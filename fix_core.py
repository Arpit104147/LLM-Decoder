"""
Fix answers: a computed weight edit (least squares) in one layer's MLP output matrix.

You pick positions (in saved traces, or in a corrected copy of a reply) and the token the model should have said
there. For each fix:
  key   k = what the edited matrix reads at that position (the layer's neuron activations), times the factor its
            output is scaled by (an expert's router weight, the shared expert's gate; 1 for a dense MLP)
  goal  r = the change the MLP's raw output needs so the wanted token wins by `margin`. Found with the real model:
            a direction toward the wanted token's output row (through the MLP's output norm when the model has
            one), scaled by a line search through the later layers and refined a few times
Then, per edited matrix, the smallest change to its columns S, measured on the activations of other saved chats
(so their outputs move as little as possible), that gives exactly r for every key and exactly 0 for protected keys:
  ΔW_S = R (K A⁻¹ Kᵀ)⁻¹ K A⁻¹,   A = covariance of the kept activations on S (+ a small ridge)

What gets edited in layer L:
  dense MLP              blk.L.ffn_down.weight                (Llama, Qwen, Mistral, Phi, Granite, Command-R…)
  dense MLP + post-norm  blk.L.ffn_down.weight, solved through the norm (Gemma 2/3, OLMo 2, LFM)
  MoE with shared expert blk.L.ffn_down_shexp.weight          (Qwen-MoE, DeepSeek, Llama 4, GLM…)
  MoE, routed only       blk.L.ffn_down_exps.weight, the expert each fixed token was sent to first (OLMoE, Qwen3-MoE,
                         GPT-OSS, Mixtral…): one solve per expert
The edit is saved as computed/<name>.npz (patches: tensor, expert or -1, columns, values to ADD) and applied after
grid / CSV / edit_weights.py edits on export and in Chat & trace.
"""
import copy
import itertools
import json
import re
import time
import uuid
import weakref

import numpy as np

try:
    import torch
    _TORCH_OK = True
except ImportError:  # pragma: no cover
    torch = None
    _TORCH_OK = False

import gguf_core as core
import trace_core as tc

_SOL = {}            # solution id -> unsaved solution
_LAST = None         # the last solve's matrices (for tests)
CHUNK = 64
MAX_FIXES = 512
BIG_EDIT_PCT = 50.0     # an edit bigger than this share of its matrix (by size) is blocked from one-click apply


def computed_dir(ws):
    return core.workspace_dir(ws) / "computed"


# ------------------------------------------------------------------ what a layer's fix edits
def _weight_shape(model, name):
    if isinstance(model.T, tc.LazyWeights):
        return tuple(model.T.shapes[name]) if name in model.T.shapes else None
    arr = model.T.get(name)
    return tuple(arr.shape) if arr is not None else None


def edit_target(model, L, part="mlp", *, allow_nonlinear=False, allow_scaled=False, allow_post_norm_moe=False):
    """{"part": mlp | attn, "kind": dense | shared | routed | attn | ssm_out | rwkv_ffn, "tensor", "post", "ff"}
    Pass allow_nonlinear=True / allow_scaled=True / allow_post_norm_moe=True (or call edit_target_universal)
    to unlock Gemma 4, Gemma 3n, Qwen3.8/4, Mamba, RWKV, scaled tensors & post-normed MoE layers."""
    if not 0 <= L < model.n_layer:
        raise ValueError(f"Layer must be 0–{model.n_layer - 1}")
    nonlinear = False
    if not model.attribution_exact:
        if not allow_nonlinear:
            raise ValueError("In this architecture a layer's output reaches the answer through later mixing steps "
                             "(Gemma 3n, Gemma 4, Qwen3.8 / Qwen4, NemoChonk, Inkling 2), so Fix answers can't edit it yet")
        nonlinear = True
    if part == "attn":
        tg = _attn_target(model, L, allow_scaled=allow_scaled, allow_nonlinear=allow_nonlinear)
        tg["nonlinear"] = bool(tg.get("nonlinear") or nonlinear)
        return tg
    post = model.post_norm_names(L)[1]
    if model.is_moe(L):
        if post and not allow_post_norm_moe:
            raise ValueError(f"Layer {L}: a mixture-of-experts layer with an output norm isn't supported yet")
        sh_name = f"blk.{L}.ffn_down_shexp.weight"
        sh_shape = _weight_shape(model, sh_name)
        if sh_shape is not None and len(sh_shape) == 2:
            sh = model.T[sh_name] if not isinstance(model.T, tc.LazyWeights) else None
            tg = {"kind": "shared", "tensor": sh_name, "post": post, "ff": int(sh_shape[1]), "W": sh}
        else:
            dn_name = f"blk.{L}.ffn_down_exps.weight"
            dn_shape = _weight_shape(model, dn_name)
            if dn_shape is None or len(dn_shape) != 3:
                raise ValueError(f"Layer {L} has no expert output matrix to edit")
            Dn = model.T[dn_name] if not isinstance(model.T, tc.LazyWeights) else None
            tg = {"kind": "routed", "tensor": dn_name, "post": post, "ff": int(dn_shape[2]), "W": Dn}
    else:
        dn_name = f"blk.{L}.ffn_down.weight"
        w_shape = _weight_shape(model, dn_name)
        kind = "dense"
        if w_shape is None or len(w_shape) != 2:
            if allow_nonlinear:
                for alt_name, alt_kind in (
                    (f"blk.{L}.ssm_out.weight", "ssm_out"),
                    (f"blk.{L}.channel_mix.value.weight", "rwkv_ffn"),
                    (f"blk.{L}.time_mix.output.weight", "rwkv_time"),
                ):
                    alt_sh = _weight_shape(model, alt_name)
                    if alt_sh is not None and len(alt_sh) == 2:
                        dn_name, w_shape, kind = alt_name, alt_sh, alt_kind
                        nonlinear = True
                        break
            if w_shape is None or len(w_shape) != 2:
                raise ValueError(f"Layer {L} has no MLP output matrix (ffn_down) to edit (Mamba / RWKV layers have none)")
        W = model.T[dn_name] if not isinstance(model.T, tc.LazyWeights) else None
        tg = {"kind": kind, "tensor": dn_name, "post": post, "ff": int(w_shape[1]), "W": W}
    scale_t = _unwrap_scale(model, tg["tensor"])
    if scale_t is not None and not allow_scaled:
        _refuse_scaled(model, tg["tensor"])
    tg["scale_tensor"] = scale_t
    tg["nonlinear"] = nonlinear
    tg["part"] = "mlp"
    tg["layer"] = L
    return tg


def edit_target_universal(model, L, part="mlp"):
    """Universal edit_target supporting Gemma 4, 3n, Qwen3.8/4, Mamba, RWKV, scaled tensors & normed MoE."""
    return edit_target(model, L, part=part, allow_nonlinear=True, allow_scaled=True, allow_post_norm_moe=True)


def _unwrap_scale(model, name):
    """Return separate scale tensor multiplying `name`, or None if unscaled."""
    scaled = getattr(model, "scaled", ())
    if name not in scaled:
        return None
    if isinstance(scaled, dict):
        return scaled.get(name)
    for cand in (name + ".scale", name[:-len("weight")] + "scale" if name.endswith("weight") else ""):
        if cand and cand in model.T:
            return model.T[cand]
    return np.array(1.0, dtype=np.float32)


def _refuse_scaled(model, name):
    """A weight the file multiplies by a scale tensor can't be edited directly: the change would be off by the scale."""
    if name in getattr(model, "scaled", ()):
        raise ValueError(f"{name} is multiplied by a separate scale tensor in this file, so it can't be fixed by "
                         "editing it. Pick another layer.")


def _attn_target(model, L, *, allow_scaled=False, allow_nonlinear=False):
    nonlinear = False
    if type(model).block is not tc.Model.block:
        if not allow_nonlinear:
            raise ValueError(f"Layer {L}: attention edits need the standard layer layout (not hybrid Mamba / RWKV blocks)")
        nonlinear = True
    if isinstance(model.T, tc.LazyWeights) or nonlinear:
        cands = (f"blk.{L}.attn_output.weight", f"blk.{L}.ssm_out.weight",
                 f"blk.{L}.shortconv.out_proj.weight", f"blk.{L}.time_mix.output.weight")
        name = next((c for c in cands if _weight_shape(model, c) is not None), None)
        w_shape = _weight_shape(model, name) if name else None
        if name is None or w_shape is None or len(w_shape) != 2:
            raise ValueError(f"Layer {L} has no attention output matrix to edit")
        W = None if isinstance(model.T, tc.LazyWeights) else model.T.get(name)
        b_name = name[:-len("weight")] + "bias"
        b = model.T.get(b_name) if (name.endswith("weight") and _weight_shape(model, b_name) is not None) else None
    else:
        W = model.out_proj(L)
        if W is None or getattr(W, "ndim", 0) != 2:
            raise ValueError(f"Layer {L} has no attention output matrix to edit")
        name = next((n for n, v in model.T.items() if v is W), None)
        if name is None:
            raise ValueError(f"Layer {L}: can't find the attention output tensor")
        w_shape = tuple(W.shape)
        b = model.T.get(name[:-len("weight")] + "bias") if name.endswith("weight") else None
    scale_t = _unwrap_scale(model, name)
    if scale_t is not None and not allow_scaled:
        _refuse_scaled(model, name)
    return {"part": "attn", "kind": "attn", "tensor": name, "post": model.post_norm_names(L)[0], "ff": int(w_shape[1]),
            "W": W, "bias": b, "layer": L, "scale_tensor": scale_t, "nonlinear": nonlinear}


def apply_scale_reparam(delta_eff, scale_tensor, eps=1e-6):
    """Exact inverse scale re-parameterization: Delta_stored = Delta_eff / safe_scale."""
    d_eff = np.asarray(delta_eff, dtype=np.float64)
    if scale_tensor is None:
        return d_eff
    s = np.asarray(scale_tensor, dtype=np.float64)
    if s.ndim == 1 and s.size == d_eff.shape[0]:
        s = s[:, None]
    elif s.ndim == 1 and s.size == d_eff.shape[1]:
        s = s[None, :]
    safe_s = np.where(np.abs(s) < eps, np.where(s < 0, -eps, eps), s)
    return d_eff / safe_s


def invert_post_norm_delta(y, z_target, gamma, eps=1e-6, iters=4, damp=1e-4):
    """Damped Gauss-Newton RMSNorm inversion solving RMSNorm(y + dy; gamma) ≈ z_target."""
    y64 = np.asarray(y, dtype=np.float64).reshape(-1)
    zt = np.asarray(z_target, dtype=np.float64).reshape(-1)
    g = np.asarray(gamma, dtype=np.float64).reshape(-1)
    d = y64.size
    dy = np.zeros_like(y64)

    def _rms(v):
        r = float(np.sqrt(np.mean(v * v) + float(eps)))
        return g * (v / r), r

    for _ in range(max(1, int(iters))):
        yc = y64 + dy
        zc, r = _rms(yc)
        err = zt - zc
        if float(np.linalg.norm(err)) < 1e-7:
            break
        # Exact RMSNorm Jacobian: J = diag(g)/r * (I - yc yc^T / (d * r^2))
        gs = g / r
        proj_c = yc / (float(np.sqrt(d)) * r)
        # Apply J and solve (J^T J + damp I) step = J^T err via exact dense solve when d <= 512, else GD step
        if d <= 512:
            J = gs[:, None] * (np.eye(d, dtype=np.float64) - np.outer(proj_c, proj_c))
            A = J.T @ J + float(damp) * np.eye(d, dtype=np.float64)
            step = np.linalg.solve(A, J.T @ err)
        else:
            # Matrix-free J^T err step with optimal step-size alpha
            ge = gs * err
            jt_err = ge - proj_c * float(np.dot(proj_c, ge))
            jt_j_s = gs * (jt_err - proj_c * float(np.dot(proj_c, jt_err)))
            alpha = float(np.dot(jt_err, jt_err)) / (float(np.dot(jt_j_s, jt_j_s)) + float(damp) * float(np.dot(jt_err, jt_err)) + 1e-12)
            step = alpha * jt_err
        # Backtracking check
        cur_norm = float(np.linalg.norm(err))
        for bt in (1.0, 0.5, 0.25):
            cand = dy + bt * step
            if float(np.linalg.norm(zt - _rms(y64 + cand)[0])) < cur_norm:
                dy = cand
                break
    return dy


def solve_universal_nonlinear(
    W_base,
    K_goal,
    eval_fn,
    *,
    K_protect=None,
    rank=4,
    steps=18,
    lr=0.05,
    reg_norm=1e-4,
    seed=42,
    scale_tensor=None,
):
    """Universal null-space constrained low-rank nonlinear surgery (for Gemma 4, 3n, Mamba, RWKV, scaled/normed blocks).

    Parameterizes Delta_eff = U @ V^T @ P_null(K_protect) where P_null = I - U0 U0^T from AlphaEdit thin SVD,
    optimizing tiny rank-r coordinates directly against exact nonlinear `eval_fn(W_eff) -> scalar_loss`!
    Returns (delta_stored, info_dict).
    """
    import alpha_edit as _ae
    import torch

    W0 = np.asarray(W_base, dtype=np.float64)
    d_out, d_in = W0.shape
    r = max(1, min(int(rank), min(d_out, d_in)))
    U0 = None
    if K_protect is not None and np.asarray(K_protect).size > 0:
        Kp = np.asarray(K_protect, dtype=np.float64)
        if Kp.ndim == 1:
            Kp = Kp[:, None]
        if Kp.shape[0] != d_in and Kp.shape[1] == d_in:
            Kp = Kp.T
        U0, _ = _ae.fit_thin_basis(Kp, max_rank=min(64, d_in), energy_thresh=1e-10)

    rng = np.random.default_rng(int(seed))
    Kg = np.asarray(K_goal, dtype=np.float64)
    if Kg.ndim == 1:
        Kg = Kg[:, None]
    if Kg.shape[0] != d_in and Kg.shape[1] == d_in:
        Kg = Kg.T

    # Initialize V strictly in the goal span projected orthogonal to protected keys K_protect
    Q_v = Kg[:, :r] if Kg.shape[1] >= r else np.concatenate([Kg, rng.standard_normal((d_in, r - Kg.shape[1]))], axis=1)
    if U0 is not None and U0.size > 0:
        Q_v = Q_v - U0 @ (U0.T @ Q_v)
    Q_v, _ = np.linalg.qr(Q_v, mode="reduced")
    r_eff = Q_v.shape[1]
    V_fixed = Q_v.T  # [r_eff, d_in], guaranteed V_fixed @ K_protect == 0!

    # Optimize ONLY U [d_out, r_eff] — tiny vector! Uses PyTorch autograd if eval_fn accepts torch.Tensor, else SPSA.
    W0_t = torch.tensor(W0, dtype=torch.float32)
    V_t = torch.tensor(V_fixed, dtype=torch.float32)
    U_p = torch.zeros((d_out, r_eff), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([U_p], lr=float(lr))

    used_autograd = True
    try:
        test_l = eval_fn(W0_t + U_p @ V_t)
        if not isinstance(test_l, torch.Tensor) or not test_l.requires_grad:
            used_autograd = False
    except Exception:
        used_autograd = False

    losses = []
    if used_autograd:
        for _ in range(max(1, int(steps))):
            opt.zero_grad()
            delta_t = U_p @ V_t
            loss_t = eval_fn(W0_t + delta_t) + float(reg_norm) * delta_t.pow(2).sum()
            loss_t.backward()
            opt.step()
            losses.append(float(loss_t.item()))
        d_eff = (U_p.detach().double().numpy()) @ V_fixed
    else:
        U_np = np.zeros((d_out, r_eff), dtype=np.float64)
        eps = 1e-3
        for s_i in range(max(1, int(steps))):
            Z = rng.choice([-1.0, 1.0], size=U_np.shape)
            lp = float(eval_fn(W0 + (U_np + eps * Z) @ V_fixed))
            lm = float(eval_fn(W0 + (U_np - eps * Z) @ V_fixed))
            g = ((lp - lm) / (2.0 * eps)) * Z + 2.0 * float(reg_norm) * U_np
            U_np -= float(lr) * g
            losses.append(0.5 * (lp + lm))
        d_eff = U_np @ V_fixed

    if U0 is not None and U0.size > 0:
        d_eff = _ae.proj_null_np(d_eff, U0)
    d_stored = apply_scale_reparam(d_eff, scale_tensor)
    prot_leak = float(np.linalg.norm(d_eff @ Kp)) if (K_protect is not None and np.asarray(K_protect).size > 0) else 0.0
    return d_stored, {
        "mode": "autograd" if used_autograd else "spsa_nullspace",
        "rank": int(r_eff),
        "init_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "protected_leak": prot_leak,
        "scale_reparam": scale_tensor is not None,
    }


def editable_layers(model, part="mlp"):
    out = []
    for L in range(model.n_layer):
        try:
            edit_target(model, L, part)
            out.append(L)
        except ValueError:
            pass
    return out


# ------------------------------------------------------------------ running parts of the model
_PFX = {}          # the last prefix read: {"model", "ids", "st"} (token fixes of one answer share most of their text)


def _forget_prefix():
    _PFX.clear()


def _prefix_state(model, ids):
    """Every layer's state after reading ids (positions 0..len-1). Starts from the last prefix read when ids extends
    it (same model, same weights), so the token fixes of one answer don't re-read the whole reply each time."""
    ids = [int(i) for i in ids]
    c = _PFX
    if c.get("model") is not None and c["model"]() is model and len(c["ids"]) <= len(ids) and ids[:len(c["ids"])] == c["ids"]:
        st, start = copy.deepcopy(c["st"]), len(c["ids"])
    else:
        st, start = tc.State(model.n_layer), 0
    rec = tc.NullRecorder()
    for s0 in range(start, len(ids), CHUNK):
        x = model.embed(ids[s0:s0 + CHUNK])
        pos = np.arange(s0, s0 + len(x))
        for L in range(model.n_layer):
            x = model.block(L, x, pos, st, rec)[0].astype(np.float32, copy=False)
    _PFX.update(model=weakref.ref(model), ids=ids, st=copy.deepcopy(st))     # weak: an unloaded model can be freed
    return st


def _moe_rows(rec, L):
    if f"moe{L}_ids" not in rec.cols:
        return None
    return {k: np.concatenate(rec.cols[f"moe{L}_{k}"]) for k in ("ids", "w", "sg")}


def _upto(model, st, tok, pos, L):
    """The token at `pos` through layers 0..L (st's layers 0..L then include pos, the later ones don't yet).
    Returns the parts of layer L: neuron activations, residual after it, the MLP output it added, routing."""
    rec, x, p = tc.Recorder(), model.embed([tok]), np.array([pos])
    x_in = x
    for l in range(L + 1):
        if l == L:
            x_in = x
        out = model.block(l, x, p, st, rec)
        x = out[0].astype(np.float32, copy=False)
    moe = _moe_rows(rec, L)
    return {"act": out[1][0].astype(np.float64), "x": x, "m_out": out[4][0].astype(np.float64),
            "x_in": x_in[0].astype(np.float64), "a_out": out[3][0].astype(np.float64),
            "hv": np.asarray(out[2], np.float64)[0].reshape(-1),
            "moe": {k: v[0] for k, v in moe.items()} if moe else None}


def _finish(model, st, x, pos, L):
    """Residual after layer L at `pos` -> (logits, final residual), on a copy of the state."""
    st, rec, p = copy.deepcopy(st), tc.NullRecorder(), np.array([pos])
    for l in range(L + 1, model.n_layer):
        x = model.block(l, x, p, st, rec)[0].astype(np.float32, copy=False)
    return model.logits(model.final(x))[0].astype(np.float64), x[0].astype(np.float64)


def _keys(model, tg, parts):
    """[(group, key)] for one position: group = expert index for routed experts, else None."""
    act, moe = parts["act"], parts["moe"]
    if tg["kind"] == "attn":
        return [(None, parts["hv"][:tg["ff"]])]
    if tg["kind"] == "dense":
        return [(None, act[:tg["ff"]])]
    ids = np.atleast_1d(moe["ids"])
    k = len(ids)
    if tg["kind"] == "shared":
        ffe = (act.shape[-1] - tg["ff"]) // k
        return [(None, act[k * ffe:k * ffe + tg["ff"]] * float(moe["sg"]))]
    ffe = tg["ff"]
    w = np.atleast_1d(moe["w"])
    return [(int(ids[s]), act[s * ffe:(s + 1) * ffe] * (1.0 if model.moe_weight_before else float(w[s]))) for s in range(k)]


def _raw(model, tg, parts, L):
    """The edited matrix's output before the output norm (dense MLP, or attention)."""
    W = tg["W"]
    if tg["part"] == "attn":
        return parts["hv"][:tg["ff"]] @ W.T.astype(np.float64) + (tg["bias"] if tg["bias"] is not None else 0)
    b = model.w(L, "ffn_down.bias")
    return parts["act"][:tg["ff"]] @ W.T.astype(np.float64) + (b if b is not None else 0)


def _rest_of_layer(model, L, x_mid):
    """The MLP half of a standard layer on a new residual (what the attention output feeds). x_mid: [D] or [n, D]."""
    if np.ndim(x_mid) == 2:
        return np.stack([_rest_of_layer(model, L, r) for r in x_mid]) if model.is_moe(L) else _rest_rows(model, L, x_mid)
    return _rest_rows(model, L, np.asarray(x_mid)[None])[0]


def _rest_rows(model, L, X):
    pa, pf = model.post_norm_names(L)
    if pa and model.w(L, "ffn_norm.weight") is not None:
        fn = f"blk.{L}.ffn_norm.weight"
    elif model.w(L, "attn_norm.weight") is None:
        fn = None
    else:
        fn = model.pre_ffn_norm(L)
    X = np.asarray(X, np.float64)
    h2 = model.norm(X.astype(np.float32), fn) if fn else X.astype(np.float32)
    _act, m = model.ffn(L, h2, None)
    m, _div = model._post(m, pf)
    return X + float(model.res_scale) * m.astype(np.float64)


def _resid(model, tg, parts, dm, L):
    """Residual after layer L at the position when the MLP's raw output changes by dm."""
    x = parts["x"][0].astype(np.float64)
    rs = float(model.res_scale)
    if tg["part"] == "attn":
        if tg["post"]:
            a_new = rs * model._post((parts["raw"] + dm)[None].astype(np.float32), tg["post"])[0][0].astype(np.float64)
        else:
            a_new = parts["a_out"] + rs * dm
        if model.parallel:                             # attention and MLP read the same input: only the sum changes
            return x - parts["a_out"] + a_new
        return _rest_of_layer(model, L, parts["x_in"] + a_new)   # the MLP of this layer reads the new attention output
    if tg["post"]:
        x_mid = x - parts["m_out"]
        y = model._post((parts["raw"] + dm)[None].astype(np.float32), tg["post"])[0][0].astype(np.float64)
        return x_mid + rs * y
    return x + rs * dm


def _margin(lg, t):
    o = lg.copy()
    o[t] = -np.inf
    j = int(o.argmax())
    return lg[t] - lg[j], j


def _probs(lg):
    e = np.exp(lg - lg.max())
    return e / e.sum()


def _score_diff(model, X, t, j):
    """score(t) − score(j) for final residuals X [n, D] (final norm, output rows t and j, bias, scale, softcap)."""
    xf = model.final(np.asarray(X, np.float32)).astype(np.float64)
    yt, yj = xf @ model.U[t].astype(np.float64), xf @ model.U[j].astype(np.float64)
    if model.out_bias is not None:
        yt, yj = yt + float(model.out_bias[t]), yj + float(model.out_bias[j])
    if model.logit_scale != 1.0:
        yt, yj = yt / model.logit_scale, yj / model.logit_scale
    if model.softcap_final:
        c = float(model.softcap_final)
        yt, yj = np.tanh(yt / c) * c, np.tanh(yj / c) * c
    return yt - yj


def _vjp(fn, v, g=None, rel=1e-2):
    """gᵀ·J of a row-wise map fn (R^D -> R^D, or -> R when g is None) at v, by central differences over all D
    coordinates at once (exact for linear maps; a 1% step: smaller ones drown in float32 rounding through an MLP)."""
    v = np.asarray(v, np.float64)
    D = len(v)
    h = rel * (float(np.sqrt(np.mean(v ** 2))) + 1e-6)
    out = np.zeros(D)
    for i0 in range(0, D, 1024):
        n = min(1024, D - i0)
        E = np.zeros((n, D))
        E[np.arange(n), i0 + np.arange(n)] = h
        yp, ym = np.asarray(fn(v + E), np.float64), np.asarray(fn(v - E), np.float64)
        out[i0:i0 + n] = ((yp - ym) if g is None else (yp - ym) @ g) / (2 * h)
    return out


def L_of(tg):
    return int(tg["layer"])


def _torch_norm(x_t, w_np, b_np, norm_kind, eps):
    if w_np is None and norm_kind != "layer":
        return x_t
    if norm_kind == "layer":
        mu = x_t.mean(dim=-1, keepdim=True)
        xc = x_t - mu
        var = (xc * xc).mean(dim=-1, keepdim=True)
        y = xc / torch.sqrt(var + float(eps))
        if w_np is not None:
            y = y * torch.tensor(np.asarray(w_np, np.float64), dtype=torch.float64)
        if b_np is not None:
            y = y + torch.tensor(np.asarray(b_np, np.float64), dtype=torch.float64)
        return y
    rms = torch.sqrt((x_t * x_t).mean(dim=-1, keepdim=True) + float(eps))
    y = x_t / rms
    if w_np is not None:
        y = y * torch.tensor(np.asarray(w_np, np.float64), dtype=torch.float64)
    return y


def _direction_autograd(model, tg, parts, t, j, x_final):
    """Exact analytic gradient of score(t) - score(j) via PyTorch autograd (100x-1000x faster than 2*D _vjp)."""
    if not _TORCH_OK:
        return None
    if tg["part"] == "attn" and not model.parallel:
        return None  # falls back cleanly for attention -> same-layer MLP path
    if tg["post"] and type(model)._post is not tc.Model._post:
        return None
    try:
        xf = torch.tensor(np.asarray(x_final, np.float64), dtype=torch.float64, requires_grad=True)
        xf_n = _torch_norm(xf, model.out_norm, getattr(model, "out_norm_b", None), model.norm_kind, model.eps)
        u_diff = torch.tensor(np.asarray(model.U[t], np.float64) - np.asarray(model.U[j], np.float64), dtype=torch.float64)
        if model.out_bias is None and model.logit_scale == 1.0 and not model.softcap_final:
            margin = torch.dot(xf_n, u_diff)
        else:
            ut = torch.tensor(np.asarray(model.U[t], np.float64), dtype=torch.float64)
            uj = torch.tensor(np.asarray(model.U[j], np.float64), dtype=torch.float64)
            yt = torch.dot(xf_n, ut)
            yj = torch.dot(xf_n, uj)
            if model.out_bias is not None:
                yt = yt + float(model.out_bias[t])
                yj = yj + float(model.out_bias[j])
            if model.logit_scale != 1.0:
                yt = yt / float(model.logit_scale)
                yj = yj / float(model.logit_scale)
            if model.softcap_final:
                c = float(model.softcap_final)
                yt = torch.tanh(yt / c) * c
                yj = torch.tanh(yj / c) * c
            margin = yt - yj
        g = torch.autograd.grad(margin, xf)[0]
        if tg["post"]:
            w_post = model.T.get(tg["post"])
            b_name = tg["post"][:-len("weight")] + "bias" if tg["post"].endswith("weight") else ""
            b_post = model.T.get(b_name) if (b_name and b_name in model.T) else None
            raw = torch.tensor(np.asarray(parts["raw"], np.float64), dtype=torch.float64, requires_grad=True)
            y_post = _torch_norm(raw, w_post, b_post, model.norm_kind, model.eps)
            g = torch.autograd.grad(y_post, raw, grad_outputs=g.detach())[0]
        out = g.detach().numpy()
        if not np.all(np.isfinite(out)):
            return None
        return out / (np.linalg.norm(out) + 1e-12)
    except Exception:
        return None


def _direction(model, tg, parts, t, j, x_final):
    """Steepest direction, per unit of change, in the edited matrix's raw output that raises token t's score over
    token j's: exact PyTorch autograd along the direct path when available, with automatic central-diff _vjp fallback."""
    ag = _direction_autograd(model, tg, parts, t, j, x_final)
    if ag is not None:
        return ag
    g = _vjp(lambda X: _score_diff(model, X, t, j), x_final)            # d margin / d final residual
    if tg["part"] == "attn" and not model.parallel:                      # this layer's MLP re-reads the attention output
        g = _vjp(lambda X: _rest_of_layer(model, L_of(tg), X), parts["x_in"] + parts["a_out"], g)
    if tg["post"]:                                                       # residual += res_scale · norm(raw)
        g = _vjp(lambda Y: model._post(np.asarray(Y, np.float32), tg["post"])[0], parts["raw"], g)
    return g / (np.linalg.norm(g) + 1e-12)


def _goal(model, tg, st, parts, pos, L, t, margin, log):
    """Smallest change of the MLP's raw output (along refined score directions) that makes t win by margin.
    Returns (dm, logits before, logits with dm, residual change)."""
    dm = np.zeros(model.D)
    run = lambda d: _finish(model, st, _resid(model, tg, parts, d, L)[None].astype(np.float32), pos, L)
    lg0, xf = run(dm)
    m, j = _margin(lg0, t)
    if m >= margin:
        return dm, lg0, lg0
    base = np.linalg.norm(parts["raw"] if tg["post"] else parts["x"][0]) + 1e-6
    for _round in range(4):
        g = _direction(model, tg, parts, t, j, xf)
        lo, hi, got = 0.0, None, None
        a = 0.02 * base
        best_a, best_m = 0.0, m
        for _ in range(18):
            lg = run(dm + a * g)[0]
            ma = _margin(lg, t)[0]
            if ma >= margin:
                hi, got = a, lg
                break
            if ma > best_m:
                best_a, best_m = a, ma
            lo, a = a, a * 2
        if hi is None:                               # not reached along this direction: keep the step that came closest
            dm = dm + best_a * g
            lg_, xf = run(dm)
            m, j = _margin(lg_, t)
            continue
        for _ in range(7):                           # bisect to the smallest step that still reaches the margin
            mid = (lo + hi) / 2
            lg = run(dm + mid * g)[0]
            if _margin(lg, t)[0] >= margin:
                hi, got = mid, lg
            else:
                lo = mid
        return dm + hi * g, lg0, got
    log(f"  could not make the token win by {margin} at position {pos}; using the closest change found")
    return dm, lg0, run(dm)[0]


_GOALS = {"model": None, "cache": {}}     # goals already found: settings that edit the same layer share them
_ACTIVE = []                               # patches currently added to the model (part of the goal's key)
_TOKEN = itertools.count()


class _Saved(list):
    pass


def goal(model, tg, st, parts, ids, pos, L, t, margin, log):
    """_goal, remembered: (dm, {"was", "was_p", "target_p_before", "goal_target_p"}). The same fix at the same layer
    with the same weights (no patch in place, or the same ones) always has the same goal, so trying several settings
    (rank, strength, mode) on one layer computes it once."""
    c = _GOALS
    if c["model"] is None or c["model"]() is not model:
        c.update(model=weakref.ref(model), cache={})
    key = (tg["part"], int(L), tuple(int(i) for i in ids[:pos + 1]), int(pos), int(t), float(margin), tuple(_ACTIVE))
    if key not in c["cache"]:
        dm, lg0, lg1 = _goal(model, tg, st, parts, pos, L, t, margin, log)
        p0, p1 = _probs(lg0), _probs(lg1)
        if len(c["cache"]) >= 20000:
            c["cache"].clear()
        c["cache"][key] = (dm, {"was": int(lg0.argmax()), "was_p": float(p0.max()), "target_p_before": float(p0[t]),
                                "goal_target_p": float(p1[t])})
    dm, info = c["cache"][key]
    return dm.copy(), dict(info)


def forget_goals():
    _GOALS.update(model=None, cache={})


def forced(model, ids):
    """Teacher-forced pass over ids: the trace arrays (as a saved trace has them) for positions 0..len-2."""
    st, rec = tc.State(model.n_layer), tc.Recorder()
    for s0 in range(0, len(ids) - 1, CHUNK):
        chunk = ids[s0:min(s0 + CHUNK, len(ids) - 1)]
        lg = model.logits(model.forward(chunk, st, rec))
        tc._record_preds(rec, lg, ids[s0 + 1:s0 + 1 + len(chunk)])
    return tc._pack(model, rec)


def _position_parts(model, tg, ids, pos, L, st=None):
    st = st if st is not None else _prefix_state(model, ids[:pos])
    parts = _upto(model, st, ids[pos], pos, L)
    if tg["post"] or tg["part"] == "attn":
        parts["raw"] = _raw(model, tg, parts, L)
    return st, parts


def _trace_keys(ws, model, which, tid, L, tg):
    """{group: keys [n, ff]} at every position of a saved trace, for the weights being edited."""
    info, A = tc._open_trace(ws, tid)
    mk = f"moe{L}_ids"
    if info.get("weights") == which and not tc._stale(ws, info) and "act" in A and (tg["kind"] in ("dense", "attn") or mk in A):
        act = A["act"][:, L].astype(np.float64)
        hv = A["heads"][:, L].astype(np.float64)
        moe = {k: A[f"moe{L}_{k}"] for k in ("ids", "w", "sg")} if tg["kind"] in ("shared", "routed") else None
    else:
        ids = info["ids"][:-1]
        st, rec, acts, hvs = tc.State(model.n_layer), tc.Recorder(), [], []
        for s0 in range(0, len(ids), CHUNK):
            x = model.embed(ids[s0:s0 + CHUNK])
            pos = np.arange(s0, s0 + len(x))
            for l in range(L + 1):
                r = model.block(l, x, pos, st, rec)
                x = r[0].astype(np.float32, copy=False)
            acts.append(r[1])
            hvs.append(np.asarray(r[2]).reshape(len(x), -1))
        act = np.concatenate(acts).astype(np.float64)
        hv = np.concatenate(hvs).astype(np.float64)
        moe = _moe_rows(rec, L)
    if tg["kind"] == "attn":
        return {None: hv[:, :tg["ff"]]}
    out = {}
    if tg["kind"] == "routed":
        ffe, k = tg["ff"], moe["ids"].shape[1]
        wf = np.ones_like(moe["w"]) if model.moe_weight_before else moe["w"]
        for s in range(k):
            keys = act[:, s * ffe:(s + 1) * ffe] * wf[:, s:s + 1]
            for e in np.unique(moe["ids"][:, s]):
                out.setdefault(int(e), []).append(keys[moe["ids"][:, s] == e])
        return {e: np.concatenate(v) for e, v in out.items()}
    if tg["kind"] == "shared":
        k = moe["ids"].shape[1]
        ffe = (act.shape[1] - tg["ff"]) // k if act.shape[1] > tg["ff"] else 0
        return {None: act[:, k * ffe:k * ffe + tg["ff"]] * moe["sg"][:, None]}
    return {None: act[:, :tg["ff"]]}


def _own_logprobs(model, ids):
    """Log-probability of each next token of ids and the top token, at every position."""
    st, rec, lps, tops = tc.State(model.n_layer), tc.NullRecorder(), [], []
    for s0 in range(0, len(ids) - 1, CHUNK):
        lg = model.logits(model.forward(ids[s0:min(s0 + CHUNK, len(ids) - 1)], st, rec)).astype(np.float64)
        m = lg.max(-1, keepdims=True)
        lse = (m + np.log(np.exp(lg - m).sum(-1, keepdims=True)))[:, 0]
        nxt = np.asarray(ids[s0 + 1:s0 + 1 + len(lg)])
        lps.append(lg[np.arange(len(lg)), nxt] - lse)
        tops.append(lg.argmax(-1))
    return np.concatenate(lps), np.concatenate(tops)


def _fix_ids(ws, f):
    return list(f["ids"]) if f.get("ids") is not None else tc._open_trace(ws, f["trace"])[0]["ids"]


def goal_costs(ws, fixes, layers, margin=1.0, which="edited", log=print, part="mlp"):
    """For each candidate layer: how far the residual must move (mean over the fixes) relative to that layer's
    typical MLP output. Lower = a smaller edit there. Returns [{"layer", "cost", ...}]."""
    model, tok = tc.get_model(ws, which, log)
    out = []
    bases = {}
    for L in layers:
        tg = edit_target(model, L, part)
        goals, typ = [], []
        for n, f in enumerate(fixes):
            tc.check_stop()
            ids, pos, t = _fix_ids(ws, f), int(f["pos"]), int(f["target"])
            if n not in bases:
                bases[n] = _prefix_state(model, ids[:pos])
            st, parts = _position_parts(model, tg, ids, pos, L, copy.deepcopy(bases[n]))
            dm, _info = goal(model, tg, st, parts, ids, pos, L, t, float(margin), lambda m: None)
            goals.append(float(np.linalg.norm(_resid(model, tg, parts, dm, L) - parts["x"][0])))
            typ.append(float(np.linalg.norm(parts["a_out"] if part == "attn" else parts["m_out"])) + 1e-9)
        out.append({"layer": L, "part": part, "cost": float(np.mean(goals) / np.mean(typ)), "goal_norms": [round(g, 3) for g in goals],
                    "typical_mlp_output": round(float(np.mean(typ)), 3), "kind": tg["kind"]})
        log(f"  layer {L} {'attention' if part == 'attn' else 'MLP'} ({tg['kind']}): residual push needed {np.mean(goals):.2f} "
            f"vs its output {np.mean(typ):.2f} -> cost {out[-1]['cost']:.2f}")
    return out


def _fit(K, R, C, nS, n_fix):
    """Columns S (neurons strongly active on the fixes, relative to how active they are elsewhere) and the
    smallest change dW on them, in the metric of the kept activations, with dW·k = r exactly for every key."""
    ff = K.shape[1]
    d = np.diag(C)
    eps = 1e-4 * float(np.mean(d)) + 1e-12
    if nS >= ff:
        S = np.arange(ff)
    else:
        score = (K[:n_fix] ** 2).sum(0) / (d + float(np.mean(d)))
        S = np.sort(np.argsort(-score)[:nS])
    Ks = K[:, S]
    A = C[np.ix_(S, S)] + eps * np.eye(len(S))
    AiKt = np.linalg.solve(A, Ks.T)                                   # [s, n]
    M = Ks @ AiKt
    M += 1e-9 * np.trace(M) / len(M) * np.eye(len(M))
    dW = (R.T @ np.linalg.solve(M, AiKt.T)).astype(np.float32)        # [D, s]
    fit = float(np.linalg.norm(dW @ Ks.T - R.T) / (np.linalg.norm(R) + 1e-12))
    return S, dW, fit


def _fit_general(K, R, C, nS, n_fix, rank, strength):
    """One shared correction of rank <= `rank` for all the fixes (instead of one exact answer per fix):
    minimise  sum_fix |dW k - r|^2 + 3 sum_protect |dW k|^2 + lam * (change of the output on the kept activations),
    lam = strength x (energy of the fix keys / energy of the kept keys). With M = K'K + lam C the best rank-r dW is the
    truncated SVD of R'K M^-1/2, times M^-1/2. Returns (columns, dW, relative miss on the fixes)."""
    ff = K.shape[1]
    d = np.diag(C)
    if nS >= ff:
        S = np.arange(ff)
    else:
        score = (K[:n_fix] ** 2).sum(0) / (d + float(np.mean(d)))
        S = np.sort(np.argsort(-score)[:nS])
    w = np.ones(len(K))
    w[n_fix:] = 3.0
    Kw = K[:, S] * np.sqrt(w)[:, None]
    Rw = R * np.sqrt(w)[:, None]
    G = Kw.T @ Kw
    Cs = C[np.ix_(S, S)]
    lam = float(strength) * float(np.trace(G)) / (float(np.trace(Cs)) + 1e-12)
    M = G + lam * Cs + 1e-6 * float(np.trace(G)) / len(G) * np.eye(len(G))
    ev, V = np.linalg.eigh(M)
    ev = np.maximum(ev, 1e-12 * ev.max())
    Mih = (V / np.sqrt(ev)) @ V.T
    B = Rw.T @ Kw @ Mih                                               # [D, s]
    U, sv, Vt = np.linalg.svd(B, full_matrices=False)
    r = max(1, min(int(rank), len(sv)))
    dW = (((U[:, :r] * sv[:r]) @ Vt[:r]) @ Mih).astype(np.float32)
    fit = float(np.linalg.norm(dW @ K[:n_fix, S].T - R[:n_fix].T) / (np.linalg.norm(R[:n_fix]) + 1e-12))
    return S, dW, fit


def _patch_matrix(model, p):
    name = p["tensor"]
    ex = int(p["expert"])
    if isinstance(model.T, tc.LazyWeights):
        if ex >= 0:
            if name in model.T.pinned:
                return model.T.pinned[name][ex]
            return model.T._get_slice(name, ex)
        W = model.T[name]
        return W
    W = model.T[name]
    return W[ex] if ex >= 0 else W


def _apply(model, patches):
    """Add the patches in place (or pin patched copies in LazyWeights); returns what _restore needs."""
    _forget_prefix()                                   # states read with the old weights are no longer valid
    saved = _Saved()
    saved.token = next(_TOKEN)
    if isinstance(model.T, tc.LazyWeights):
        saved.lazy_restore = []
        for p in patches:
            name = p["tensor"]
            ex = int(p["expert"])
            was_pinned = name in model.T.pinned
            prev_val = model.T.pinned[name].copy() if was_pinned else None
            if ex >= 0:
                # Only materialize a dict-backed override for touched experts, or full pinned array if already pinned
                base_arr = model.T.pinned[name] if was_pinned else np.array(
                    [model.T._get_slice(name, ei) for ei in range(model.T.shapes[name][0])], dtype=np.float32
                )
                model.T.pinned[name] = base_arr
                base_arr[ex][:, p["cols"]] += p["delta"]
            else:
                base_arr = np.array(model.T[name], dtype=np.float32, copy=True) if not was_pinned else model.T.pinned[name]
                model.T.pinned[name] = base_arr
                base_arr[:, p["cols"]] += p["delta"]
            saved.lazy_restore.append((model.T, name, was_pinned, prev_val))
        _ACTIVE.append(saved.token)
        return saved
    for p in patches:
        M = _patch_matrix(model, p)
        saved.append((M, p["cols"], M[:, p["cols"]].copy()))
        M[:, p["cols"]] += p["delta"]
    _ACTIVE.append(saved.token)
    return saved


def _restore(saved):
    _forget_prefix()
    lazy_r = getattr(saved, "lazy_restore", None)
    if lazy_r is not None:
        for lw, name, was_pinned, prev_val in reversed(lazy_r):
            if was_pinned:
                lw.pinned[name] = prev_val
            else:
                lw.pinned.pop(name, None)
    else:
        for M, cols, orig in reversed(saved):
            M[:, cols] = orig
    tok = getattr(saved, "token", None)
    if tok in _ACTIVE:
        _ACTIVE.remove(tok)


def _logits_at(model, ids, pos):
    st = _prefix_state(model, ids[:pos])
    parts = _upto(model, st, ids[pos], pos, model.n_layer - 1)
    return model.logits(model.final(parts["x"]))[0].astype(np.float64)


def _solve_layer(ws, model, tok, fixes, L, neurons, margin, which, keep, keep_traces, protect, log, mode="exact",
                 rank=4, strength=0.5, part="mlp", goal_fn=None, exclude=()):
    """One layer's computed edit for these fixes (with any earlier edits already in place in the model).
    goal_fn(i, fix, tg, st, parts) -> (dm, info): the change each fix needs from this part (default: enough to make
    the right token win by the margin). Returns (patches, rows, info)."""
    tg = edit_target(model, L, part)
    D = model.D
    keys, rows = [], []                       # keys: (group, key, goal)
    for i, f in enumerate(fixes):
        tc.check_stop()
        ids, pos, t = _fix_ids(ws, f), int(f["pos"]), int(f["target"])
        st, parts = _position_parts(model, tg, ids, pos, L)
        dm, gi = goal(model, tg, st, parts, ids, pos, L, t, margin, log) if goal_fn is None else goal_fn(i, f, tg, st, parts)
        g, k = _keys(model, tg, parts)[0]                            # routed: the expert the token was sent to first
        keys.append((g, k, dm))
        rows.append({"trace": f.get("trace"), "pos": pos, "target": t, "target_text": tok.decode([t]),
                     "corrected": f.get("ids") is not None, "expert": g,
                     "was": gi["was"], "was_text": tok.decode([gi["was"]]),
                     "was_p": gi["was_p"], "target_p_before": gi["target_p_before"], "goal_target_p": gi["goal_target_p"],
                     "goal_norm": float(np.linalg.norm(dm))})
    groups = list(dict.fromkeys(g for g, _k, _r in keys))
    n_prot = 0
    for f in (protect or [])[:256]:                    # right answers: their MLP output stays exactly the same
        ids = _fix_ids(ws, f)
        _st, parts = _position_parts(model, tg, ids, int(f["pos"]), L)
        for g, k in _keys(model, tg, parts):
            if g in groups:
                keys.append((g, k, np.zeros(D)))
                n_prot += 1
    if n_prot:
        log(f"Protecting {n_prot} answer position(s) that must not change")
    fix_tr = [t for t in dict.fromkeys(f.get("trace") for f in fixes) if t]
    ex = set(exclude or ())                           # never fitted to: they measure the side effects afterwards
    others = [t["id"] for t in tc.list_traces(ws) if t["id"] not in fix_tr and t["id"] not in ex][:int(keep_traces)]
    if keep is not None:             # these first (e.g. a test's right answers), then other saved chats
        extra = [t for t in others if t not in set(keep)]
        others = [t for t in dict.fromkeys(keep) if t not in fix_tr][:200] + extra[:int(keep_traces)]
    kept = {}
    for tid in fix_tr + others:
        for g, Kg in _trace_keys(ws, model, which, tid, L, tg).items():
            if g in groups:
                kept.setdefault(g, []).append(Kg)
    patches, fits, nkept, last = [], [], 0, {}
    rng = np.random.default_rng(0)
    for g in groups:
        sel = [(k, r) for gg, k, r in keys if gg == g]
        n_fix_g = sum(1 for gg, _k, _r in keys[:len(rows)] if gg == g)
        K = np.array([k for k, _r in sel])
        R = np.array([r for _k, r in sel])
        Kk = np.concatenate(kept[g]) if g in kept else np.zeros((0, K.shape[1]))
        if len(Kk) > 20000:
            Kk = Kk[rng.choice(len(Kk), 20000, replace=False)]
        nkept += len(Kk)
        C = Kk.T @ Kk / len(Kk) if len(Kk) else np.eye(K.shape[1]) * float(np.mean(K ** 2) + 1e-12)
        ff = K.shape[1]
        nS = ff if int(neurons) <= 0 or int(neurons) >= ff else int(neurons)
        if mode == "general":
            S, dW, fit = _fit_general(K, R, C, nS, n_fix_g, rank, strength)
        else:
            S, dW, fit = _fit(K, R, C, nS, n_fix_g)
        last[g] = {"K": K, "R": R, "C": C, "n_fix": n_fix_g, "S": S, "dW": dW}
        patches.append({"tensor": tg["tensor"], "expert": -1 if g is None else int(g), "cols": S.astype(np.int64),
                        "delta": dW, "layer": L})
        fits.append(fit)
    global _LAST
    _LAST = last
    sizes = [float(np.linalg.norm(p["delta"]) / (np.linalg.norm(_patch_matrix(model, p)) + 1e-12) * 100) for p in patches]
    where = tg["tensor"] + (f", expert(s) {', '.join(str(p['expert']) for p in patches)}" if tg["kind"] == "routed" else "")
    log(f"Kept the outputs on {nkept:,} positions from {len(fix_tr) + len(others)} saved chat(s) as unchanged as possible")
    log(f"Solved{' (general, rank ' + str(rank) + ')' if mode == 'general' else ''}: {where}; "
        f"{sum(p['delta'].size for p in patches):,} numbers; size of the change = {max(sizes):.2f}% of the matrix")
    return patches, rows, {"layer": L, "part": part, "tensor": tg["tensor"], "kind": tg["kind"], "size": max(sizes),
                           "fit": max(fits), "kept": nkept, "n_fixes": len(fixes), "others": others}


def solve(ws, fixes, layer=None, neurons=0, margin=1.0, keep_traces=40, check_traces=8, which="edited", keep=None,
          check=None, protect=None, chain=2, mode="exact", rank=4, strength=0.5, part="mlp", exclude=(), log=print):
    """fixes: [{"trace": id, "pos": position (it predicts token pos+1), "target": token id, "ids": optional token
    list to use instead of the trace's (a corrected reply)}]. Nothing is saved.
    keep / check: trace ids whose outputs must stay the same / are re-run to measure side effects (default: the
    most recent other saved traces). protect: [{"trace" or "ids", "pos"}] positions whose MLP output must not
    change. chain: if some fixes aren't reached at `layer`, keep that edit and add one in up to `chain` earlier
    editable layers for the rest (a layer can only move the residual so far, e.g. behind an output norm).
    mode="exact": every fix reached exactly. mode="general": one shared correction of rank <= `rank` for all fixes,
    traded off against the kept outputs by `strength` (higher = change other answers less, fix fewer)."""
    if mode not in ("exact", "general"):
        raise ValueError("mode must be exact or general")
    if mode == "general":
        chain = 0                    # one shared correction in one layer: not chained
    if not fixes:
        raise ValueError("Add at least one fix: open a trace, click a token, pick the token it should have been")
    if len(fixes) > MAX_FIXES:
        raise ValueError(f"At most {MAX_FIXES} token fixes at once")
    t0 = time.time()
    model, tok = tc.get_model(ws, which, log)
    _forget_prefix()
    L0 = model.n_layer - 1 if layer in (None, "") else int(layer)
    edit_target(model, L0, part)
    for i, f in enumerate(fixes):
        ids, pos, t = _fix_ids(ws, f), int(f["pos"]), int(f["target"])
        if not 0 <= pos < len(ids) - (0 if f.get("ids") is not None else 1):
            raise ValueError(f"Fix {i + 1}: position {pos} isn't in the reply")
        if not 0 <= t < model.U.shape[0]:
            raise ValueError(f"Fix {i + 1}: token id must be 0–{model.U.shape[0] - 1}")
    order = [L0] + [l for l in reversed(editable_layers(model, part)) if l < L0][:max(0, int(chain))]
    margin = float(margin)
    rows = [None] * len(fixes)
    patches, steps, applied = [], [], []
    remaining = list(range(len(fixes)))
    try:
        for n, L in enumerate(order):
            log(f"Layer {L}: {len(remaining)} token fix(es)")
            ps, rws, info = _solve_layer(ws, model, tok, [fixes[i] for i in remaining], L, neurons, margin, which,
                                         keep, keep_traces, protect, log, mode, rank, strength, part, exclude=exclude)
            for i, r in zip(remaining, rws):
                rows[i] = rows[i] or r
            applied.append(_apply(model, ps))
            patches += ps
            steps.append(info)
            # re-check EVERY fix: an edit in an earlier layer changes what the later edited layers read
            remaining = [i for i in range(len(fixes)) if int(np.argmax(_logits_at(model, _fix_ids(ws, fixes[i]), rows[i]["pos"]))) != rows[i]["target"]]
            if not remaining:
                break
            if n + 1 < len(order):
                log(f"{len(remaining)} token fix(es) not reached at layer {L}; adding an edit in layer {order[n + 1]} for them")
        _final_rows(ws, model, tok, fixes, rows)
    finally:
        for s in reversed(applied):
            _restore(s)
    return _package(ws, model, fixes, rows, patches, steps, check, check_traces, which, margin, mode, rank, strength, part,
                    L0, t0, log)


def _final_rows(ws, model, tok, fixes, rows):
    """Every fix, with every layer's edit in place: what the model writes there now."""
    for r, f in zip(rows, fixes):
        lg = _logits_at(model, _fix_ids(ws, f), r["pos"])
        p = _probs(lg)
        r.update(now=int(lg.argmax()), now_text=tok.decode([int(lg.argmax())]), now_p=float(p.max()),
                 target_p_after=float(p[r["target"]]), fixed=int(lg.argmax()) == r["target"])


def _package(ws, model, fixes, rows, patches, steps, check, check_traces, which, margin, mode, rank, strength, part, L0,
             t0, log, extra=None):
    """Side-effect checks on other chats, then the solution record (kept in memory until saved)."""
    fix_tr = [t for t in dict.fromkeys(f.get("trace") for f in fixes) if t]
    others = steps[0]["others"]
    checks_on = [t for t in (check if check is not None else others[:int(check_traces)]) if t not in fix_tr]
    if max(s["size"] for s in steps) > BIG_EDIT_PCT and len(checks_on) > 3:
        checks_on = checks_on[:3]                     # far too big to apply: 3 chats are enough to show the damage
        log("The edit is too big to apply safely: checking its side effects on 3 chats only")
    checks = []
    for tid in checks_on:
        tc.check_stop()
        ids = tc._open_trace(ws, tid)[0]["ids"]
        lp0, top0 = _own_logprobs(model, ids)
        saved = _apply(model, patches)
        try:
            lp1, top1 = _own_logprobs(model, ids)
        finally:
            _restore(saved)
        checks.append({"trace": tid, "positions": len(lp0), "top_changed": int((top0 != top1).sum()),
                       "dlogp": float((lp1 - lp0).mean())})
        log(f"  check {tid}: top token changed at {checks[-1]['top_changed']}/{len(lp0)} positions")
    npos = sum(c["positions"] for c in checks)
    n_numbers = int(sum(p["delta"].size for p in patches))
    sid = uuid.uuid4().hex[:10]
    n_model = int(core.load_info(core.workspace_dir(ws)).get("n_parameters") or 0) or None
    kinds = {s["layer"]: s["kind"] for s in steps}
    res = {"sid": sid, "part": part, "tensor": steps[-1]["tensor"], "tensors": list(dict.fromkeys(p["tensor"] for p in patches)),
           "kind": steps[0]["kind"], "layer": L0, "layers": [s["layer"] for s in steps],
           "experts": [p["expert"] for p in patches if p["expert"] >= 0],
           "columns": sorted({int(c) for p in patches for c in p["cols"]}), "n_numbers": n_numbers,
           "pct_of_model": (100 * n_numbers / n_model) if n_model else None,
           "change_pct_of_tensor": max(s["size"] for s in steps), "fit_error": max(s["fit"] for s in steps),
           "steps": [{k: v for k, v in s.items() if k != "others"} for s in steps], "layer_kinds": kinds,
           "margin": margin, "mode": mode, "rank": int(rank) if mode == "general" else None,
           "strength": float(strength) if mode == "general" else None,
           "weights": which, "fixes": rows, "fixed": sum(r["fixed"] for r in rows),
           "checks": checks, "check_positions": npos,
           "check_top_changed_pct": (100 * sum(c["top_changed"] for c in checks) / npos) if npos else None,
           "check_dlogp": (sum(c["dlogp"] * c["positions"] for c in checks) / npos) if npos else None,
           "kept_positions": int(sum(s["kept"] for s in steps)), "seconds": round(time.time() - t0, 1), **(extra or {})}
    big = res["change_pct_of_tensor"] > BIG_EDIT_PCT
    res["too_big"] = big
    if big:
        tips = ["the general mode (one small shared correction)" if mode == "exact" else "a lower rank or a higher keep strength",
                "fewer answers at a time", "a smaller margin", "another layer"]
        res["warning"] = (f"This edit changes {res['tensor']} by {res['change_pct_of_tensor']:.0f}% of its size, which will very "
                          f"likely change many other answers. Try {', '.join(tips[:-1])} or {tips[-1]}.")
        log("Warning: " + res["warning"])
    _SOL[sid] = {"res": res, "patches": patches}
    while len(_SOL) > 8:
        _SOL.pop(next(iter(_SOL)))
    log(f"Fixed {res['fixed']}/{len(rows)} token(s) using layer(s) {', '.join(map(str, res['layers']))}"
        + (f"; other chats: top token changed at {res['check_top_changed_pct']:.1f}% of {npos} positions" if npos else ""))
    return res


# ------------------------------------------------------------------ one correction spread over several layers
def _resid_rows(model, tg, parts, DM, L):
    """_resid for many changes at once: residual after layer L for each row of DM [n, D]."""
    DM = np.asarray(DM, np.float64)
    x = parts["x"][0].astype(np.float64)
    rs = float(model.res_scale)
    post = lambda Y: model._post(np.asarray(Y, np.float32), tg["post"])[0].astype(np.float64)
    if tg["part"] == "attn":
        a_new = rs * post(parts["raw"][None] + DM) if tg["post"] else parts["a_out"][None] + rs * DM
        if model.parallel:
            return x[None] - parts["a_out"][None] + a_new
        return _rest_of_layer(model, L, parts["x_in"][None] + a_new)
    if tg["post"]:
        return (x - parts["m_out"])[None] + rs * post(parts["raw"][None] + DM)
    return x[None] + rs * DM


def _toward(model, tg, parts, L, delta, iters=8):
    """The change dm of this part's raw output that moves the residual after layer L by `delta` (as nearly as it
    can): exact for a plain residual add; through the output norm / this layer's MLP by Gauss–Newton steps with the
    finite-difference Jacobian (all D directions at once)."""
    rs = float(model.res_scale)
    if not tg["post"] and (tg["part"] == "mlp" or model.parallel):
        return np.asarray(delta, np.float64) / rs                     # the residual moves by exactly rs·dm
    x0 = _resid_rows(model, tg, parts, np.zeros((1, model.D)), L)[0]
    base = parts["raw"] if (tg["post"] or tg["part"] == "attn") else parts["x"][0]
    err = lambda d: float(np.linalg.norm(delta - (_resid_rows(model, tg, parts, d[None], L)[0] - x0)))
    dm, e = np.zeros(model.D), float(np.linalg.norm(delta))
    for _ in range(iters):
        if e <= 1e-4 * (np.linalg.norm(delta) + 1e-12):
            break
        miss = delta - (_resid_rows(model, tg, parts, dm[None], L)[0] - x0)
        h = 1e-2 * (float(np.sqrt(np.mean(np.asarray(base, np.float64) ** 2))) + 1e-6)
        J = np.zeros((model.D, model.D))
        for i0 in range(0, model.D, 1024):
            n = min(1024, model.D - i0)
            E = np.zeros((n, model.D))
            E[np.arange(n), i0 + np.arange(n)] = h
            J[:, i0:i0 + n] = ((_resid_rows(model, tg, parts, dm[None] + E, L) - _resid_rows(model, tg, parts, dm[None] - E, L)) / (2 * h)).T
        # an output norm ignores the length of its input: J has a direction that does (almost) nothing, which finite
        # differences blur into a tiny singular value; cut those directions instead of stepping hugely along them
        step = np.linalg.lstsq(J, miss, rcond=1e-3)[0]
        a = 1.0
        while a > 1e-3:                                # take the step only as far as it really lowers the miss
            e_new = err(dm + a * step)
            if e_new < e:
                dm, e = dm + a * step, e_new
                break
            a /= 2
        else:
            break
    return dm


def _top_residual(model, st, x, pos, L, L_top):
    """Residual after layer L_top at pos, from the residual after layer L (on a copy of the state)."""
    if L >= L_top:
        return np.asarray(x, np.float64).reshape(-1)
    st, rec, p = copy.deepcopy(st), tc.NullRecorder(), np.array([pos])
    x = np.asarray(x, np.float32).reshape(1, -1)
    for l in range(L + 1, L_top + 1):
        x = model.block(l, x, p, st, rec)[0].astype(np.float32, copy=False)
    return x[0].astype(np.float64)


def solve_spread(ws, fixes, spread, neurons=0, margin=1.0, keep_traces=40, check_traces=8, which="edited", keep=None,
                 check=None, protect=None, mode="exact", rank=4, strength=0.5, exclude=(), log=print):
    """One correction shared by several parts (MEMIT-style). spread: [(part "mlp" | "attn", layer, weight)], the
    weights from how much each part decided the mistakes.
      1. goal: with the real model, where the residual after the last part's layer must be for every fix
         (the change that makes the right token win by `margin` there)
      2. the parts in model order: each takes its share of what is still missing,
         share = weight / (its weight + the weights of the parts after it), moving the residual after its own layer
         by share × (target − where the edits so far got it); solved by least squares in that layer as usual
         (active-on-wrong neurons change most, neurons other answers use least, protected answers exactly 0)
      3. after each part the model is re-run, so the next part only covers what is still missing; the last part
         takes the rest, with the exact goal (the right token wins by the margin)
    Returns the same solution record as solve(), plus "spread": each part's weight, share and size."""
    if mode not in ("exact", "general"):
        raise ValueError("mode must be exact or general")
    if not fixes:
        raise ValueError("Add at least one fix")
    if len(fixes) > MAX_FIXES:
        raise ValueError(f"At most {MAX_FIXES} token fixes at once")
    t0 = time.time()
    model, tok = tc.get_model(ws, which, log)
    _forget_prefix()
    order = {"attn": 0, "mlp": 1}
    spread = sorted(((str(p), int(L), max(0.0, float(w))) for p, L, w in spread), key=lambda x: (x[1], order[x[0]]))
    spread = [x for x in spread if x[2] > 0] or [(p, L, 1.0) for p, L, _w in spread]
    if not spread:
        raise ValueError("No parts to spread the edit over")
    for p_, L, _w in spread:
        edit_target(model, L, p_)                      # refuses parts that can't be edited, with the reason
    if len(spread) == 1:
        p_, L, _w = spread[0]
        return solve(ws, fixes, layer=L, neurons=neurons, margin=margin, keep_traces=keep_traces, check_traces=check_traces,
                     which=which, keep=keep, check=check, protect=protect, chain=0, mode=mode, rank=rank, strength=strength,
                     part=p_, exclude=exclude, log=log)
    margin = float(margin)
    p_top, L_top, _w = spread[-1]
    tg_top = edit_target(model, L_top, p_top)
    names = lambda p_, L: f"{'attention' if p_ == 'attn' else 'MLP'} L{L}"
    log(f"Spreading one correction over {len(spread)} parts: " + ", ".join(f"{names(p_, L)} ({w:.2f})" for p_, L, w in spread))
    # 1. the target residual after the top layer, for every fix
    targets, infos = [], []
    for i, f in enumerate(fixes):
        tc.check_stop()
        ids, pos, t = _fix_ids(ws, f), int(f["pos"]), int(f["target"])
        st, parts = _position_parts(model, tg_top, ids, pos, L_top)
        dm, gi = goal(model, tg_top, st, parts, ids, pos, L_top, t, margin, log)
        targets.append(_resid(model, tg_top, parts, dm, L_top))
        infos.append(gi)
        if (i + 1) % 20 == 0 or i + 1 == len(fixes):
            log(f"  goals at {names(p_top, L_top)}: {i + 1}/{len(fixes)}")
    rows = [None] * len(fixes)
    patches, steps, applied, shares = [], [], [], []
    try:
        for j, (p_, L, w) in enumerate(spread):
            last = j == len(spread) - 1
            share = w / sum(x[2] for x in spread[j:])
            log(f"{names(p_, L)}: takes {share:.0%} of what is still missing" if not last else
                f"{names(p_, L)}: takes the rest (the right token must win by {margin})")
            moved = []

            def goal_fn(i, f, tg, st, parts, L=L, share=share, last=last, moved=moved):
                ids, pos, t = _fix_ids(ws, f), int(f["pos"]), int(f["target"])
                if last:
                    return goal(model, tg, st, parts, ids, pos, L, t, margin, log)
                now = _top_residual(model, st, parts["x"][0], pos, L, L_top)
                delta = share * (targets[i] - now)
                moved.append(float(np.linalg.norm(targets[i] - now)))
                return _toward(model, tg, parts, L, delta), infos[i]

            ps, rws, info = _solve_layer(ws, model, tok, fixes, L, neurons, margin, which, keep, keep_traces, protect, log,
                                         mode, rank, strength, p_, goal_fn=goal_fn, exclude=exclude)
            for i, r in enumerate(rws):
                rows[i] = rows[i] or r
            applied.append(_apply(model, ps))
            patches += ps
            steps.append(info)
            shares.append({"part": p_, "layer": L, "weight": w, "share": share, "size": info["size"], "tensor": info["tensor"],
                           "missing_before": float(np.mean(moved)) if moved else None})
        _final_rows(ws, model, tok, fixes, rows)
    finally:
        for s_ in reversed(applied):
            _restore(s_)
    wsum = sum(x[2] for x in spread)
    for x in shares:
        x["weight_pct"] = 100 * x["weight"] / wsum
    return _package(ws, model, fixes, rows, patches, steps, check, check_traces, which, margin, mode, rank, strength, p_top,
                    L_top, t0, log, extra={"spread": shares})


def save(ws, sid, name, force=False):
    if sid not in _SOL:
        raise ValueError("That result is gone (the app restarted?). Solve again.")
    key = _SOL[sid]["res"].get("weights_key")
    if key and key != [str(x) for x in tc._ws_stamp(core.workspace_dir(ws))]:
        raise ValueError("The workspace weights changed after this edit was computed (a weight was edited, or another "
                         "edit was applied or removed), so it no longer fits them. Compute it again.")
    if _SOL[sid]["res"].get("too_big") and not force:
        raise ValueError(_SOL[sid]["res"]["warning"] + " To apply it anyway, choose Apply anyway.")
    if not re.fullmatch(r"[\w-]{1,60}", name or ""):
        raise ValueError("Name: letters, digits, - and _ only")
    d = computed_dir(ws)
    d.mkdir(exist_ok=True)
    if (d / f"{name}.npz").exists():
        raise ValueError(f"A computed edit named {name!r} already exists")
    s = _SOL[sid]
    arrs = {"n": np.array(len(s["patches"]))}
    for i, p in enumerate(s["patches"]):
        arrs.update({f"tensor{i}": np.array(p["tensor"]), f"expert{i}": np.array(p["expert"]),
                     f"cols{i}": p["cols"], f"delta{i}": p["delta"]})
    np.savez(d / f"{name}.npz", **arrs)
    meta = {**s["res"], "name": name, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.pop("sid", None)
    (d / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return list_saved(ws)


def list_saved(ws):
    d = computed_dir(ws)
    out = []
    for p in sorted(d.glob("*.npz")) if d.is_dir() else []:
        j = p.with_suffix(".json")
        m = json.loads(j.read_text(encoding="utf-8")) if j.exists() else {}
        out.append({"name": p.stem, "tensor": m.get("tensor"), "tensors": m.get("tensors") or [m.get("tensor")],
                    "layer": m.get("layer"), "n_numbers": m.get("n_numbers"),
                    "experts": m.get("experts", []), "fixed": m.get("fixed"), "n_fixes": len(m.get("fixes", [])),
                    "saved": m.get("saved"),
                    "fixes": [{k: f.get(k) for k in ("was_text", "target_text", "trace", "pos")} for f in m.get("fixes", [])]})
    return out


def delete(ws, name):
    if not re.fullmatch(r"[\w-]{1,60}", name or ""):
        raise ValueError("Bad name")
    d = computed_dir(ws)
    for ext in (".npz", ".json"):
        (d / f"{name}{ext}").unlink(missing_ok=True)
    return list_saved(ws)


def solve_from_mixture(ws, mixture, layer=None, part="mlp", mode="general", rank=4, strength=0.5,
                       margin=1.0, max_fixes=64, max_protect=64, max_tokens=64, which="edited",
                       emit=None, cancel=None, log=print):
    """Multi-dataset surgical weight editing from a dataset_core.build_mixture() result.

    Evaluates gradable QA items across categories using test_core.run + test_core.analyze, samples wrong
    answers proportionally to each category's target mix_pct (protecting right answers proportionally too),
    and solves either a single-layer edit or spread edit via solve().
    """
    import test_core as tst

    train_items = list(mixture.get("train") or []) + list(mixture.get("val") or [])
    qa_rows = []
    cat_by_q = {}
    for ex in train_items:
        kind = getattr(ex, "kind", None) or ex.get("kind")
        if kind != "qa":
            continue
        q_txt = (getattr(ex, "question", None) or ex.get("question") or "").strip()
        a_txt = (getattr(ex, "answer", None) or ex.get("answer") or "").strip()
        cat = getattr(ex, "category", None) or ex.get("category") or "QA"
        if not q_txt or not a_txt:
            continue
        gi = getattr(ex, "grade_item", None) if hasattr(ex, "grade_item") else ex.get("grade_item")
        if gi is not None:
            rec = {"question": gi["question"], "answer": gi["answer"]}
            if gi.get("choices"):
                rec["choices"] = gi["choices"]
            if gi.get("solution"):
                rec["solution"] = gi["solution"]
            qa_rows.append(rec)
            cat_by_q[gi["question"]] = cat
        else:
            qa_rows.append({"question": q_txt, "answer": a_txt})
            cat_by_q[q_txt] = cat
    if not qa_rows:
        raise ValueError("Surgical mode needs gradable Q&A datasets (question + answer). Switch to LoRA mode for chat or plain text datasets.")

    cap = max(2, min(int(max_fixes) + int(max_protect), len(qa_rows)))
    qa_rows = qa_rows[:cap]
    text_payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in qa_rows)
    log(f"Running baseline surgical probe on {len(qa_rows)} QA item(s) across {len(set(cat_by_q.values()))} category(ies)…")
    tr = tst.run(ws, text_payload, instruction="", max_tokens=max(4, min(256, int(max_tokens))),
                 which=which, name="surgery_probe", engine="tracer", log=log, emit=emit, cancel=cancel)
    an = tst.analyze(ws, tr["id"], log=log, with_ids=True)
    if not an["rows"]:
        raise ValueError(f"The model already answered all {tr['right']}/{len(qa_rows)} QA item(s) correctly — no surgical edit needed.")

    # Group located fixes by category and sample proportionally up to max_fixes
    per_source = mixture.get("per_source") or []
    weights_by_cat = {r["category"]: max(0.01, float(r.get("mix_pct_target") or 1.0)) for r in per_source}
    by_cat = {}
    for row in an["rows"]:
        cat = cat_by_q.get(tr["items"][row["i"]]["question"], "QA")
        by_cat.setdefault(cat, []).append(row)
    selected_fixes = []
    cats = list(by_cat.keys())
    if cats:
        import dataset_core as dsc
        quotas = dsc.allocate_mixture_quotas([weights_by_cat.get(c, 1.0) for c in cats], min(int(max_fixes), sum(len(v) for v in by_cat.values())))
        for c, q_n in zip(cats, quotas):
            for row in by_cat[c]:
                for fx in row["fixes"]:
                    if len([x for x in selected_fixes if x.get("_cat") == c]) >= q_n:
                        break
                    selected_fixes.append({
                        "trace": fx["trace"], "ids": fx["ids"], "pos": fx["pos"], "target": fx["target"], "_cat": c,
                    })
    if not selected_fixes:
        raise ValueError("Could not locate any editable wrong-token positions for the failed questions.")
    selected_fixes = selected_fixes[:MAX_FIXES]

    # Protect right answers from the probe
    protect = []
    for it in tr["items"]:
        if it.get("correct") and it.get("trace"):
            try:
                info_p = tc._open_trace(ws, it["trace"])[0]
                protect.append({"trace": it["trace"], "pos": max(0, info_p["n_prompt"] - 1)})
            except Exception:
                continue
        if len(protect) >= int(max_protect):
            break

    target_layer = int(layer) if layer is not None else int(an["recommended_layer"])
    clean_fixes = [{k: v for k, v in f.items() if k != "_cat"} for f in selected_fixes]
    res = solve(ws, clean_fixes, layer=target_layer, margin=float(margin), which=which,
                keep=[it["trace"] for it in tr["items"] if it.get("trace")], check=[], protect=protect,
                mode=mode, rank=int(rank), strength=float(strength), part=part, log=log)
    res["probe_test_id"] = tr["id"]
    res["categories"] = sorted(set(cat_by_q.values()))
    res["n_protected"] = len(protect)
    res["n_fixes"] = len(res.get("fixes", []))
    return res
