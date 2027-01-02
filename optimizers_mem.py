"""
Memory-Efficient Full-Parameter Optimizers (optimizers_mem.py).

Implements four peer-reviewed low-memory full-parameter optimization strategies:
  1. APOLLO & APOLLO-Mini (Zhu et al., 2024): Random-projection auxiliary scaling (zero SVD cost),
     achieving SGD-level optimizer memory with AdamW-level convergence.
  2. GaLore (Zhao et al., ICML 2024): Periodic truncated SVD gradient low-rank projection.
  3. AdaLOMO (Lv et al., ACL 2024): Fused post-accumulate backward-hook updates with Adafactor-style
     factored row/column second moments and immediate `param.grad = None` freeing!
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


class ApolloOptimizer(torch.optim.Optimizer):
    """SGD-memory, AdamW-convergence full-parameter optimizer (Zhu et al., 2024)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        rank: int = 16,
        update_proj_gap: int = 200,
        scale_type: str = "tensor",
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if scale_type not in ("tensor", "channel"):
            raise ValueError("scale_type must be 'tensor' or 'channel'")
        defaults = dict(
            lr=float(lr), rank=int(rank), update_proj_gap=max(1, int(update_proj_gap)),
            scale_type=scale_type, betas=betas, eps=float(eps), weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            b1, b2 = group["betas"]
            rank, gap, stype = group["rank"], group["update_proj_gap"], group["scale_type"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                step = st.get("step", 0) + 1
                st["step"] = step
                if p.ndim != 2 or min(p.shape) <= rank:
                    m = st.setdefault("m", torch.zeros_like(g))
                    v = st.setdefault("v", torch.zeros_like(g))
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
                    upd = (m / bc1) / ((v / bc2).sqrt() + eps)
                else:
                    trans = g.shape[0] > g.shape[1]
                    G = g.T if trans else g
                    m_dim, n_dim = G.shape
                    r = max(1, min(rank, m_dim))
                    if "proj" not in st or (step - 1) % gap == 0:
                        gen = torch.Generator(device=G.device).manual_seed(step * 1009 + m_dim * 31 + n_dim)
                        st["proj"] = torch.randn(r, m_dim, device=G.device, dtype=torch.float32, generator=gen) / math.sqrt(float(r))
                    R = st["proj"] @ G
                    ms = st.setdefault("m_sub", torch.zeros_like(R))
                    vs = st.setdefault("v_sub", torch.zeros_like(R))
                    ms.mul_(b1).add_(R, alpha=1.0 - b1)
                    vs.mul_(b2).addcmul_(R, R, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
                    N = (ms / bc1) / ((vs / bc2).sqrt() + eps)
                    if stype == "channel":
                        scale = N.norm(dim=0, keepdim=True) / (R.norm(dim=0, keepdim=True) + eps)
                    else:
                        scale = N.norm() / (R.norm() + eps)
                    scale = scale.clamp(max=10.0)
                    upd = (G * scale).T if trans else (G * scale)
                if wd != 0.0 and p.ndim >= 2:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)
        return loss

    def state_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += int(v.numel() * v.element_size())
        return total


class GaLoreAdamW(torch.optim.Optimizer):
    """Gradient Low-Rank Projection AdamW (Zhao et al., ICML 2024)."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 1e-4,
        rank: int = 32,
        update_proj_gap: int = 200,
        alpha: float = 0.25,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = dict(
            lr=float(lr), rank=int(rank), update_proj_gap=max(1, int(update_proj_gap)),
            alpha=float(alpha), betas=betas, eps=float(eps), weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, wd, eps, alpha = group["lr"], group["weight_decay"], group["eps"], group["alpha"]
            b1, b2 = group["betas"]
            rank, gap = group["rank"], group["update_proj_gap"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                step = st.get("step", 0) + 1
                st["step"] = step
                if p.ndim != 2 or min(p.shape) <= rank:
                    m = st.setdefault("m", torch.zeros_like(g))
                    v = st.setdefault("v", torch.zeros_like(g))
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
                    upd = (m / bc1) / ((v / bc2).sqrt() + eps)
                else:
                    trans = g.shape[0] > g.shape[1]
                    G = g.T if trans else g
                    r = max(1, min(rank, G.shape[0]))
                    if "proj" not in st or (step - 1) % gap == 0:
                        U, _S, _Vt = torch.linalg.svd(G, full_matrices=False)
                        st["proj"] = U[:, :r].contiguous()  # [m, r]
                    P = st["proj"]
                    R = P.T @ G  # [r, n]
                    ms = st.setdefault("m_sub", torch.zeros_like(R))
                    vs = st.setdefault("v_sub", torch.zeros_like(R))
                    ms.mul_(b1).add_(R, alpha=1.0 - b1)
                    vs.mul_(b2).addcmul_(R, R, value=1.0 - b2)
                    bc1, bc2 = 1.0 - b1 ** step, 1.0 - b2 ** step
                    N = (ms / bc1) / ((vs / bc2).sqrt() + eps)
                    upd_g = alpha * (P @ N)
                    upd = upd_g.T if trans else upd_g
                if wd != 0.0 and p.ndim >= 2:
                    p.mul_(1.0 - lr * wd)
                p.add_(upd.to(p.dtype), alpha=-lr)
        return loss

    def state_bytes(self) -> int:
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += int(v.numel() * v.element_size())
        return total


class AdaLOMOHookManager:
    """Fused backward-pass AdaLOMO optimizer freeing param.grad immediately after each layer updates!"""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1e-4,
        beta2: float = 0.999,
        eps: float = 1e-6,
        weight_decay: float = 0.01,
        clip_norm: float = 1.0,
    ):
        self.lr = float(lr)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.clip_norm = float(clip_norm)
        self._handles: list = []
        self._state: dict[int, dict[str, torch.Tensor]] = {}
        self.step_count = 0

        for p in model.parameters():
            if not p.requires_grad:
                continue
            h = p.register_post_accumulate_grad_hook(self._make_hook(p))
            self._handles.append(h)

    def _make_hook(self, param: nn.Parameter):
        @torch.no_grad()
        def _hook(_p: nn.Parameter) -> None:
            g = param.grad
            if g is None:
                return
            gf = g.float()
            gn = float(gf.norm().item())
            if self.clip_norm > 0 and gn > self.clip_norm:
                gf = gf * (self.clip_norm / (gn + 1e-8))
            st = self._state.setdefault(id(param), {})
            if param.ndim == 2:
                m, n = gf.shape
                vr = st.get("vr")
                vc = st.get("vc")
                if vr is None:
                    vr = torch.zeros(m, device=gf.device, dtype=torch.float32)
                    vc = torch.zeros(n, device=gf.device, dtype=torch.float32)
                    st["vr"], st["vc"] = vr, vc
                g2 = gf * gf
                vr.mul_(self.beta2).add_(g2.mean(dim=1), alpha=1.0 - self.beta2)
                vc.mul_(self.beta2).add_(g2.mean(dim=0), alpha=1.0 - self.beta2)
                v_hat = (vr[:, None] * vc[None, :]) / (vr.mean() + self.eps)
                upd = gf / (v_hat.sqrt() + self.eps)
            else:
                v = st.get("v")
                if v is None:
                    v = torch.zeros_like(gf)
                    st["v"] = v
                v.mul_(self.beta2).addcmul_(gf, gf, value=1.0 - self.beta2)
                upd = gf / (v.sqrt() + self.eps)
            if self.weight_decay != 0.0 and param.ndim >= 2:
                param.mul_(1.0 - self.lr * self.weight_decay)
            param.add_(upd.to(param.dtype), alpha=-self.lr)
            # Free gradient memory immediately!
            param.grad = None
        return _hook

    def state_bytes(self) -> int:
        total = 0
        for st in self._state.values():
            for v in st.values():
                total += int(v.numel() * v.element_size())
        return total

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
