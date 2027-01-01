#!/usr/bin/env python3
"""Battery 01: Deep GGUF metadata, tensor audit, mmproj companion, arch tier, hardware planner, codegen & fix_core checks."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
from gguf import GGUFReader

import codegen_pytorch as cpt
import gguf_core as core
import scale_core as sc
import trace_core as tc
import universal_arch as ua

MODEL = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf")
MMPROJ = Path("/home/arpit/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-QAT-GGUF/mmproj-gemma-4-26B-A4B-it-QAT-BF16.gguf")
OUT_DIR = ROOT / "studies" / "gemma4-26b-a4b"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0


def decode_kv(val):
    try:
        v = val.contents()
        if isinstance(v, list) and len(v) > 20:
            return f"<list len={len(v)} sample={v[:5]} ... {v[-3:]}>"
        if isinstance(v, str) and len(v) > 240:
            return v[:240] + f"... <len={len(v)}>"
        return v
    except Exception as e:
        return f"<ERR: {e}>"


def main():
    t0 = time.perf_counter()
    res: dict = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rss_start_mb": rss_mb()}
    findings: list[dict] = []

    def record(name: str, status: str, detail):
        findings.append({"check": name, "status": status, "detail": detail})
        print(f"[{status}] {name}: {str(detail)[:240]}")

    # 1. Main GGUF metadata & tensor audit
    t_open = time.perf_counter()
    reader = GGUFReader(str(MODEL))
    open_s = round(time.perf_counter() - t_open, 3)
    res["main_file"] = {
        "path": str(MODEL),
        "size_bytes": MODEL.stat().st_size,
        "size_gb": round(MODEL.stat().st_size / 1e9, 3),
        "size_gib": round(MODEL.stat().st_size / (1024**3), 3),
        "mmap_open_s": open_s,
        "rss_after_open_mb": rss_mb(),
        "n_tensors": len(reader.tensors),
        "n_fields": len(reader.fields),
    }

    kv = {}
    for k, field in reader.fields.items():
        if k.startswith("tokenizer.ggml.") and k in ("tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"):
            try:
                kv[k] = f"<len={len(field.contents())}>"
            except Exception as e:
                kv[k] = f"<ERR: {e}>"
        else:
            kv[k] = decode_kv(field)
    res["main_metadata"] = kv
    arch = kv.get("general.architecture", "")
    record("main_gguf_open", "PASS" if arch == "gemma4" else "FAIL", f"arch={arch}, tensors={len(reader.tensors)}, open_s={open_s}, rss={rss_mb()}MB")

    q_counts = Counter()
    q_bytes = Counter()
    dims_counts = Counter()
    layer_tensor_suffixes: dict[int, set[str]] = {}
    special_tensors = []
    unaligned_tensors = []
    total_params = 0

    for t in reader.tensors:
        qname = t.tensor_type.name
        q_counts[qname] += 1
        q_bytes[qname] += int(t.n_bytes)
        dims = list(tc._unpadded(reversed([int(x) for x in t.shape])))
        dims_counts[len(dims)] += 1
        n_el = 1
        for d in dims:
            n_el *= d
        total_params += n_el
        if (t.data_offset % 32) != 0:
            unaligned_tensors.append((t.name, t.data_offset))
        if t.name.startswith("blk."):
            parts = t.name.split(".", 2)
            if len(parts) == 3 and parts[1].isdigit():
                layer_tensor_suffixes.setdefault(int(parts[1]), set()).add(parts[2])
        else:
            special_tensors.append({"name": t.name, "shape": dims, "quant": qname, "mb": round(t.n_bytes / 1e6, 2)})

    res["quant_breakdown"] = {k: {"count": q_counts[k], "mb": round(q_bytes[k] / 1e6, 2)} for k in sorted(q_counts)}
    res["ndim_breakdown"] = dict(dims_counts)
    res["total_params_b"] = round(total_params / 1e9, 4)
    res["non_layer_tensors"] = special_tensors
    res["unaligned_tensors"] = unaligned_tensors[:20]
    record("tensor_alignment_32", "PASS" if not unaligned_tensors else "WARN", f"unaligned={len(unaligned_tensors)}")

    # Layer structure differences (detect shared KV, no attn_v, MoE, PLE, layer_output_scale, etc.)
    n_layers = len(layer_tensor_suffixes)
    all_suffixes = sorted(set().union(*layer_tensor_suffixes.values()))
    layer_groups: dict[tuple[str, ...], list[int]] = {}
    for L in sorted(layer_tensor_suffixes):
        sig = tuple(sorted(layer_tensor_suffixes[L]))
        layer_groups.setdefault(sig, []).append(L)
    res["layer_count"] = n_layers
    res["all_layer_suffixes"] = all_suffixes
    res["layer_signature_groups"] = [
        {"layers": Ls, "n_suffixes": len(sig), "missing_vs_all": sorted(set(all_suffixes) - set(sig))}
        for sig, Ls in layer_groups.items()
    ]
    record("layer_topology_audit", "PASS", f"n_layers={n_layers}, distinct_layer_sigs={len(layer_groups)}, suffixes={all_suffixes}")

    # Sample layer 0, 5 (global?), last layer shapes
    sample_layers = {}
    for L in sorted({0, 4, 5, n_layers // 2, max(0, n_layers - 3), max(0, n_layers - 1)}):
        if L in layer_tensor_suffixes:
            sample_layers[str(L)] = {
                t.name.split(".", 2)[2]: {"shape": list(tc._unpadded(reversed([int(x) for x in t.shape]))), "quant": t.tensor_type.name, "mb": round(t.n_bytes / 1e6, 2)}
                for t in reader.tensors if t.name.startswith(f"blk.{L}.")
            }
    res["sample_layer_shapes"] = sample_layers

    # Check MoE 3D expert tensors specifically
    moe_tensors = [
        {"name": t.name, "shape": list(tc._unpadded(reversed([int(x) for x in t.shape]))), "quant": t.tensor_type.name, "mb": round(t.n_bytes / 1e6, 2)}
        for t in reader.tensors if "exps" in t.name
    ]
    res["moe_expert_tensors_count"] = len(moe_tensors)
    res["moe_expert_tensors_sample"] = moe_tensors[:6]

    # 2. Companion mmproj GGUF audit
    try:
        mm_reader = GGUFReader(str(MMPROJ))
        mm_kv = {k: decode_kv(f) for k, f in mm_reader.fields.items()}
        mm_q = Counter(t.tensor_type.name for t in mm_reader.tensors)
        res["mmproj"] = {
            "exists": True,
            "size_gb": round(MMPROJ.stat().st_size / 1e9, 3),
            "n_tensors": len(mm_reader.tensors),
            "quants": dict(mm_q),
            "metadata": mm_kv,
        }
        comps = core.find_companions(str(MODEL))
        res["find_companions"] = [str(c) for c in comps]
        record("mmproj_companion_discovery", "PASS" if any("mmproj" in str(c) for c in comps) else "FAIL", f"found={res['find_companions']}, tensors={len(mm_reader.tensors)}")
        del mm_reader
    except Exception as e:
        record("mmproj_companion_discovery", "FAIL", traceback.format_exc())

    # 3. Universal Arch tier & trainable tensor discovery edge cases
    ot = {t.name: t for t in reader.tensors}
    tier = ua.detect_arch_tier(arch, ot)
    res["arch_tier"] = tier
    record("detect_arch_tier", "PASS" if tier == "tier3" else "WARN", f"tier={tier}")

    d_all = ua.discover_trainable_2d_tensors(ot)
    d_last5 = ua.discover_trainable_2d_tensors(ot, target_layers=list(range(n_layers - 5, n_layers)))
    d_empty = ua.discover_trainable_2d_tensors(ot, target_layers=[])
    d_oob = ua.discover_trainable_2d_tensors(ot, target_layers=[-1, 9999])
    res["discover_2d"] = {
        "all_count": len(d_all),
        "last5_count": len(d_last5),
        "empty_count": len(d_empty),
        "oob_count": len(d_oob),
        "sample_first10": d_all[:10],
        "sample_last10": d_all[-10:],
    }
    record("discover_2d_all", "PASS" if len(d_all) > 0 else "FAIL", f"all={len(d_all)}, last5={len(d_last5)}")
    record("discover_2d_edge_empty_oob", "PASS" if len(d_empty) == 0 and len(d_oob) == 0 else "FAIL", f"empty={len(d_empty)}, oob={len(d_oob)}")

    # Check if discover_2d accidentally includes router/norm/conv/ple/scale tensors!
    suspicious_2d = [n for n in d_all if any(tok in n for tok in ("norm", "scale", "gate_inp", "inp_gate", "proj", "per_layer", "sinks", "bias"))]
    res["suspicious_discovered_2d"] = suspicious_2d
    record("discover_2d_no_suspicious", "WARN" if suspicious_2d else "PASS", f"suspicious={suspicious_2d[:10]} (total {len(suspicious_2d)})")

    # 4. gguf_core.load_model & workspace helpers (read-only temp dir)
    try:
        info_inspect = core.inspect_gguf(str(MODEL)) if hasattr(core, "inspect_gguf") else None
        res["gguf_core_inspect"] = str(info_inspect)[:500] if info_inspect is not None else "no inspect_gguf fn"
        # Check open_tensor_map / load_gguf
        if hasattr(core, "is_gguf"):
            record("gguf_core_is_gguf", "PASS" if core.is_gguf(MODEL) else "FAIL", f"is_gguf={core.is_gguf(MODEL)}")
        if hasattr(core, "tensor_names"):
            pass
    except Exception as e:
        record("gguf_core_helpers", "FAIL", traceback.format_exc())

    # 5. scale_core.auto_plan_hardware across hardware tiers
    hw_plans = {}
    for label, hw_ov in (
        ("cpu_8gb", {"ram_gb": 8.0, "cuda_gpus": 0, "gpu_vram_gb": 0.0, "has_avx_vnni": True, "has_avx2": True}),
        ("cpu_32gb", {"ram_gb": 32.0, "cuda_gpus": 0, "gpu_vram_gb": 0.0, "has_avx_vnni": True, "has_avx2": True}),
        ("gpu_1x24gb", {"ram_gb": 64.0, "cuda_gpus": 1, "gpu_vram_gb": 24.0, "has_avx_vnni": False, "has_avx2": True}),
        ("gpu_1x48gb", {"ram_gb": 128.0, "cuda_gpus": 1, "gpu_vram_gb": 48.0, "has_avx_vnni": False, "has_avx2": True}),
        ("gpu_8x80gb", {"ram_gb": 1024.0, "cuda_gpus": 8, "gpu_vram_gb": 80.0, "has_avx_vnni": False, "has_avx2": True}),
    ):
        hw_plans[label] = sc.auto_plan_hardware(arch=arch, n_params=int(total_params), dataset_rows=5000, dataset_mb=10.0, hw_override=hw_ov)
    hw_plans["real_host_small"] = sc.auto_plan_hardware(arch=arch, n_params=int(total_params), dataset_rows=100, dataset_mb=1.0)
    hw_plans["real_host_120gb"] = sc.auto_plan_hardware(arch=arch, n_params=int(total_params), dataset_rows=10_000_000, dataset_mb=120_000.0)
    res["hardware_plans"] = hw_plans
    record("scale_core_auto_plan", "PASS", f"real_small={hw_plans['real_host_small']['engine']}, real_120gb={hw_plans['real_host_120gb']['data_pipeline']}, gpu_1x48gb={hw_plans['gpu_1x48gb']['engine']}, gpu_8x80gb={hw_plans['gpu_8x80gb']['engine']}")

    # 6. codegen_pytorch support check (expect clean refusal/unsupported, NO silent wrong code!)
    try:
        sup = cpt.pytorch_supported(str(MODEL))
        res["codegen_pytorch_supported"] = sup
        record("codegen_pytorch_supported", "PASS" if not sup.get("supported") else "WARN", str(sup)[:240])
    except Exception as e:
        record("codegen_pytorch_supported", "FAIL", f"{type(e).__name__}: {e}")
    try:
        spec = cpt.extract_spec(str(MODEL))
        record("codegen_pytorch_extract_spec", "WARN", f"unexpectedly succeeded: {spec}")
    except Exception as e:
        record("codegen_pytorch_extract_spec_refusal", "PASS", f"cleanly rejected: {type(e).__name__}: {e}")
    try:
        ok_cpt = arch in cpt.FAMILY_PREFIX
        record("codegen_pytorch_family_prefix", "PASS" if not ok_cpt else "WARN", f"'gemma4' in FAMILY_PREFIX = {ok_cpt}")
    except Exception as e:
        record("codegen_pytorch_family_prefix", "FAIL", str(e))

    # 7. study_core check on gemma4
    try:
        import study_core as stc
        meta_norm = {k: (f.contents() if not k.startswith("tokenizer.ggml.") else None) for k, f in reader.fields.items()}
        if hasattr(stc, "explain_arch"):
            ex = stc.explain_arch(arch)
            record("study_core_explain_arch", "PASS" if ex else "WARN", str(ex)[:200])
        elif hasattr(stc, "ARCH_NOTES"):
            record("study_core_arch_notes", "PASS" if arch in stc.ARCH_NOTES else "WARN", str(stc.ARCH_NOTES.get(arch, "MISSING"))[:200])
        else:
            record("study_core_tok_rule", "PASS" if "gemma4" in getattr(stc, "TOK_KIND", {}) else "INFO", f"available={dir(stc)[:20]}")
    except Exception as e:
        record("study_core_check", "FAIL", traceback.format_exc())

    # 8. Check trace_core Gemma4 attribute coverage vs actual tensors
    try:
        # Pass lowmem_budget=512MB! Without it, load_file() eagerly dequantizes 25.23B -> ~101 GB FP32 (OOM!).
        res["trace_core_load_note"] = "Using lowmem_budget=512MB because lowmem_budget=None eagerly unpacks 25.23B -> ~101 GB FP32!"
        g_model, g_tok, g_meta = tc.load_file(str(MODEL), lowmem_budget=512 * 1024 * 1024)
        res["trace_core_load"] = {
            "class": type(g_model).__name__,
            "n_layer": g_model.n_layer,
            "D": g_model.D,
            "n_vocab": getattr(g_model, "V", getattr(g_model, "n_vocab", None)),
            "eps": g_model.eps,
            "attn_scale": g_model.attn_scale,
            "hd": g_model.hd,
            "hd_swa": g_model.hd_swa,
            "n_rot": g_model.n_rot,
            "n_rot_swa": g_model.n_rot_swa,
            "kv_from_start": g_model.kv_from_start,
            "dpl": g_model.dpl,
            "swa_l": list(g_model.swa_l),
            "n_head_l": list(g_model.n_head_l),
            "n_kv_l": list(g_model.n_kv_l),
            "has_kv_l": [g_model.has_kv(L) for L in range(g_model.n_layer)],
            "kv_source_l": [g_model.kv_source(L) for L in range(g_model.n_layer)],
            "is_moe_l": [g_model.is_moe(L) for L in range(g_model.n_layer)],
            "n_exp": getattr(g_model, "n_exp", None),
            "n_used": getattr(g_model, "n_used", None),
            "moe_norm": g_model.moe_norm,
            "rope_style": g_model.rope_style,
            "act": g_model.act,
            "emb_scale_sqrt": g_model.emb_scale_sqrt,
            "attribution_exact": g_model.attribution_exact,
            "freq_base": getattr(g_model, "freq_base", None),
            "freq_base_swa": getattr(g_model, "freq_base_swa", None),
            "has_freq_factors": g_model.freq_factors is not None,
            "tok_class": type(g_tok).__name__,
            "tok_vocab_len": len(g_tok.tokens) if hasattr(g_tok, "tokens") else None,
            "tok_bos": getattr(g_tok, "bos", None),
            "tok_eos": getattr(g_tok, "eos", None),
            "tok_eot": getattr(g_tok, "eot", None),
            "rss_after_tc_load_mb": rss_mb(),
        }
        # Verify kv_source(L) points to a valid layer with SAME swa flag and SAME head_dim!
        kv_bugs = []
        for L in range(g_model.n_layer):
            src = g_model.kv_source(L)
            if not g_model.has_kv(L):
                if src < 0 or src >= g_model.n_layer or not g_model.has_kv(src):
                    kv_bugs.append(f"L{L}: invalid kv_source {src}")
                elif g_model.swa_l[src] != g_model.swa_l[L]:
                    kv_bugs.append(f"L{L}(swa={g_model.swa_l[L]}) shares KV with L{src}(swa={g_model.swa_l[src]})!")
                elif g_model.head_dim(src) != g_model.head_dim(L):
                    kv_bugs.append(f"L{L}(hd={g_model.head_dim(L)}) shares KV with L{src}(hd={g_model.head_dim(src)})!")
                elif g_model.n_kv_l[src] != g_model.n_kv_l[L]:
                    kv_bugs.append(f"L{L}(n_kv={g_model.n_kv_l[L]}) shares KV with L{src}(n_kv={g_model.n_kv_l[src]})!")
        res["kv_source_bugs"] = kv_bugs
        record("trace_core_load_gemma4", "PASS" if type(g_model).__name__ == "Gemma4" and not kv_bugs else "FAIL",
               f"cls={type(g_model).__name__}, n_layer={g_model.n_layer}, D={g_model.D}, kv_from_start={g_model.kv_from_start}, kv_bugs={kv_bugs}, rss={rss_mb()}MB")

        # Verify attn_q / k / v / output / router tensor existence matches Gemma4.mixer expectations!
        mixer_gaps = []
        for L in range(g_model.n_layer):
            if g_model.w(L, "attn_q.weight") is None:
                mixer_gaps.append(f"L{L}: missing attn_q.weight")
            if g_model.has_kv(L) and g_model.w(L, "attn_k.weight") is None:
                mixer_gaps.append(f"L{L}: has_kv=True but missing attn_k.weight")
            if g_model.has_kv(L) and g_model.w(L, "attn_v.weight") is None:
                mixer_gaps.append(f"L{L}: info no attn_v (K reused as V)")
            if g_model.is_moe(L) and g_model.w(L, "ffn_gate_inp.scale") is None:
                mixer_gaps.append(f"L{L}: MoE missing ffn_gate_inp.scale!")
            if g_model.is_moe(L) and g_model.w(L, "post_ffw_norm_1.weight") is None:
                mixer_gaps.append(f"L{L}: MoE missing post_ffw_norm_1.weight!")
            if g_model.is_moe(L) and g_model.w(L, "post_ffw_norm_2.weight") is None:
                mixer_gaps.append(f"L{L}: MoE missing post_ffw_norm_2.weight!")
            if g_model.is_moe(L) and g_model.w(L, "pre_ffw_norm_2.weight") is None:
                mixer_gaps.append(f"L{L}: MoE missing pre_ffw_norm_2.weight!")
        res["mixer_gaps"] = mixer_gaps
        record("trace_core_tensor_contract", "PASS" if not any("missing ffn_gate" in x or "missing attn_q" in x or "missing attn_k" in x for x in mixer_gaps) else "FAIL", f"notes={len(mixer_gaps)}: {mixer_gaps[:8]}")

        # Check head_layout for all layers
        try:
            layouts = [g_model.head_layout(L) for L in range(g_model.n_layer)]
            record("trace_core_head_layout_all_layers", "PASS", f"{len(layouts)} layers ok")
        except Exception as e:
            record("trace_core_head_layout_all_layers", "FAIL", traceback.format_exc())

        # Check gemma4 kinds()
        kinds = g_model.kinds()
        res["layer_kinds"] = kinds
        record("trace_core_kinds", "PASS", f"unique={sorted(set(kinds))}")

        # Check per-layer scale values & global rope_freqs summary
        scales = []
        for L in range(g_model.n_layer):
            s = g_model.w(L, "layer_output_scale.weight")
            scales.append(float(np.asarray(s).reshape(-1)[0]) if s is not None else None)
        res["layer_output_scales"] = scales
        if g_model.freq_factors is not None:
            ff = np.asarray(g_model.freq_factors, dtype=np.float32)
            res["rope_freq_factors"] = {"shape": list(ff.shape), "min": float(ff.min()), "max": float(ff.max()), "first8": [float(x) for x in ff[:8]], "last8": [float(x) for x in ff[-8:]]}
        # Check router gate_inp.scale stats
        r_scales = []
        for L in range(g_model.n_layer):
            rs = g_model.T.get(f"blk.{L}.ffn_gate_inp.scale")
            if rs is not None:
                arr = np.asarray(rs, dtype=np.float32)
                r_scales.append({"L": L, "shape": list(arr.shape), "min": float(arr.min()), "max": float(arr.max()), "mean": float(arr.mean())})
        res["router_scale_stats_sample"] = r_scales[:4] + r_scales[-2:]

        # Check attn_q_norm / k_norm / post_ffw_norm presence across layers
        res["final_norm_keys"] = [t.name for t in reader.tensors if not t.name.startswith("blk.")]
    except Exception as e:
        record("trace_core_load_gemma4", "FAIL", traceback.format_exc())

    res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    res["findings"] = findings
    (OUT_DIR / "b01_raw.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"\nBattery 01 DONE in {res['elapsed_s']}s | findings={len(findings)} | PASS={sum(f['status']=='PASS' for f in findings)} WARN={sum(f['status']=='WARN' for f in findings)} FAIL={sum(f['status']=='FAIL' for f in findings)}")


if __name__ == "__main__":
    main()
