"""
Hardware Auto-Planner, Multi-GPU FSDP2/DDP & Turnkey Cloud Cluster Bundle Export (scale_core.py).

Automatically inspects host CPU SIMD flags (avx_vnni / avx2), available RAM, CUDA GPUs, model
architecture paradigm (dense / MoE / MLA / hybrid / unknown future arch), and dataset size,
selecting the optimal training engine with zero guesswork. Also exports a self-contained
`torchrun` FSDP2/DDP cluster bundle (.zip) that outputs a drop-in `.lora.gguf`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any
import zipfile

import codegen_pytorch as cpt
import cpu_ops
import gguf_core as core
import universal_arch as uarch

try:
    import torch
    TORCH_OK = True
except ImportError:  # pragma: no cover
    torch = None
    TORCH_OK = False


def _detect_host_hardware() -> dict[str, Any]:
    flags = ""
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    flags = line.split(":", 1)[1]
                    break
    except Exception:
        pass
    mem_s = core.get_memory_settings()
    avail_gb = float(mem_s.get("avail_gb") or 0.0)
    budget_gb = float(mem_s.get("effective_budget_gb") or avail_gb)

    n_gpu = int(torch.cuda.device_count()) if (TORCH_OK and torch.cuda.is_available()) else 0
    gpu_vram_gb = 0.0
    if n_gpu > 0:
        try:
            gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        except Exception:
            pass
    return {
        "cpu_count": int(os.cpu_count() or 1),
        "avail_ram_gb": round(avail_gb, 1),
        "ram_budget_gb": round(budget_gb, 1),
        "ram_budget_mode": mem_s.get("mode", "auto"),
        "no_repack_mode": mem_s.get("no_repack", "auto"),
        "has_avx2": "avx2" in flags,
        "has_avx_vnni": "avx_vnni" in flags or cpu_ops.HAS_AVX_VNNI,
        "has_native_cpu_kernels": cpu_ops.HAS_NATIVE_CPU_KERNELS,
        "cuda_gpus": n_gpu,
        "gpu_vram_gb": round(gpu_vram_gb, 1),
    }


def auto_plan_hardware(
    ws: str | None = None,
    *,
    arch: str | None = None,
    n_params: int | None = None,
    dataset_rows: int = 0,
    dataset_mb: float = 0.0,
    hw_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select optimal streaming, kernel & training engine automatically from hardware + model + dataset."""
    hw = dict(hw_override) if hw_override is not None else _detect_host_hardware()
    if ws and (arch is None or n_params is None):
        info = core.load_info(core.workspace_dir(ws))
        arch = arch or info.get("architecture") or "llama"
        n_params = n_params if n_params is not None else int(info.get("n_parameters") or 0)
    arch = str(arch or "llama").lower()
    params_b = float(n_params or 0) / 1e9
    tier = uarch.detect_arch_tier(arch)
    use_streaming = (int(dataset_rows) > 50_000) or (float(dataset_mb) > 100.0)

    if hw.get("cuda_gpus", 0) >= 2:
        engine = "fsdp2_ddp_multigpu"
        reason = f"Detected {hw['cuda_gpus']} CUDA GPUs — use multi-GPU FSDP2/DDP + BF16 FlashAttention."
    elif hw.get("cuda_gpus", 0) == 1 and hw.get("gpu_vram_gb", 0) >= max(6.0, params_b * 1.2):
        engine = "cuda_single_gpu"
        reason = f"Detected CUDA GPU ({hw['gpu_vram_gb']:.0f} GB VRAM) — use BF16 FlashAttention + Cut Cross-Entropy."
    elif tier == "tier3":
        engine = "basis_lozo_llama"
        reason = f"Architecture '{arch}' uses Tier-3 universal zero-restart Basis-LoZO over llama-server."
    elif tier == "tier2":
        engine = "moe_sparse_lora"
        reason = f"MoE/MLA architecture '{arch}' — use Sparse Hot-Expert MoE LoRA (cold experts frozen!)."
    elif params_b >= 4.0:
        engine = "lisa_badam_cpu"
        reason = f"Dense {params_b:.1f}B model on CPU — use LISA/BAdam 2-layer block-coordinate descent + native SIMD."
    else:
        engine = "lora_native_cpu"
        simd = "AVX-VNNI" if hw.get("has_avx_vnni") else ("AVX2" if hw.get("has_avx2") else "FP32")
        reason = f"Dense {params_b:.2f}B model on CPU ({simd}) — use fused zero-dequant kernels + CCE + PiSSA/LoRA-Pro."

    ram_budget_gb = float(hw.get("ram_budget_gb") or hw.get("avail_ram_gb") or 16.0)
    recommend_no_repack = (params_b >= 12.0) and (ram_budget_gb < max(20.0, params_b * 1.1))
    ram_warning = None
    if params_b >= 12.0 and ram_budget_gb < params_b * 0.75:
        ram_warning = f"Model ({params_b:.1f}B) is large for current app RAM budget ({ram_budget_gb:.1f} GB). Low-RAM --no-repack and streaming mode are recommended."

    return {
        "engine": engine,
        "arch": arch,
        "arch_tier": tier,
        "params_b": round(params_b, 2),
        "use_streaming_shard": use_streaming,
        "data_pipeline": "streaming_dsir_packed" if use_streaming else "in_memory_mixture",
        "recommend_no_repack": recommend_no_repack,
        "ram_warning": ram_warning,
        "reason": reason,
        "hardware": hw,
    }


_DISTRIBUTED_SCRIPT_PATH = Path(__file__).resolve().parent / "cluster_trainer_template.py"


def export_cluster_bundle(ws: str, out_path: str | Path | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Export a self-contained torchrun FSDP2/DTensor/DDP cluster job .zip package."""
    d = core.workspace_dir(ws)
    info = core.load_info(d)
    arch = str(info.get("architecture") or "llama")
    out = Path(out_path) if out_path else (d / "exports" / f"{ws}_cluster_job.zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    dist_src = _DISTRIBUTED_SCRIPT_PATH.read_text(encoding="utf-8")

    shard_cfg = {
        "workspace": ws,
        "model_name": info.get("model_name"),
        "arch": arch,
        "fingerprint": info.get("fingerprint"),
        "hidden_size": int(info.get("hidden_size") or 64),
        "vocab_size": int(info.get("vocab_size") or 512),
        "n_layers": int(info.get("block_count") or 2),
        "recommended_plan": auto_plan_hardware(ws, dataset_rows=100_000, dataset_mb=500.0),
        "user_config": dict(config or {}),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    readme = (
        f"# LLM-Decoder Cluster Training Bundle — `{ws}`\n\n"
        "```bash\n"
        "pip install -r requirements_gpu.txt\n"
        "torchrun --nproc_per_node=8 train_distributed.py --base-gguf ./model.gguf --shard ./packed_shard --strategy fsdp2 --out ./cluster_adapter.lora.gguf\n"
        "```\n\n"
        "Drop `cluster_adapter.lora.gguf` back into LLM-Decoder for Smart-Bit Merge & 3-way verification!\n"
    )
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train_distributed.py", dist_src)
        zf.writestr("dsir_shard_config.json", json.dumps(shard_cfg, indent=2))
        zf.writestr("requirements_gpu.txt", "torch>=2.4\nnumpy\ngguf\n")
        zf.writestr("README_RUN.md", readme)
        if arch in cpt.FAMILY_PREFIX:
            try:
                pkg = cpt.generate_pytorch_package(Path(info["gguf_path"]))
                zf.writestr("modeling.py", pkg["modeling.py"])
            except Exception:
                pass
    return {
        "path": str(out),
        "filename": out.name,
        "size_bytes": int(out.stat().st_size),
        "download_url": f"/api/ws/{ws}/exports/{out.name}",
    }
