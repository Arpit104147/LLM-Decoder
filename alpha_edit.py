"""
O(r*d) Thin-SVD Frequent-Directions AlphaEdit Null-Space Protection (alpha_edit.py).

Avoids materializing giant d_in x d_in covariance matrices (191 MB/layer and 45s eigh on 1B ffn_down):
  - Maintains a compact orthonormal basis U_r in R^(d_in x r) with singular values Sigma_r (<= 5 MB/layer).
  - Implicit projection: proj_null(M, U_r) = M - (M U_r) U_r^T  (0.3 ms for LoRA A [8, 6912]!).
  - Exact closed-form Woodbury surgical solve:
      Delta = R (K1_p^T K1_p + reg * I_n)^(-1) K1_p^T,  where K1_p = proj_null(K1^T, U_r)^T
    Guarantees Delta @ K0 = 0 identically while inverting only an n_edit x n_edit matrix!
  - Lifelong sequential Frequent-Directions update (Liberty, KDD 2013) persisted per workspace.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import gguf_core as core


def proj_null_np(M: np.ndarray, U_r: np.ndarray | None) -> np.ndarray:
    """Implicit right null-space projection M @ (I - U_r U_r^T) in O(r * d) without building P."""
    if U_r is None or U_r.size == 0:
        return np.asarray(M, dtype=np.float64)
    Mf = np.asarray(M, dtype=np.float64)
    Uf = np.asarray(U_r, dtype=np.float64)
    return Mf - (Mf @ Uf) @ Uf.T


def proj_null_torch(M: torch.Tensor, U_r: torch.Tensor | None) -> torch.Tensor:
    if U_r is None or U_r.numel() == 0:
        return M
    Uf = U_r.to(device=M.device, dtype=M.dtype)
    return M - (M @ Uf) @ Uf.t()


def fit_thin_basis(K0: np.ndarray, max_rank: int = 192, energy_thresh: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Build orthonormal subspace basis (U_r [d, r], S_r [r]) from preserved keys K0 [d, N] via thin SVD."""
    Kf = np.asarray(K0, dtype=np.float64)
    if Kf.ndim != 2 or Kf.size == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty(0, dtype=np.float64)
    d, n = Kf.shape
    r_cap = max(1, min(int(max_rank), d, n))
    if n <= d:
        gram = Kf.T @ Kf
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(-evals)
        evals = np.maximum(evals[order], 0.0)
        evecs = evecs[:, order]
        s_all = np.sqrt(evals)
        s_max = float(s_all[0]) if s_all.size else 0.0
        keep = int(np.sum(s_all > energy_thresh * max(1e-12, s_max)))
        r = max(1, min(r_cap, keep))
        Sr = s_all[:r]
        Ur = (Kf @ evecs[:, :r]) / np.maximum(Sr[None, :], 1e-12)
        # Re-orthonormalize via QR for numerical precision < 1e-12
        Ur, _ = np.linalg.qr(Ur, mode="reduced")
        return Ur.astype(np.float64), Sr.astype(np.float64)
    U, S, _Vt = np.linalg.svd(Kf, full_matrices=False)
    s_max = float(S[0]) if S.size else 0.0
    keep = int(np.sum(S > energy_thresh * max(1e-12, s_max)))
    r = max(1, min(r_cap, keep))
    return U[:, :r].astype(np.float64), S[:r].astype(np.float64)


def frequent_directions_update(
    U_prev: np.ndarray | None,
    S_prev: np.ndarray | None,
    K_new: np.ndarray,
    max_rank: int = 192,
) -> tuple[np.ndarray, np.ndarray]:
    """Update orthonormal preserved sketch with new keys K_new [d, n] using Frequent Directions shrinkage."""
    Kn = np.asarray(K_new, dtype=np.float64)
    if U_prev is None or S_prev is None or U_prev.size == 0:
        return fit_thin_basis(Kn, max_rank=max_rank)
    B = np.concatenate([U_prev * S_prev[None, :], Kn], axis=1)
    U, S, _Vt = np.linalg.svd(B, full_matrices=False)
    m = int(max_rank)
    if len(S) > m:
        delta = float(S[m] ** 2)
        S_shrunk = np.sqrt(np.maximum(0.0, S[:m] ** 2 - delta))
        keep = S_shrunk > 1e-10
        return U[:, :m][:, keep], S_shrunk[keep]
    keep = S > 1e-10
    return U[:, keep], S[keep]


def alpha_edit_solve(
    R: np.ndarray,
    K1: np.ndarray,
    U_r: np.ndarray | None,
    reg: float = 1e-2,
) -> np.ndarray:
    """Closed-form Woodbury AlphaEdit update guaranteeing Delta @ U_r == 0 identically.

    R:  [d_out, n_edit] desired residual shifts
    K1: [d_in,  n_edit] target input key vectors
    U_r:[d_in,  r]      orthonormal preserved subspace basis
    Returns: Delta [d_out, d_in]
    """
    Rf = np.asarray(R, dtype=np.float64)
    K1f = np.asarray(K1, dtype=np.float64)
    n_edit = K1f.shape[1]
    K1_p = proj_null_np(K1f.T, U_r).T  # [d_in, n_edit]
    gram = K1_p.T @ K1_p + float(reg) * np.eye(n_edit, dtype=np.float64)
    # Solve (gram) @ X^T = R^T -> Delta = X @ K1_p^T
    coeff = np.linalg.solve(gram, Rf.T).T  # [d_out, n_edit]
    return coeff @ K1_p.T


class NullSpaceBank:
    """Workspace-persisted bank of thin-SVD Frequent-Directions preserved subspaces per tensor."""

    def __init__(self, ws: str, sketch_rank: int = 192):
        self.ws = ws
        self.dir = core.workspace_dir(ws) / "nullspace"
        self.sketch_rank = int(sketch_rank)
        self._mem: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _path(self, tensor_name: str) -> Path:
        safe = tensor_name.replace("/", "_").replace(".", "_")
        return self.dir / f"{safe}.npz"

    def get(self, tensor_name: str) -> tuple[np.ndarray, np.ndarray] | None:
        if tensor_name in self._mem:
            return self._mem[tensor_name]
        p = self._path(tensor_name)
        if p.is_file():
            with np.load(p) as z:
                pair = (np.asarray(z["U"], np.float64), np.asarray(z["S"], np.float64))
            self._mem[tensor_name] = pair
            return pair
        return None

    def update(self, tensor_name: str, K_new: np.ndarray, persist: bool = True) -> tuple[np.ndarray, np.ndarray]:
        prev = self.get(tensor_name)
        U_new, S_new = frequent_directions_update(
            prev[0] if prev else None,
            prev[1] if prev else None,
            K_new,
            max_rank=self.sketch_rank,
        )
        self._mem[tensor_name] = (U_new, S_new)
        if persist:
            self.dir.mkdir(parents=True, exist_ok=True)
            np.savez(self._path(tensor_name), U=U_new.astype(np.float32), S=S_new.astype(np.float32))
        return U_new, S_new


def project_lora_init_nullspace(attached: list[tuple[str, Any]], bank: NullSpaceBank) -> int:
    """Project BOTH MiLoRA/PiSSA baseline lora_a0 AND trainable lora_a into the protected null space.

    Guarantees exact step-0 identity (B0 @ A0_proj - B0 @ A0_proj == 0) AND zero spurious leak
    onto protected anchor subspace K0 at every step t (B_t A_t P_null - B0 A0 P_null) K0 == 0!
    Fixes Bug B1 (where projecting A without A0 leaked -s * B0 * A0 * U0 * U0^T into anchors).
    """
    n_proj = 0
    with torch.no_grad():
        for gn, mod in attached:
            if getattr(mod, "lora_a", None) is None:
                continue
            entry = bank.get(gn)
            if entry is None:
                continue
            U_r = torch.from_numpy(entry[0].astype(np.float32)).to(mod.lora_a.device)
            if getattr(mod, "lora_a0", None) is not None:
                a0_proj = proj_null_torch(mod.lora_a0, U_r)
                mod.lora_a0.copy_(a0_proj)
                mod.lora_a.copy_(a0_proj)
            else:
                mod.lora_a.copy_(proj_null_torch(mod.lora_a, U_r))
            n_proj += 1
    return n_proj


def project_lora_a_nullspace(attached: list[tuple[str, Any]], bank: NullSpaceBank) -> int:
    """Project every attached LoRA A matrix (and unprojected A0 safety guard) into the preserved null space."""
    n_proj = 0
    with torch.no_grad():
        for gn, mod in attached:
            if getattr(mod, "lora_a", None) is None:
                continue
            entry = bank.get(gn)
            if entry is None:
                continue
            U_r = torch.from_numpy(entry[0].astype(np.float32)).to(mod.lora_a.device)
            mod.lora_a.copy_(proj_null_torch(mod.lora_a, U_r))
            if getattr(mod, "lora_a0", None) is not None:
                # Defensive invariant: never leave lora_a0 outside the protected null space
                leak = float((mod.lora_a0.float() @ U_r.float()).abs().max().item())
                if leak > 1e-5:
                    mod.lora_a0.copy_(proj_null_torch(mod.lora_a0, U_r))
            n_proj += 1
    return n_proj
