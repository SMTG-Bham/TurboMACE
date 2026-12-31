"""3x3 matrix functions of the barostats, one matrix per system.

``cpp/include/turbomace/md_cell.hpp`` has them as one loop on the CPU and one CUDA kernel. ``torch.linalg`` runs a
batched solver of its own for each, which on CUDA waits for the solver's status on the host: a millisecond or so per
call for a few 3x3 matrices, and no CUDA graph can hold it. A non-finite matrix gives a non-finite result, which the
step's check finds, where the solvers raise. HIP and Metal keep the ``torch.linalg`` forms, which agree to
rounding."""

from __future__ import annotations

import torch

_SYM_EXPM, _INVERSE, _UNROTATE, _DET, _EXPM = range(5)  # md_cell::Op


def _native(op, a, b=None):
    """``op`` of ``a`` (and ``b``) in the engine module, or ``None`` where it has none."""
    kind = a.device.type
    if a.dtype != torch.float64 or kind not in ("cpu", "cuda"):
        return None
    from .. import _core

    a = a.contiguous()
    b = None if b is None else b.contiguous()
    out = a.new_empty(a.shape[:1] if op == _DET else a.shape)
    if kind == "cpu":
        _core._md_cell(op, a.numpy(), None if b is None else b.numpy(), out.numpy())
    elif torch.version.hip is None and hasattr(_core, "_cuda_md_cell"):
        _core._cuda_md_cell(a.shape[0], op, a.data_ptr(), 0 if b is None else b.data_ptr(), out.data_ptr(),
                            torch.cuda.current_stream(a.device).cuda_stream)
    else:
        return None
    return out


def graph_safe() -> bool:
    """Whether an MD step graph can capture these functions (they read nothing on the host)."""
    return torch.version.hip is None


def sym_expm(m):
    """``exp`` of the symmetric part of ``(S, 3, 3)`` matrices."""
    out = _native(_SYM_EXPM, m)
    if out is None:
        w, q = torch.linalg.eigh(0.5 * (m + m.transpose(1, 2)))
        out = (q * torch.exp(w)[:, None, :]) @ q.transpose(1, 2)
    return out


def expm(m):
    """``exp`` of ``(S, 3, 3)`` matrices; a triangular one stays triangular."""
    out = _native(_EXPM, m)
    return torch.linalg.matrix_exp(m) if out is None else out


def inverse(m):
    """Inverses of ``(S, 3, 3)`` matrices."""
    out = _native(_INVERSE, m)
    return torch.linalg.inv(m) if out is None else out


def det(m):
    """Determinants ``(S,)`` of ``(S, 3, 3)`` matrices."""
    out = _native(_DET, m)
    return torch.linalg.det(m) if out is None else out


def unrotate(cell, ref_cell):
    """Rotations ``Q`` ``(S, 3, 3)`` that make each ``ref_cell^-1 (cell Q)`` symmetric (row convention).

    Symmetric rescaling steps add no rotation of their own, but their product is not symmetric, so the box would
    slowly turn; rotating the whole system (cell, positions, velocities, forces) by ``Q`` after each step removes
    it exactly. ``Q = V W^T`` from the SVD ``ref^-1 cell = W Sigma V^T`` (the polar decomposition)."""
    out = _native(_UNROTATE, cell, ref_cell)
    if out is None:
        w, _, vh = torch.linalg.svd(torch.linalg.solve(ref_cell, cell))
        out = vh.transpose(1, 2) @ w.transpose(1, 2)
    return out
