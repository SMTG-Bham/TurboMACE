"""Batched 3x3 algebra and the log-strain cell variable for variable-cell relaxation.

**Cell variable.** Each system keeps its starting cell ``C0`` (row vectors). The deformation
gradient is ``F = expm(L)`` with ``L`` the log-strain, the current cell is ``C = C0 F^T`` and the
positions are ``r = s F^T``, where ``s`` are coordinates in the reference (undeformed) frame. With
``L`` itself as the variable no matrix logarithm is ever needed.

**Gradients.** Let ``W = sum_e d_e (x) dE/dd_e`` be the engine's ``dE_dstrain`` (eV) for the edge
vectors ``d_e``, which deform as ``d = F d0``. A change ``dF`` moves every edge by
``dF F^-1 d``, so ``dE = <dF F^-1, W> = <dF, W F^-T>`` and ``dE/dF = W F^-T``. With an external
pressure ``p`` the enthalpy ``H = E + p V`` adds ``p V F^-T`` (``dV/dF = V F^-T``). The chain rule
through ``F = expm(L)`` needs the Frechet derivative ``D(L)[E]`` of the matrix exponential in each
direction ``E_kl``, ``dH/dL_kl = <dH/dF, D(L)[E_kl]>``; it is read off the block identity
``expm([[L, E], [0, L]]) = [[expm(L), D(L)[E]], [0, expm(L)]]`` (Higham, *Functions of Matrices*,
SIAM 2008, Thm. 3.6 / Sec. 10.6). Under the Frobenius pairing, the adjoint of ``D(L)`` is
``D(L^T)``, so a single block gives all nine entries of ``dH/dL = D(L^T)[dH/dF]``. For the atoms,
``dE/ds = -f F`` with ``f`` the Cartesian forces.

The optimisers see the cell through ``X = c L`` with ``c`` the number of atoms of the system, so
the cell rows carry forces ``-dH/dL / c`` that are comparable in size to atomic forces (the same
scaling as ASE's ``FrechetCellFilter``).

``expm`` uses a fixed scaling-and-squaring Taylor series: no data-dependent branch, so nothing
synchronises with the device.
"""

from __future__ import annotations

import torch

from . import _host

EXPM_SQUARINGS = 8   # ||A / 2^8|| <= 0.03 for |L_ij| <= MAX_LOG_STRAIN in the 6x6 blocks
EXPM_DEGREE = 12     # Taylor truncation error far below double precision at that norm
MAX_LOG_STRAIN = 2.0  # clamp on |L_ij|; the volume guard stops a structure long before this
VOLUME_RANGE = (1.0 / 3.0, 3.0)  # a structure whose volume leaves this range of its start is stopped


def expm(a: torch.Tensor) -> torch.Tensor:
    """Matrix exponential of a batch ``[..., n, n]`` by fixed scaling and squaring.

    Accurate to double precision for entries of magnitude up to about ``MAX_LOG_STRAIN`` (and the
    6x6 Frechet blocks built from them).
    """
    if a.dim() > 2 and a.shape[-1] in (3, 6) and a.numel() and _host.on_host(a):
        return _host.expm(a)
    a = a / float(1 << EXPM_SQUARINGS)
    eye = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device).expand_as(a)
    result, term = eye.clone(), eye
    for k in range(1, EXPM_DEGREE + 1):
        term = (term @ a) / k
        result = result + term
    for _ in range(EXPM_SQUARINGS):
        result = result @ result
    return result


def frechet_basis(log_f: torch.Tensor) -> torch.Tensor:
    """``D(L)[E_kl]`` for the 9 unit directions: ``[S, 3, 3] -> [S, 9, 3, 3]`` (index ``3k + l``)."""
    S = log_f.shape[0]
    blk = log_f.new_zeros((S, 9, 6, 6))
    blk[:, :, :3, :3] = log_f[:, None]
    blk[:, :, 3:, 3:] = log_f[:, None]
    unit = torch.eye(9, dtype=log_f.dtype, device=log_f.device).view(9, 3, 3)
    blk[:, :, :3, 3:] = unit
    return expm(blk)[:, :, :3, 3:]


def det33(m: torch.Tensor) -> torch.Tensor:
    """Determinant of ``[..., 3, 3]`` (closed form)."""
    return (m[..., 0, 0] * (m[..., 1, 1] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 1])
            - m[..., 0, 1] * (m[..., 1, 0] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 0])
            + m[..., 0, 2] * (m[..., 1, 0] * m[..., 2, 1] - m[..., 1, 1] * m[..., 2, 0]))


def inv33(m: torch.Tensor) -> torch.Tensor:
    """Inverse of ``[..., 3, 3]`` by the adjugate (no pivoting, no host branch)."""
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    adj = torch.stack([
        torch.stack([e * i - f * h, c * h - b * i, b * f - c * e], -1),
        torch.stack([f * g - d * i, a * i - c * g, c * d - a * f], -1),
        torch.stack([d * h - e * g, b * g - a * h, a * e - b * d], -1)], -2)
    return adj / det33(m)[..., None, None]


def deform_rows(s: torch.Tensor, f_def: torch.Tensor, system: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """``F s`` of every row of ``s`` ``[N, 3]`` with the matrix ``F`` ``[S, 3, 3]`` of its system (``transpose``:
    ``F^T s``)."""
    if _host.on_host(s, f_def):
        return _host.deform_rows(s, f_def, system, transpose)
    return torch.einsum("ni,nij->nj" if transpose else "nj,nij->ni", s, f_def[system])


def cell_gradient(log_f: torch.Tensor, f_def: torch.Tensor, dE_dstrain: torch.Tensor,
                  volume: torch.Tensor, pressure: float = 0.0) -> torch.Tensor:
    """``dH/dL`` per system, ``[S, 3, 3]``, with ``H = E + p V`` (see the module docstring)."""
    w = dE_dstrain
    if pressure:
        w = w + pressure * volume.view(-1, 1, 1) * torch.eye(3, dtype=w.dtype, device=w.device)
    d_f = w @ inv33(f_def).transpose(-1, -2)               # dH/dF
    # Each power contributes a sum of L^i E L^j. Moving both factors across the inner product
    # transposes L on both sides, leaving d_f and the result in their original orientations.
    # Bound the load's row sums by one to retain the Taylor input range even for extensive virials.
    scale = d_f.abs().sum(-1, keepdim=True).amax(-2, keepdim=True).clamp(1.0, torch.finfo(d_f.dtype).max)
    lt = log_f.transpose(-1, -2)
    block = log_f.new_zeros((log_f.shape[0], 6, 6))
    block[:, :3, :3] = lt
    block[:, 3:, 3:] = lt
    block[:, :3, 3:] = d_f / scale
    return expm(block)[:, :3, 3:] * scale
