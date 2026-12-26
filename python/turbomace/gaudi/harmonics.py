"""Real spherical harmonics up to l = 3 (e3nn's ``normalize=True``, ``normalization="component"``)
with a closed-form gradient, for the Gaudi backend's host geometry.

On the unit sphere each degree-l harmonic is a homogeneous degree-l polynomial of the unit vector,
and that representation is unique, so the coefficients are fitted once from e3nn itself (residual
about 1e-15). The gradient with respect to the edge vector is (grad_u P - l P u) / r, which avoids
e3nn's autograd graph (about 2x faster forward and backward on 856k edges).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations_with_replacement
from typing import List, Tuple

import numpy as np
import torch

from ..reference.executor import _e3nn_o3


def _exponents(l: int) -> List[Tuple[int, int, int]]:
    out = []
    for combo in combinations_with_replacement(range(3), l):
        out.append(tuple(combo.count(i) for i in range(3)))
    return out


@lru_cache(maxsize=None)
def coefficients(lmax: int = 3):
    """[(exponents (n_mono, 3), C (n_mono, 2l+1))] per l, fitted to e3nn on random unit vectors."""
    rng = np.random.default_rng(0)
    u = rng.standard_normal((4000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    Y = _e3nn_o3().spherical_harmonics(list(range(lmax + 1)), torch.as_tensor(u), normalize=True,
                                       normalization="component").numpy()
    out, col = [], 0
    for l in range(lmax + 1):
        ex = np.array(_exponents(l), dtype=np.int64).reshape(-1, 3)
        A = np.prod(u[:, None, :] ** ex[None, :, :], axis=2)
        C, *_ = np.linalg.lstsq(A, Y[:, col: col + 2 * l + 1], rcond=None)
        res = np.abs(A @ C - Y[:, col: col + 2 * l + 1]).max()
        if res > 1e-12:
            raise RuntimeError(f"spherical harmonics fit for l={l} has residual {res:.1e}")
        out.append((ex, C))
        col += 2 * l + 1
    return out


@lru_cache(maxsize=None)
def symmetric_tensors(lmax: int = 3):
    """T_l [3^l, 2l+1]: symmetric coefficient tensors with Y_l = (u^{(x)l}) T_l, so that
    grad_u Y_l = l * T_l contracted with u^{(x)(l-1)}."""
    from math import factorial

    out = []
    for l, (ex, C) in enumerate(coefficients(lmax)):
        T = np.zeros((3 ** l, 2 * l + 1))
        index = {tuple(e): j for j, e in enumerate(ex.tolist())}
        for flat in range(3 ** l):
            digits = np.unravel_index(flat, (3,) * l) if l else ()
            e = tuple(int(sum(1 for d in digits if d == i)) for i in range(3))
            mult = factorial(l) // (factorial(e[0]) * factorial(e[1]) * factorial(e[2]))
            T[flat] = C[index[e]] / mult
        out.append(T)
    return out


def _outer_powers(u: torch.Tensor, lmax: int):
    U = [torch.ones(u.shape[0], 1, dtype=u.dtype)]
    for _ in range(lmax):
        U.append((U[-1][:, :, None] * u[:, None, :]).reshape(u.shape[0], -1))
    return U  # U[l]: [E, 3^l], u^{(x)l} flattened (last index fastest)


class SphericalHarmonics(torch.autograd.Function):
    """Y = spherical_harmonics(vec) for l = 0..lmax, shape [E, (lmax+1)^2]; float64."""

    @staticmethod
    def forward(ctx, vec: torch.Tensor, lmax: int = 3):
        r = torch.linalg.norm(vec, dim=-1, keepdim=True)
        u = vec / r
        U = _outer_powers(u, lmax)
        Ts = [torch.as_tensor(T, dtype=vec.dtype) for T in symmetric_tensors(lmax)]
        Y = torch.cat([U[l] @ Ts[l] for l in range(lmax + 1)], dim=1)
        ctx.save_for_backward(u, r, Y)
        ctx.lmax = lmax
        return Y

    @staticmethod
    def backward(ctx, gY: torch.Tensor):
        u, r, Y = ctx.saved_tensors
        lmax = ctx.lmax
        U = _outer_powers(u, lmax - 1)
        Ts = [torch.as_tensor(T, dtype=u.dtype) for T in symmetric_tensors(lmax)]
        E = u.shape[0]
        G = torch.zeros_like(u)
        col = 1
        for l in range(1, lmax + 1):
            g = gY[:, col: col + 2 * l + 1]
            w = (g @ Ts[l].T).reshape(E, 3, 3 ** (l - 1))  # first tensor index = derivative direction
            G += l * (w * U[l - 1][:, None, :]).sum(dim=2)
            col += 2 * l + 1
        ls = torch.cat([torch.full((2 * l + 1,), float(l), dtype=u.dtype) for l in range(lmax + 1)])
        S = (gY * Y * ls).sum(dim=1, keepdim=True)
        return (G - S * u) / r, None


def spherical_harmonics(vec: torch.Tensor, lmax: int = 3) -> torch.Tensor:
    """Differentiable real spherical harmonics [E, (lmax+1)^2] of the edge vectors ``vec`` [E, 3], lmax <= 3."""
    return SphericalHarmonics.apply(vec, lmax)
