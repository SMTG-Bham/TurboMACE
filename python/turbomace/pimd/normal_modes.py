"""Normal modes of the free ring polymer and its exact propagator (#58).

For ``P`` beads with cyclic springs ``sum_s m omega_P^2/2 |q_s - q_{s+1}|^2`` the real orthonormal transform
``q = C Q`` (``C[s, k]``, beads ``s`` and modes ``k``) diagonalises the springs:

* ``C[s, 0] = 1/sqrt(P)``, so ``Q_0 = sqrt(P) q_centroid``;
* ``C[s, k] = sqrt(2/P) cos(2 pi s k/P)`` for ``1 <= k < P/2``;
* ``C[s, P/2] = (-1)^s / sqrt(P)`` for even ``P``;
* ``C[s, k] = sqrt(2/P) sin(2 pi s k/P)`` for ``P/2 < k < P``,

with mode frequencies ``omega_k = 2 omega_P sin(pi k/P)`` (Ceriotti et al., J. Chem. Phys. 133, 124104 (2010),
section II). The spring energy is ``sum_k m omega_k^2/2 Q_k^2`` and the free ring polymer (no potential) moves
each internal mode as a harmonic oscillator and the centroid in a straight line, which :func:`free_ring_step`
does exactly.

Positions and momenta are ``[P, A, 3]`` (bead-major, the atoms of all walkers concatenated); transforms act on
the bead axis as one matrix product over ``3A`` columns.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["frequencies", "free_ring_coefficients", "free_ring_step", "from_modes", "to_modes", "transform"]


def transform(P: int) -> np.ndarray:
    """The orthonormal ``[P, P]`` matrix ``C`` with ``q = C Q`` (beads by rows, modes by columns)."""
    s = np.arange(P)
    c = np.empty((P, P))
    c[:, 0] = 1.0 / math.sqrt(P)
    for k in range(1, P):
        if 2 * k < P:
            c[:, k] = math.sqrt(2.0 / P) * np.cos(2 * math.pi * s * k / P)
        elif 2 * k == P:
            c[:, k] = (-1.0) ** s / math.sqrt(P)
        else:
            c[:, k] = math.sqrt(2.0 / P) * np.sin(2 * math.pi * s * k / P)
    return c


def frequencies(P: int) -> np.ndarray:
    """``omega_k / omega_P = 2 sin(pi k/P)`` for ``k = 0 .. P-1``."""
    return 2.0 * np.sin(np.pi * np.arange(P) / P)


def to_modes(C, x):
    """Normal-mode coordinates ``C^T x`` of bead values ``x`` (``[P, A, 3]``); ``C`` a tensor."""
    P = x.shape[0]
    return (C.T @ x.reshape(P, -1)).view(x.shape)


def from_modes(C, X):
    """Bead values ``C X`` of normal-mode values ``X`` (``[P, A, 3]``)."""
    P = X.shape[0]
    return (C @ X.reshape(P, -1)).view(X.shape)


def free_ring_coefficients(omega, mass, dt):
    """Per-(mode, atom) coefficients of the exact free ring-polymer step over ``dt``.

    ``omega``: mode frequencies ``[P, A]`` (``omega_k`` of each atom's walker); ``mass``: ``[A]``. Returns
    ``(a, b, c)`` of ``[P, A, 1]`` with ``P_k <- a P_k + b Q_k`` and ``Q_k <- c P_k + a Q_k``: a rotation in the
    ``(P_k, Q_k)`` plane for internal modes and the drift ``Q_0 <- Q_0 + dt P_0/m`` for the centroid."""
    import torch

    m = mass[None, :].expand_as(omega)
    wt = omega * dt
    a = torch.cos(wt)
    sw = torch.sin(wt)
    safe = torch.where(omega > 0, omega, torch.ones_like(omega))
    b = torch.where(omega > 0, -m * safe * sw, torch.zeros_like(omega))
    c = torch.where(omega > 0, sw / (m * safe), dt / m)
    return a[..., None], b[..., None], c[..., None]


def free_ring_step(C, q, p, coeff):
    """Advance positions ``q`` and momenta ``p`` (``[P, A, 3]``, in place) by the free ring-polymer flow."""
    a, b, c = coeff
    Q = to_modes(C, q)
    Pm = to_modes(C, p)
    Pn = a * Pm + b * Q
    Q.mul_(a).add_(c * Pm)
    q.copy_(from_modes(C, Q))
    p.copy_(from_modes(C, Pn))
