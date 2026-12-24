"""Normal modes of the free ring polymer and its exact propagator.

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
the bead axis as one matrix product per walker over its ``3n`` columns (``blocks``, the walkers' atom ranges). A
BLAS product need not round a column alike for every column count and position (Accelerate does not), so one
product over all walkers would tie a walker's bits to the others in the batch; per walker they depend on its
own values only.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["FREE_RING_SCHEMES", "contract", "contraction", "expand_forces", "frequencies", "free_ring_coefficients",
           "free_ring_step", "from_modes", "to_modes", "transform"]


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


def _mode_function(P: int, k: int, tau) -> np.ndarray:
    """Column ``k`` of :func:`transform` as a function of imaginary time ``tau`` (``tau = s/P`` at bead ``s``), with
    its lowest frequency ``min(k, P - k)``: a sine column ``k > P/2`` is ``-sqrt(2/P) sin(2 pi (P - k) tau)``."""
    tau = np.asarray(tau, dtype=np.float64)
    if k == 0:
        return np.full_like(tau, 1.0 / math.sqrt(P))
    if 2 * k < P:
        return math.sqrt(2.0 / P) * np.cos(2 * math.pi * k * tau)
    if 2 * k == P:
        return np.cos(math.pi * P * tau) / math.sqrt(P)
    return -math.sqrt(2.0 / P) * np.sin(2 * math.pi * (P - k) * tau)


def contraction(P: int, P2: int) -> np.ndarray:
    """Ring-polymer contraction matrix ``T`` (``[P2, P]``) from ``P`` to ``P2 <= P`` beads.

    ``q' = T q`` evaluates the ``P2`` lowest-frequency normal modes of the ``P``-bead path at the imaginary times
    ``s'/P2`` of the contracted beads: trigonometric interpolation of the path with its higher modes dropped
    (Markland and Manolopoulos, J. Chem. Phys. 129, 024105 (2008)). The modes kept are those of frequency index
    ``f = min(k, P - k)`` below ``P2/2``, and for even ``P2`` the cosine mode ``f = P2/2`` (its sine partner vanishes
    at the contracted beads). ``T`` is the identity for ``P2 = P`` and the centroid average for ``P2 = 1``. Forces
    computed on the contracted beads go back with :func:`expand_forces`."""
    if not (1 <= P2 <= P):
        raise ValueError(f"contraction needs 1 <= P2 <= P, got P = {P}, P2 = {P2}")
    C = transform(P)
    tau2 = np.arange(P2) / P2
    T = np.zeros((P2, P))
    kept = 0
    for k in range(P):
        f = min(k, P - k)
        if 2 * f < P2 or (2 * f == P2 and 2 * k <= P):
            T += np.outer(_mode_function(P, k, tau2), C[:, k])
            kept += 1
    assert kept == P2, (P, P2, kept)
    return T


def contract(T, x, blocks=None):
    """Contracted bead values ``T x`` (``[P2, A, 3]``) of ``x`` (``[P, A, 3]``); ``T`` from :func:`contraction`
    as a tensor."""
    return _bead_product(T, x, blocks)


def expand_forces(T, f2, blocks=None):
    """Forces on the ``P`` beads (``[P, A, 3]``) from forces ``f2`` (``[P2, A, 3]``) on the contracted beads:
    ``(P/P2) T^T f2``, the exact gradient of the contracted potential ``(P/P2) sum_s' V(q'_s')`` that stands for
    ``sum_s V(q_s)``. For ``P2 = 1`` every bead gets the force at the centroid."""
    P2, P = T.shape
    return (P / P2) * _bead_product(T.T, f2, blocks)


def frequencies(P: int) -> np.ndarray:
    """``omega_k / omega_P = 2 sin(pi k/P)`` for ``k = 0, ..., P-1``."""
    return 2.0 * np.sin(np.pi * np.arange(P) / P)


def _bead_product(M, x, blocks):
    """``M x`` over the bead axis of ``x`` (``[P, A, 3]``), one product per atom range of ``blocks``."""
    import torch

    P = x.shape[0]
    shape = (M.shape[0], *x.shape[1:])
    if blocks is None or len(blocks) <= 1:
        return (M @ x.reshape(P, -1)).view(shape)
    return torch.cat([M @ x[:, a0:a1].reshape(P, -1) for a0, a1 in blocks], dim=1).view(shape)


def to_modes(C, x, blocks=None):
    """Normal-mode coordinates ``C^T x`` of bead values ``x`` (``[P, A, 3]``); ``C`` a tensor. ``blocks``: the
    walkers' atom ranges ``[(a0, a1), ...]`` covering ``0..A`` in order, each transformed on its own (module
    docstring); ``None`` for one product over all atoms."""
    return _bead_product(C.T, x, blocks)


def from_modes(C, X, blocks=None):
    """Bead values ``C X`` of normal-mode values ``X`` (``[P, A, 3]``); ``blocks`` as for :func:`to_modes`."""
    return _bead_product(C, X, blocks)


FREE_RING_SCHEMES = ("exact", "cayley")


def free_ring_coefficients(omega, mass, dt, scheme: str = "exact", half: bool = False):
    """Per-(mode, atom) coefficients of the free ring-polymer step over ``dt``.

    ``omega``: mode frequencies ``[P, A]`` (``omega_k`` of each atom's walker); ``mass``: ``[A]``. Returns
    ``(a, b, c)`` of ``[P, A, 1]`` with ``P_k <- a P_k + b Q_k`` and ``Q_k <- c P_k + a Q_k``: a rotation in the
    ``(P_k, Q_k)`` plane for internal modes and the drift ``Q_0 <- Q_0 + dt P_0/m`` for the centroid.

    ``scheme="exact"`` rotates mode ``k`` by ``omega_k dt``. ``"cayley"`` (Korol, Bou-Rabee and Miller,
    J. Chem. Phys. 151, 124103 (2019)) replaces ``exp(dt L)`` by its Cayley transform
    ``(1 - dt L/2)^-1 (1 + dt L/2)``. For a harmonic mode that is the exact rotation of the same oscillator by the
    angle ``2 atan(omega_k dt/2)`` (below ``pi`` for every mode): it keeps each mode's energy
    ``P_k^2/2m + m omega_k^2 Q_k^2/2`` (so the conserved quantity is unchanged) and keeps the splitting stable
    however stiff the springs, at the cost of slowing the highest internal modes.

    ``half=True`` returns the square root of the step instead, for a splitting that takes the step in two halves. For
    the Cayley step that is a rotation by ``atan(omega_k dt/2)`` (Korol, Rosa-Raices, Bou-Rabee and Miller,
    J. Chem. Phys. 152, 104102 (2020)). It is not the Cayley step over ``dt/2``: two of those turn mode ``k`` by
    ``4 atan(omega_k dt/4)``, which passes ``pi`` for ``omega_k dt > 4`` and makes the splitting unstable."""
    import torch

    if scheme not in FREE_RING_SCHEMES:
        raise ValueError(f"free_ring must be one of {', '.join(map(repr, FREE_RING_SCHEMES))}, got {scheme!r}")
    m = mass[None, :].expand_as(omega)
    if scheme == "cayley" and half:
        x = 0.5 * dt * omega
        a = 1.0 / torch.sqrt(1.0 + x * x)
        return a[..., None], (-m * omega * x * a)[..., None], (0.5 * dt * a / m)[..., None]
    if half:
        dt = 0.5 * dt
    if scheme == "cayley":
        h = 0.5 * dt
        d = 1.0 + (h * omega) ** 2
        a = (1.0 - (h * omega) ** 2) / d
        b = -m * omega * omega * (2.0 * h) / d
        c = (2.0 * h) / (m * d)
        return a[..., None], b[..., None], c[..., None]
    wt = omega * dt
    a = torch.cos(wt)
    sw = torch.sin(wt)
    safe = torch.where(omega > 0, omega, torch.ones_like(omega))
    b = torch.where(omega > 0, -m * safe * sw, torch.zeros_like(omega))
    c = torch.where(omega > 0, sw / (m * safe), dt / m)
    return a[..., None], b[..., None], c[..., None]


def free_ring_step(C, q, p, coeff, blocks=None):
    """Advance positions ``q`` and momenta ``p`` (``[P, A, 3]``, in place) by the free ring-polymer flow;
    ``blocks`` as for :func:`to_modes`."""
    a, b, c = coeff
    Q = to_modes(C, q, blocks)
    Pm = to_modes(C, p, blocks)
    Pn = a * Pm + b * Q
    Q.mul_(a).add_(c * Pm)
    q.copy_(from_modes(C, Q, blocks))
    p.copy_(from_modes(C, Pn, blocks))
