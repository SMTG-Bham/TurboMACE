"""A Nose-Hoover chain acting on one group of momenta per system (private helper of :mod:`turbomace.md.mtk`).

Written from G. J. Martyna, M. L. Klein and M. Tuckerman, J. Chem. Phys. 97, 2635 (1992) (the chain equations,
their eqs. 2.13-2.16 and conserved quantity eq. 2.17), with the reversible integrator of G. J. Martyna,
M. E. Tuckerman, D. J. Tobias and M. L. Klein, Mol. Phys. 87, 1117 (1996), Sec. 4 (the half-step propagator
``exp(iL_NHC dt/2)`` built from Trotter factorisations, with ``n_c`` multiple time steps and the Suzuki-Yoshida
weights of their eq. 30), as summarised by M. E. Tuckerman, J. Alejandre, R. Lopez-Rendon, A. L. Jochim and
G. J. Martyna, J. Phys. A 39, 5629 (2006), eqs. 46-47 (and Shinohara, arXiv:2603.24061, eqs. 12-15 and 74 for
the barostat chain).

The chain thermostats ``ndof`` quadratic degrees of freedom whose kinetic energy is ``ke2 / 2`` (``ke2 = sum p^2/m``):

    d xi_j / dt = p_xi_j / Q_j
    d p_xi_1 / dt = (ke2 - ndof kT) - p_xi_1 p_xi_2 / Q_2
    d p_xi_j / dt = (p_xi_{j-1}^2 / Q_{j-1} - kT) - p_xi_j p_xi_{j+1} / Q_{j+1}     (last: no friction term)
    d p / dt = -(p_xi_1 / Q_1) p

with ``Q_1 = ndof kT tau^2`` and ``Q_j = kT tau^2`` (Martyna, Klein and Tuckerman 1992, Sec. II.B). Its energy
``sum p_xi_j^2 / (2 Q_j) + ndof kT xi_1 + kT sum_{j>1} xi_j`` is the chain's part of the conserved quantity.

Everything is batched over systems: ``xi`` and ``pxi`` are ``(S, M)`` tensors, ``ndof``, ``kt`` and ``ke2`` ``(S,)``.
Kept in one small module so it can be reconciled with the public Nose-Hoover chain thermostat.
"""

from __future__ import annotations

import torch

_W3 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W5 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
#: Suzuki-Yoshida weights (Martyna et al. 1996, eq. 30; Tuckerman et al. 2006, eq. 47).
SUZUKI_YOSHIDA = {1: (1.0,), 3: (_W3, 1.0 - 2.0 * _W3, _W3), 5: (_W5, _W5, 1.0 - 4.0 * _W5, _W5, _W5)}


def masses(ndof, kt, tau, length):
    """``Q`` ``(S, length)``: ``ndof kT tau^2`` for the first thermostat, ``kT tau^2`` for the others."""
    q = (kt * tau * tau)[:, None].expand(-1, length).clone()
    q[:, 0] = q[:, 0] * ndof
    return q


def half_step(xi, pxi, q, ke2, ndof, kt, h, steps=1, order=3):
    """Propagate the chain by ``h`` (in place on ``xi``, ``pxi``) and return the factor ``(S,)`` by which the
    thermostatted momenta are scaled.

    ``ke2`` is ``sum p^2/m`` of the thermostatted momenta at the start. The step is the symmetric factorisation of
    Martyna et al. (1996), Sec. 4: ``steps`` sub-steps, each split by the Suzuki-Yoshida weights of ``order``.
    """
    m = pxi.shape[1]
    scale = torch.ones_like(ke2)
    ke2 = ke2.clone()

    def force(j):
        if j == 0:
            return ke2 - ndof * kt
        return pxi[:, j - 1] ** 2 / q[:, j - 1] - kt

    def inner(j, d):
        # p_xi_j <- p_xi_j s^2 + (d/2) G_j s, s = exp(-(d/4) p_xi_{j+1}/Q_{j+1}) (an exact solution of the
        # friction plus a half kick, split symmetrically)
        s = torch.exp(-0.25 * d * pxi[:, j + 1] / q[:, j + 1])
        pxi[:, j] = pxi[:, j] * s * s + 0.5 * d * force(j) * s

    for _ in range(steps):
        for w in SUZUKI_YOSHIDA[order]:
            d = w * h / steps
            pxi[:, m - 1] += 0.5 * d * force(m - 1)
            for j in range(m - 2, -1, -1):
                inner(j, d)
            xi += d * pxi / q
            f = torch.exp(-d * pxi[:, 0] / q[:, 0])
            scale = scale * f
            ke2 = ke2 * f * f
            for j in range(m - 1):
                inner(j, d)
            pxi[:, m - 1] += 0.5 * d * force(m - 1)
    return scale


def energy(xi, pxi, q, ndof, kt):
    """The chain's energy ``(S,)``: ``sum p_xi^2/(2Q) + ndof kT xi_1 + kT sum_{j>1} xi_j``."""
    return (0.5 * pxi * pxi / q).sum(1) + ndof * kt * xi[:, 0] + kt * xi[:, 1:].sum(1)


def check(chain_length, chain_steps, order):
    """Validate the chain's integer settings (``ValueError``)."""
    for name, v in (("chain_length", chain_length), ("chain_steps", chain_steps)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    if order not in SUZUKI_YOSHIDA:
        raise ValueError(f"chain_order must be one of {sorted(SUZUKI_YOSHIDA)}, got {order!r}")


__all__ = ["SUZUKI_YOSHIDA", "check", "energy", "half_step", "masses"]
