"""A Nose-Hoover chain acting on one group of momenta per system (shared by :class:`turbomace.md.NoseHooverChain` and :mod:`turbomace.md.mtk`).

Written from G. J. Martyna, M. L. Klein and M. Tuckerman, J. Chem. Phys. 97, 2635 (1992) (the chain equations
and their conserved quantity), with the reversible integrator of G. J. Martyna, M. E. Tuckerman, D. J. Tobias
and M. L. Klein, Mol. Phys. 87, 1117 (1996) (the half-step propagator ``exp(iL_NHC dt/2)`` as a Trotter
factorisation with ``n_c`` multiple time steps and Suzuki-Yoshida weights), as used for the barostat chain by
M. E. Tuckerman, J. Alejandre, R. Lopez-Rendon, A. L. Jochim and G. J. Martyna, J. Phys. A 39, 5629 (2006) and
K. Shinohara, arXiv:2603.24061 (2026), eqs. 12-15 (forces and masses), 74 (the barostat chain operator) and
46-47 (the Suzuki-Yoshida factorisation).

The chain thermostats ``ndof`` quadratic degrees of freedom whose kinetic energy is ``ke2 / 2`` (``ke2 = sum p^2/m``):

    d xi_j / dt = p_xi_j / Q_j
    d p_xi_1 / dt = (ke2 - ndof kT) - p_xi_1 p_xi_2 / Q_2
    d p_xi_j / dt = (p_xi_{j-1}^2 / Q_{j-1} - kT) - p_xi_j p_xi_{j+1} / Q_{j+1}     (last: no friction term)
    d p / dt = -(p_xi_1 / Q_1) p

with ``Q_1 = ndof kT tau^2`` and ``Q_j = kT tau^2`` (Shinohara 2026, eq. 13). Its energy
``sum p_xi_j^2 / (2 Q_j) + ndof kT xi_1 + kT sum_{j>1} xi_j`` is the chain's part of the conserved quantity.

Everything is batched over systems: ``xi`` and ``pxi`` are ``(S, M)`` tensors, ``ndof``, ``kt`` and ``ke2`` ``(S,)``.
This one propagator serves the public :class:`turbomace.md.NoseHooverChain` thermostat and the MTK barostats' chains.
"""

from __future__ import annotations

import torch

from .._validation import count

_W3 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W5 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
_Y1, _Y2, _Y3 = 0.784513610477560, 0.235573213359357, -1.17767998417887
#: Suzuki-Yoshida weights w_a of the higher-order factorisation of the chain propagator, MTTK 1996 eq. 29
#: (Shinohara 2026, eq. 47):
#: n = 3: w_1 = w_3 = 1/(2 - 2^(1/3)), w_2 = 1 - 2 w_1 (MTTK below eq. 29; Yoshida 1990 eq. 4.6);
#: n = 5: w_1 = w_2 = w_4 = w_5 = 1/(4 - 4^(1/3)), w_3 = 1 - 4 w_1 (MTTK below eq. 29, after Suzuki);
#: n = 7: Yoshida 1990 Table 1, solution A (his w_3, w_2, w_1 = 0.7845.., 0.2355.., -1.1776..), with the central
#:        weight w_0 = 1 - 2(w_1 + w_2 + w_3) of his eq. 5.18 and the symmetric order of his eq. 5.1.
#: Each set sums to one and is symmetric.
SUZUKI_YOSHIDA = {1: (1.0,), 3: (_W3, 1.0 - 2.0 * _W3, _W3), 5: (_W5, _W5, 1.0 - 4.0 * _W5, _W5, _W5),
                  7: (_Y1, _Y2, _Y3, 1.0 - 2.0 * (_Y1 + _Y2 + _Y3), _Y3, _Y2, _Y1)}


def masses(ndof, kt, tau, length):
    """``Q`` ``(S, length)``: ``ndof kT tau^2`` for the first thermostat, ``kT tau^2`` for the others."""
    q = (kt * tau * tau)[:, None].expand(-1, length).clone()
    q[:, 0] = q[:, 0] * ndof
    return q


def sub_steps(h, steps, order):
    """The lengths that each of ``steps`` parts of a step ``h`` is split into."""
    return [w * h / steps for w in SUZUKI_YOSHIDA[order]]


def half_step(xi, pxi, q, ke2, ndof, kt, h, steps=1, order=3):
    """Propagate the chain by ``h`` (in place on ``xi``, ``pxi``) and return the factor ``(S,)`` by which the
    thermostatted momenta are scaled.

    ``ke2`` is ``sum p^2/m`` of the thermostatted momenta at the start. The step is the symmetric factorisation of
    Martyna et al. (1996): ``steps`` sub-steps, each split by the Suzuki-Yoshida weights of ``order``.
    """
    d = sub_steps(h, steps, order)
    scale = _native_half_step(xi, pxi, q, ke2, ndof, kt, steps, d)
    if scale is not None:
        return scale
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
        for a in d:
            pxi[:, m - 1] += 0.5 * a * force(m - 1)
            for j in range(m - 2, -1, -1):
                inner(j, a)
            xi += a * pxi / q
            f = torch.exp(-a * pxi[:, 0] / q[:, 0])
            scale = scale * f
            ke2 = ke2 * f * f
            for j in range(m - 1):
                inner(j, a)
            pxi[:, m - 1] += 0.5 * a * force(m - 1)
    return scale


def _native_half_step(xi, pxi, q, ke2, ndof, kt, steps, d):
    """:func:`half_step` as one loop on the CPU or one CUDA kernel (``cpp/include/turbomace/md_chain.hpp``), with
    sub-steps of length ``d``. ``None`` where the engine has none (HIP, Metal): the tensor operations of
    :func:`half_step` give the same values to rounding, at some 60 operations per sub-step."""
    arrays = (xi, pxi, q, ke2, ndof, kt)
    if any(a.dtype != torch.float64 or not a.is_contiguous() for a in arrays):
        return None
    from .. import _core

    scale = torch.empty_like(ke2)
    if xi.device.type == "cpu":
        _core._md_chain(*(a.numpy() for a in arrays), steps, d, scale.numpy())
    elif xi.device.type == "cuda" and torch.version.hip is None and hasattr(_core, "_cuda_md_chain"):
        _core._cuda_md_chain(*xi.shape, *(a.data_ptr() for a in arrays), steps, d, scale.data_ptr(),
                             torch.cuda.current_stream(xi.device).cuda_stream)
    else:
        return None
    return scale


def energy(xi, pxi, q, ndof, kt):
    """The chain's energy ``(S,)``: ``sum p_xi^2/(2Q) + ndof kT xi_1 + kT sum_{j>1} xi_j``."""
    return (0.5 * pxi * pxi / q).sum(1) + ndof * kt * xi[:, 0] + kt * xi[:, 1:].sum(1)


def check(chain_length, chain_steps, order):
    """Validate the chain's integer settings (``ValueError``)."""
    for name, v in (("chain_length", chain_length), ("chain_steps", chain_steps)):
        count(name, v, types=int)
    if order not in SUZUKI_YOSHIDA:
        raise ValueError(f"chain_order must be one of {sorted(SUZUKI_YOSHIDA)}, got {order!r}")


__all__ = ["SUZUKI_YOSHIDA", "check", "energy", "half_step", "masses"]
