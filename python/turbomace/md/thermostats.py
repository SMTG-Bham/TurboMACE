"""Thermostats for :func:`turbomace.md.md` (components of :class:`turbomace.md.NVT` and :class:`turbomace.md.NPT`).

Written from the papers (see :mod:`turbomace.md.integrators` for the formulas):

* :class:`Langevin`: BAOAB splitting, B. Leimkuhler and C. Matthews, Appl. Math. Res. Express 2013, 34 (2013) and
  J. Chem. Phys. 138, 174102 (2013).
* :class:`Bussi`: stochastic velocity rescaling, G. Bussi, D. Donadio and M. Parrinello, J. Chem. Phys. 126, 014101
  (2007), eq. A7.
* :class:`Berendsen`: weak coupling to a heat bath, H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren,
  A. DiNola and J. R. Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11.
* :class:`NoseHooverChain`: Nose-Hoover chains, G. J. Martyna, M. L. Klein and M. Tuckerman, J. Chem. Phys. 97,
  2635 (1992), in the form restated by G. J. Martyna, M. E. Tuckerman, D. J. Tobias and M. L. Klein, Mol. Phys.
  87, 1117 (1996) (MTTK) eqs. 1-2 and Sec. 2.5, integrated with MTTK's reversible Trotter / Suzuki-Yoshida scheme,
  eqs. 24-29 and 35; Yoshida weights from H. Yoshida, Phys. Lett. A 150, 262 (1990), eqs. 4.6 and 5.18, Table 1.

Units: times in fs, friction in 1/fs.
"""

from __future__ import annotations

import math
import numbers

import torch
from ase import units

from . import integrators as integ
from .component import Stage, Thermostat, positive

__all__ = ["Berendsen", "Bussi", "Langevin", "NoseHooverChain", "Thermostat"]


class Langevin(Thermostat):
    """Langevin dynamics with the BAOAB splitting (Leimkuhler and Matthews 2013).

    Between the two half drifts the velocities take the exact Ornstein-Uhlenbeck step
    ``v <- c1 v + sqrt((1 - c1^2) kT/m) xi`` with ``c1 = exp(-friction dt)``, then (with ``fix_com``) each
    system's centre-of-mass velocity is removed. Samples the canonical ensemble.

    Parameters
    ----------
    friction : float
        Friction coefficient gamma in 1/fs (default 0.01); ``1/friction`` is the velocity relaxation time.
    """

    stages = (Stage.MID,)
    params = ("friction",)

    def __init__(self, friction: float = 0.01):
        self.friction = positive("friction", friction)

    def apply(self, st, stage):
        c1 = math.exp(-self.friction * st.timestep)
        sigma = st.cached(("langevin_sigma", c1),
                          lambda: torch.sqrt((1 - c1 ** 2) * st.kt[st.system] * st.inv_mass)[:, None])
        if st.hash_noise:
            integ.langevin_o_hash(st.vel, c1, sigma, st.keys, st.nstep, st.seed)
        else:
            integ.langevin_o(st.vel, c1, sigma, st.gen)
        if st.fix_com:
            st.remove_com_velocity()


class Bussi(Thermostat):
    """Stochastic velocity rescaling (Bussi, Donadio and Parrinello 2007).

    After each velocity-Verlet step the kinetic energy of every system is rescaled by the factor of their eq. A7
    with ``c = exp(-dt/tau)``. Samples the canonical ensemble; ``tau`` sets the relaxation time of the kinetic
    energy and hardly affects the dynamics for ``tau`` above about 100 fs.

    Parameters
    ----------
    tau : float
        Time constant in fs (default 100).
    """

    stages = (Stage.POST_STEP,)
    params = ("tau",)

    def __init__(self, tau: float = 100.0):
        self.tau = positive("tau", tau)

    def apply(self, st, stage):
        c = math.exp(-st.timestep / self.tau)
        if st.hash_noise:
            k = st.kinetic()
            chi_atom, r1 = integ.bussi_hash_terms(st.keys, st.flat, st.n_per_atom, st.dof_per_atom, st.nstep,
                                                  st.seed, st.sys_keys)
            alpha = integ.bussi_alpha(k, st.dof, st.kt, c, st.sum(chi_atom), r1)
            st.vel.mul_(alpha[st.system][:, None])
        else:
            integ.bussi_rescale(st.vel, st.mass, st.system, st.S, st.dof, st.kt, c, st.chi_mask, st.gen)


class Berendsen(Thermostat):
    """Berendsen weak-coupling thermostat (Berendsen et al. 1984, eq. 11).

    After each velocity-Verlet step the velocities of every system are scaled by
    ``lambda = sqrt(1 + (dt/tau) (T0/T - 1))``, so the temperature relaxes to ``T0`` exponentially with time
    constant ``tau``. It does not sample the canonical ensemble (the kinetic-energy fluctuations are suppressed):
    use it to equilibrate, and :class:`Bussi` or :class:`Langevin` to sample.

    Parameters
    ----------
    tau : float
        Coupling time constant in fs (default 100; ``tau = dt`` rescales to ``T0`` in one step).
    """

    stages = (Stage.POST_STEP,)
    params = ("tau",)

    def __init__(self, tau: float = 100.0):
        self.tau = positive("tau", tau)

    def apply(self, st, stage):
        k = st.kinetic()
        ok = (st.dof > 0) & (k > 0)
        target = 0.5 * st.dof * st.kt  # the kinetic energy at T0: T0/T = target/k
        ratio = target / torch.where(ok, k, torch.ones_like(k))
        lam = torch.sqrt((1 + (st.timestep / self.tau) * (ratio - 1)).clamp_min(0))
        st.vel.mul_(torch.where(ok, lam, torch.ones_like(lam))[st.system][:, None])


def _count(name, value, allowed=None):
    """``value`` as an int, or ``ValueError`` unless it is a positive integer (in ``allowed`` when given)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if allowed is not None and value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(str, allowed))}, got {value!r}")
    return int(value)


# Suzuki-Yoshida weights w_a of the higher-order factorisation of the chain propagator, MTTK 1996 eq. 29:
# n = 3: w_1 = w_3 = 1/(2 - 2^(1/3)), w_2 = 1 - 2 w_1 (MTTK below eq. 29; Yoshida 1990 eq. 4.6);
# n = 5: w_1 = w_2 = w_4 = w_5 = 1/(4 - 4^(1/3)), w_3 = 1 - 4 w_1 (MTTK below eq. 29, after Suzuki);
# n = 7: Yoshida 1990 Table 1, solution A (his w_3, w_2, w_1 = 0.7845.., 0.2355.., -1.1776..), with the central
#        weight w_0 = 1 - 2(w_1 + w_2 + w_3) of his eq. 5.18 and the symmetric order of his eq. 5.1.
# Each set sums to one and is symmetric; sum w^3 = 0 for the 3- and 5-weight (4th-order) sets.
def _yoshida_weights(n):
    if n == 1:
        return (1.0,)
    if n == 3:
        w = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
        return (w, 1.0 - 2.0 * w, w)
    if n == 5:
        w = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
        return (w, w, 1.0 - 4.0 * w, w, w)
    w1, w2, w3 = 0.784513610477560, 0.235573213359357, -1.17767998417887
    w4 = 1.0 - 2.0 * (w1 + w2 + w3)
    return (w1, w2, w3, w4, w3, w2, w1)


class NoseHooverChain(Thermostat):
    """Nose-Hoover chain thermostat (Martyna, Klein and Tuckerman 1992; integrator of Martyna, Tuckerman, Tobias
    and Klein 1996).

    Every system is coupled to its own chain of ``M = chain_length`` thermostat variables ``xi_j`` with momenta
    ``p_j`` and masses ``Q_1 = N_f kT tau^2``, ``Q_j = kT tau^2`` (``j > 1``; MTTK 1996 Sec. 2.5,
    ``Q_1 = N_f kT/omega^2``, ``Q_j = kT/omega^2``, after MKT 1992, with ``tau = 1/omega`` the bath's time scale),
    ``N_f`` the system's degrees of freedom. The equations of motion of MKT 1992 (as restated in MTTK 1996, eq. 1)
    are::

        dv/dt = F/m - (p_1/Q_1) v
        dxi_j/dt = p_j / Q_j
        dp_1/dt = 2K - N_f kT - (p_2/Q_2) p_1
        dp_j/dt = p_{j-1}^2/Q_{j-1} - kT - (p_{j+1}/Q_{j+1}) p_j        (p_{M+1} = 0)

    and they conserve (MTTK 1996 eq. 2)::

        H' = E_pot + K + sum_j p_j^2/(2 Q_j) + N_f kT xi_1 + kT sum_{j>1} xi_j,

    logged as ``conserved``; its drift measures the integration error. For ergodic dynamics they sample the
    canonical ensemble.

    The step is the symmetric Trotter factorisation of MTTK 1996 eq. 26 (their NVT scheme, Liouville operator
    eq. 24, without the barostat): a half step of the chain propagator ``exp(iL_NHC dt/2)``, the velocity-Verlet
    step (eqs. 21-23), and another half step of the chain (eqs. 33-34). Each chain half step is split into
    ``n_respa`` multiple-time-step cycles (eq. 27) and, within each, into the ``n_yoshida`` Suzuki-Yoshida weights
    ``w_a`` (eq. 29); a substep of length
    ``delta = w_a dt / (2 n_respa)`` updates ``p_M`` by ``delta/2 G_M``, then ``p_{M-1} .. p_1`` with the
    ``exp(-delta/4 p_{j+1}/Q_{j+1})`` scalings around a ``delta/2 G_j`` kick, then all ``xi_j`` by
    ``delta p_j/Q_j``, scales the velocities by ``exp(-delta p_1/Q_1)``, and repeats the chain updates in the
    reverse order (MTTK 1996 eq. 28 and its direct translation, eq. 35, including the factorised
    ``exp``-``kick``-``exp`` update of eq. 32; ``G_1 = 2K - N_f kT``, ``G_j = p_{j-1}^2/Q_{j-1} - kT``, eq. 25 times
    ``Q_j``). As in eq. 35 the velocity scalings are accumulated and applied once, with the kinetic energy scaled
    alongside. The scheme is time reversible and has no tunable damping beyond ``tau``.

    The chain variables are per-system state (``xi``, ``p_xi``, ``(S, M)``, starting at zero), carried across
    requeued batches and the checkpoints of ``md(..., domains=...)``; the kinetic energy is the only reduction over
    atoms (and ranks). With ``fix_com`` the centre-of-mass momentum stays zero (the velocities are only scaled)
    and ``N_f = 3n - 3``.

    Parameters
    ----------
    tau : float
        Thermostat time constant in fs (default 100): the period scale of the chain's oscillations; about
        20-100 time steps is typical.
    chain_length : int
        Number of thermostats in each chain, ``M`` (default 3; 1 is the plain Nose-Hoover thermostat, which is
        not ergodic for stiff or small systems).
    n_respa : int
        Multiple-time-step cycles of the chain per half step, ``n_c`` (default 1).
    n_yoshida : int
        Suzuki-Yoshida order ``n_ys``: 1, 3, 5 or 7 (default 3).
    """

    stages = (Stage.PRE_STEP, Stage.POST_STEP)
    params = ("tau", "chain_length", "n_respa", "n_yoshida")
    state_tags = {"xi": "sys", "p_xi": "sys"}

    def __init__(self, tau: float = 100.0, chain_length: int = 3, n_respa: int = 1, n_yoshida: int = 3):
        self.tau = positive("tau", tau)
        self.chain_length = _count("chain_length", chain_length)
        self.n_respa = _count("n_respa", n_respa)
        self.n_yoshida = _count("n_yoshida", n_yoshida, (1, 3, 5, 7))

    def init_state(self, st):
        if not bool((st.kt > 0).all()):
            raise ValueError("NoseHooverChain needs a positive temperature for every structure")
        z = torch.zeros((st.S, self.chain_length), dtype=torch.float64, device=st.kt.device)
        return {"xi": z, "p_xi": z.clone()}

    def _masses(self, st):
        """Chain masses ``Q`` ``(S, M)`` in eV (ASE time)^2 (``N_f`` at least 1, so ``Q_1 > 0``)."""
        def make():
            t2 = (self.tau * units.fs) ** 2
            q = (st.kt * t2)[:, None].repeat(1, self.chain_length)
            q[:, 0] *= st.dof.clamp_min(1)
            return q
        return st.cached(("nhc_q", self.tau, self.chain_length), make)

    def apply(self, st, stage):
        q = self._masses(st)
        p = st.cstate["p_xi"].clone()
        xi = st.cstate["xi"]
        kt, nkt, M = st.kt, st.dof * st.kt, self.chain_length
        two_k = 2.0 * st.kinetic()
        scale = torch.ones_like(two_k)

        def force(j):
            return two_k - nkt if j == 0 else p[:, j - 1] ** 2 / q[:, j - 1] - kt

        def update(j, d):  # p_j <- (p_j e + d/2 G_j) e, e = exp(-d/4 p_{j+1}/Q_{j+1}) (no scaling for j = M)
            if j == M - 1:
                p[:, j] += 0.5 * d * force(j)
            else:
                e = torch.exp(-0.25 * d * p[:, j + 1] / q[:, j + 1])
                p[:, j] = (p[:, j] * e + 0.5 * d * force(j)) * e

        half = 0.5 * st.dt
        for _ in range(self.n_respa):
            for w in _yoshida_weights(self.n_yoshida):
                d = w * half / self.n_respa
                for j in range(M - 1, -1, -1):
                    update(j, d)
                xi.add_(d * p / q)
                s = torch.exp(-d * p[:, 0] / q[:, 0])
                scale *= s
                two_k *= s * s
                for j in range(M):
                    update(j, d)
        st.cstate["p_xi"].copy_(p)
        st.vel.mul_(scale[st.system][:, None])

    def energy(self, st):
        p, xi, q = st.cstate["p_xi"], st.cstate["xi"], self._masses(st)
        return (0.5 * p * p / q).sum(1) + st.dof * st.kt * xi[:, 0] + st.kt * xi[:, 1:].sum(1)
