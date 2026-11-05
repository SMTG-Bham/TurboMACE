"""Thermostats for :func:`turbomace.md.md` (components of :class:`turbomace.md.NVT` and :class:`turbomace.md.NPT`).

Written from the papers (see :mod:`turbomace.md.integrators` for the formulas):

* :class:`Langevin`: BAOAB splitting, B. Leimkuhler and C. Matthews, Appl. Math. Res. Express 2013, 34 (2013) and
  J. Chem. Phys. 138, 174102 (2013).
* :class:`Bussi`: stochastic velocity rescaling, G. Bussi, D. Donadio and M. Parrinello, J. Chem. Phys. 126, 014101
  (2007), eq. A7.
* :class:`Berendsen`: weak coupling to a heat bath, H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren,
  A. DiNola and J. R. Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11.
* :class:`GJF`: the Gronbech-Jensen-Farago Verlet-type Langevin integrator, N. Gronbech-Jensen and O. Farago,
  Mol. Phys. 111, 983 (2013) (arXiv:1212.1244), eqs. 19-20 with ``b`` and ``a`` of their eqs. 16 and 21.

Units: times in fs, friction in 1/fs.
"""

from __future__ import annotations

import math

import torch

from . import integrators as integ
from .component import Stage, Thermostat, positive

__all__ = ["Berendsen", "Bussi", "GJF", "Langevin", "Thermostat"]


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


class GJF(Thermostat):
    """Langevin dynamics with the Gronbech-Jensen-Farago (G-JF) integrator (Mol. Phys. 111, 983 (2013)).

    One step of their eqs. 19-20,

    ``r(n+1) = r(n) + b dt v(n) + b dt^2/(2m) f(n) + b dt/(2m) beta(n+1)``,
    ``v(n+1) = a v(n) + dt/(2m) (a f(n) + f(n+1)) + (b/m) beta(n+1)``,

    with ``b = 1/(1 + gamma dt/2)``, ``a = (1 - gamma dt/2) b`` (eqs. 16 and 21 with ``alpha = m gamma``) and one
    Gaussian ``beta`` per degree of freedom and step of variance ``2 m gamma kT dt``. In the velocity-Verlet
    skeleton: after the first half kick (``w = v(n) + dt f(n)/(2m)``) the drift velocity becomes
    ``u = b (w + beta/(2m))``, the drift moves the atoms by ``dt u``, and after the second half kick the velocity is
    corrected by ``u - w`` (since ``a w + b beta/m = 2u - w``); with ``fix_com`` each system's centre-of-mass
    velocity is removed from ``u``.

    Its configurational sampling is exact for harmonic forces at any stable time step (their Sec. III.B) and depends
    little on the time step otherwise; the kinetic temperature of the on-site velocities ``v(n)`` is not (for a
    harmonic mode of frequency ``Omega`` it reads ``1 - (Omega dt)^2/4`` of the target), so at large time steps
    judge the temperature by configurational measures.

    The step is algebraically the BAOAB step of :class:`Langevin` with ``c1 = a`` instead of ``exp(-gamma dt)``:
    ``(1 + a)/2 = b`` and ``1 - a^2 = 2 gamma dt b^2``, so the drift ``dt b (w + beta/(2m))`` equals BAOAB's two half
    drifts around its O step and ``2u - w`` equals the velocity after the O step, for the same normal ``xi``. So
    ``GJF(friction=g)`` samples exactly as ``Langevin(friction=-ln(a)/dt)`` (with ``noise="hash"`` the trajectories
    agree to rounding) and does not sample configurations better than BAOAB. It is here as the particle integrator of
    the :class:`turbomace.md.LangevinPiston` barostat (Gronbech-Jensen and Farago, J. Chem. Phys. 141, 194108
    (2014)), whose position update (their eq. 32) scales the whole drift ``dt u`` of one step, which BAOAB splits
    around its O step.

    Parameters
    ----------
    friction : float
        Friction coefficient gamma in 1/fs (default 0.01); ``gamma dt`` must be below 2.
    """

    stages = (Stage.AFTER_KICK, Stage.POST_STEP)
    params = ("friction",)
    state_tags = {"dv": "step"}  # u - w, written after the first half kick, added after the second

    def __init__(self, friction: float = 0.01):
        self.friction = positive("friction", friction)

    def init_state(self, st):
        return {"dv": torch.zeros_like(st.vel)}

    def apply(self, st, stage):
        if stage is Stage.POST_STEP:
            st.vel.add_(st.cstate["dv"])
            return
        gdt = self.friction * st.timestep
        if gdt >= 2:
            raise ValueError(f"GJF: friction * timestep = {gdt:g} must be below 2 (a = (1 - gamma dt/2) b < 0 "
                             "makes the velocities oscillate)")
        b = 1.0 / (1.0 + 0.5 * gdt)
        # beta/m: per atom standard deviation sqrt(2 gamma dt kT/m), velocity units
        sigma = st.cached(("gjf_sigma", gdt), lambda: torch.sqrt(2 * gdt * st.kt[st.system] * st.inv_mass)[:, None])
        if st.hash_noise:
            xi = integ.hashed_normals(st.keys, st.nstep, integ.langevin_stream(st.seed))
        else:
            xi = torch.randn(st.vel.shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
        w = st.vel.clone()
        st.vel.addcmul_(xi, sigma, value=0.5).mul_(b)  # u = b (w + beta/(2m))
        if st.fix_com:
            st.remove_com_velocity()
        st.cstate["dv"] = st.vel - w
