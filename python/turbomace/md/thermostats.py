"""Thermostats for :func:`turbomace.md.md` (components of :class:`turbomace.md.NVT` and :class:`turbomace.md.NPT`).

Written from the papers (see :mod:`turbomace.md.integrators` for the formulas):

* :class:`Langevin`: BAOAB splitting, B. Leimkuhler and C. Matthews, Appl. Math. Res. Express 2013, 34 (2013) and
  J. Chem. Phys. 138, 174102 (2013).
* :class:`Bussi`: stochastic velocity rescaling, G. Bussi, D. Donadio and M. Parrinello, J. Chem. Phys. 126, 014101
  (2007), eq. A7.
* :class:`Berendsen`: weak coupling to a heat bath, H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren,
  A. DiNola and J. R. Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11.

Units: times in fs, friction in 1/fs.
"""

from __future__ import annotations

import math

import torch

from . import integrators as integ
from .component import Stage, Thermostat, positive

__all__ = ["Berendsen", "Bussi", "Langevin", "Thermostat"]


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
