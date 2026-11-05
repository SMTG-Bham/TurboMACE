"""Thermostats for :func:`turbomace.md.md` (components of :class:`turbomace.md.NVT` and :class:`turbomace.md.NPT`).

Written from the papers (see :mod:`turbomace.md.integrators` for the formulas):

* :class:`Langevin`: BAOAB splitting, B. Leimkuhler and C. Matthews, Appl. Math. Res. Express 2013, 34 (2013) and
  J. Chem. Phys. 138, 174102 (2013).
* :class:`Bussi`: stochastic velocity rescaling, G. Bussi, D. Donadio and M. Parrinello, J. Chem. Phys. 126, 014101
  (2007), eq. A7.
* :class:`Berendsen`: weak coupling to a heat bath, H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren,
  A. DiNola and J. R. Haak, J. Chem. Phys. 81, 3684 (1984), eq. 11.
* :class:`Andersen`: stochastic collisions with a heat bath, H. C. Andersen, J. Chem. Phys. 72, 2384 (1980), the
  constant-temperature method.

Units: times in fs, friction and collision frequency in 1/fs.
"""

from __future__ import annotations

import math

import torch

from . import integrators as integ
from .component import Stage, Thermostat, positive

__all__ = ["Andersen", "Berendsen", "Bussi", "Langevin", "Thermostat"]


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


class Andersen(Thermostat):
    """Andersen thermostat: stochastic collisions with a heat bath (Andersen 1980, constant-temperature MD).

    Every atom collides with the bath as a Poisson process of rate ``collision_frequency`` (nu): after each
    velocity-Verlet step it collides with probability ``1 - exp(-nu dt)`` (independently of the other atoms and of
    earlier steps), and a colliding atom's velocity is replaced by one drawn from the Maxwell-Boltzmann
    distribution at the target temperature. Samples the canonical ensemble for any ``nu > 0``; the dynamics between
    collisions is Newtonian, but collisions decorrelate velocities, so transport properties (diffusion, viscosity)
    depend on ``nu``: take it small enough to perturb the dynamics little and large enough to equilibrate within
    the run (the kinetic energy relaxes over about ``1/nu``).

    With ``fix_com`` (``md``'s default) each system's total momentum stays zero: the colliding atoms of a system
    draw their velocities from the Maxwell-Boltzmann distribution conditioned on the system's zero total momentum,
    i.e. fresh Maxwell-Boltzmann velocities shifted by one common vector that restores the colliding atoms' total
    momentum (a heat-bath update of those atoms given the others; it leaves the zero-momentum canonical
    distribution with ``3n - 3`` degrees of freedom exactly invariant). A step in which a single atom of a system
    collides then leaves it unchanged. With ``fix_com=False`` collisions are Andersen's, unconstrained.

    Noise follows ``md``'s ``noise`` argument: one ``torch.Generator`` per batch, or counter-based (``"hash"``: the
    collisions and new velocities depend only on the seed, the atom and the step, so a trajectory does not depend
    on batching or on the number of GPUs with ``domains``).

    Parameters
    ----------
    collision_frequency : float
        Collision rate nu per atom in 1/fs (default 0.01); ``1/nu`` is the mean time between an atom's collisions.
    """

    stages = (Stage.POST_STEP,)
    params = ("collision_frequency",)

    def __init__(self, collision_frequency: float = 0.01):
        self.collision_frequency = positive("collision_frequency", collision_frequency)

    def apply(self, st, stage):
        p = -math.expm1(-self.collision_frequency * st.timestep)  # P(at least one collision in dt)
        sigma = st.cached("andersen_sigma", lambda: torch.sqrt(st.kt[st.system] * st.inv_mass)[:, None])
        if st.hash_noise:
            s_hit, s_vel = integ.andersen_streams(st.seed)
            u = torch.special.ndtr(integ.hashed_normals(st.keys, st.nstep, s_hit)[:, 0])
            z = integ.hashed_normals(st.keys, st.nstep, s_vel)
        else:
            n = st.vel.shape[0]
            u = torch.rand((n,), dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
            z = torch.randn((n, 3), dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
        integ.andersen_collide(st.vel, u < p, z, sigma, st.mass, st.sum, st.system, bool(st.fix_com))
