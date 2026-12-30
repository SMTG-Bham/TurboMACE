"""Thermostats for :class:`turbomace.md.MD` (components of :class:`turbomace.md.NVT` and :class:`turbomace.md.NPT`).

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
* :class:`GJF`: the Gronbech-Jensen-Farago Verlet-type Langevin integrator, N. Gronbech-Jensen and O. Farago,
  Mol. Phys. 111, 983 (2013) (arXiv:1212.1244), eqs. 19-20 with ``b`` and ``a`` of their eqs. 16 and 21.
* :class:`Andersen`: stochastic collisions with a heat bath, H. C. Andersen, J. Chem. Phys. 72, 2384 (1980), the
  constant-temperature method.

Units: times in fs, friction and collision frequency in 1/fs.
"""

from __future__ import annotations

import math

import torch
from ase import units

from . import _chain, _couple
from . import integrators as integ
from .._validation import count
from .component import Stage, Thermostat, positive
from .qtb import AdaptiveQTB, QTB
from .schedule import check_positive

__all__ = ["AdaptiveQTB", "QTB", "Andersen", "Berendsen", "Bussi", "GJF", "Langevin", "NoseHooverChain", "Thermostat", "VECLangevin"]


class _Heat:
    """Accumulate energy removed by the stochastic substep, in the component's checkpoint state."""

    track_heat = False

    def _set_heat(self, track_heat):
        if not isinstance(track_heat, bool):
            raise ValueError("track_heat must be True or False")
        if track_heat:  # preserve old serialisations and the stateless path otherwise
            self.track_heat = True
            self.params = (*self.params, "track_heat")
            self.state_tags = dict(self.state_tags, heat="sys")

    def init_state(self, st):
        return {"heat": torch.zeros_like(st.kt)} if self.track_heat else {}

    def energy(self, st):
        return st.cstate["heat"] if self.track_heat else None

    @staticmethod
    def _exchange(st, before, after):
        if st.constraints is not None:
            # The stepper projects after the stage. Measure only the admissible velocity change.
            after = after.clone()
            st.constraints.project(st, after, st.pos)
        delta = ((before - after) * (before + after)).sum(1)
        st.cstate["heat"].add_(0.5 * st.sum(st.mass * delta))


class Langevin(_Heat, Thermostat):
    """Langevin dynamics with the BAOAB splitting (Leimkuhler and Matthews 2013).

    Between the two half drifts the velocities take the exact Ornstein-Uhlenbeck step
    ``v <- c1 v + sqrt((1 - c1^2) kT/m) xi`` with ``c1 = exp(-friction dt)``, then (with ``fix_com``) each
    system's centre-of-mass velocity is removed. Samples the canonical ensemble.

    Parameters
    ----------
    friction : float
        Friction coefficient gamma in 1/fs (default 0.01); ``1/friction`` is the velocity relaxation time.
    track_heat : bool, optional
        Include the cumulative kinetic energy removed by the bath in ``conserved`` (default False).
    """

    stages = (Stage.MID,)
    mps_state = True
    params = ("friction",)
    graph_safe = True

    def __init__(self, friction: float = 0.01, *, track_heat=False):
        self._set_heat(track_heat)
        self.friction = positive("friction", friction)

    def scales(self, st):
        """``(c1, sigma)`` of the Ornstein-Uhlenbeck step: ``c1 = exp(-friction dt)`` and the per-atom ``(N, 1)``
        ``sigma = sqrt((1 - c1^2) kT / m)`` (cached per batch)."""
        c1 = math.exp(-self.friction * st.timestep)
        sigma = st.kt_cached(("langevin_sigma", c1),
                          lambda: torch.sqrt((1 - c1 ** 2) * st.kt[st.system] * st.inv_mass)[:, None])
        return c1, sigma

    def apply(self, st, stage):
        c1, sigma = self.scales(st)
        if self.track_heat:
            before = st.vel.clone()
        if st.hash_noise:
            integ.langevin_o_hash(st.vel, c1, sigma, st.keys, st.nstep, st.seed)
        else:
            integ.langevin_o(st.vel, c1, sigma, st.gen)
        if st.fix_com:
            st.remove_com_velocity()
        if self.track_heat:
            self._exchange(st, before, st.vel)


class Bussi(_Heat, Thermostat):
    """Stochastic velocity rescaling (Bussi, Donadio and Parrinello 2007).

    After each velocity-Verlet step the kinetic energy of every system is rescaled by the factor of their eq. A7
    with ``c = exp(-dt/tau)``. Samples the canonical ensemble; ``tau`` sets the relaxation time of the kinetic
    energy and hardly affects the dynamics for ``tau`` above about 100 fs.

    Parameters
    ----------
    tau : float
        Time constant in fs (default 100).
    track_heat : bool, optional
        Include the cumulative kinetic energy removed by the bath in ``conserved`` (default False).
    """

    stages = (Stage.POST_STEP,)
    mps_state = True
    params = ("tau",)
    graph_safe = True

    def __init__(self, tau: float = 100.0, *, track_heat=False):
        self._set_heat(track_heat)
        self.tau = positive("tau", tau)

    def apply(self, st, stage):
        c = math.exp(-st.timestep / self.tau)
        if st.hash_noise:
            chi_atom, r1 = integ.bussi_hash_terms(st.keys, st.flat, st.n_per_atom, st.dof_per_atom, st.nstep,
                                                  st.seed, st.sys_keys)
            scaled = _couple.bussi(st, c, r1, chi=chi_atom)
        else:
            normals = torch.randn(st.vel.shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
            r1 = torch.randn((st.S,), dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
            scaled = _couple.bussi(st, c, r1, normals)
        if scaled is None:
            k = st.kinetic()
            if not st.hash_noise:
                chi_atom = (normals * normals * st.chi_mask).sum(1)
            alpha = integ.bussi_alpha(k, st.dof, st.kt, c, st.sum(chi_atom), r1)
            st.vel.mul_(alpha[st.system][:, None])
        else:
            k, alpha = scaled
        if self.track_heat:
            st.cstate["heat"].add_((1 - alpha.square()) * k)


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
    mps_state = True
    params = ("tau",)
    graph_safe = True

    def __init__(self, tau: float = 100.0):
        self.tau = positive("tau", tau)

    def apply(self, st, stage):
        k = st.kinetic()
        ok = (st.dof > 0) & (k > 0)
        target = 0.5 * st.dof * st.kt  # the kinetic energy at T0: T0/T = target/k
        ratio = target / torch.where(ok, k, torch.ones_like(k))
        lam = torch.sqrt((1 + (st.timestep / self.tau) * (ratio - 1)).clamp_min(0))
        st.vel.mul_(torch.where(ok, lam, torch.ones_like(lam))[st.system][:, None])


def _yoshida_weights(n):
    """Suzuki-Yoshida weights (:data:`turbomace.md._chain.SUZUKI_YOSHIDA`)."""
    return _chain.SUZUKI_YOSHIDA[n]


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
    graph_safe = True  # the chain state is carried in the step graphs' ring

    def __init__(self, tau: float = 100.0, chain_length: int = 3, n_respa: int = 1, n_yoshida: int = 3):
        self.tau = positive("tau", tau)
        self.chain_length = count("chain_length", chain_length)
        self.n_respa = count("n_respa", n_respa)
        self.n_yoshida = count("n_yoshida", n_yoshida, (1, 3, 5, 7))

    def init_state(self, st):
        # its chain masses Q = N_f kT tau^2 follow the target: 0 K would divide by zero
        check_positive(st, "NoseHooverChain", "")
        z = torch.zeros((st.S, self.chain_length), dtype=torch.float64, device=st.kt.device)
        return {"xi": z, "p_xi": z.clone()}

    def _masses(self, st):
        """Chain masses ``Q`` ``(S, M)`` in eV (ASE time)^2 (``N_f`` at least 1, so ``Q_1 > 0``)."""
        return st.kt_cached(("nhc_q", self.tau, self.chain_length),
                         lambda: _chain.masses(st.dof.clamp_min(1), st.kt, self.tau * units.fs, self.chain_length))

    def apply(self, st, stage):
        # the chain propagator is shared with the MTK barostats' chain (turbomace.md._chain)
        q, h = self._masses(st), 0.5 * st.dt
        xi, p_xi = st.cstate["xi"], st.cstate["p_xi"]
        if _couple.chain(st, xi, p_xi, q, _chain.sub_steps(h, self.n_respa, self.n_yoshida), self.n_respa):
            return
        scale = _chain.half_step(xi, p_xi, q, 2.0 * st.kinetic(), st.dof, st.kt, h, steps=self.n_respa,
                                 order=self.n_yoshida)
        st.vel.mul_(scale[st.system][:, None])

    def energy(self, st):
        return _chain.energy(st.cstate["xi"], st.cstate["p_xi"], self._masses(st), st.dof, st.kt)


class Andersen(_Heat, Thermostat):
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
    track_heat : bool, optional
        Include the cumulative kinetic energy removed by the bath in ``conserved`` (default False).
    """

    stages = (Stage.POST_STEP,)
    mps_state = True
    params = ("collision_frequency",)
    graph_safe = True

    def __init__(self, collision_frequency: float = 0.01, *, track_heat=False):
        self._set_heat(track_heat)
        self.collision_frequency = positive("collision_frequency", collision_frequency)

    def apply(self, st, stage):
        p = -math.expm1(-self.collision_frequency * st.timestep)  # P(at least one collision in dt)
        sigma = st.kt_cached("andersen_sigma", lambda: torch.sqrt(st.kt[st.system] * st.inv_mass)[:, None])
        if st.hash_noise:
            s_hit, s_vel = integ.andersen_streams(st.seed)
            u = torch.special.ndtr(integ.hashed_normals(st.keys, st.nstep, s_hit)[:, 0])
            z = integ.hashed_normals(st.keys, st.nstep, s_vel)
        else:
            n = st.vel.shape[0]
            u = torch.rand((n,), dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
            z = torch.randn((n, 3), dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
        if self.track_heat:
            before = st.vel.clone()
        integ.andersen_collide(st.vel, u < p, z, sigma, st.mass, st.sum, st.system, bool(st.fix_com))
        if self.track_heat:
            self._exchange(st, before, st.vel)


class GJF(_Heat, Thermostat):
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
    track_heat : bool, optional
        Include the cumulative kinetic energy removed by the bath in ``conserved`` (default False).
    """

    stages = (Stage.AFTER_KICK, Stage.POST_STEP)
    mps_state = True
    params = ("friction",)
    graph_safe = True  # its velocity correction is carried in the step graphs' ring
    state_tags = {"dv": "step"}  # u - w, written after the first half kick, added after the second

    def __init__(self, friction: float = 0.01, *, track_heat=False):
        self._set_heat(track_heat)
        self.friction = positive("friction", friction)

    def init_state(self, st):
        return dict(super().init_state(st), dv=torch.zeros_like(st.vel))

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
        sigma = st.kt_cached(("gjf_sigma", gdt), lambda: torch.sqrt(2 * gdt * st.kt[st.system] * st.inv_mass)[:, None])
        if st.hash_noise:
            xi = integ.hashed_normals(st.keys, st.nstep, integ.langevin_stream(st.seed))
        else:
            xi = torch.randn(st.vel.shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
        w = st.vel.clone()
        st.vel.add_(xi * sigma * 0.5).mul_(b)  # u = b (w + beta/(2m)); no fused addcmul_: batch-independent bits
        if st.fix_com:
            st.remove_com_velocity()
        st.cstate["dv"] = st.vel - w
        if self.track_heat:
            # The O step takes w to 2u-w. The second kick is deterministic.
            self._exchange(st, w, st.vel + st.cstate["dv"])


class VECLangevin(_Heat, Thermostat):
    """Langevin dynamics with the second-order scheme of Vanden-Eijnden and Ciccotti (Chem. Phys. Lett. 429, 310
    (2006)), the velocity-Verlet-like (non-splitting) Langevin integrator.

    For ``dx = v dt``, ``dv = (f/m - gamma v) dt + sigma dW`` with ``sigma = sqrt(2 gamma kT/m)``, one step of
    length ``h`` with two independent standard normals ``xi`` and ``eta`` per degree of freedom is::

        A      = h^2/2 (f(n)/m - gamma v(n)) + sigma h^(3/2) (xi/2 + eta/(2 sqrt 3))
        x(n+1) = x(n) + h v(n) + A
        v(n+1) = v(n) + h/2 (f(n) + f(n+1))/m - h gamma v(n) + sigma sqrt(h) xi - gamma A

    ``xi`` and ``eta`` give the Gaussian increments ``int dW`` and ``int (W(t) - W(n)) dt`` over the step with
    their exact covariance, which makes the scheme weakly second order. In the velocity-Verlet skeleton: after the
    first half kick (``w = v(n) + h f(n)/(2m)``) the drift velocity becomes ``u = v(n) + A/h``, the drift moves the
    atoms by ``h u``, and after the second half kick (which adds ``h f(n+1)/(2m)``) the velocity is corrected by the
    stored ``w - h gamma v(n) + sigma sqrt(h) xi - gamma A - u``. With ``fix_com`` the centre-of-mass velocity of
    each system is removed from ``u`` and from the final velocity. At ``kT = 0`` the step is deterministic.

    :class:`Langevin` (BAOAB) samples configurations more accurately at large time steps; this scheme is here for
    parity with ASE's ``Langevin``, which is also a second-order non-splitting scheme: compared as a black box at
    0 K, its first position differs by ``-gamma h^3 (f/m - gamma v)/8``. At finite temperature the
    two coefficient pairs also agree to leading order in the step (see the MD guide).

    Parameters
    ----------
    friction : float
        Friction coefficient gamma in 1/fs (default 0.01); ``gamma dt`` must be below 1.
    track_heat : bool, optional
        Include the cumulative kinetic energy removed by the bath in ``conserved`` (default False).
    """

    stages = (Stage.AFTER_KICK, Stage.POST_STEP)
    mps_state = True
    params = ("friction",)
    graph_safe = True  # its velocity correction is carried in the step graphs' ring
    state_tags = {"dv": "step"}

    def __init__(self, friction: float = 0.01, *, track_heat=False):
        self._set_heat(track_heat)
        self.friction = positive("friction", friction)

    def init_state(self, st):
        return dict(super().init_state(st), dv=torch.zeros_like(st.vel))

    def apply(self, st, stage):
        if stage is Stage.POST_STEP:
            st.vel.add_(st.cstate["dv"])
            if st.fix_com:
                st.remove_com_velocity()
            return
        g, h = self.friction * st.timestep, st.dt  # gamma in 1/(ASE time) is friction * timestep / dt
        if g >= 1:
            raise ValueError(f"VECLangevin: friction * timestep = {g:g} must be below 1")
        gam = g / h
        # sigma sqrt(h) per atom: sqrt(2 gamma h kT/m), velocity units
        sig = st.kt_cached(("vec_sigma", g), lambda: torch.sqrt(2 * g * st.kt[st.system] * st.inv_mass)[:, None])
        if st.hash_noise:
            xi = integ.hashed_normals(st.keys, st.nstep, integ.langevin_stream(st.seed))
            eta = integ.hashed_normals(st.keys, st.nstep, integ.vec_stream(st.seed))
        else:
            xi = torch.randn(st.vel.shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
            eta = torch.randn(st.vel.shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
        w = st.vel.clone()                               # v(n) + h a(n)/2
        acc = st.forces * st.inv_mass[:, None]
        v0 = w - (0.5 * h) * acc                         # v(n)
        a_h = (0.5 * h) * (h * acc - g * v0) + (h * sig) * (0.5 * xi + eta / (2 * math.sqrt(3.0)))  # A
        st.vel.copy_(v0 + a_h / h)                       # u
        if st.fix_com:
            st.remove_com_velocity()
        st.cstate["dv"] = w - g * v0 + sig * xi - gam * a_h - st.vel
        if self.track_heat:
            after = st.vel + st.cstate["dv"]
            if st.fix_com:
                # The final velocity has its centre-of-mass motion removed.
                momentum = st.sum(st.mass[:, None] * after)
                if st.com_mask is not None:
                    momentum = momentum * st.com_mask[:, None]
                after.sub_((momentum / st.total_mass[:, None])[st.system])
            self._exchange(st, w, after)
