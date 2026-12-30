"""Barostats for :class:`turbomace.md.MD` (components of :class:`turbomace.md.NPT`).

Written from the papers (formulas in :mod:`turbomace.md.integrators`):

* :class:`CRescale`, isotropic: stochastic cell rescaling, M. Bernetti and G. Bussi, J. Chem. Phys. 153, 114107
  (2020), eq. 5 with the Euler scheme of their Sec. II.4;
* :class:`CRescale`, ``anisotropic=True``: V. Del Tatto, P. Raiteri, M. Bernetti and G. Bussi, Appl. Sci. 12, 1139
  (2022), eqs. 2.16-2.17 and 2.27-2.29 under a hydrostatic target, rotations removed;
* :class:`BerendsenBarostat`: weak coupling to a pressure bath, H. J. C. Berendsen, J. P. M. Postma,
  W. F. van Gunsteren, A. DiNola and J. R. Haak, J. Chem. Phys. 81, 3684 (1984), the pressure-coupling scaling
  of coordinates and box (isotropic, and its tensor form for orthorhombic or fully anisotropic scaling);
* :class:`LangevinPiston`, isotropic: the G-JF Langevin piston, N. Gronbech-Jensen and O. Farago, J. Chem. Phys. 141,
  194108 (2014) (arXiv:1408.2151), eqs. 11, 13-16 and 32-34;
* :class:`LangevinPiston`, ``anisotropic=True``: the same discretisation with one piston per cell length, the
  Langevin piston on independent cell degrees of freedom of D. Quigley and M. I. J. Probert, J. Chem. Phys. 120,
  11432 (2004) (arXiv:cond-mat/0403756), Sec. IV, restricted to the three lengths (angles fixed).

Units: pressure in GPa, compressibility in 1/GPa, times in fs.
"""

from __future__ import annotations

import math

import torch
from ase import units

from . import _couple, _mat3
from . import integrators as integ
from .component import Barostat, Stage, finite, positive

__all__ = ["Barostat", "BerendsenBarostat", "CRescale", "LangevinPiston"]


class CRescale(Barostat):
    """Stochastic cell rescaling (Bernetti and Bussi 2020; anisotropic: Del Tatto et al. 2022).

    After the velocity-Verlet step (and the thermostat), the cell, positions and velocities of every system are
    rescaled once by a stochastic step of the volume (isotropic: ``ln V`` with
    ``P_int = (2K - tr W)/(3V)``, the cell keeps its shape) or of the whole cell (anisotropic: a symmetric 3x3
    rescaling from the pressure tensor ``(2 K - W)/V``, so every length and angle fluctuates, then a rigid rotation
    back to the input cell's orientation). Forces are not recomputed after the change. Samples the
    isothermal-isobaric ensemble with any positive ``compressibility``; it and ``tau`` set how fast the volume
    relaxes. Needs structures periodic in all three directions.

    Parameters
    ----------
    pressure : float
        Target (hydrostatic) pressure in GPa (default 0).
    compressibility : float
        The barostat's estimate of the isothermal compressibility in 1/GPa (default 0.45, water; about 0.005-0.03
        for solids).
    tau : float
        Barostat time constant in fs (default 1000).
    anisotropic : bool
        Fluctuate the full cell instead of only the volume (default ``False``).
    molecular : bool
        Scale the rigid molecules (clusters held by ``FixBondLengths`` or ``FixInternals``) by their centres of
        mass instead of every atom (default ``False``): the atoms of a molecule move rigidly with its centre, only
        its centre-of-mass velocity is rescaled, and the pressure is the molecular one (the virial of the molecules'
        forces and the kinetic energy of their centres of mass, no bond-constraint virial). Needs bond constraints
        (``ValueError`` otherwise); not with ``domains=``, fixed atoms, lines, planes or ``FixCom``, or
        ``FixSymmetry``.
    """

    stages = (Stage.POST_STEP,)
    refresh_final = True  # the returned geometry was scaled after the last force call
    mps_state = True
    params = ("pressure", "compressibility", "tau", "anisotropic")

    @property
    def graph_safe(self):
        """Pure device work, captured in the MD step graphs (anisotropic: with the kernels of
        :mod:`turbomace.md._mat3`); molecular scaling indexes the clusters."""
        return not self.molecular and (not self.anisotropic or _mat3.graph_safe())

    def __init__(self, pressure: float = 0.0, compressibility: float = 0.45, tau: float = 1000.0,
                 anisotropic: bool = False, molecular: bool = False):
        self.pressure = finite("pressure", pressure)
        self.compressibility = positive("compressibility", compressibility)
        self.tau = positive("tau", tau)
        if not isinstance(anisotropic, bool):
            raise ValueError(f"anisotropic must be True or False, got {anisotropic!r}")
        self.anisotropic = anisotropic
        self._set_molecular(molecular)

    def init_state(self, st):
        self._check_molecular(st)
        return {}

    def apply(self, st, stage):
        p0, beta, tau_p = self.pressure * units.GPa, self.compressibility / units.GPa, self.tau * units.fs
        dt, f64 = st.dt, st.vel.dtype
        if self.anisotropic:
            if st.hash_noise:
                r = integ.barostat_normals_aniso(st.sys_keys, st.nstep, st.seed)
            else:
                r = torch.randn((st.S, 3, 3), dtype=f64, device=st.vel.device, generator=st.gen)
            if st.constraints is not None and st.constraints.has_cell:  # FixSymmetry: noise within the group
                r = st.constraints.cell(st, r)
            if not self.molecular and _couple.rescale_cell(st, p0, beta, tau_p, r):
                return
            mu = integ.crescale_mu_aniso(self._kinetic_tensor(st), st.W, st.volume, st.kt, p0, beta, tau_p, dt, r)
            st.pos.copy_(self._move(st, mu))
            self._scale_velocity(st, _mat3.inverse(mu))
            cell = st.cell @ mu
            q = _mat3.unrotate(cell, st.cell_ref)  # keep the box's orientation (a rigid rotation of everything)
            cell = cell @ q
            for x in (st.pos, st.vel, st.forces):
                x.copy_(torch.einsum("ni,nij->nj", x, q[st.system]))
            st.set_cell(cell, _mat3.det(cell).abs())
        else:
            if st.hash_noise:
                xi = integ.hashed_normals(st.sys_keys, st.nstep, integ.barostat_stream(st.seed))[:, 0]
            else:
                xi = torch.randn((st.S,), dtype=f64, device=st.vel.device, generator=st.gen)
            if not self.molecular and _couple.rescale_cell(st, p0, beta, tau_p, xi):
                return
            k = self._kinetic(st)
            tr_w = st.W.diagonal(dim1=1, dim2=2).sum(1)
            deps = integ.crescale_deps(k, tr_w, st.volume, st.kt, p0, beta, tau_p, dt, xi)
            mu = torch.exp(deps / 3)
            if self.molecular:
                eye = torch.eye(3, dtype=mu.dtype, device=mu.device)
                st.pos.copy_(self._move(st, mu[:, None, None] * eye))
                self._scale_velocity(st, (1.0 / mu)[:, None, None] * eye)
            else:
                st.pos.mul_(mu[st.system][:, None])
                st.vel.div_(mu[st.system][:, None])
            st.set_cell(st.cell * mu[:, None, None], st.volume * mu ** 3)


class BerendsenBarostat(Barostat):
    """Berendsen weak-coupling barostat (Berendsen et al. 1984, pressure coupling).

    The pressure relaxes to the target ``P0`` as ``dP/dt = (P0 - P)/tau``: after the velocity-Verlet step (and the
    thermostat) the coordinates and the cell of every system are scaled once by ``mu`` (velocities are not scaled,
    as in the paper; forces are not recomputed after the change). With the instantaneous pressure tensor
    ``P = (2 K - W)/V`` (``K = sum m v v^T / 2``, ``W = dE/dstrain`` the virial) and ``beta`` the compressibility:

    * ``mode="isotropic"``: ``mu = [1 - (beta dt/tau) (P0 - P)]^(1/3)`` with ``P = tr P / 3``; the cell keeps its
      shape;
    * ``mode="orthorhombic"``: ``mu = diag(1 - (beta dt/(3 tau)) (P0 - P_aa))``, each Cartesian axis ``a`` scaled by
      its own diagonal pressure (the cell's angles are kept when its vectors lie along the axes);
    * ``mode="anisotropic"``: the paper's tensor form ``mu = I - (beta dt/(3 tau)) (P0 I - P)`` with the
      symmetrised ``P``, so every length and angle relaxes to the hydrostatic target; the slow rotation that
      products of symmetric steps accumulate is undone after each step by rotating the whole system back to the
      input cell's orientation (as :class:`CRescale` does).

    It drives the pressure to ``P0`` but suppresses the volume fluctuations, so it does not sample the
    isothermal-isobaric ensemble: use it to equilibrate, and :class:`CRescale` to sample (as :class:`Berendsen`
    is to :class:`Bussi` for the temperature). ``beta`` only scales the coupling: with the true compressibility the
    pressure relaxes with time constant ``tau``. Needs structures periodic in all three directions; keep
    ``beta |P0 - P| dt/tau`` well below 1.

    Parameters
    ----------
    pressure : float
        Target (hydrostatic) pressure in GPa (default 0).
    compressibility : float
        The barostat's estimate of the isothermal compressibility in 1/GPa (default 0.45, water; about 0.005-0.03
        for solids).
    tau : float
        Pressure coupling time constant in fs (default 1000).
    mode : str
        ``"isotropic"`` (default), ``"orthorhombic"`` or ``"anisotropic"`` (see above).
    molecular : bool
        Scale the rigid molecules (clusters held by ``FixBondLengths`` or ``FixInternals``) by their centres of
        mass instead of every atom (default ``False``), with the molecular pressure (see :class:`CRescale`).
    """

    stages = (Stage.POST_STEP,)
    refresh_final = True  # the returned geometry was scaled after the last force call
    mps_state = True
    params = ("pressure", "compressibility", "tau", "mode")
    MODES = ("isotropic", "orthorhombic", "anisotropic")

    @property
    def graph_safe(self):
        """Pure device work (the modes that change the cell's shape: with the kernels of :mod:`turbomace.md._mat3`);
        molecular scaling indexes the clusters."""
        return not self.molecular and (self.mode == "isotropic" or _mat3.graph_safe())

    def __init__(self, pressure: float = 0.0, compressibility: float = 0.45, tau: float = 1000.0,
                 mode: str = "isotropic", molecular: bool = False):
        self.pressure = finite("pressure", pressure)
        self.compressibility = positive("compressibility", compressibility)
        self.tau = positive("tau", tau)
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {', '.join(map(repr, self.MODES))}, got {mode!r}")
        self.mode = mode
        self._set_molecular(molecular)

    def init_state(self, st):
        self._check_molecular(st)
        return {}

    def apply(self, st, stage):
        p0, beta, tau_p = self.pressure * units.GPa, self.compressibility / units.GPa, self.tau * units.fs
        coupling = beta * st.dt / tau_p
        if self.mode == "isotropic":
            p = integ.pressure(self._kinetic(st), st.W.diagonal(dim1=1, dim2=2).sum(1), st.volume)
            mu = (1 - coupling * (p0 - p)) ** (1.0 / 3.0)
            if self.molecular:
                st.pos.copy_(self._move(st, mu[:, None, None] * torch.eye(3, dtype=mu.dtype, device=mu.device)))
            else:
                st.pos.mul_(mu[st.system][:, None])
            st.set_cell(st.cell * mu[:, None, None], st.volume * mu ** 3)
            return
        eye = torch.eye(3, dtype=st.W.dtype, device=st.W.device)
        p = (2 * self._kinetic_tensor(st) - st.W) / st.volume[:, None, None]
        p = 0.5 * (p + p.transpose(1, 2))
        mu = eye - (coupling / 3) * (p0 * eye - p)
        if self.mode == "orthorhombic":
            mu = torch.diag_embed(mu.diagonal(dim1=1, dim2=2))
        st.pos.copy_(self._move(st, mu))
        cell = st.cell @ mu
        if self.mode == "anisotropic":
            q = _mat3.unrotate(cell, st.cell_ref)  # keep the box's orientation (a rigid rotation of everything)
            cell = cell @ q
            for x in (st.pos, st.vel, st.forces):
                x.copy_(torch.einsum("ni,nij->nj", x, q[st.system]))
        st.set_cell(cell, _mat3.det(cell).abs())


class LangevinPiston(Barostat):
    """Langevin piston barostat with the G-JF discretisation (Gronbech-Jensen and Farago 2014).

    The volume ``V`` (or, with ``anisotropic=True``, each cell length ``L_mu``) is a coordinate ``X`` of mass ``Q``
    that follows Langevin dynamics with friction ``Q friction`` in the effective potential of the
    isothermal-isobaric configurational distribution, ``U_eff = U + P V - N kT ln V`` (their eqs. 9-10). Its force
    is (their eq. 11, with ``sum f.r = -tr W`` from the engine's virial ``W = dE/dstrain``)

    ``f_V = (N kT - tr W/3)/V - P``, and ``f_mu = (N kT - (h W h^-1)_mu,mu - P V)/L_mu`` per cell length,

    where ``N`` is the structure's number of degrees of freedom over three (``N - 1`` atoms with ``fix_com``): the
    kinetic energy of the particles is replaced by its average, as the paper argues, so the piston does not see the
    time-step error of discrete velocities. ``X`` takes the G-JF step of their eqs. 13-16 (one Gaussian of variance
    ``2 Q friction kT dt`` per step); the particles take their eq. 32,
    ``r(n+1) = lambda r(n) + (2 lambda/(1 + lambda)) dt u`` with ``lambda = L(n+1)/L(n)`` per cell direction and
    ``u`` the drift velocity of the thermostat (``b (v + dt f/(2m) + beta/(2m))`` with :class:`turbomace.md.GJF`),
    and their velocities do not depend on the cell change (eq. 33). For a general cell, ``lambda`` scales the cell
    vectors: ``h -> diag(lambda) h`` (rows of ``h`` are the cell vectors), positions ``r -> r h^-1 diag(lambda) h``.

    The scheme is the paper's with :class:`turbomace.md.GJF` as the thermostat (its configurational averages and
    volume fluctuations depend little on the time step); with another thermostat the piston still samples the
    right ensemble as ``dt -> 0``, and the particles drift with the velocity after the first half kick.

    ``anisotropic=True`` gives each cell length its own piston (a Langevin piston on independent cell degrees of
    freedom, as Quigley and Probert 2004, Sec. IV, but on the three lengths only, with the cell angles fixed), so an
    orthorhombic cell stays orthorhombic and its axes relax independently. It samples
    ``V^N exp(-(U + P V)/kT) dL_x dL_y dL_z``; the isotropic piston samples ``V^N exp(-(U + P V)/kT) dV``.

    The mass is fixed per structure at the start from the input volume: ``Q = (tau/2 pi)^2 / (beta_T V)`` for the
    volume (the period of small volume oscillations is about ``tau`` if ``beta_T`` is the true compressibility), and
    ``Q_mu = (tau/2 pi)^2 V / (beta_T L_mu^2)`` per length. The friction damps the piston (critical damping near
    ``friction = 4 pi/tau``); neither changes the sampled distribution. Needs structures periodic in all three
    directions.

    Parameters
    ----------
    pressure : float
        Target (hydrostatic) pressure in GPa (default 0).
    compressibility : float
        The barostat's estimate of the isothermal compressibility in 1/GPa, used only for the piston mass
        (default 0.45, water; about 0.005-0.03 for solids).
    tau : float
        Period of the piston oscillation in fs (default 1000).
    friction : float
        Piston friction coefficient in 1/fs (default 0.005); ``friction * timestep`` must be below 2.
    anisotropic : bool
        One piston per cell length instead of one for the volume (default ``False``).
    molecular : bool
        Scale the rigid molecules (clusters held by ``FixBondLengths`` or ``FixInternals``) by their centres of
        mass instead of every atom (default ``False``): the particles of eq. 32 are the centres, ``N`` is their
        number (three degrees of freedom each, less the removed translations) and the pressure is the molecular one
        (see :class:`CRescale`).
    track_heat : bool, optional
        Add the piston kinetic energy, ``P V - N kT ln V`` and cumulative heat removed from
        the piston to ``conserved`` (default False). Pair with ``GJF(track_heat=True)`` for the
        particle heat as well. No extra force evaluation is needed.
    """

    stages = (Stage.AFTER_KICK, Stage.POST_STEP)
    params = ("pressure", "compressibility", "tau", "friction", "anisotropic")
    track_heat = False
    state_tags = {"mass": "sys", "vel": "sys"}  # piston mass Q and velocity dX/dt, (S, 1) or (S, 3) per system

    @property
    def graph_safe(self):
        """Pure device work, its state in the step graphs' ring (anisotropic: with the kernels of
        :mod:`turbomace.md._mat3`); molecular scaling indexes the clusters."""
        return not self.molecular and (not self.anisotropic or _mat3.graph_safe())

    def __init__(self, pressure: float = 0.0, compressibility: float = 0.45, tau: float = 1000.0,
                 friction: float = 0.005, anisotropic: bool = False, molecular: bool = False, *, track_heat=False):
        if not isinstance(track_heat, bool):
            raise ValueError("track_heat must be True or False")
        if track_heat:
            self.track_heat = True
            self.state_tags = dict(self.state_tags, heat="sys")
            self.params = (*self.params, "track_heat")
        self.pressure = finite("pressure", pressure)
        self.compressibility = positive("compressibility", compressibility)
        self.tau = positive("tau", tau)
        self.friction = positive("friction", friction)
        if not isinstance(anisotropic, bool):
            raise ValueError(f"anisotropic must be True or False, got {anisotropic!r}")
        self.anisotropic = anisotropic
        self._set_molecular(molecular)

    def _coords(self, cell, volume):
        """The piston coordinates ``X``: ``(S, 1)`` volumes or ``(S, 3)`` cell lengths."""
        return torch.linalg.vector_norm(cell, dim=2) if self.anisotropic else volume[:, None]

    def init_state(self, st):
        self._check_molecular(st)
        beta = self.compressibility / units.GPa  # A^3/eV
        w2 = (2 * math.pi / (self.tau * units.fs)) ** 2
        vol = st.volume.to(st.vel.dtype)
        if self.anisotropic:
            lengths = self._coords(st.cell, vol)
            mass = vol[:, None] / (beta * w2 * lengths ** 2)
        else:
            mass = 1.0 / (beta * w2 * vol[:, None])
        cs = {"mass": mass, "vel": torch.zeros_like(mass)}
        if self.track_heat:
            cs["heat"] = torch.zeros_like(st.kt)
        return cs

    def energy(self, st):
        """Piston energy and cumulative heat per system in eV, with volume measured in Angstrom cubed."""
        if not self.track_heat:
            return None
        cs = st.cstate
        kinetic = 0.5 * (cs["mass"] * cs["vel"].square()).sum(1)
        # All three log-length terms sum to log volume (up to a fixed angle factor).
        pressure = self.pressure * units.GPa * st.volume
        return kinetic + cs["heat"] + pressure - self._dof(st) / 3 * st.kt * st.volume.log()

    def _force(self, st):
        """``-dU_eff/dX`` of every system at the current configuration (eV per unit of ``X``)."""
        p0 = self.pressure * units.GPa
        nkt = (self._dof(st) / 3.0 * st.kt)[:, None]
        if self.anisotropic:
            cell = st.cell
            g = cell @ st.W @ _mat3.inverse(cell)  # h W h^-1: dU/dL_mu = (h W h^-1)_mu,mu / L_mu
            return (nkt - g.diagonal(dim1=1, dim2=2) - p0 * st.volume[:, None]) / self._coords(cell, st.volume)
        tr_w = st.W.diagonal(dim1=1, dim2=2).sum(1)[:, None]
        return (nkt - tr_w / 3.0) / st.volume[:, None] - p0

    def moves_cell(self, st, stage):
        return stage is Stage.AFTER_KICK

    def apply(self, st, stage):
        cs, dt = st.cstate, st.dt
        q = cs["mass"]
        p0 = self.pressure * units.GPa
        if stage is Stage.POST_STEP:  # second half kick of the piston with the force at the new cell
            if not self.molecular and _couple.piston(st, _couple.PISTON_KICK, p0, cs["vel"], q):
                return
            cs["vel"] = cs["vel"] + (0.5 * dt) * self._force(st) / q
            return
        gdt = self.friction * st.timestep
        if gdt >= 2:
            raise ValueError(f"LangevinPiston: friction * timestep = {gdt:g} must be below 2")
        b = 1.0 / (1.0 + 0.5 * gdt)
        k = q.shape[1]
        if st.hash_noise:
            xi = integ.hashed_normals(st.sys_keys, st.nstep, integ.barostat_stream(st.seed))[:, :k]
        else:
            xi = torch.randn(q.shape, dtype=q.dtype, device=st.vel.device, generator=st.gen)
        if not self.molecular and _couple.piston(st, _couple.PISTON_MOVE, p0, cs["vel"], q, gdt, xi, cs.get("heat")):
            return
        noise = torch.sqrt(2 * gdt * st.kt[:, None] / q) * xi  # beta~/Q
        x = self._coords(st.cell, st.volume)
        yh = cs["vel"] + (0.5 * dt) * self._force(st) / q  # eqs. 13-14 split at the half step
        ud = b * (yh + 0.5 * noise)
        x_new = x + dt * ud
        cs["vel"] = 2 * ud - yh  # a Y + a dt f/(2Q) + b beta~/Q; POST_STEP adds dt f(n+1)/(2Q)
        if self.track_heat:
            # Cancel the stochastic kinetic change between the two deterministic half kicks.
            cs["heat"].add_(0.5 * (q * (yh - cs["vel"]) * (yh + cs["vel"])).sum(1))
        lam = x_new / x
        if self.molecular:  # eq. 32 for the scaled centres: R' = lambda R + (c - 1) dt V, the atoms follow rigidly
            eye = torch.eye(3, dtype=lam.dtype, device=lam.device)
            if self.anisotropic:
                inv = _mat3.inverse(st.cell)
                m = inv @ (lam[:, :, None] * st.cell)
                mc = inv @ ((2 * lam / (1 + lam) - 1)[:, :, None] * st.cell)
                new_cell, new_vol = lam[:, :, None] * st.cell, st.volume * lam.prod(1)
            else:
                lam = lam.pow(1.0 / 3.0)
                m, mc = lam[:, :, None] * eye, (2 * lam / (1 + lam) - 1)[:, :, None] * eye
                new_cell, new_vol = st.cell * lam[:, :, None], st.volume * lam[:, 0] ** 3
            veff = st.centre_velocities()
            st.pos.copy_(self._move(st, m) + dt * torch.einsum("ni,nij->nj", veff, mc[st.system]))
            st.set_cell(new_cell, new_vol)
            return
        if not self.anisotropic:
            lam = lam.pow(1.0 / 3.0)
            c = 2 * lam / (1 + lam)
            lam_a, c_a = lam[st.system], c[st.system]
            st.pos.mul_(lam_a).add_(st.vel * (c_a - 1) * dt)  # eq. 32; the drift adds dt u (no fused add: batch-independent bits)
            st.set_cell(st.cell * lam[:, :, None], st.volume * lam[:, 0] ** 3)
            return
        cell = st.cell
        inv = _mat3.inverse(cell)
        m = inv @ (lam[:, :, None] * cell)  # r -> r h^-1 diag(lambda) h
        mc = inv @ ((2 * lam / (1 + lam) - 1)[:, :, None] * cell)  # h^-1 (C - I) h, C = diag(2 lam/(1 + lam))
        st.pos.copy_(torch.einsum("ni,nij->nj", st.pos, m[st.system])
                     + dt * torch.einsum("ni,nij->nj", st.vel, mc[st.system]))
        st.set_cell(lam[:, :, None] * cell, st.volume * lam.prod(1))
