"""Energy contour exploration (#45, item 8): M. J. Waters and J. M. Rondinelli, "Energy contour exploration with
potentiostatic kinematics", arXiv:2103.08054 (2021), Algorithm 1 (the counterpart of ASE's ``ContourExploration``).

The atoms walk along the iso-energy surface ``U(x) = U_target`` of each structure instead of following Newtonian
dynamics: there is no time step and no temperature. Each step, from the forces ``F`` and energy ``U`` at ``x`` and the
previous step ``dr_old``, every structure (all its atoms as one ``3n`` vector) takes:

1. the unit normal ``N = F/|F|`` and the unit tangent ``T``, the previous step direction with its component along
   ``N`` removed (the initial velocities on the first step);
2. the curvature ``kappa = |dN/ds|`` with ``dN/ds = (N - N_old)/|dr_old|`` (and ``dT/ds`` the same way);
3. the step length ``s = min(sqrt(2 - 2 cos phi) / kappa, s_max)`` (eq. 6: the step over which the normal turns by
   the angle limit ``phi``); on the first step, the default is ``s = s_max / 4`` and
   ``initialization_step_scale`` sets the fraction;
4. the potentiostat (eq. 1 with the step scale ``alpha``): ``s_perp = alpha (U - U_target)/|F|`` along ``N_new``, which
   takes priority;
5. the rest ``s_remain^2 = s^2 - s_perp^2`` (zero if negative) split into ``s_par = sqrt(1 - beta^2) s_remain`` along
   the contour and ``s_drift = beta s_remain`` in a random direction orthogonal to both ``N_new`` and ``T_new``;
6. ``N_new``, ``T_new``: ``N`` and ``T`` advanced by ``s_par`` along their derivatives and normalised (Algorithm 1,
   line 6);
7. ``dr_par = (s_par - s_par^3 kappa^2/6) T + (s_par^2 kappa / 2) N`` (eq. 3, the Frenet-Serret expansion of the
   contour curve to second order, the arc length being ``s_par``);
8. ``dr = s_perp N_new + dr_par + s_drift D`` (eq. 7), with ``D`` Gaussian, rejected from ``N_new`` and ``T_new`` and
   normalised.

``dr`` is applied as the drift of the MD skeleton (so constraints, the neighbour list, trajectories and the log work as
in :class:`turbomace.md.MD`), and becomes the direction ``T`` is taken from on the next step. With ``fix_com`` the
tangent and the random direction have no net translation. The logged ``kinetic`` energy and ``temperature`` are those of
the step ``dr`` per unit MD time and carry no physical meaning; the logged ``energy`` is the potential energy, which
the potentiostat keeps at ``U_target``.

Clean room: written from the paper; ASE is not read.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from . import integrators as integ
from .component import Component, Stage, finite, positive
from .ensembles import Ensemble

__all__ = ["Contour", "ContourExploration"]

_CONTOUR_BASE = (1 << 21) + (1 << 20)  # noise stream of the random drift direction (far from the thermostats')


class ContourExploration(Component):
    """Energy contour exploration (Waters and Rondinelli 2021, Algorithm 1; see :mod:`turbomace.md.contour`). Run it
    as ``md(structures, model, ensemble=Contour(ContourExploration(...)), steps=...)``.

    Parameters
    ----------
    energy_target : float or None
        Target potential energy per structure (eV); ``None`` (default) keeps each structure's starting energy.
    maxstep : float
        Largest step ``s_max`` per structure (the norm of the ``3n`` displacement, Angstrom; default 0.5).
    angle_limit : float
        Angle ``phi`` (degrees) by which the contour normal may turn in one step (default 20; the paper finds below 30
        safe).
    parallel_drift : float
        Fraction ``beta`` of the free step that goes into the random drift (default 0.1; the paper uses 0.1-0.2).
    potentiostat_step_scale : float or None
        Scale ``alpha`` of the potentiostat step (default ``None``: the paper's heuristic ``1.1 + 0.6 beta``).
    initialization_step_scale : float
        Fraction of maxstep used on the first step, in (0, 1]. The default is 0.25. ASE 3.29 uses 0.01.
    """

    kind = "contour"
    FIRST_STEP = 0.25  # the first step (no curvature yet) is this fraction of maxstep; the paper does not say
    stages = (Stage.AFTER_KICK, Stage.POST_STEP)
    params = ("energy_target", "maxstep", "angle_limit", "parallel_drift", "potentiostat_step_scale",
              "initialization_step_scale")
    state_tags = {"dir": "atom", "n_old": "atom", "t_old": "atom", "ds_old": "sys", "started": "sys",
                  "target": "sys", "dr": "step"}

    def __init__(self, energy_target: Optional[float] = None, maxstep: float = 0.5, angle_limit: float = 20.0,
                 parallel_drift: float = 0.1, potentiostat_step_scale: Optional[float] = None,
                 initialization_step_scale: float = FIRST_STEP):
        self.energy_target = None if energy_target is None else finite("energy_target", energy_target)
        self.maxstep = positive("maxstep", maxstep)
        self.initialization_step_scale = positive("initialization_step_scale", initialization_step_scale)
        if self.initialization_step_scale > 1:
            raise ValueError("initialization_step_scale must be at most 1")
        self.angle_limit = positive("angle_limit", angle_limit)
        if not self.angle_limit < 180:
            raise ValueError(f"angle_limit must be below 180 degrees, got {angle_limit!r}")
        beta = finite("parallel_drift", parallel_drift)
        if not 0 <= beta < 1:
            raise ValueError(f"parallel_drift must be in [0, 1), got {parallel_drift!r}")
        self.parallel_drift = beta
        self.potentiostat_step_scale = (None if potentiostat_step_scale is None
                                        else positive("potentiostat_step_scale", potentiostat_step_scale))

    def to_dict(self):
        cfg = super().to_dict()
        if self.initialization_step_scale == self.FIRST_STEP:
            del cfg["initialization_step_scale"]  # preserve the existing checkpoint representation
        return cfg

    @property
    def alpha(self) -> float:
        a = self.potentiostat_step_scale
        return 1.1 + 0.6 * self.parallel_drift if a is None else a

    def init_state(self, st):
        z = torch.zeros_like(st.vel)
        zs = st.vel.new_zeros(st.S)
        return {"dir": z.clone(), "n_old": z.clone(), "t_old": z.clone(), "ds_old": zs.clone(),
                "started": torch.zeros(st.S, dtype=torch.bool, device=st.vel.device), "target": zs.clone(),
                "dr": z.clone()}

    # per-structure vector algebra on (N, 3) rows
    def _dot(self, st, a, b):
        return st.sum((a * b).sum(1))

    def _unit(self, st, a):
        n = self._dot(st, a, a).sqrt()
        return a / n.clamp_min(1e-300)[st.system][:, None], n

    def _reject(self, st, a, n_hat):
        return a - self._dot(st, a, n_hat)[st.system][:, None] * n_hat

    def _no_translation(self, st, a):
        if not st.fix_com:
            return a
        mean = st.sum(a) / st.sum(torch.ones_like(st.mass))[:, None]
        if st.com_mask is not None:
            mean = mean * st.com_mask[:, None]
        return a - mean[st.system]

    def apply(self, st, stage):
        cs = st.cstate
        if stage is Stage.POST_STEP:  # the walk carries its own direction, not the kicked velocity
            st.vel.copy_(cs["dr"] / st.dt)
            return
        if getattr(st, "energy", None) is None:
            raise NotImplementedError("ContourExploration needs the potential energy in the MD state")
        h = st.dt
        u = st.energy.to(st.vel.dtype)
        first = ~cs["started"]
        target = self.energy_target if self.energy_target is not None else None
        cs["target"] = torch.where(first, u if target is None else torch.full_like(u, target), cs["target"])
        fa = first[st.system][:, None]
        # the direction of travel: the previous step, or the initial velocity (before the first half kick)
        v_prev = torch.where(fa, st.vel - (0.5 * h) * st.forces * st.inv_mass[:, None], cs["dir"])
        n_hat, fnorm = self._unit(st, st.forces)
        t_hat, _ = self._unit(st, self._no_translation(st, self._reject(st, v_prev, n_hat)))
        ds = cs["ds_old"].clamp_min(1e-300)[st.system][:, None]
        dn = torch.where(fa, torch.zeros_like(n_hat), (n_hat - cs["n_old"]) / ds)
        dt_ = torch.where(fa, torch.zeros_like(t_hat), (t_hat - cs["t_old"]) / ds)
        kappa = self._dot(st, dn, dn).sqrt()
        chord = math.sqrt(2 - 2 * math.cos(math.radians(self.angle_limit)))
        s = torch.where(kappa > 0, chord / kappa.clamp_min(1e-300), torch.full_like(kappa, self.maxstep))
        s = s.clamp(max=self.maxstep)
        s = torch.where(first, torch.full_like(s, self.initialization_step_scale * self.maxstep), s)  # no curvature known yet
        s_perp = self.alpha * (u - cs["target"]) / fnorm.clamp_min(1e-300)
        s_perp = s_perp.clamp(-s, s)  # the potentiostat takes priority, within the step
        s_rem = (s * s - s_perp * s_perp).clamp_min(0).sqrt()
        beta = self.parallel_drift
        s_par, s_drift = math.sqrt(1 - beta * beta) * s_rem, beta * s_rem
        sp = s_par[st.system][:, None]
        n_new, _ = self._unit(st, n_hat + dn * sp)
        t_new, _ = self._unit(st, t_hat + dt_ * sp)
        k = kappa[st.system][:, None]
        dr = (sp - sp ** 3 * k * k / 6) * t_hat + (0.5 * sp * sp * k) * n_hat + s_perp[st.system][:, None] * n_new
        if beta > 0:
            if st.hash_noise:
                d = integ.hashed_normals(st.keys, st.nstep, _CONTOUR_BASE + int(st.seed))
            else:
                d = torch.randn(st.vel.shape, dtype=st.vel.dtype, device=st.vel.device, generator=st.gen)
            d = self._no_translation(st, d)
            d = self._reject(st, d, n_new)
            t2, _ = self._unit(st, self._reject(st, t_new, n_new))
            d, _ = self._unit(st, self._reject(st, d, t2))
            dr = dr + s_drift[st.system][:, None] * d
        cs["dr"] = dr
        st.vel.copy_(dr / h)  # the drift moves the atoms by dr
        cs["n_old"], cs["t_old"] = n_hat, t_hat
        cs["dir"] = dr
        cs["ds_old"] = self._dot(st, dr, dr).sqrt()
        cs["started"] = torch.ones_like(cs["started"])


class Contour(Ensemble):
    """Energy contour exploration as an ``md`` ensemble: ``Contour(ContourExploration(...))`` (see
    :mod:`turbomace.md.contour`). No thermostat or barostat; the cell is fixed."""

    def __init__(self, explorer=None):
        explorer = ContourExploration() if explorer is None else explorer
        if not isinstance(explorer, ContourExploration):
            raise ValueError(f"Contour takes a ContourExploration, got {explorer!r}")
        self.explorer = explorer

    @property
    def components(self):
        return [self.explorer]

    def to_dict(self):
        return {"type": "Contour", "explorer": self.explorer.to_dict()}

    def __repr__(self):
        return f"Contour({self.explorer!r})"
