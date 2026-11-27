"""Monte-Carlo barostat for :func:`turbomace.md.md` (a component of :class:`turbomace.md.NPT`, #117).

Written from the isothermal-isobaric Monte Carlo of D. Frenkel and B. Smit, *Understanding Molecular Simulation*
(2nd ed., Academic Press 2002), Sec. 5.4 (volume moves in ``ln V``, the acceptance rule of their eq. 5.4.13 with the
``N + 1`` of the logarithmic step), used between molecular-dynamics steps as in J. Aqvist, P. Wennerstrom,
M. Nervall, S. Bjelic and B. O. Brandsdal, Chem. Phys. Lett. 384, 288 (2004): the thermostatted dynamics samples the
positions at fixed volume, and every ``interval`` steps one volume move per system samples the volume at fixed scaled
positions. Momenta are not changed by the move, so their distribution stays that of the thermostat.

A move of system ``s`` draws ``ln V' = ln V + d (2 u - 1)`` (``u`` uniform in [0, 1), ``d`` the system's step),
scales the cell and the positions (about the origin) by ``(V'/V)^(1/3)``, evaluates the potential energy ``U'`` there
(energy only: no forces and no virial), and accepts with probability ``min(1, exp(-w / kT))``,

    w = U' - U + P (V' - V) - (N + 1) kT ln(V'/V),

which keeps ``V^N exp(-(U + P V)/kT)`` invariant (the ``+ 1`` is the Jacobian of the logarithmic step). An accepted
move is followed by a force evaluation at the new geometry (the next half kick needs the forces there). The step
``d`` adapts towards an acceptance of about one half (``adapt=True``: every 10 moves, times 1.1 above 0.6 and 0.9
below 0.4, as is usual for Monte-Carlo barostats; the adaptation is a small departure from detailed balance while
it moves, ``adapt=False`` keeps ``d`` fixed).

With position constraints (fixed atoms, components, lines, planes, the centre of mass) and atom-pair
restraints the move scales every atom about the origin, so the constrained atoms keep their place in the reference
frame of the cell (the lines and planes scale with it); the restraints' energy is part of ``U'`` and ``U``, and ``N``
in the rule becomes the position degrees of freedom the constraints leave over three. Bond-length and internal
coordinate constraints (rigid molecules: SHAKE water, X-H bonds) make the move scale the centre of mass of every
bonded cluster, made whole along its bonds, and carry its atoms rigidly with it (molecular scaling, Frenkel and Smit
Sec. 5.4 for molecules), so the bonds keep their lengths and ``N`` in the rule is the number of scaled centres, the
clusters plus the atoms in none (#514). They combine with atom-pair restraints but not with the position
constraints (fixed atoms, lines, planes, the centre of mass: a fixed atom inside a moving cluster has no meaning).
``FixSymmetry`` is refused (not tested with the move).

Unlike the other barostats it needs no virial, so the force evaluations of the dynamics run without it; each move
costs one energy-only evaluation (the forward pass) plus, when accepted, one full evaluation.
"""

from __future__ import annotations

import torch
from ase import units

from . import integrators as integ
from .._validation import count
from .component import Barostat, Stage, finite, positive

__all__ = ["MonteCarloBarostat"]


class MonteCarloBarostat(Barostat):
    """Isotropic Monte-Carlo volume moves every ``interval`` steps (Frenkel and Smit Sec. 5.4; Aqvist et al. 2004).

    Parameters
    ----------
    pressure : float
        Target pressure in GPa (default 0).
    interval : int
        MD steps between volume moves (default 25).
    max_dv : float
        Initial largest change of ``ln V`` per move (about the relative volume change; default 0.01).
    adapt : bool
        Adapt each system's step towards half of the moves accepted (default ``True``).
    """

    stages = (Stage.POST_STEP,)
    params = ("pressure", "interval", "max_dv", "adapt")
    needs_virial = False
    evaluates = True  # asks the driver for energies at trial geometries (state.trial_energy)
    # speculative chunks and step graphs end before every move step (the driver's chunk cap, #503): inside them
    # apply() has nothing to do
    graph_safe = True
    state_tags = {"dlnv": "sys", "tries": "sys", "accepted": "sys", "window_tries": "sys", "window_accepted": "sys"}

    def __init__(self, pressure: float = 0.0, interval: int = 25, max_dv: float = 0.01, adapt: bool = True):
        self.pressure = finite("pressure", pressure)
        self.interval = count("interval", interval, types=int)
        self.max_dv = positive("max_dv", max_dv)
        if not isinstance(adapt, bool):
            raise ValueError(f"adapt must be True or False, got {adapt!r}")
        self.adapt = adapt

    def init_state(self, st):
        f64, dev = torch.float64, st.cell.device
        z = torch.zeros(st.S, dtype=f64, device=dev)
        return {"dlnv": torch.full((st.S,), self.max_dv, dtype=f64, device=dev), "tries": z.clone(),
                "accepted": z.clone(), "window_tries": z.clone(), "window_accepted": z.clone()}

    def moves_at(self, nstep: int) -> bool:
        """Whether step ``nstep`` makes a volume move (the driver takes those steps alone, #503)."""
        return nstep % self.interval == 0

    def next_move(self, nstep: int) -> int:
        """The first step from ``nstep`` on that makes a volume move."""
        return -(-nstep // self.interval) * self.interval

    def apply(self, st, stage):
        if torch.is_tensor(st.nstep):  # a captured step graph: the driver never puts a move step in one
            return
        if int(st.nstep) % self.interval:
            return
        cs, f64 = st.cstate, torch.float64
        if st.hash_noise:
            r = integ.hashed_normals(st.sys_keys, st.nstep, integ.mc_barostat_stream(st.seed))
            u = 0.5 * (1.0 + torch.erf(r[:, :2] / 2.0 ** 0.5))  # two uniforms per system from the normals
        else:
            u = torch.rand((st.S, 2), dtype=f64, device=st.vel.device, generator=st.gen)
        dln = cs["dlnv"] * (2.0 * u[:, 0] - 1.0)
        scale = torch.exp(dln / 3.0)
        rigid = st.constraints is not None and st.constraints.has_bonds
        if rigid:  # bonded clusters move as rigid bodies: their centres of mass scale (#514)
            pos_t = st.constraints.scale_molecules(st, st.pos, st.mass, scale)
        else:
            pos_t = st.pos * scale[st.system][:, None]
        cell_t = st.cell * scale[:, None, None]
        vol_t = st.volume * torch.exp(dln)
        e_t = st.trial_energy(pos_t, cell_t)
        # N of the acceptance rule: the atoms per system, or with position constraints and restraints the position
        # degrees of freedom they leave over three (each free Cartesian coordinate scales with V^(1/3), a fixed atom,
        # line or plane coordinate stays at its place in the reference frame of the cell: #514)
        # (with bonded clusters: the scaled centres, the clusters plus the atoms in none)
        n = st.cached("mc_n_atoms", lambda: st.sum(torch.ones_like(st.mass)) if st.constraints is None
                      else st.constraints.scaled_centres(st).to(st.mass.dtype) if rigid
                      else st.constraints.configuration_dof().to(st.mass.dtype) / 3.0)
        w = e_t - st.energy + self.pressure * units.GPa * (vol_t - st.volume) - (n + 1.0) * st.kt * dln
        acc = u[:, 1] < torch.exp(torch.clamp(-w / st.kt, max=0.0))
        acc = acc & torch.isfinite(e_t)
        cs["tries"] += 1.0
        cs["accepted"] += acc.to(f64)
        if self.adapt:
            cs["window_tries"] += 1.0
            cs["window_accepted"] += acc.to(f64)
            full = cs["window_tries"] >= 10
            rate = cs["window_accepted"] / cs["window_tries"].clamp_min(1.0)
            one = torch.ones_like(rate)
            factor = torch.where(rate > 0.6, 1.1 * one, torch.where(rate < 0.4, 0.9 * one, one))
            cs["dlnv"] = torch.where(full, cs["dlnv"] * factor, cs["dlnv"])
            cs["window_tries"] = torch.where(full, torch.zeros_like(rate), cs["window_tries"])
            cs["window_accepted"] = torch.where(full, torch.zeros_like(rate), cs["window_accepted"])
        st.pos.copy_(torch.where(acc[st.system][:, None], pos_t, st.pos))
        st.set_cell(torch.where(acc[:, None, None], cell_t, st.cell), torch.where(acc, vol_t, st.volume))
        st.request_forces(acc)
