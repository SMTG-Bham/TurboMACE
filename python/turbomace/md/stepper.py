"""The velocity-Verlet step shared by the single-device driver (:mod:`turbomace.md.driver`) and the
domain-decomposed one (:mod:`turbomace.domain_decomposition.md`).

:class:`MDStepper` runs the skeleton and calls the ensemble's components at their stages
(:mod:`turbomace.md.component`). The two drivers differ only in their :class:`MDState`: the single-device batch
sums over the atoms of each system (:class:`turbomace._segsum.Segments`: ``index_add_`` on the CPU, a fixed-order
segmented sum on CUDA); the distributed one also reduces the sums over the ranks
and moves the cell through the domains.
"""

from __future__ import annotations

from .._segsum import Segments
from . import integrators as integ
from .component import Stage


class MDState:
    """What the components act on (attributes set by the driver's subclass).

    Per atom of this process: ``pos``, ``vel``, ``forces`` ``(N, 3)`` (changed in place), ``mass``, ``inv_mass``,
    ``system`` (the system of each atom, int64), and the counter-based noise keys ``keys`` (int64), ``flat`` (index
    of the atom in its structure), ``n_per_atom`` and ``dof_per_atom`` (its structure's size and degrees of
    freedom). Per system (``S`` of them): ``kt`` (eV), ``dof`` (float), ``total_mass``, ``sys_keys``, ``cell``
    ``(S, 3, 3)``, ``cell_ref`` (the input cell), ``volume`` and, at ``POST_STEP`` when a component needs it, the
    virial ``W = dE/dstrain`` ``(S, 3, 3)``. Run constants: ``dt`` (ASE time units), ``timestep`` (fs), ``seed``,
    ``fix_com``, ``hash_noise`` (counter-based noise) or ``gen`` (a ``torch.Generator``; with it ``chi_mask``, see
    :func:`turbomace.md.integrators.chi_square_mask`), and ``nstep``, the number of the step being taken (1 for the
    first; noise is keyed by it). ``comp_state[k]``: the per-run state of component ``k`` (see ``state_tags``), and
    ``cstate``, that of the component being applied.
    """

    S: int
    timestep: float
    dt: float
    constraints = None  # a turbomace.constraints.BatchConstraints (single-device batches only)
    com_mask = None     # per system: 1.0 where remove_com_velocity acts (None: everywhere)

    @property
    def segments(self):
        """The :class:`~turbomace._segsum.Segments` plan of ``system`` (rebuilt when ``system`` is replaced)."""
        seg = self.__dict__.get("_segments")
        if seg is None or seg.index is not self.system or seg.n != self.S:
            seg = self._segments = Segments(self.system, self.S)
        return seg

    def sum(self, values):
        """Per-system sum of per-atom ``values`` (over every process; a fixed order on CUDA)."""
        return integ.system_sum(values, self.segments, self.S)

    def kinetic(self):
        """Kinetic energy of every system (eV)."""
        return 0.5 * self.sum(self.mass * (self.vel * self.vel).sum(1))

    def kinetic_tensor(self):
        """``sum m v v^T / 2`` of every system, ``(S, 3, 3)``."""
        return 0.5 * self.sum(self.mass[:, None, None] * self.vel[:, :, None] * self.vel[:, None, :])

    def centre_of_mass(self):
        """Centre of mass of every system ``(S, 3)`` from the unwrapped positions (summed over every process)."""
        return self.sum(self.mass[:, None] * self.pos) / self.total_mass[:, None]

    def remove_com_velocity(self):
        """Subtract each system's centre-of-mass velocity."""
        p = self.sum(self.mass[:, None] * self.vel)
        if self.com_mask is not None:  # structures anchored by a constraint keep their centre-of-mass motion
            p = p * self.com_mask[:, None]
        self.vel.sub_((p / self.total_mass[:, None])[self.system])

    def set_cell(self, cell, volume):
        """Move every system to ``cell`` ``(S, 3, 3)`` of volume ``volume`` (positions are moved by the caller)."""
        raise NotImplementedError

    def cached(self, key, make):
        """A value derived from the atoms and run constants, made once per batch (or per atom set) by ``make()``."""
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            cache[key] = make()
        return cache[key]

    def clear_cache(self):
        self.__dict__["_cache"] = {}

    def trial_energy(self, pos, cell):
        """Potential energy ``(S,)`` of every system at trial positions and cells (no forces, no virial), for
        components with ``evaluates`` (:class:`turbomace.md.MonteCarloBarostat`). The single-device driver provides it."""
        raise NotImplementedError("this MD driver does not evaluate trial geometries (MonteCarloBarostat runs on "
                                  "one device, without domains=)")

    def request_forces(self, which):
        """Ask the driver for a force evaluation at the current geometry before the next step (``which``: per system,
        a bool tensor; the driver re-evaluates the whole batch when any is set)."""
        raise NotImplementedError("this MD driver does not re-evaluate forces inside a step")


class MDStepper:
    """One velocity-Verlet step of ``ensemble`` split around the force evaluation.

    With constraints (``state.constraints``, :mod:`turbomace.constraints`) the step is RATTLE (Andersen, J. Comput.
    Phys. 52, 24 (1983)): every drift is followed by the position correction (SHAKE for bond lengths, with the same
    correction divided by the drift time added to the velocities), the forces are projected after each evaluation
    (:meth:`constrain_forces`, which the drivers call), and the velocities are projected after the second half kick
    and after every stage at which a component acted (the thermostat's noise or rescaling), as in the geodesic BAOAB
    scheme of Leimkuhler and Matthews (Proc. R. Soc. A 472, 20160138 (2016)). This is generic: components need not
    know about constraints.
    """

    def __init__(self, ensemble):
        comps = ensemble.components
        self.ensemble = ensemble
        self.at = {stage: [(k, c) for k, c in enumerate(comps) if stage in c.stages] for stage in Stage}
        # POST_STEP: inner components first (stable: ensemble order otherwise); PRE_STEP in the reverse order, so
        # components acting at both compose into a symmetric, time-reversible splitting of the step
        def rank(kc):
            return (0 if kc[1].inner else 1, kc[0])

        self.at[Stage.POST_STEP] = sorted(self.at[Stage.POST_STEP], key=rank)
        self.at[Stage.PRE_STEP] = sorted(self.at[Stage.PRE_STEP], key=rank, reverse=True)
        self.split_drift = bool(self.at[Stage.MID])
        self.needs_virial = ensemble.needs_virial
        self.varies_cell = ensemble.varies_cell

    def _stage(self, st, stage):
        for k, c in self.at[stage]:
            st.cstate = st.comp_state[k]
            c.apply(st, stage)
        if self.at[stage] and st.constraints is not None:
            st.constraints.project(st, st.vel, st.pos)

    def _drift(self, st, h):
        c = st.constraints
        if c is None:
            st.pos.add_(st.vel, alpha=h)
            return
        x_old = st.pos.clone()
        st.pos.add_(st.vel, alpha=h)
        x_free = st.pos.clone()
        c.adjust_positions(st, x_old, st.pos)
        st.vel.add_(st.pos - x_free, alpha=1.0 / h)  # RATTLE: the constraint impulse of the position correction

    def constrain_forces(self, st):
        """Add restraint forces and energies and project the forces (after every force evaluation)."""
        if st.constraints is not None:
            st.constraints.forces(st, st.pos, st.forces, st.energy)

    def before_forces(self, st):
        """Pre-step components, half kick, drift (split around the ``MID`` components)."""
        half = 0.5 * st.dt
        self._stage(st, Stage.PRE_STEP)
        integ.half_kick(st.vel, st.forces, st.inv_mass, half)
        self._stage(st, Stage.AFTER_KICK)
        if self.split_drift:
            self._drift(st, half)
            self._stage(st, Stage.MID)
            self._drift(st, half)
        else:
            self._drift(st, st.dt)

    def extended_energy(self, st):
        """Sum of the components' :meth:`~turbomace.md.component.Component.energy` per system, or ``None``."""
        total = None
        for k, c in enumerate(self.ensemble.components):
            st.cstate = st.comp_state[k]
            e = c.energy(st)
            if e is not None:
                total = e if total is None else total + e
        return total

    def after_forces(self, st):
        """Half kick with the new forces, then the post-step components."""
        integ.half_kick(st.vel, st.forces, st.inv_mass, 0.5 * st.dt)
        if st.constraints is not None:
            st.constraints.project(st, st.vel, st.pos)
        self._stage(st, Stage.POST_STEP)
