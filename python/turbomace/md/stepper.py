"""The velocity-Verlet step shared by the single-device driver (:mod:`turbomace.md.driver`) and the
domain-decomposed one (:mod:`turbomace.md.domains`).

:class:`MDStepper` runs the skeleton and calls the ensemble's components at their stages
(:mod:`turbomace.md.component`). The two drivers differ only in their :class:`MDState`: the single-device batch
sums over the atoms of each system with ``index_add``; the distributed one also reduces the sums over the ranks
and moves the cell through the domains.
"""

from __future__ import annotations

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

    def sum(self, values):
        """Per-system sum of per-atom ``values`` (over every process)."""
        return integ.system_sum(values, self.system, self.S)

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


class MDStepper:
    """One velocity-Verlet step of ``ensemble`` split around the force evaluation."""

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

    def before_forces(self, st):
        """Pre-step components, half kick, drift (split around the ``MID`` components)."""
        half = 0.5 * st.dt
        self._stage(st, Stage.PRE_STEP)
        integ.half_kick(st.vel, st.forces, st.inv_mass, half)
        self._stage(st, Stage.AFTER_KICK)
        if self.split_drift:
            st.pos.add_(st.vel, alpha=half)
            self._stage(st, Stage.MID)
            st.pos.add_(st.vel, alpha=half)
        else:
            st.pos.add_(st.vel, alpha=st.dt)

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
        self._stage(st, Stage.POST_STEP)
