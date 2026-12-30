"""The velocity-Verlet step shared by the single-device driver (:mod:`turbomace.md.driver`) and the
domain-decomposed one (:mod:`turbomace.domain_decomposition.md`).

:class:`MDStepper` runs the skeleton and calls the ensemble's components at their stages
(:mod:`turbomace.md.component`). The two drivers differ only in their :class:`MDState`: the single-device batch
sums over the atoms of each system (:class:`turbomace._segsum.Segments`: ``index_add_`` on the CPU, a fixed-order
segmented sum on CUDA); the distributed one also reduces the sums over the ranks
and moves the cell through the domains.
"""

from __future__ import annotations

import torch

from .. import _core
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
    constraints = None  # a turbomace.constraints.BatchConstraints
    kt_schedule = None  # a turbomace.md.schedule.KtSchedule when a target temperature moves
    com_mask = None     # per system: 1.0 where remove_com_velocity acts (None: everywhere)
    pos_lo = None       # float32 state (Metal): what ``pos`` lacks of the positions (see compensated_drift)
    pos_ver = -1        # ``pos._version`` after the last compensated drift
    static_cell = False  # ``volume`` is a buffer written in place (a CUDA step graph's): set_cell copies into it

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

    def centre_velocities(self):
        """Per atom the velocity of its scaled centre: the cluster's centre-of-mass velocity for the atoms of a bonded
        cluster, its own otherwise (molecular barostats)."""
        return self.constraints.centre_velocity(self, self.vel, self.mass)

    def kinetic_molecular(self):
        """Kinetic energy of the scaled centres (the molecules' centre-of-mass motion), per system (eV)."""
        v = self.centre_velocities()
        return 0.5 * self.sum(self.mass * (v * v).sum(1))

    def kinetic_tensor_molecular(self):
        """``sum m V V^T / 2`` of the scaled centres' velocities ``V``, ``(S, 3, 3)``."""
        v = self.centre_velocities()
        return 0.5 * self.sum(self.mass[:, None, None] * v[:, :, None] * v[:, None, :])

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

    def kt_cached(self, key, make):
        """As :meth:`cached` for a value derived from ``kt``: made again at every use while a target-temperature
        schedule moves ``kt``, so thermostats follow the ramp (and CUDA step graphs capture the recomputation)."""
        return make() if self.kt_schedule is not None else self.cached(key, make)

    def clear_cache(self):
        self.__dict__["_cache"] = {}

    def trial_energy(self, pos, cell):
        """Potential energy ``(S,)`` of every system at trial positions and cells (no forces, no virial), for
        components with ``evaluates`` (:class:`turbomace.md.MonteCarloBarostat`). The single-device driver provides it."""
        raise NotImplementedError("this MD driver does not evaluate trial geometries (MonteCarloBarostat runs on "
                                  "one device, without domains=)")

    def trial_derivatives(self, pos, cell):
        """Return trial energy, force and strain derivative together for a guided cell move."""
        raise NotImplementedError("this MD driver does not evaluate trial forces and virials")

    def request_forces(self, which):
        """Ask the driver for a force evaluation at the current geometry before the next step (``which``: per system,
        a bool tensor; the driver re-evaluates the whole batch when any is set)."""
        raise NotImplementedError("this MD driver does not re-evaluate forces inside a step")


def compensated_drift(st, h):
    """``pos += h vel`` with the rounding carried in ``st.pos_lo`` (Kahan's compensated summation): the positions are
    ``pos + pos_lo``. Float32 state (Metal) rounds every drift to the positions' spacing (2e-6 A at 30 A), a
    random walk in the energy: NVE, 1728 Si at 600 K, MACE-MP-0 medium, 2000 fs, three seeds, the fitted drift of the
    conserved energy (eV per 1000 steps) was +3.2, +1.2, +1.3e-4 with the float64 host state, +2.7, +1.2, +0.9e-4
    carried and +1.5, -3.1, +4.6e-4 plain float32. ``pos`` itself stays the float32 value the engine reads. Anything else that moves
    ``pos`` in place (a barostat's scaling, an undo) changes its version counter: the carried part is dropped then,
    which costs at most half a float32 spacing once."""
    pos, lo = st.pos, st.pos_lo
    if pos._version != st.pos_ver:
        lo.zero_()
    # Plain multiply then add, not torch's fused add_(alpha=)/addcmul_/lerp: on arm64 those round differently in
    # their vector loop and scalar tail, so an atom's bits would depend on the batch it runs in.
    y = lo + st.vel * h
    t = pos + y
    lo.copy_(y - (t - pos))
    pos.copy_(t)
    st.pos_ver = pos._version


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
        # a barostat that scales the bonded clusters as rigid bodies (molecular=True): the pressure is the
        # molecular one (virial without the constraint forces', kinetic term of the centres of mass)
        self.molecular = any(getattr(c, "molecular", False) for c in ensemble.components)
        # stages at which a barostat acts: with constraints the cell move is followed by _constrain_cell
        self.cell_stages = {stage: any(getattr(c, "varies_cell", False) for _, c in self.at[stage]) for stage in Stage}

    def _stage(self, st, stage):
        cons = st.constraints
        moves_cell = cons is not None and self.cell_stages.get(stage, False)
        if moves_cell:
            x0, cell0 = st.pos.clone(), st.cell.clone()
        for k, c in self.at[stage]:
            st.cstate = st.comp_state[k]
            c.apply(st, stage)
        if moves_cell:
            self._constrain_cell(st, x0, cell0)
        if self.at[stage] and cons is not None:
            cons.project(st, st.vel, st.pos)

    @staticmethod
    def _constrain_cell(st, x0, cell0):
        """Put the constraints back after a barostat moved the cell and the atoms (only with constraints and a
        barostat). The deformation ``F`` (``cell = cell0 F``) is averaged over :class:`FixSymmetry`'s group, so the
        cell keeps the symmetry (the atoms follow ``F^-1 F_sym``); then the positions are moved back onto the
        constraints from the old positions carried affinely by ``F``: position constraints (fixed atoms, lines,
        planes, the centre of mass, the symmetrised displacements) hold in the reference frame of the cell, as in a
        variable-cell relaxation, and bond lengths and internal coordinates hold as they are (SHAKE after the
        coordinate scaling, as GROMACS constrains after pressure coupling)."""
        cons = st.constraints
        cell = st.cell
        if torch.equal(cell, cell0):  # a stage that moved no cell (MTK's and the piston's momentum half steps)
            return
        f = torch.linalg.solve(cell0, cell)  # cell0 F = cell
        if cons.has_cell:
            f_sym = cons.cell(st, f)  # FixSymmetry's systems only; the others' F is returned as it is
            changed = (f_sym != f).any(-1).any(-1)
            if bool(changed.any()):
                fix = torch.linalg.solve(f, f_sym)  # F^-1 F_sym
                moved = changed[st.system]
                st.pos.copy_(torch.where(moved[:, None], torch.einsum("ni,nij->nj", st.pos, fix[st.system]),
                                         st.pos))
                cell = torch.where(changed[:, None, None], cell0 @ f_sym, cell)
                st.set_cell(cell, torch.linalg.det(cell).abs())
                f = torch.where(changed[:, None, None], f_sym, f)
        ref = torch.einsum("ni,nij->nj", x0, f[st.system])
        cons.adjust_positions(st, ref, st.pos)

    def _drift(self, st, h):
        c = st.constraints
        if c is None or c.zero_drift:
            v0 = None
            if c is not None:  # SHAKE as the change of velocity it implies (RATTLE), so the positions need no correction
                if self.varies_cell and c.has_bonds and not self.molecular:
                    v0 = st.vel.clone()
                c.adjust_velocities(st, st.pos, st.vel, h)
            if st.pos_lo is not None:
                compensated_drift(st, h)
            elif integ.on_host(st.pos):
                _core._md_drift(st.pos.numpy(), st.vel.numpy(), h)
            else:
                st.pos.add_(st.vel * h)
            if v0 is not None:
                self._add_shake_virial(st, c.impulse_virial(st, st.pos, st.vel - v0, st.dt))
            return
        x_old = st.pos.clone()
        st.pos.add_(st.vel * h)
        x_free = st.pos.clone()
        if self.varies_cell and c.has_bonds and not self.molecular:  # a barostat sees the bond constraints' centripetal forces too
            self._add_shake_virial(st, c.shake_virial(st, x_old, x_free, h, st.dt))
        c.adjust_positions(st, x_old, st.pos)
        st.vel.add_((st.pos - x_free) * (1.0 / h))  # RATTLE: the constraint impulse of the position correction

    @staticmethod
    def _add_shake_virial(st, w):
        st.w_shake = w if getattr(st, "w_shake", None) is None else st.w_shake + w

    def constrain_forces(self, st):
        """Add restraint forces and energies and project the forces (after every force evaluation). With a barostat
        the bond constraints' virial is added to ``st.W`` (fixed-cell runs keep the unconstrained virial they log)."""
        if st.constraints is not None:
            virial = st.W if self.varies_cell and st.W is not None else None
            if virial is not None and (st.constraints.has_bonds or st.constraints.has_restraint_virial):
                st.W = virial = virial.clone()  # the engine's output stays untouched
                if st.constraints.has_bonds and getattr(st, "w_shake", None) is not None:  # this step's drift (not
                    virial.add_(st.w_shake)  # consumed: re-evaluations of the same step add it again to fresh W)
            st.constraints.forces(st, st.pos, st.forces, st.energy, virial=virial,
                                  **({"molecular": True} if self.molecular else {}))  # (domains= refuses it)

    def before_forces(self, st):
        """Pre-step components, half kick, drift (split around the ``MID`` components)."""
        half = 0.5 * st.dt
        if st.kt_schedule is not None:  # the target temperature of this step (a function of st.nstep alone)
            st.kt_schedule.apply(st)
        if st.constraints is not None:
            st.w_shake = None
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
