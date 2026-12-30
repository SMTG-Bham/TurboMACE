"""The extension point of :class:`turbomace.md.MD`: thermostats and barostats as components of an ensemble.

The driver runs one velocity-Verlet skeleton per step and calls every component of the ensemble at the named
stages it declares (:class:`Stage`), in the order thermostat, barostat (at ``PRE_STEP`` the reverse order, barostat,
thermostat, so that a pair of components acting at ``PRE_STEP`` and ``POST_STEP`` composes into a symmetric,
time-reversible splitting):

1. ``PRE_STEP``: before the first half kick;
2. half kick ``v += (dt/2) f/m``;
3. ``AFTER_KICK``;
4. drift ``x += dt v``, split into two half drifts with ``MID`` between them when any component acts there
   (the O step of BAOAB Langevin dynamics);
5. force evaluation (with the virial ``W`` when a component asks for it, :attr:`Component.needs_virial`);
6. half kick;
7. ``POST_STEP``: after the second half kick (stochastic velocity rescaling, cell rescaling). Components with
   :attr:`Component.inner` act here before the others (barostat, then thermostat), so that a deterministic
   barostat's step is the mirror image of its ``PRE_STEP`` (the thermostat outermost, as in the Trotter
   factorisations of Tuckerman et al., J. Phys. A 39, 5629 (2006)).

A component may move the cell (``state.set_cell``) at any stage; positions are moved by the component.

A component never sees the batching or the domain decomposition: it acts on an :class:`turbomace.md.stepper.MDState`
(per-atom tensors of this process, per-system tensors of the batch, and :meth:`~turbomace.md.stepper.MDState.sum`,
which sums per-atom values over the atoms of each system on every process). A new method is one subclass of
:class:`Thermostat` or :class:`Barostat` with ``stages`` and ``apply``; neither driver changes.

Components are configuration only: ``apply`` keeps nothing on ``self`` (one object may drive several runs at once,
as :class:`turbomace.MultiGPU` does). Per-system state lives in the run (``state_tags`` / :meth:`Component.init_state`,
the same layout tags as the relax optimisers), so batch requeueing and checkpoints carry it.
"""

from __future__ import annotations

import enum
from typing import Dict

import torch

from .._validation import Params, finite, positive  # noqa: F401 - the components import finite, positive from here

_REGISTRY: Dict[str, type] = {}


class Stage(enum.Enum):
    """Where in the velocity-Verlet step a component acts (see the module docstring)."""

    PRE_STEP = "pre_step"
    AFTER_KICK = "after_kick"
    MID = "mid"
    POST_STEP = "post_step"


class Component(Params):
    """Base of thermostats and barostats.

    Subclasses set

    * ``stages``: the :class:`Stage` values at which :meth:`apply` is called;
    * ``params``: the constructor's argument names, which are also attributes (for ``repr``, ``to_dict`` and
      ``from_dict``);
    * ``needs_virial``: whether ``apply`` reads the virial ``state.W`` (evaluated every step then);
    * ``varies_cell``: whether the component changes the cell (the neighbour list then keeps integer images);
    * ``inner``: act before the other components at ``POST_STEP`` (default ``False``: in ensemble order,
      thermostat then barostat);
    * ``state_tags``: per-run state, ``{name: "sys" | "atom" | "step"}`` (first dimension systems or atoms), created
      by :meth:`init_state` and found in ``state.comp_state[k]`` (``k`` the component's index in the ensemble).
      ``"step"`` is per-atom scratch that lives only inside one step (written at one stage, read at a later stage
      of the same step, such as the velocity correction of :class:`turbomace.md.GJF`): it moves with atoms that
      migrate between domains during the step, but checkpoints and requeued batches do not keep it (requeues and
      checkpoints happen between steps; :meth:`init_state` makes it again).

    and may override :meth:`energy` when the method has an extended-system energy (a Nose-Hoover chain's bath
    energy, for example), which the drivers add to the logged ``conserved`` quantity.

    Subclasses are registered by class name, so :func:`turbomace.md.ensemble_from_dict` restores them (from a
    checkpoint, for example) once their module is imported.
    """

    kind = "component"
    stages: tuple = ()
    params: tuple = ()
    needs_virial = False
    varies_cell = False
    inner = False
    graph_safe = False  # apply() is pure device work (no host reads, no state beyond torch ops): may be CUDA-graphed
    evaluates = False  # apply() calls state.trial_energy / state.request_forces (the driver then syncs every step)
    mps_state = False  # runs on the float32 state of a Metal model on mps (others keep the float64 host state)
    state_tags: dict = {}

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        _REGISTRY[cls.__name__] = cls

    def init_state(self, state) -> dict:
        """Initial per-run state of a new batch (tensors with the layout of ``state_tags``)."""
        return {}

    def apply(self, state, stage: Stage) -> None:
        """Act on ``state`` (in place) at ``stage``."""
        raise NotImplementedError

    def moves_cell(self, state, stage: Stage) -> bool:
        """Whether :meth:`apply` moves the cell at ``stage`` of this step, for the constraints that follow the cell.
        ``False`` saves them a comparison of the cells, which waits for the device."""
        return self.varies_cell

    def energy(self, state):
        """Energy of the component's extended variables (eV, a tensor ``(S,)``, one per system), or ``None``.

        Called at log steps with ``state.cstate`` set, after the step is complete. The drivers log
        ``conserved = potential + kinetic + sum of the components' energies``, which a deterministic extended
        system (Nose-Hoover chains) conserves. Stochastic thermostats can return the accumulated heat
        they have removed. Components with no contribution return ``None``."""
        return None

    @classmethod
    def from_dict(cls, d: dict):
        d = dict(d)
        name = d.pop("type", cls.__name__)
        target = _REGISTRY.get(name)
        if target is None:
            raise ValueError(f"unknown {cls.kind} {name!r} (is the module that defines it imported?)")
        if not issubclass(target, cls):
            raise ValueError(f"{name} is not a {cls.kind}")
        return target(**d)


class Thermostat(Component):
    """Base of thermostats: control the kinetic energy at the target temperature ``state.kt`` (eV, per system)."""

    kind = "thermostat"


class RestartableBath:
    """A single-device, counter-driven NVT bath with per-walker state in ASE endpoint atoms."""

    def restart_field_pending(self, field, step):
        """Whether every entry is an unmeasured NaN at this endpoint."""
        return False

    def restart_record(self, item, timestep, seed, fix_com):
        return dict(thermostat=self.to_dict(), timestep=timestep, seed=seed, structure_id=item.sid,
                    step=item.steps_done, kt=item.kt, fix_com=bool(fix_com), numbers=item.numbers.copy(),
                    masses=item.masses.copy(), positions=item.positions.copy(),
                    velocities=item.velocities.copy(), bath=item.comp_state[0])

    def _matches_bath(self, saved):
        return saved == self.to_dict()

    def restore(self, item, atoms, timestep, seed, fix_com):
        import numpy as np

        record = atoms.info.get(self.restart_key)
        name = type(self).__name__
        if (not isinstance(record, dict) or not self._matches_bath(record.get("thermostat"))
                or (record.get("step"), record.get("timestep"), record.get("seed"), record.get("structure_id"),
                    record.get("kt")) != (item.steps_done, timestep, seed, item.sid, item.kt)
                or record.get("fix_com") != bool(fix_com) or not np.array_equal(record.get("positions"), item.positions)
                or not np.array_equal(record.get("numbers"), item.numbers)
                or not np.array_equal(record.get("masses"), item.masses)):
            raise ValueError(f"{name} continuation needs matching saved bath, step, timestep, seed, structure id, "
                             "masses and temperature in the input atoms")
        data = record.get("bath")
        if not isinstance(data, dict) or set(data) != set(self.state_tags):
            raise ValueError(f"incomplete {name} checkpoint state")
        for field in self.state_tags:
            shape = self.restart_shape(field, len(atoms))
            pending = self.restart_field_pending(field, item.steps_done)
            check = np.isnan if pending else np.isfinite
            if np.shape(data[field]) != shape or not check(data[field]).all():
                expected = "all NaN" if pending else "finite"
                raise ValueError(f"{name} checkpoint {field} must be {expected} with shape {shape}")
        velocity = np.asarray(record.get("velocities"))
        if velocity.shape != (len(atoms), 3) or not np.array_equal(atoms.get_momenta(), velocity * item.masses[:, None]):
            raise ValueError(f"{name} continuation needs the saved endpoint momenta")
        # ASE stores m*v. Retain v itself to avoid a roundoff on restart.
        item.velocities = velocity.copy()
        item.comp_state = [data]


class Barostat(Component):
    """Base of barostats: control the pressure by changing the cell (``state.set_cell``)."""

    kind = "barostat"
    needs_virial = True
    varies_cell = True
    molecular = False  # True: the bonded clusters (rigid molecules) scale as wholes, see :meth:`_set_molecular`

    # ---- molecular scaling (``molecular=True``): the time-stepping barostats scale the centres of mass of the
    # clusters that bond or internal-coordinate constraints hold rigid, and the pressure is the molecular one (the
    # virial of the molecules' forces and the kinetic energy of their centres of mass). Off (the default), nothing here
    # is used and the barostat's atomic scaling and its output are those of earlier versions.
    def _set_molecular(self, molecular):
        if not isinstance(molecular, bool):
            raise ValueError(f"molecular must be True or False, got {molecular!r}")
        self.molecular = molecular

    def to_dict(self):
        d = super().to_dict()
        if self.molecular:  # only when set, so earlier serialised ensembles and their repr are unchanged
            d["molecular"] = True
        return d

    def __repr__(self):
        r = super().__repr__()
        return r[:-1] + ", molecular=True)" if self.molecular else r

    def _check_molecular(self, st):
        """``molecular=True`` needs bonded clusters to scale (bond-length or internal-coordinate constraints)."""
        if self.molecular and (st.constraints is None or not st.constraints.has_bonds):
            raise ValueError(f"{type(self).__name__}(molecular=True) needs bond-length or internal-coordinate "
                             "constraints (FixBondLengths, FixInternals) that hold the molecules rigid: without them "
                             "every atom scales on its own")

    def _kinetic(self, st):
        return st.kinetic_molecular() if self.molecular else st.kinetic()

    def _kinetic_tensor(self, st):
        return st.kinetic_tensor_molecular() if self.molecular else st.kinetic_tensor()

    def _dof(self, st):
        """The degrees of freedom of the particles the barostat scales: the structure's, or with molecular scaling
        those of the centres (three per centre less the removed translations)."""
        return st.constraints.molecular_dof(st, st.dof) if self.molecular else st.dof

    def _move(self, st, pos_matrix):
        """The positions after the deformation ``x <- x M`` (``M`` per system ``(S, 3, 3)``), the clusters' centres of
        mass scaled and their atoms carried rigidly with molecular scaling. Returns a new tensor."""
        if self.molecular:
            return st.constraints.scale_molecules(st, st.pos, st.mass, pos_matrix)
        return torch.einsum("ni,nij->nj", st.pos, pos_matrix[st.system])

    def _scale_velocity(self, st, mat):
        """``v <- v M^{-1}``-type velocity change by ``mat`` per system ``(S, 3, 3)`` (row vectors): the atoms' own
        velocities, or with molecular scaling only the centre-of-mass velocity of each cluster is multiplied (internal
        motion is not)."""
        if self.molecular:
            eye = torch.eye(3, dtype=mat.dtype, device=mat.device)
            veff = st.centre_velocities()
            st.vel.add_(torch.einsum("ni,nij->nj", veff, (mat - eye)[st.system]))
        else:
            st.vel.copy_(torch.einsum("ni,nij->nj", st.vel, mat[st.system]))
