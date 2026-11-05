"""The extension point of :func:`turbomace.md.md`: thermostats and barostats as components of an ensemble.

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
import math
from typing import Dict

_REGISTRY: Dict[str, type] = {}


class Stage(enum.Enum):
    """Where in the velocity-Verlet step a component acts (see the module docstring)."""

    PRE_STEP = "pre_step"
    AFTER_KICK = "after_kick"
    MID = "mid"
    POST_STEP = "post_step"


def positive(name: str, value) -> float:
    """``value`` as a float, or ``ValueError`` unless it is positive and finite."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return v


def finite(name: str, value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


class Component:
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

    def energy(self, state):
        """Energy of the component's extended variables (eV, a tensor ``(S,)``, one per system), or ``None``.

        Called at log steps with ``state.cstate`` set, after the step is complete. The drivers log
        ``conserved = potential + kinetic + sum of the components' energies``, which a deterministic extended
        system (Nose-Hoover chains) conserves; components without extended variables return ``None``."""
        return None

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: getattr(self, p) for p in self.params}}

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

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={getattr(self, p)!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


class Thermostat(Component):
    """Base of thermostats: control the kinetic energy at the target temperature ``state.kt`` (eV, per system)."""

    kind = "thermostat"


class Barostat(Component):
    """Base of barostats: control the pressure by changing the cell (``state.set_cell``)."""

    kind = "barostat"
    needs_virial = True
    varies_cell = True
