"""Target-temperature schedules for :class:`turbomace.md.MD` (#127).

``MD(...).run(structures, temperature=Ramp(300, 1500, steps=5000))`` moves every thermostat's target from 300 K to
1500 K: the target of step ``n`` (the step being taken, 1 for the first) is

    start + (end - start) * clamp((n - hold) / steps, 0, 1)

so it stays at ``start`` for the first ``hold`` steps, moves linearly over the next ``steps`` and stays at ``end``
afterwards. It is a function of the step number alone, so speculative chunks that undo and replay steps
(``TM_MD_SYNC``), CUDA step graphs (the step counter lives on the device), restarts from a checkpoint and the
domain-decomposed driver all see the same target at the same step. Initial Maxwell-Boltzmann velocities are drawn at
``start``. A constant ``temperature`` keeps today's arithmetic (no schedule is installed).

Components whose masses scale with the target (``NoseHooverChain``'s chain, the MTK barostats' cell and chain masses)
need a positive ``start`` and ``end``; the other thermostats accept 0 K. A single-device run starts the ramp at its
first step (a later call starts it again); a ``domains=`` run resumed from a checkpoint continues it when given the
same ``Ramp`` and the same total ``steps`` (the checkpoint does not store the schedule).
"""

from __future__ import annotations

import math
import numbers
import warnings
from typing import Optional

import numpy as np
import torch


def _real(v) -> bool:
    """A real scalar (Python or NumPy), not a bool."""
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _integer(v) -> bool:
    """An integral scalar (Python or NumPy int, or an integral float), not a bool."""
    return _real(v) and math.isfinite(float(v)) and float(v).is_integer()


class Ramp:
    """Linear target-temperature ramp from ``start`` to ``end`` K.

    Parameters
    ----------
    start, end : float
        Target temperatures in K at the start and at the end of the ramp (finite, non-negative).
    steps : int, optional
        Number of steps over which the target moves (positive). Default: the whole run (the ``steps`` of the call
        less ``hold``; at least 1).
    hold : int, optional
        Steps at ``start`` before the ramp begins (default 0).
    """

    _md_schedule = True  # MultiGPU and the drivers treat one schedule as one value shared by every structure

    def __init__(self, start: float, end: float, steps: Optional[int] = None, hold: int = 0):
        for name, v in (("start", start), ("end", end)):
            if not _real(v) or not math.isfinite(float(v)) or float(v) < 0:
                raise ValueError(f"Ramp {name} must be a finite, non-negative temperature in K")
        if steps is not None and (not _integer(steps) or int(steps) < 1):
            raise ValueError("Ramp steps must be a positive integer or None (the whole run)")
        if not _integer(hold) or int(hold) < 0:
            raise ValueError("Ramp hold must be a non-negative integer")
        self.start, self.end = float(start), float(end)
        self.steps = None if steps is None else int(steps)
        self.hold = int(hold)

    def __repr__(self):
        return f"Ramp(start={self.start}, end={self.end}, steps={self.steps}, hold={self.hold})"

    def resolved(self, run_steps: int):
        """``(start, end, hold, length)`` for a run of ``run_steps`` steps."""
        length = self.steps if self.steps is not None else max(int(run_steps) - self.hold, 1)
        return self.start, self.end, self.hold, length

    def at(self, n: int, run_steps: int) -> float:
        """Target temperature (K) of step ``n`` (1 for the first step) of a run of ``run_steps`` steps."""
        s, e, hold, length = self.resolved(run_steps)
        f = min(max((n - hold) / length, 0.0), 1.0)
        return e if f >= 1.0 else s + (e - s) * f


def is_schedule(value) -> bool:
    return getattr(value, "_md_schedule", False)


def resolve(temperature, n: int, run_steps: int):
    """Per structure ``(start, end, hold, length)`` (K, K, steps, steps) and whether any target moves.

    ``temperature`` is a float, a :class:`Ramp`, or one of either per structure. Constant structures get
    ``(T, T, 0, 1)``. Raises ``ValueError`` for a wrong length or invalid temperatures."""
    import numpy as np

    vals = [temperature] * n if (is_schedule(temperature) or np.ndim(temperature) == 0) else list(temperature)
    if len(vals) != n:
        raise ValueError("temperature must be one value or one per structure")
    out, ramps = [], False
    for v in vals:
        if is_schedule(v):
            s, e, hold, length = v.resolved(run_steps)
            ramps = ramps or s != e
            out.append((s, e, hold, length))
        else:
            t = float(v)
            if not math.isfinite(t) or t < 0:
                raise ValueError("temperature must be finite and non-negative")
            out.append((t, t, 0, 1))
    return out, ramps


def warn_unfollowed(ramps: bool, ensemble):
    """Warn when a target temperature moves but the ensemble has no thermostat to follow it (``NVE``, ``Contour``):
    only the logged ``target_temperature`` would change."""
    if ramps and getattr(ensemble, "thermostat", None) is None:
        warnings.warn(f"a temperature Ramp with {ensemble!r}, which has no thermostat: only the logged "
                      "target_temperature follows it", UserWarning, stacklevel=3)


def check_positive(st, name: str, why: str):
    """``ValueError`` unless every structure's target temperature is positive at the start and, under a
    :class:`Ramp`, at its end (a linear ramp between them stays positive): for components whose masses scale with
    ``kT``, which would reach 0 with the target."""
    ok = st.kt > 0
    sch = getattr(st, "kt_schedule", None)
    if sch is not None:
        ok = ok & (sch.kt0 > 0) & (sch.kt1 > 0)
    if not bool(ok.all()):
        tail = " (at the start and the end of a Ramp)" if sch is not None else ""
        raise ValueError(f"{name} needs a positive temperature for every structure{tail}{why}")


class KtSchedule:
    """The batch's per-system schedule on the device; :meth:`apply` writes the target ``kt`` of step ``st.nstep``
    into ``st.kt`` in place (so CUDA graphs that read ``st.kt`` see it; ``st.nstep`` may be a device counter)."""

    def __init__(self, kt0, kt1, hold, length, device, dtype=torch.float64):
        f64 = self.dtype = dtype  # (float32 for the Metal state, #391)
        self.kt0 = torch.as_tensor(kt0, dtype=f64, device=device)
        self.kt1 = torch.as_tensor(kt1, dtype=f64, device=device)
        self.hold = torch.as_tensor(hold, dtype=f64, device=device)
        self.length = torch.as_tensor(length, dtype=f64, device=device)

    def factor(self, nstep):
        # a host step number enters as a Python scalar (no host-to-device copy, so no sync per eager step); a device
        # counter (CUDA step graphs) as a tensor: the same float64 arithmetic either way
        n = nstep.to(self.dtype) if torch.is_tensor(nstep) else float(nstep)
        return torch.clamp((n - self.hold) / self.length, 0.0, 1.0)

    def apply(self, st):
        f = self.factor(st.nstep)
        # exactly end on the plateau (kt0 + (kt1 - kt0) * 1 can miss it by a rounding step), exactly start before
        st.kt.copy_(torch.where(f >= 1.0, self.kt1, self.kt0 + (self.kt1 - self.kt0) * f))

