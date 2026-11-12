"""Target-temperature schedules for :class:`turbomace.md.MD` (#127).

``MD(...).run(structures, temperature=Ramp(300, 1500, steps=5000))`` moves every thermostat's target from 300 K to
1500 K: the target of step ``n`` (the step being taken, 1 for the first) is

    start + (end - start) * clamp((n - hold) / steps, 0, 1)

so it stays at ``start`` for the first ``hold`` steps, moves linearly over the next ``steps`` and stays at ``end``
afterwards. It is a function of the step number alone, so speculative chunks that undo and replay steps
(``TM_MD_SYNC``), CUDA step graphs (the step counter lives on the device), restarts from a checkpoint and the
domain-decomposed driver all see the same target at the same step. Initial Maxwell-Boltzmann velocities are drawn at
``start``. A constant ``temperature`` keeps today's arithmetic (no schedule is installed).
"""

from __future__ import annotations

import math
from typing import Optional

import torch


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
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0:
                raise ValueError(f"Ramp {name} must be a finite, non-negative temperature in K")
        if steps is not None and (int(steps) != steps or int(steps) < 1):
            raise ValueError("Ramp steps must be a positive integer or None (the whole run)")
        if int(hold) != hold or int(hold) < 0:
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
        return s + (e - s) * f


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


class KtSchedule:
    """The batch's per-system schedule on the device; :meth:`apply` writes the target ``kt`` of step ``st.nstep``
    into ``st.kt`` in place (so CUDA graphs that read ``st.kt`` see it; ``st.nstep`` may be a device counter)."""

    def __init__(self, kt0, kt1, hold, length, device):
        f64 = torch.float64
        self.kt0 = torch.as_tensor(kt0, dtype=f64, device=device)
        self.kt1 = torch.as_tensor(kt1, dtype=f64, device=device)
        self.hold = torch.as_tensor(hold, dtype=f64, device=device)
        self.length = torch.as_tensor(length, dtype=f64, device=device)

    def factor(self, nstep):
        n = nstep.to(torch.float64) if torch.is_tensor(nstep) else torch.tensor(float(nstep), dtype=torch.float64,
                                                                                device=self.kt0.device)
        return torch.clamp((n - self.hold) / self.length, 0.0, 1.0)

    def apply(self, st):
        st.kt.copy_(self.kt0 + (self.kt1 - self.kt0) * self.factor(st.nstep))

