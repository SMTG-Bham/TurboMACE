"""Native biases on packed collective variables, evaluated with the force model."""

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import torch

from ..cv import CollectiveVariable


def _parameter(value, name):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim > 1 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite scalar or a nonempty vector")
    if name == "kappa" and (x < 0).any():
        raise ValueError("restraint stiffness must be nonnegative")
    return float(x) if x.ndim == 0 else tuple(x.tolist())


@dataclass
class Restraint:
    """A static harmonic bias. Each parameter is shared or follows the input structures."""

    cv: CollectiveVariable
    at: float | Sequence[float]
    kappa: float | Sequence[float]
    name: str = "cv"

    def __post_init__(self):
        self.at = _parameter(self.at, "at")
        self.kappa = _parameter(self.kappa, "kappa")

    def _bind(self, b):
        # Packed rows and random stream ids may differ from input indices.
        # Keep the original term intact for retries, splits and subsequent runs.
        term = copy(self)
        for name in ("at", "kappa"):
            values = getattr(self, name)
            if isinstance(values, tuple):
                packed = [values[it.index] for it in b.items]
                # A singleton (including a split tail) can use the original scalar path.
                setattr(term, name, packed[0] if len(packed) == 1 else b.pos.new_tensor(packed))
        return term

    def _parameters(self, s):
        # Direct potential() calls have no batch. MD already bound vectors on device.
        at = s.new_tensor(self.at) if isinstance(self.at, tuple) else self.at
        k = s.new_tensor(self.kappa) if isinstance(self.kappa, tuple) else self.kappa
        return at, k

    def potential(self, s, step):
        at, k = self._parameters(s)
        d = _displacement(self.cv, s, at)
        return k * 0.5 * d.square(), k * d


@dataclass
class Wall(Restraint):
    side: str = "upper"
    scale: float = 1.0
    exponent: int = 2

    def __post_init__(self):
        super().__post_init__()
        if (
            self.side not in ("lower", "upper")
            or self.scale <= 0
            or not np.isfinite(self.scale)
        ):
            raise ValueError(
                "wall needs an upper or lower side and a positive length scale"
            )
        if not isinstance(self.exponent, int) or self.exponent < 2:
            raise ValueError("wall exponent must be an integer of at least two")

    def potential(self, s, step):
        sign = 1 if self.side == "upper" else -1
        at, k = self._parameters(s)
        x = (sign * _displacement(self.cv, s, at) / self.scale).clamp_min(0)
        return k * x.pow(self.exponent), sign * k * self.exponent * x.pow(self.exponent - 1) / self.scale


@dataclass
class MovingRestraint:
    cv: CollectiveVariable
    steps: list
    at: list
    kappa: list
    name: str = "cv"

    def __post_init__(self):
        if (
            not len(self.steps)
            or len(self.steps) != len(self.at)
            or len(self.steps) != len(self.kappa)
            or any(int(v) != v or v < 0 for v in self.steps)
            or any(np.diff(self.steps) <= 0)
            or not np.isfinite([self.at, self.kappa]).all()
            or min(self.kappa) < 0
        ):
            raise ValueError(
                "moving restraints need increasing integer steps and finite centres and nonnegative stiffnesses"
            )

    def parameters(self, step):
        c, k = self.at[0], self.kappa[0]
        for i in range(1, len(self.steps)):
            a, b = self.steps[i - 1 : i + 1]
            fraction = (
                ((step - a) / (b - a)).clamp(0.0, 1.0)
                if torch.is_tensor(step)
                else min(1.0, max(0.0, (step - a) / (b - a)))
            )
            c = c + fraction * (self.at[i] - self.at[i - 1])
            k = k + fraction * (self.kappa[i] - self.kappa[i - 1])
        return c, k

    def protocol(self, s, step):
        # Use the same device arithmetic on eager steps and on graph replay.
        counter = step.to(s.dtype) if torch.is_tensor(step) else s.new_full((), step)
        return self.parameters(counter)

    def potential(self, s, step):
        c, k = self.protocol(s, step)
        d = _displacement(self.cv, s, c)
        return 0.5 * k * d.square(), k * d


def _displacement(cv, s, center):
    d = s - center
    return torch.remainder(d + torch.pi, 2 * torch.pi) - torch.pi if cv.periodic else d


class NativeBias:
    """Sum of named restraints and walls. Optional COLVAR paths follow the input structures."""

    def __init__(self, *terms, colvar=None):
        if not terms or not all(
            isinstance(term, (Restraint, MovingRestraint)) for term in terms
        ):
            raise ValueError("supply one or more native restraints or walls")
        self.terms = terms
        self.paths = (
            None
            if colvar is None
            else tuple(
                Path(p)
                for p in ([colvar] if isinstance(colvar, (str, Path)) else colvar)
            )
        )
        if self.paths and len({p.resolve() for p in self.paths}) != len(self.paths):
            raise ValueError("COLVAR paths must be distinct")
        self.fields = []
        self.state_tags = {"energy": "sys"}
        for term in terms:
            if not isinstance(term.cv, CollectiveVariable) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]*", term.name
            ):
                raise ValueError(
                    "each restraint needs a collective variable and a valid field name"
                )
            self.fields.append(term.name)
            self.state_tags[term.name] = "sys"
            if isinstance(term, MovingRestraint):
                self.fields.append(term.name + "_work")
                for suffix in ("_work", "_delta", "_center", "_kappa"):
                    self.state_tags[term.name + suffix] = "sys"
        if len(self.state_tags) != 1 + sum(
            5 if isinstance(t, MovingRestraint) else 1 for t in terms
        ):
            raise ValueError("bias field names must be distinct")

    def check_count(self, n):
        if self.paths is not None and len(self.paths) != n:
            raise ValueError("supply a distinct COLVAR path per structure")
        for term in self.terms:
            if isinstance(term, Restraint):
                for name in ("at", "kappa"):
                    values = getattr(term, name)
                    if isinstance(values, tuple) and len(values) != n:
                        raise ValueError(f"{term.name}.{name} needs one value per structure ({n})")

    def init_state(self, b):
        return {name: b.pos.new_zeros(b.S) for name in self.state_tags}

    def bind(self, b):
        pbc = np.stack([it.pbc for it in b.items])
        terms = []
        for term in self.terms:
            if isinstance(term, Restraint):
                term = term._bind(b)
            terms.append((term, term.cv.bind(b.offsets, b.cell, pbc)))
        return BoundBias(terms)


class BoundBias:
    def __init__(self, terms):
        self.terms = terms

    def energy(self, pos, cell, step):
        return sum(
            term.potential(evaluate(pos, cell)[0], step)[0]
            for term, evaluate in self.terms
        )

    def readout(self, b, energy, forces, strain):
        """Apply the current restraint without advancing the saved work protocol."""
        from copy import copy

        view = copy(b)
        state = {name: value.clone() for name, value in b.comp_state[-1].items()}
        view.comp_state = [*b.comp_state[:-1], state]
        self.apply(view, b.step, energy, forces, strain, initial=True)
        return state["energy"]

    def apply(self, b, step, energy, forces, strain, *, initial=False):
        """The buffers belong to this evaluation. Trial evaluations leave all work counters alone."""
        state = b.comp_state[-1]
        state["energy"].zero_()
        for term, evaluate in self.terms:
            val, grad, tensor = evaluate(b.pos, b.cell)
            if isinstance(term, MovingRestraint):
                center, k = term.protocol(val, step)
                d = _displacement(term.cv, val, center)
                derivative = k * d
                v = 0.5 * k * d.square()
            else:
                v, derivative = term.potential(val, step)
            name = term.name
            state[name].copy_(val)
            state["energy"].add_(v)
            energy.add_(v)
            forces.sub_(derivative[b.system, None] * grad)
            if strain is not None:
                strain.add_(
                    derivative[:, None, None] * (tensor + tensor.transpose(1, 2)) * 0.5
                )
            if isinstance(term, MovingRestraint):
                if not initial:
                    old_c, old_k, old_d = (
                        state[name + s] for s in ("_center", "_kappa", "_delta")
                    )
                    # Trapezoidal integral of the two protocol derivatives, -k*d and d^2/2.
                    state[name + "_work"].add_(
                        -0.5 * (k * d + old_k * old_d) * (center - old_c)
                        + 0.25 * (d.square() + old_d.square()) * (k - old_k)
                    )
                state[name + "_center"].copy_(center)
                state[name + "_kappa"].copy_(k)
                state[name + "_delta"].copy_(d)
