"""Argument checks shared by the public constructors and drivers.

The modules keep their own policies (whether booleans count as numbers, the bounds, the wording of the error); the
helpers here take those as arguments, so every module raises the messages it always has. :func:`plain` is the reverse
direction: the plain-Python form of a checked parameter, for ``repr`` and ``to_dict``; :class:`Params` derives
``to_dict``, ``repr``, equality and the hash of a configuration object from its parameter names.
"""

import math
import numbers

import numpy as np


def as_float(name, value):
    """Convert a named scalar, normalizing conversion failures to the public argument error."""
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None


def finite(name, value, bool_error=None, error="finite"):
    """``value`` as a float, or ``ValueError`` (``"{name} must be {error}, got ..."``) unless it is finite.

    Booleans count as 0 and 1 unless ``bool_error`` is given; they are then rejected with
    ``"{name} must be {bool_error}, got ..."``.
    """
    v = as_float(name, value)
    if bool_error is not None and isinstance(value, bool):
        raise ValueError(f"{name} must be {bool_error}, got {value!r}")
    if not math.isfinite(v):
        raise ValueError(f"{name} must be {error}, got {value!r}")
    return v


def positive(name, value) -> float:
    """``value`` as a float, or ``ValueError`` unless it is positive and finite (booleans count as 0 and 1)."""
    v = as_float(name, value)
    if not (math.isfinite(v) and v > 0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return v


def number(name, value, positive=True, integer=False, minimum=None, maximum=None, open_max=False,
           bool_error="a number", error="finite"):
    """``value`` as a float (int with ``integer``), or ``ValueError`` unless it is finite and in range.

    Booleans are rejected; ``bool_error`` and ``error`` word the errors for a boolean and a non-finite value (see
    :func:`finite`). ``maximum`` is inclusive unless ``open_max``.
    """
    v = finite(name, value, bool_error, error)
    if integer:
        if int(v) != v:
            raise ValueError(f"{name} must be an integer, got {value!r}")
        v = int(v)
    if positive and not v > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    if minimum is not None and v < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    if maximum is not None and (v >= maximum if open_max else v > maximum):
        raise ValueError(f"{name} must be {'below' if open_max else 'at most'} {maximum}, got {value!r}")
    return v


def random_seed(value):
    """Keep every entropy bit when passing an integer to NumPy's SeedSequence."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f"seed must be a nonnegative integer, got {value!r}")
    return int(value)


def count(name, value, allowed=None, types=numbers.Integral):
    """``value`` as an int, or ``ValueError`` unless it is a positive integer (in ``allowed`` when given).

    ``types``: the integer types accepted (``isinstance``; booleans are always rejected). The default takes any
    integral scalar, NumPy's included; modules that accept Python ``int`` only pass ``types=int``.
    """
    if isinstance(value, bool) or not isinstance(value, types) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if allowed is not None and value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(map(str, allowed))}, got {value!r}")
    return int(value)


def real(v) -> bool:
    """A real scalar (Python or NumPy), not a bool."""
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def integral(v) -> bool:
    """An integral scalar (Python or NumPy int, or an integral float), not a bool."""
    return real(v) and math.isfinite(float(v)) and float(v).is_integer()


class Params:
    """Mixin of configuration objects described by their constructor arguments: ``params`` names them (each is
    also an attribute), and ``to_dict``, ``repr``, equality and the hash follow from it. Used by the MD components
    (:class:`turbomace.md.component.Component`) and :class:`turbomace.pimd.PILE`."""

    params: tuple = ()

    def to_dict(self) -> dict:
        return {"type": type(self).__name__, **{p: getattr(self, p) for p in self.params}}

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(f'{p}={getattr(self, p)!r}' for p in self.params)})"

    def __eq__(self, other):
        return type(self) is type(other) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(repr(self))


def plain(v):
    """The plain-Python form of a parameter: tuples (recursively) and arrays as lists, anything else as it is."""
    if isinstance(v, tuple):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
