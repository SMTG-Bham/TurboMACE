"""Thermal properties from mode energies. Energies are in eV and temperatures in K."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import units
from ._validation import number

# Bound the floating-point work arrays for a large phonon mesh or temperature sweep.
_BLOCK = 131072
_Value = float | np.ndarray


@dataclass(frozen=True)
class ThermoResult:
    """Harmonic thermodynamic quantities at one or more temperatures.

    Energies are in eV and include the potential energy and zero-point
    contribution. Entropy and constant-volume heat capacity are in eV/K.
    Scalar temperatures return scalars. Otherwise each thermal property
    has the temperature array's shape. ``mode_weight`` is the sum of
    retained weights. The three counts describe omitted zero modes,
    omitted unstable modes and positive energies raised to a floor.
    """

    temperature: _Value
    internal_energy: _Value
    entropy: _Value
    helmholtz_energy: _Value
    cv: _Value
    zero_point_energy: float
    mode_weight: float
    zero_modes: int
    imaginary_modes: int
    raised_modes: int


def _array(name, values):
    a = np.asarray(values)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return a.astype(float, copy=False)


def _spectrum(energies, weights, imaginary, zero_cutoff, raise_to):
    if imaginary not in ("raise", "ignore"):
        raise ValueError("imaginary must be 'raise' or 'ignore'")
    cutoff = number("zero_cutoff", zero_cutoff, positive=False, minimum=0.)
    floor = number("raise_to", raise_to, positive=False, minimum=0.)
    values = np.asarray(energies)
    if values.ndim != 1 or values.dtype.kind not in "iufc" or not np.isfinite(values).all():
        raise ValueError("energies must be a finite one-dimensional array in eV")
    weights = np.ones(len(values)) if weights is None else _array("weights", weights)
    if values.shape != weights.shape or (weights < 0).any():
        raise ValueError("provide one nonnegative weight per mode")
    used = weights > 0
    zero = (np.abs(values) <= cutoff) & used
    unstable = used & ~zero & ((values.real < 0) | (values.imag != 0))
    n_unstable = int(unstable.sum())
    if n_unstable and imaginary == "raise":
        raise ValueError(f"{n_unstable} imaginary modes exceed zero_cutoff. Check the structure and modes.")
    keep = used & ~zero & ~unstable
    eps = np.asarray(values.real[keep], dtype=float)
    raised = int((eps < floor).sum())
    if raised:
        np.maximum(eps, floor, out=eps)
    return eps, weights[keep], int(zero.sum()), n_unstable, raised


def _sum_modes(eps, weights, temperatures):
    """Sum thermal U, log partition term and Cv in units of kBT, kBT and kB."""
    result = np.zeros((3, temperatures.size))
    positive = np.flatnonzero(temperatures > 0)
    if not len(eps) or not len(positive):
        return result
    step = max(1, _BLOCK // len(eps))
    for i in range(0, len(positive), step):
        rows = positive[i:i + step]
        kt = (units.kB * temperatures[rows])[:, None]
        for j in range(0, len(eps), _BLOCK):
            modes = eps[None, j:j + _BLOCK]
            w = weights[j:j + _BLOCK]
            # exp(-x) vanishes beyond 746 in double precision. Avoid
            # forming exp(+x) and the indeterminate product infinity * 0.
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                x = np.minimum(modes / kt, 750.)
                q = np.exp(-x)
                den = -np.expm1(-x)
                # q can round to 1 for soft modes. For frozen modes
                # den can round to 1 instead. Keep the small argument.
                logden = np.where(x < np.log(2.), np.log(den), np.log1p(-q))
                b = np.divide(x, den, out=np.ones_like(x), where=den > 0)
                if (x == 0).any():
                    logden = np.where(x == 0, np.log(modes) - np.log(kt), logden)
                u = b * q
                result[0, rows] += np.einsum("ij,j->i", u, w)
                result[1, rows] += np.einsum("ij,j->i", logden, w)
                result[2, rows] += np.einsum("ij,ij,j->i", u, b, w)
    return result


def _value(a):
    return float(a) if np.ndim(a) == 0 else a


def _harmonic(energies, weights, temperature, potentialenergy, imaginary, zero_cutoff, raise_to):
    t = _array("temperature", temperature)
    if not t.size or np.any(t < 0):
        raise ValueError("temperature must contain nonnegative values in K")
    e0 = number("potentialenergy", potentialenergy, positive=False)
    eps, weights, zero, unstable, raised = _spectrum(energies, weights, imaginary, zero_cutoff, raise_to)
    zpe = float(.5 * np.dot(eps, weights))
    u, f, cv = _sum_modes(eps, weights, t.ravel()).reshape((3,) + t.shape)
    kt = units.kB * t
    return ThermoResult(_value(t.copy()), _value(e0 + zpe + kt * u), _value(units.kB * (u - f)),
                        _value(e0 + zpe + kt * f), _value(units.kB * cv), zpe, float(weights.sum()),
                        zero, unstable, raised)


def harmonic_thermo(energies, temperature, *, potentialenergy=0., imaginary="raise", zero_cutoff=0., raise_to=0.):
    """Sum independent harmonic oscillators at one temperature or across a grid.

    Parameters
    ----------
    energies : array-like
        One-dimensional mode energies in eV. Either negative real energies
        or imaginary frequencies indicate unstable modes.
    temperature : float or array-like
        Nonnegative temperature in K. At zero only the potential and
        zero-point energies remain.
    potentialenergy : float
        Static energy in eV.
    imaginary : {"raise", "ignore"}
        Reject instabilities by default. Explicitly ignoring them removes
        their contribution and records the count.
    zero_cutoff : float
        Omit all modes of absolute energy at or below this tolerance in eV.
        The default omits only exact zeros.
    raise_to : float
        Positive retained energies below this floor in eV are replaced by
        it for every property, including zero-point energy. Default zero.

    Returns
    -------
    ThermoResult
        Internal and Helmholtz energies, entropy, heat capacity and mode counts.
    """
    return _harmonic(energies, None, temperature, potentialenergy, imaginary, zero_cutoff, raise_to)
