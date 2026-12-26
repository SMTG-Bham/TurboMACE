"""First-order discretisation error of stationary observables from MD and PIMD logs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import units
from ._validation import count, number


@dataclass(frozen=True)
class TimestepError:
    """An observable and its estimated timestep bias, both in the observable's units.

    Attributes
    ----------
    mean, error : float or numpy.ndarray
        Sample mean on the paired rows and its block standard error.
    shift, shift_error : float or numpy.ndarray
        Estimated finite-step mean minus the zero-step limit and its block standard error.
    window : float
        Actual time between the paired rows (fs), rounded up to the log spacing.
    """

    mean: float | np.ndarray
    error: float | np.ndarray
    shift: float | np.ndarray
    shift_error: float | np.ndarray
    window: float


def _log_scales(log, timestep, temperature, beads, ensemble):
    names = log.dtype.names
    if log.ndim != 1 or not names or not {"step", "conserved"}.issubset(names) or len(log) < 3:
        raise ValueError("expected a structured MD or PIMD log with step, conserved and at least three rows")
    stride = np.diff(log["step"])
    # A run ending between two regular log steps records a short last interval.
    if stride[0] <= 0 or np.any(stride[:-1] != stride[0]) or not 0 < stride[-1] <= stride[0]:
        raise ValueError("expected strictly increasing, equally spaced log steps")
    n = len(log) - int(stride[-1] < stride[0])
    if "time" in names:
        spacing = np.diff(log["time"][:n])
        dt = number("timestep", spacing[0] / stride[0] if timestep is None else timestep)
        if not np.allclose(spacing, dt * stride[0], atol=0., rtol=1e-7):
            raise ValueError("timestep does not match the log times")
    else:
        dt = number("timestep", timestep)
    if "target_temperature" in names:
        target = log["target_temperature"]
        if temperature is None:
            temperature = target[0]
        if not np.allclose(target, number("temperature", temperature), atol=0., rtol=1e-6):
            raise ValueError("the log must have a constant target temperature matching temperature")
    kt = units.kB * number("temperature", temperature)
    if "kinetic_cv" in names and beads is None:
        raise ValueError("supply the number of beads for a PIMD log")
    p = 1 if beads is None else count("beads", beads)
    if "kinetic" in names and "energy" in names:
        if p != 1:
            raise ValueError("a classical MD log needs beads=1")
        mechanical = log["energy"] + log["kinetic"]
        if "bias" in names:
            mechanical += log["bias"]
        if np.array_equal(mechanical, log["conserved"]):
            raise ValueError("the MD log omits bath heat, use a thermostat with track_heat=True")
    if "volume" in names:
        volume = log["volume"]
        if np.isfinite(volume).any() and not np.allclose(volume, volume[0], rtol=1e-12, atol=0.):
            from .md import GJF, LangevinPiston, NPT

            if ("kinetic" not in names or not isinstance(ensemble, NPT)
                    or not isinstance(ensemble.thermostat, GJF) or not ensemble.thermostat.track_heat
                    or not isinstance(ensemble.barostat, LangevinPiston) or not ensemble.barostat.track_heat):
                raise ValueError("a variable volume requires the GJF and LangevinPiston ensemble with "
                                 "track_heat=True on both components")
            if not np.isfinite(volume).all() or (volume <= 0).any():
                raise ValueError("the volume must be positive and finite")
    return n, dt * stride[0], kt * p


def timestep_error(log, *, timestep=None, temperature=None, beads=None, friction=None, window=None,
                   blocks=8, observables=None, ensemble=None):
    """Estimate timestep shifts and their uncertainty from a stationary run.

    For each observable f, compute its covariance with the increase in the heat-inclusive
    conserved energy over the preceding window, divided by kT (P kT with P beads).
    This is a first-order diagnostic based on the shadow work of Sivak, Chodera and Crooks
    (Phys. Rev. X 3, 011007, 2013). Check stability against longer windows and smaller steps.
    Large shifts can be nonlinear. Use equilibrium data without ramps, exchange or moving biases.

    Parameters
    ----------
    log : numpy.ndarray
        One walker's structured log after equilibration. MD needs heat tracking, PIMD already
        includes heat. A shorter final interval is dropped.
    timestep : float, optional
        Integrator step in fs. Required for MD, inferred from PIMD log times.
    temperature : float, optional
        Target in K. Required for PIMD, inferred from MD's target temperature.
    beads : int, optional
        Ring size, required for PIMD. Defaults to one for MD.
    friction : float, optional
        Velocity relaxation rate in 1/fs. Sets a default window of two relaxation times.
    window : float, optional
        Minimum lag in fs. Overrides the friction estimate. Supply this or friction.
    blocks : int, optional
        Number of contiguous blocks for both standard errors (default eight).
        Each block must span at least two windows and should be much longer than the memory time.
    observables : mapping, optional
        Names and arrays with one value per log row, for example a bond length.
        By default use all finite floating-point observables except time, target and conserved energy.
    ensemble : turbomace.md.NPT, optional
        For a changing volume, supply the actual ensemble used to record the log. Only G-JF with
        a Langevin piston and heat tracking on both components is supported. Include the piston
        relaxation in the window.

    Returns
    -------
    dict
        One :class:`~turbomace.md.TimestepError` per observable. Tensor columns are treated component by component.
    """
    log = np.asarray(log)
    n, spacing, scale = _log_scales(log, timestep, temperature, beads, ensemble)
    if window is None:
        window = 2 / number("friction", friction)
    samples = number("window", window) / spacing
    # Do not add a spurious row at an integer multiple of an inexact decimal timestep.
    lag = max(1, round(samples) if math.isclose(samples, round(samples), rel_tol=1e-10) else math.ceil(samples))
    blocks = count("blocks", blocks)
    if blocks < 2 or n - lag < 2 * blocks * lag:
        raise ValueError("need at least two blocks with two windows each after the first lag")
    energy = log["conserved"][:n]
    if not np.isfinite(energy).all():
        raise ValueError("conserved energy must be finite")
    work = (energy[lag:] - energy[:-lag]) / scale
    work -= work.mean()
    if observables is None:
        exclude = {"time", "step", "target_temperature", "conserved"}
        observables = {name: log[name] for name in log.dtype.names if name not in exclude
                       and log[name].dtype.kind == "f" and np.isfinite(log[name][:n]).all()}

    def error(x):
        averages = [chunk.mean(axis=0) for chunk in np.array_split(x, blocks)]
        return np.std(averages, axis=0, ddof=1) / math.sqrt(blocks)

    out = {}
    for name, values in observables.items():
        x = np.asarray(values, dtype=np.float64)
        if not x.ndim or len(x) != len(log) or not np.isfinite(x[:n]).all():
            raise ValueError(f"{name} must have one finite value per log row")
        x = x[lag:n]
        mean = x.mean(axis=0)
        products = (x - mean) * work.reshape((-1,) + (1,) * (x.ndim - 1))
        out[name] = TimestepError(mean, error(x), products.mean(axis=0), error(products), lag * spacing)
    return out
