"""Centroid quantum transition-state isotope effects by scaled-coordinate FEP of umbrella windows (#536)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .. import units
from .._validation import number
from .analysis import _logsumexp, _overlap_groups, harmonic_bias, mbar, overlap_matrix, read_colvar
from .statistics import statistical_inefficiency
from .umbrella import UmbrellaWindows

_ARCHIVE = "isotope_windows.npz"
_PENDING = "isotope_windows.pending"


def _begin_update(windows, steps, isotope):
    """Mark the previous snapshot stale before an extension or a replacement isotope calculation."""
    archive = windows.run_dir / _ARCHIVE
    if isotope is None:
        if not archive.exists():
            return
        with np.load(archive, allow_pickle=False) as saved:
            if steps <= int(saved["completed_step"]):
                return
        reason = "sampling extended without isotope_masses"
    else:
        cv, _, target, _ = isotope
        reason = f"pending isotope masses {target.tolist()} on {cv!r}"
    (windows.run_dir / _PENDING).write_text(f"through step {steps}: {reason}")



def _prepare_isotopes(windows, structures, model, beads, masses, cv, options):
    from ..model import resolve_potential
    from ..multi_gpu import MultiGPU
    from .cv import CentroidCV
    from .driver import _exchange_inputs, _per_structure_masses
    from .forces import resolve_contraction
    from .gle import require_canonical
    from .isotopes import _bead_observables
    from .plumed import parse_input
    from .state import check_mass_elements, resolve_masses

    actions = parse_input(windows.template)
    restraints = [keys for name, _, keys, _, _ in actions if name == "RESTRAINT"]
    unit_lines = [keys for name, _, keys, _, _ in actions if name == "UNITS"]
    if (len(restraints) != 1 or restraints[0].get("ARG") != windows.cv or restraints[0].get("AT") != "AT"
            or restraints[0].get("KAPPA") != "KAPPA" or float(restraints[0].get("SLOPE", 0)) != 0):
        raise ValueError("isotope MBAR requires exactly one harmonic restraint on the printed CV")
    if len(unit_lines) != 1 or any(unit_lines[0].get(k, "").lower() != v for k, v in
                                   (("LENGTH", "a"), ("ENERGY", "ev"), ("TIME", "fs"))):
        raise ValueError("isotope MBAR requires PLUMED units LENGTH=A ENERGY=eV TIME=fs")
    cv = windows._proton_transfer_cv() if cv is None else cv
    if not isinstance(cv, CentroidCV):
        raise TypeError("isotope_cv must be a CartesianCV or DistanceCV")
    require_canonical(options.get("thermostat"), "umbrella isotope perturbation")
    if options.get("path_integral", "trotter") not in ("trotter", "eco"):
        raise ValueError("umbrella isotope perturbation needs Trotter or Eco paths")
    if any(options.get(k) is not None for k in ("barostat", "freeze_centroid", "constrain_centroid")):
        raise ValueError("umbrella isotope perturbation needs unconstrained, fixed-cell paths")
    if not options.get("beads_in_trajectory", True):
        raise ValueError("umbrella isotope perturbation needs beads_in_trajectory=True")
    options["beads_in_trajectory"] = True
    interval = options.setdefault("trajectory_interval", windows.stride)
    if interval <= 0 or interval % windows.stride:
        raise ValueError("isotope trajectory_interval must be a positive multiple of the COLVAR stride")
    source = structures[0]
    cv.check(len(source))
    if isinstance(masses, dict):
        check_mass_elements(masses, structures)
    initial = _per_structure_masses(options.get("masses"), structures, False)
    m0 = resolve_masses(source, initial[0])
    target = source.copy()
    target.set_masses(m0)
    m1 = resolve_masses(target, masses)
    tm = resolve_potential(model.models[0] if isinstance(model, MultiGPU) else model, "umbrella isotope perturbation",
                           needs=(("compute_torch", "engine"),))
    correction = resolve_contraction(tm, options.get("contraction"), beads)
    models = (("base", tm), ("full", correction[0] if correction else None))
    ref = _exchange_inputs(models, source)
    for atoms, light in zip(structures, initial):
        if atoms.constraints or atoms.pbc.any():
            raise ValueError("umbrella isotope effects require isolated unconstrained molecules")
        if (not np.array_equal(atoms.numbers, source.numbers) or not np.array_equal(resolve_masses(atoms, light), m0)
                or not np.array_equal(atoms.cell.array, source.cell.array) or _exchange_inputs(models, atoms) != ref):
            raise ValueError("isotope windows must have the same species, masses, cell and model inputs")
    evaluate = partial(_bead_observables, tm, source, options.get("max_atoms"), correction)
    return cv, m0, m1, evaluate


def _save_isotopes(windows, results, cv, m0, m1, evaluate, temperature, timestep):
    if any(r.failed for r in results):
        raise ValueError("an isotope umbrella walker failed; a complete set of windows is required")
    steps = results[0].trajectory_steps
    scale = np.sqrt(m0 / m1)[None, None, :, None]
    frames = []
    for k, r in enumerate(results):
        if not np.array_equal(r.trajectory_steps, steps):
            raise ValueError("isotope windows require aligned saved steps")
        col = read_colvar(windows.colvar(k))
        times = steps * timestep
        # PLUMED prints time in decimal text. Match by integer MD step and verify the units.
        recorded = np.rint(col["time"] / timestep).astype(np.int64)
        row = np.searchsorted(recorded, steps)
        if (np.any(np.diff(recorded) <= 0) or np.any(row == len(col)) or not np.array_equal(recorded[row], steps)
                or not np.allclose(col["time"][row], times, rtol=0, atol=6e-7)):
            raise ValueError("saved isotope frames need matching COLVAR times in fs")
        blocks = []
        for start in range(0, len(steps), 128):
            q = r.trajectory[start:start + 128]
            centre = q.mean(axis=1)
            x = cv.value(centre)
            if not np.allclose(x, col[windows.cv][row[start:start + len(x)]], atol=6e-6, rtol=1e-7):
                raise ValueError("isotope_cv differs from the restrained COLVAR coordinate at the saved frames")
            dv = np.zeros(len(q))
            if q.shape[1] > 1 and np.any(m0 != m1):
                scaled = centre[:, None] + scale * (q - centre[:, None])
                dv = (evaluate(scaled)[0] - evaluate(q)[0]).mean(axis=1)
            blocks.append(np.column_stack((x, dv, np.sqrt(cv.metric(centre, m0)), np.sqrt(cv.metric(centre, m1)))))
        frames.append(np.concatenate(blocks))
    frames = np.asarray(frames)
    if not np.isfinite(frames).all():
        raise ValueError("non-finite isotope perturbation, CV or flux metric")
    # Replace the complete analysis snapshot together, including on extension of a checkpointed run.
    path = windows.run_dir / _ARCHIVE
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            np.savez(tmp, frames=frames, times=times, temperature=temperature, centres=windows.centres,
                     kappa=windows.kappa, m0=m0, m1=m1, cv=json.dumps(cv.to_dict()), completed_step=results[0].steps,
                     exchange=bool(results[0].config.get("exchange")))
        os.replace(tmp.name, path)
        (windows.run_dir / _PENDING).unlink(missing_ok=True)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@dataclass
class UmbrellaIsotopeEffect:
    """Two centroid PMFs (eV, zero at the dividing bin), paired bootstrap errors and bound-reactant QTST KIE.

    ``barrier_shift`` (eV) is the heavy minus light activation free energy relative to the integrated
    reactant basin. ``prefactor`` is the ratio of the surface averages of the square-root mass metric.
    ``heavy_effective_samples`` is the Kish count of unbiased, heavy-isotope weights in each bin, before
    autocorrelation adjustment. ``block_lengths`` gives the resampling block length in frames for every window.
    ``bootstrap_disconnected`` counts the draws out of ``bootstrap_draws`` that lost window overlap.
    Any such draw leaves the global profile and rate uncertainties undefined (NaN).
    """

    grid: np.ndarray
    light_pmf: np.ndarray
    heavy_pmf: np.ndarray
    light_error: np.ndarray
    heavy_error: np.ndarray
    ratio: float
    error: float
    barrier_shift: float
    prefactor: float
    overlap: np.ndarray
    heavy_effective_samples: np.ndarray
    block_lengths: np.ndarray
    m0: np.ndarray
    m1: np.ndarray
    last_time: float
    bootstrap_draws: int = 0
    bootstrap_disconnected: int = 0


def _profiles(frames, bias, kt, edges, barrier, left):
    """Fit both isotopes on these frames, returning None if the windows lack a shared normalization."""
    x, dv, z0, z1 = frames.reshape(-1, 4).T
    counts = np.full(len(frames), frames.shape[1])
    reduced = bias(x) / kt
    f, logw = mbar(reduced, counts)
    overlap = overlap_matrix(reduced, counts, f)
    if len(_overlap_groups(overlap)) > 1:
        return None
    # Bin convention follows numpy.histogram, including the right edge of the final bin.
    bins = np.searchsorted(edges, x, side="right") - 1
    bins[x == edges[-1]] = len(edges) - 2
    surface_bin = np.searchsorted(edges, barrier, side="right") - 1
    surface = bins == surface_bin
    basin = ((x >= edges[0]) & (x < barrier)) if left else ((x > barrier) & (x <= edges[-1]))
    profiles = []
    fluxes, activations = [], []
    ess = np.zeros(len(edges) - 1)
    for w, metric in ((logw, z0), (logw - dv / kt, z1)):
        logmass = np.full(len(edges) - 1, np.nan)
        for j in range(len(logmass)):
            selected = w[bins == j]
            if len(selected):
                logmass[j] = _logsumexp(selected)
                ess[j] = np.exp(-_logsumexp(2 * (selected - logmass[j])))
        density = logmass - np.log(np.diff(edges))
        profiles.append(-kt * (density - density[surface_bin]))
        fluxes.append(np.exp(w[surface] - logmass[surface_bin]) @ metric[surface] if surface.any() else np.nan)
        activations.append(_logsumexp(w[basin]) - density[surface_bin] if basin.any() else np.nan)
    prefactor = fluxes[0] / fluxes[1] if fluxes[1] > 0 else np.nan
    shift = activations[1] - activations[0]
    return profiles, prefactor * np.exp(shift), kt * shift, prefactor, overlap, ess


def umbrella_isotope_effect(windows, bins, barrier, *, reactant_side="left", discard=0., until=None,
                            n_bootstrap=100, seed=0):
    """Recover light/heavy centroid PMFs and the bound-reactant QTST rate ratio from a saved umbrella run.

    Run :func:`~turbomace.pimd.umbrella` with ``isotope_masses`` to store one scaled-coordinate energy difference and
    both flux metrics per saved centroid. ``bins`` are increasing edges in the printed CV's units.
    ``barrier`` is the dividing coordinate; place it at the centre of a narrow, populated bin.
    The bounded reactant basin extends from the outer edge on ``reactant_side`` to the barrier.
    Converge the outer edge and bin width. Retained times in fs range from ``discard`` through the
    optional inclusive ``until``. The result records the actual last retained frame time.

    A circular block bootstrap resamples the paired quantities within each window and solves MBAR anew
    for every draw. With exchanges, all windows resample the same time blocks. If sampling is extended
    without isotope weights or the weight calculation is interrupted, rerun ``umbrella`` with the same
    full-bead settings and the desired ``isotope_masses`` to refresh the snapshot. Empty bins give NaN;
    check the overlap, effective samples and bootstrap uncertainties before interpreting a rate.
    """
    windows = windows if isinstance(windows, UmbrellaWindows) else UmbrellaWindows.load(windows)
    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("bins must be finite, strictly increasing edges")
    if not edges[0] < barrier < edges[-1] or reactant_side not in ("left", "right"):
        raise ValueError("barrier must lie inside the bin edges and reactant_side must be 'left' or 'right'")
    discard = number("discard", discard, positive=False, minimum=0)
    if until is not None:
        until = number("until", until, positive=False, minimum=discard)
    n_bootstrap = number("n_bootstrap", n_bootstrap, positive=False, minimum=0, integer=True)
    pending = windows.run_dir / _PENDING
    if pending.exists():
        raise ValueError(f"stale or incomplete isotope weights ({pending.read_text()}); resume umbrella with "
                         "isotope_masses to refresh the saved windows")
    path = windows.run_dir / _ARCHIVE
    if not path.exists():
        raise ValueError(f"{path} is missing; run umbrella with isotope_masses and saved bead frames")
    with np.load(path, allow_pickle=False) as saved:
        times = saved["times"]
        keep = times >= discard
        if until is not None:
            keep &= times <= until
        frames = saved["frames"][:, keep]
        times = times[keep]
        kt = units.kB * float(saved["temperature"])
        bias = harmonic_bias(saved["centres"], saved["kappa"])
        exchange = bool(saved["exchange"])
        m0, m1 = saved["m0"], saved["m1"]
    if not frames.shape[1]:
        raise ValueError("no saved isotope frames in the requested time range")
    args = (bias, kt, edges, barrier, reactant_side == "left")
    fit = _profiles(frames, *args)
    if fit is None:
        raise ValueError("isotope umbrella windows do not overlap; relative PMFs are undetermined")
    pmfs, ratio, shift, prefactor, overlap, ess = fit
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("the dividing bin and the reactant basin need finite positive sampling and flux")
    lengths = np.array([int(np.ceil(max(statistical_inefficiency(row) for row in w.T))) for w in frames])
    if exchange:
        lengths[:] = lengths.max()
    n = frames.shape[1]
    rng = np.random.default_rng(seed)
    draws = np.full((n_bootstrap, 2 * len(ess) + 1), np.nan)
    disconnected = 0
    for draw in draws:
        indices = []
        for length in lengths[:1] if exchange else lengths:
            starts = rng.integers(0, n, size=(n + length - 1) // length)
            indices.append(((starts[:, None] + np.arange(length)) % n).ravel()[:n])
        sample = frames[np.arange(len(frames))[:, None], np.asarray(indices)]
        fit = _profiles(sample, *args)
        if fit is None:
            disconnected += 1
            continue
        boot, k, *_ = fit
        draw[:] = np.r_[boot[0], boot[1], k]
    # Every draw must support the reported quantity. A disconnected draw invalidates all errors;
    # a missing non-surface bin can leave the other uncertainties identifiable.
    errors = np.std(draws, axis=0, ddof=1) if len(draws) >= 2 else np.full(2 * len(ess) + 1, np.nan)
    return UmbrellaIsotopeEffect((edges[:-1] + edges[1:]) / 2, *pmfs, errors[:len(ess)], errors[len(ess):-1],
                                 float(ratio), float(errors[-1]), float(shift), float(prefactor), overlap, ess,
                                 lengths, m0, m1, float(times[-1]), bootstrap_draws=n_bootstrap,
                                 bootstrap_disconnected=disconnected)
