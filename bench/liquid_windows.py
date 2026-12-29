"""Estimate the cost of checking proposed Langevin steps in batches (#1279).

Use a full, unprojected ABOBA trajectory. Condition on the realised full
draws to predict how many batches a maximal coupling would need. No guessed
trajectory is used for observables. See MaceLean.DraftSteps.
"""
from __future__ import annotations

import numpy as np
from ase import units


def coefficients(masses, dt_fs, temperature, friction):
    """Decay, force multiplier and noise scale in ASE units, friction in inverse ps."""
    m = np.asarray(masses, dtype=float)
    if m.ndim != 1 or not m.size or not (np.isfinite(m) & (m > 0)).all():
        raise ValueError("need a positive finite mass per atom")
    if not all(0 < value < np.inf for value in (dt_fs, temperature, friction)):
        raise ValueError("time step, temperature and friction must be positive and finite")
    g = dt_fs * friction / 1000
    decay = np.exp(-g)
    kick = .5 * dt_fs * units.fs * (1 + decay) / m[:, None]
    noise = np.sqrt(units.kB * temperature * -np.expm1(-2 * g) / m[:, None])
    if not (np.isfinite(kick) & np.isfinite(noise) & (noise > 0) & (kick > 0)).all():
        raise ValueError("unrepresentable thermostat coefficients")
    return decay, kick, noise


def match_probability(shift, innovation):
    """Conditional probability that a proposal matched a saved full step.

    With d = (full mean - cheap mean) / sigma, a full draw with normal
    noise z needs noise z + d under the proposal. Take the smaller of one
    and the proposal density divided by the full density. A proposed draw
    in a forward simulation would use the reciprocal ratio.
    """
    d, z = np.asarray(shift, dtype=float), np.asarray(innovation, dtype=float)
    if d.shape != z.shape or d.ndim != 3 or d.shape[-1] != 3:
        raise ValueError("need matching (steps, atoms, 3) noise and mean shifts")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        log_ratio = -(d * (z + .5 * d)).sum(axis=(1, 2))
        if not np.isfinite(log_ratio).all():
            raise ValueError("nonfinite log density ratio")
        return np.exp(np.minimum(log_ratio, 0.))


def expected_batches(chances):
    """Average over all possible first failures, conditional on one full path.

    Row i holds conditional match probabilities for the window starting
    at i. The final step is emitted in either case. The cost of the empty
    suffix is zero. At an earlier check, a miss pays the cost of restarting
    after the corrected step, a match continues with the next check.
    """
    p = np.asarray(chances, dtype=float)
    if p.ndim != 2 or not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("need a matrix of probabilities")
    steps, checks = p.shape
    cost = np.zeros(steps + 1)
    for i in range(steps - 1, -1, -1):
        end = min(i + checks + 1, steps)
        rest = cost[end]
        for j in range(end - 1, i, -1):
            rest = cost[j] + p[i, j - i - 1] * (rest - cost[j])
        cost[i] = 1 + rest
    return float(cost[0])


def screen(errors, innovations, warmup, windows, predictor):
    """Force errors are full minus cheap, scaled by the kick divided by noise.

    One anchor per window, from a completed step. A later check must never
    use the true forces at an earlier step of the same proposed batch.
    """
    d, z = np.asarray(errors, dtype=float), np.asarray(innovations, dtype=float)
    if d.shape != z.shape or d.ndim != 3 or d.shape[-1] != 3 or not d.shape[1]:
        raise ValueError("need matching (steps, atoms, 3) error and noise arrays")
    if not (np.isfinite(d).all() and np.isfinite(z).all()):
        raise ValueError("nonfinite errors or noise")
    n = len(d) - warmup
    if not isinstance(warmup, (int, np.integer)) or warmup < 2 or n < 2:
        raise ValueError("need two initial force errors and at least two measured steps")
    if not windows or any(not isinstance(w, (int, np.integer)) or not 2 <= w <= n for w in windows):
        raise ValueError("each window must cover two or more measured steps and fit in the trajectory")
    if predictor not in ("none", "last", "linear"):
        raise ValueError("unknown error predictor")
    # Keep only O(steps x window) scalars, never that many arrays of forces.
    p = np.zeros((n, max(windows) - 1))
    initial = d[warmup-1:-1]
    slope = initial - d[warmup-2:-2]
    for j in range(p.shape[1]):
        shift = d[warmup+j:]
        if predictor != "none":
            shift = shift - initial[:n-j]
        if predictor == "linear":
            shift = shift - (j + 1) * slope[:n-j]
        p[:n-j, j] = match_probability(shift, z[warmup+j:])
    rows = []
    for w in windows:
        count = expected_batches(p[:, :w-1])
        rows.append(dict(width=w, batches=count, steps_per_batch=n / count))
    return dict(first_match=float(p[:, 0].mean()), windows=rows)
