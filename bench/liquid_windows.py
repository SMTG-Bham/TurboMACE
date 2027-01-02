"""Estimate the cost of checking proposed Langevin steps in batches (#1279).

Use a full, unprojected ABOBA trajectory. Condition on the realised full
draws to predict how many batches a maximal coupling would need. No guessed
trajectory is used for observables. See MaceLean.DraftSteps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import units

from bench.liquid_mts import _fit_checked, _fit_options, _inner_forces, _measure_samples, _outer, _start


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


def batch_moments(chances):
    """Mean and variance of the number of batches conditional on one full path.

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
    variance = np.zeros_like(cost)
    for i in range(steps - 1, -1, -1):
        end = min(i + checks + 1, steps)
        rest, spread = cost[end], variance[end]
        for j in range(end - 1, i, -1):
            # Mix the two suffixes before adding this one call. The
            # between-branch term avoids subtracting large raw moments.
            prob = p[i, j - i - 1]
            diff = rest - cost[j]
            spread = (1 - prob)*variance[j] + prob*spread + prob*(1 - prob)*diff**2
            rest = cost[j] + prob*diff
        cost[i] = 1 + rest
        variance[i] = spread
    return float(cost[0]), float(variance[0])


def expected_batches(chances):
    """Average over all possible first failures, including the corrected step."""
    return batch_moments(chances)[0]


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
        count, variance = batch_moments(p[:, :w-1])
        rows.append(dict(width=w, batches=count, batch_sd=variance**.5, steps_per_batch=n / count,
                         unused_slots=w * count - n, utilization=n / (w * count)))
    return dict(first_match=float(p[:, 0].mean()), windows=rows)


def full_path(atoms, full, inner, dt_fs, temperature, friction, count, seed):
    """Record the true ABOBA midpoint, mean errors and innovations before each drift.

    A half drift on either side of the kick and independent Langevin noise on
    each component leave both laws on the same support. No COM projection,
    constraints, clipping, or cheap forces in the actual updates.
    """
    if atoms.constraints or not atoms.has("momenta") or count < 1:
        raise ValueError("need unconstrained initial velocities and at least one step")
    inner.check(atoms)
    cheap = _inner_forces(inner)
    decay, kick, noise = coefficients(atoms.get_masses(), dt_fs, temperature, friction)
    h = dt_fs * units.fs
    v = atoms.get_velocities()
    x = atoms.positions + .5 * h * v
    positions, forces, errors = np.empty((3, count, *x.shape))
    innovations = np.random.default_rng(seed).standard_normal(positions.shape)
    for i, z in enumerate(innovations):
        positions[i] = x
        forces[i] = full(x)[1]
        errors[i] = (forces[i] - cheap(x)) * kick / noise
        v = decay * v + kick * forces[i] + noise * z
        x = x + h * v
        if not (np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(errors[i]).all()):
            raise ValueError(f"nonfinite trajectory at step {i}")
    return positions, forces, errors, innovations


def walker_references(args, model, inner, atoms, seed, positions, forces):
    """Match lane zero to the scored path and give each extra lane a distinct stream."""
    # Also check the warmup call. Only this prefix is needed for timing.
    keep = slice(args.warmup - 1, args.warmup + args.calls)
    x, f = [positions[keep]], [forces[keep]]
    for lane in range(1, max(args.widths)):
        stream = np.random.SeedSequence(seed, spawn_key=(lane,))
        path, reference, _, _ = full_path(
            atoms, _outer(model, atoms), inner, args.dt_fs, args.temperature, args.friction,
            args.warmup + args.calls, stream)
        # Copy the slice so a long equilibration is not retained for every lane.
        x.append(path[keep].copy())
        f.append(reference[keep].copy())
    return np.stack(x, axis=1), np.stack(f, axis=1)


def force_times(model, inner, atoms, positions, forces, widths, calls, walkers=None):
    """Rotate matched host-facing force calls and check every lane before use."""
    frames = [atoms.copy() for _ in range(max(widths))]
    groups = {"full": [1, *widths]}
    if walkers is not None:
        groups["walker"] = widths
    order = [(kind, size) for kind, sizes in groups.items() for size in sizes]
    samples = {(kind, size): [] for kind, size in order}
    for repeat in range(calls + 1):
        for kind, size in order:
            if kind == "walker":
                x, reference = walkers[0][repeat, :size], walkers[1][repeat, :size]
            else:
                start = repeat * 13 % (len(positions) - size + 1)
                x, reference = positions[start:start+size], forces[start:start+size]
            inputs = frames[:size]
            for frame, xyz in zip(inputs, x, strict=True):
                frame.positions[:] = xyz
            before = perf_counter()
            result = model.compute(inputs, forces=True, stress=False)
            elapsed = perf_counter() - before
            got = np.asarray(result["forces"]).reshape(size, len(atoms), 3)
            np.testing.assert_allclose(got, reference, rtol=1.e-8, atol=1.e-8, equal_nan=False,
                                       err_msg=f"{kind} batch differs from full reference forces")
            if repeat:
                samples[kind, size].append(1.e6 * elapsed)
        order.append(order.pop(0))
    cheap = [1.e6 * t for t in _measure_samples(_inner_forces(inner), positions[:calls])]
    if any(not 0 < t < np.inf for group in [cheap, *samples.values()] for t in group):
        raise ValueError("need positive finite force timings")
    times = dict(cheap_us=float(np.median(cheap)))
    if walkers is not None:
        times["cheap_samples_us"] = cheap
    for kind, sizes in groups.items():
        times[kind + "_us"] = {w: float(np.median(samples[kind, w])) for w in sizes}
        if walkers is not None:
            times[kind + "_samples_us"] = {w: samples[kind, w] for w in sizes}
    return times


def study(args, model, inner, atoms, seed):
    positions, forces, errors, noise = full_path(
        atoms, _outer(model, atoms), inner, args.dt_fs, args.temperature, args.friction,
        args.steps + args.warmup, seed)
    walkers = walker_references(args, model, inner, atoms, seed, positions, forces) if args.walkers else None
    times = force_times(model, inner, atoms, positions[args.warmup:], forces[args.warmup:],
                        args.widths, args.calls, walkers)
    full, cheap = times["full_us"], times["cheap_us"]
    predictors = {}
    for method in ("none", "last", "linear"):
        report = screen(errors, noise, args.warmup, args.widths, method)
        for row in report["windows"]:
            w = row["width"]
            # Always charge W proposals and a full batch, including the final partial window.
            emitted = row["steps_per_batch"]
            cost = full[w] + w * cheap
            row["force_only_ratio"] = emitted * full[1] / cost
            row["batch_budget_for_2x_us"] = emitted * full[1] / 2 - w * cheap
            if args.walkers:
                # Steps times fs, divided by microseconds, gives 1000 ps per second.
                row["force_ps_per_s"] = 1.e3 * args.dt_fs * emitted / cost
                row["walker_ps_per_s"] = 1.e3 * args.dt_fs * w / times["walker_us"][w]
                row["ratio_to_walkers"] = row["force_ps_per_s"] / row["walker_ps_per_s"]
        predictors[method] = report
    return dict(seed=seed, atoms=len(atoms), **times, predictors=predictors)


def main(argv=None):
    from bench.suite import _file_hash

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train", required=True, type=Path, nargs="+")
    parser.add_argument("--test", required=True, type=Path, nargs="+", help="held-out starts with final velocities")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "hip"))
    _fit_options(parser)
    parser.add_argument("--dt-fs", required=True, type=float)
    parser.add_argument("--temperature", type=float, default=300., help="kelvin")
    parser.add_argument("--friction", type=float, default=10., help="inverse picoseconds")
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--seed", type=int, default=1279, help="incremented for each held-out start")
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--calls", type=int, default=9, help="timed repetitions per batch size")
    parser.add_argument("--walkers", action="store_true",
                        help="also time same-width batches of independent full-force trajectories")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.warmup < 2 or not 1 <= args.calls <= args.steps or args.seed < 0:
        parser.error("need at least two warmup steps, 1..steps timing calls and a nonnegative seed")
    if len(set(args.widths)) < len(args.widths) or not all(2 <= w <= args.steps for w in args.widths):
        parser.error("widths must be distinct integers from 2 through steps")
    if not all(0 < x < np.inf for x in (args.dt_fs, args.temperature, args.friction)):
        parser.error("time step, temperature and friction must be positive and finite")
    if args.output.resolve() in {p.resolve() for p in (args.model, *args.train, *args.test)}:
        parser.error("output path would overwrite an input")

    inner, fit_s, held_out, model = _fit_checked(args, parser, device=args.device)
    starts = []
    for path, frames in zip(args.test, held_out, strict=True):
        with np.load(path, allow_pickle=False) as data:
            if "velocities" not in data:
                parser.error("need final velocities in every held-out file")
            starts.append(_start(frames, data["velocities"], None))
    results = [study(args, model, inner, atoms, args.seed + i) for i, atoms in enumerate(starts)]
    report = dict(settings={k: v for k, v in vars(args).items() if k not in ("model", "train", "test", "output")},
                  model_sha256=_file_hash(args.model), train_sha256=[_file_hash(p) for p in args.train],
                  test_sha256=[_file_hash(p) for p in args.test], fit_s=fit_s, results=results)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
