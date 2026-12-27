"""Measure centroid and single-bead force noise at independent Trotter snapshots (#534).

Supply a file of starting structures. Each starts an independent ring
trajectory. Its final centroid and first bead define two different
targets. Compare labels within the same target, using fresh independent
chains for fitting and for conditional variance measurements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def noise(labels):
    """Half the squared difference of disjoint independent pairs, per Cartesian component."""
    x = np.asarray(labels, dtype=float)
    if x.ndim != 4 or not x.size or x.shape[0] < 4 or x.shape[0] % 2 or x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("need finite labels for at least two independent pairs of chains")
    left, right = np.split(x, 2)
    v = np.mean((left - right)**2, axis=(1, 2, 3)) / 2
    return {"pair_variance": v.tolist(), "variance": float(v.mean()),
            "pair_sem": float(v.std(ddof=1) / np.sqrt(len(v)))}


def target(model, atoms, args, index):
    """Run one independent Trotter trajectory. Keep atoms in model input order."""
    from turbomace.pimd import pimd
    from turbomace.pimd.noise import stage_seed

    seed = stage_seed(args.seed, 4 * index + 1)
    start = atoms.copy()
    start.set_momenta(None)
    if start.constraints:
        raise ValueError("need unconstrained starts for conditional sampling")
    run = pimd([start], model, beads=args.beads, temperature=args.temperature, timestep=args.timestep,
               steps=args.equilibration, seed=seed, log_interval=args.equilibration, init="classical")[0]
    if run.failed or run.steps != args.equilibration or not np.isfinite(run.beads).all():
        raise RuntimeError(f"target {index} failed during equilibration")
    centroid, bead = start.copy(), start.copy()
    centroid.positions = run.beads.mean(axis=0)
    bead.positions = run.beads[0]
    return centroid, bead, seed


def measure(model, atoms, args, index):
    from turbomace.pimd.coarse_graining import (conditional_paths, fit_replica_weights, harmonic_replica_force,
                                                replica_mean_force)
    from turbomace.pimd.instanton import bead_hessians
    from turbomace.pimd.noise import stage_seed

    before = time.perf_counter()
    centroid, bead, seed = target(model, atoms, args, index)
    stages = {}
    start_sampling = time.perf_counter()

    def draw(name, structure, replica, refresh, walkers, stage):
        start = time.perf_counter()
        base = args.seed if args.sampling_seed is None else args.sampling_seed
        sub_seed = stage_seed(base, 4 * index + stage)
        q, f, acceptance = conditional_paths(
            structure, model, args.beads, args.temperature, replica=replica, walkers=walkers,
            steps=args.steps, refresh=refresh, seed=sub_seed)
        q, f = q[:, args.discard:], f[:, args.discard:]
        if not (np.isfinite(q).all() and np.isfinite(f).all() and np.isfinite(acceptance).all()):
            raise RuntimeError(f"{name} returned nonfinite samples or acceptance")
        target_positions = q.mean(axis=2) if replica is None else q[:, :, replica]
        if not np.allclose(target_positions, structure.positions, atol=1.e-10, rtol=0.):
            raise RuntimeError(f"{name} lost its fixed coordinate")
        moves = np.any(q[:, 1:] != q[:, :-1], axis=(2, 3, 4)).sum(axis=1)
        if np.any(moves == 0):
            raise RuntimeError(f"{name} has a stationary chain after discard, check refresh and length")
        stages[name] = dict(seed=sub_seed, acceptance=acceptance.tolist(), moves=moves.tolist(),
                            seconds=time.perf_counter() - start)
        return q, f

    m, t = bead.get_masses(), args.temperature
    _, cf = draw("centroid", centroid, None, args.centroid_refresh, args.walkers, 2)
    estimates = {"centroid": noise(cf.mean(axis=2))}
    # Fit on distinct paths, including a distinct random stream from both halves of every test pair.
    train_q, train_f = draw("fit", bead, 0, args.bead_refresh, args.fit_walkers, 3)
    weights = fit_replica_weights(train_q, train_f, m, t)
    q, f = draw("bead", bead, 0, args.bead_refresh, args.walkers, 4)
    start = time.perf_counter()
    h, _, _ = bead_hessians(model, bead, bead.positions[None], step=args.displacement, max_atoms=args.max_atoms)
    hessian_seconds = time.perf_counter() - start
    average = f.mean(axis=2)
    estimates["average"] = noise(average)
    for key, labels in (("bead", replica_mean_force(q, f, m, t, np.eye(args.beads)[0])),
                        ("fitted", replica_mean_force(q, f, m, t, weights)),
                        ("harmonic", harmonic_replica_force(q, f, m, t, h[0]))):
        # A paired check of the conditional mean, with independent chains as the units for uncertainty.
        delta = (labels - average).mean(axis=1)
        estimates[key] = dict(noise(labels), mean_minus_average=delta.mean(axis=0).tolist(),
                              difference_sem=(delta.std(axis=0, ddof=1) / np.sqrt(len(delta))).tolist())
    return dict(index=index, seed=seed, atoms=len(bead), target_seconds=start_sampling - before,
                hessian_seconds=hessian_seconds, wall_s=time.perf_counter() - before, sampling=stages,
                centroid=centroid.positions.tolist(), bead=bead.positions.tolist(),
                fitted_weights=weights.tolist(), estimates=estimates)


def aggregate(rows):
    """Use one observation per independent target for the uncertainty."""
    summary = {}
    for name in rows[0]["estimates"]:
        values = np.array([r["estimates"][name]["variance"] for r in rows])
        summary[name] = {"mean_variance": float(values.mean()),
                         "target_sem": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None}
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", type=Path, required=True, help="trusted .tmace model")
    p.add_argument("--starts", type=Path, required=True, help="one independent start per ASE frame")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int, default=534)
    p.add_argument("--sampling-seed", type=int, help="change conditional draws while keeping the target trajectories")
    p.add_argument("--beads", type=int, default=8)
    p.add_argument("--temperature", type=float, default=600.)
    p.add_argument("--equilibration", type=int, default=4000, help="initial Trotter steps per target")
    p.add_argument("--timestep", type=float, default=.25, help="Trotter timestep in fs")
    p.add_argument("--steps", type=int, default=1500, help="conditional proposals per chain, including discard")
    p.add_argument("--discard", type=int, default=300)
    p.add_argument("--walkers", type=int, default=8, help="even number of independent test chains per coordinate")
    p.add_argument("--fit-walkers", type=int, default=4)
    p.add_argument("--centroid-refresh", type=float, default=.57)
    p.add_argument("--bead-refresh", type=float, default=.38)
    p.add_argument("--displacement", type=float, default=.001, help="central difference displacement in Å")
    p.add_argument("--max-atoms", type=int, help="atom budget for Hessian batches")
    a = p.parse_args(argv)
    if a.beads < 2 or a.walkers < 4 or a.walkers % 2 or a.fit_walkers < 1:
        p.error("need at least two beads, two pairs of test chains and one fitting chain")
    if a.equilibration < 1 or a.discard < 0 or a.steps - a.discard < 2:
        p.error("need positive equilibration and at least two samples after a nonnegative discard")
    if not all(np.isfinite(v) and v > 0 for v in (a.temperature, a.timestep, a.displacement)):
        p.error("temperature, timestep and displacement must be positive and finite")
    if not all(0 < r <= 1 for r in (a.centroid_refresh, a.bead_refresh)):
        p.error("both refresh fractions must be in (0, 1]")
    if a.max_atoms is not None and a.max_atoms < 1:
        p.error("use a positive atom budget for Hessians")
    if a.output.exists():
        p.error("use a fresh output path")
    from ase.io import read

    from turbomace import load

    starts = read(a.starts, index=":")
    if not starts:
        p.error("empty start file")
    model = load(a.model, device=a.device, precision="fp64")
    report = {"model_sha256": hashlib.sha256(a.model.read_bytes()).hexdigest(),
              "starts_sha256": hashlib.sha256(a.starts.read_bytes()).hexdigest(),
              "settings": {k: v for k, v in vars(a).items() if not isinstance(v, Path)},
              "targets": [], "complete": False}
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.flush()
        for index, atoms in enumerate(starts):
            report["targets"].append(measure(model, atoms, a, index))
            if len(report["targets"]) == len(starts):
                report["summary"] = aggregate(report["targets"])
                report["complete"] = True
            payload = json.dumps(report, indent=2, allow_nan=False)
            stream.seek(0)
            stream.write(payload)
            stream.truncate()
            stream.flush()
            print(f"completed target {index + 1}/{len(starts)}", flush=True)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
