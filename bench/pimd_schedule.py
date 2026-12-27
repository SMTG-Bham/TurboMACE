"""Compare three OBABO schedules in balanced order with separate profiles (#1071)."""

from __future__ import annotations

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import time

import numpy as np

from bench.pimd import _sync, engine_device_bytes, water_box
from bench.pimd_multi_gpu import _check_run
from bench.suite import _array_hash, _file_hash, _peak_rss_bytes, _runtime_metadata, _source_metadata, timing_stats

SCHEDULES = {
    "beads": dict(mode_state=False, combine_thermostat=False),
    "modes": dict(mode_state=True, combine_thermostat=False),
    "joined": dict(mode_state=True, combine_thermostat=True),
}


def _observations(runs, arm, count, walkers, shape, interval):
    """Check every walker before including its timing. Copy only final states and scalar logs."""
    _check_run(runs, walkers, count, 0)
    expected = [*range(0, count, interval), count]
    for run in runs:
        if not all(run.config.get(k) == v for k, v in SCHEDULES[arm].items()):
            raise RuntimeError(f"unexpected PIMD settings for {arm}")
        if not np.array_equal(run.log["step"], expected):
            raise RuntimeError(f"incomplete log for walker {run.structure_id}")
        if run.beads.shape != shape or run.bead_momenta.shape != shape:
            raise RuntimeError(f"unexpected bead shape for walker {run.structure_id}")
    arrays = {k: np.stack([getattr(r, k) for r in runs]) for k in ("beads", "bead_momenta")}
    arrays.update({k: np.stack([r.log[k] for r in runs]) for k in ("potential", "kinetic_cv", "conserved")})
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError(f"non-finite PIMD results for {arm}")
    return arrays


def _differences(actual, reference):
    return {k: float(np.max(np.abs(v - reference[k]))) for k, v in actual.items()}


def _paired(base, trial):
    """Compare within each block so that slow periods affect both arms."""
    changes = [b["wall_s"] / a["wall_s"] - 1 for a, b in zip(base, trial, strict=True)]
    return {"change_fractions": changes, "median_change_fraction": median(changes),
            "min_change_fraction": min(changes), "max_change_fraction": max(changes)}


def _profile(stats, steps, graphs):
    if stats.steps != steps or not 0 < stats.times["propagation"] < np.inf:
        raise RuntimeError("incomplete propagation profile")
    captures, launches = stats.step_graph_captures, stats.step_graph_replays
    if graphs:
        if captures < 2 or captures + launches < 2 * steps or (steps > 1 and not launches):
            raise RuntimeError("missing CUDA half-step capture or replay")
    elif captures or launches:
        raise RuntimeError("unexpected step graph activity")
    return {"stage_ms_per_step": {k: 1e3 * v / steps for k, v in stats.times.items()},
            "host_syncs": stats.host_syncs, "rebuilds": stats.rebuilds, "chunks": stats.chunks,
            "replays": stats.replays, "replayed_steps": stats.replayed_steps, "step_graph_captures": captures,
            "step_graph_replays": launches, "step_graph_setup_s": stats.step_graph_setup_s}


def compare(model, *, device, molecules, walkers, beads, steps, warmup, rounds, log_interval, skin):
    import torch

    from turbomace.pimd import PILE, pimd

    box = water_box(molecules)
    boxes = [box] * walkers
    shape = (beads, len(box), 3)
    bead_atoms = walkers * beads * len(box)
    kw = dict(beads=beads, temperature=300., timestep=.25, seed=0, thermostat=PILE(tau=100.), skin=skin,
              log_interval=log_interval, splitting="obabo", structure_ids=list(range(walkers)))
    cuda = device == "cuda"
    graphs = cuda and not torch.version.hip and not os.environ.get("TM_PIMD_GRAPH", "").strip().startswith("0")
    references, profiles = {}, {}
    samples = {arm: [] for arm in SCHEDULES}
    orders = list(permutations(SCHEDULES)) * rounds

    def check(runs, arm, count):
        return _observations(runs, arm, count, walkers, shape, log_interval)

    for arm, settings in SCHEDULES.items():
        check(pimd(boxes, model, steps=warmup, **kw, **settings), arm, warmup)

    # Within blocks each arm occupies every slot twice and follows each other arm twice per round.
    for order in orders:
        for arm in order:
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            _sync(device)
            start = time.perf_counter()
            runs = pimd(boxes, model, steps=steps, **kw, **SCHEDULES[arm])
            _sync(device)
            wall = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() if cuda else None
            observed = check(runs, arm, steps)
            ref = references.setdefault(arm, observed)
            samples[arm].append({"wall_s": wall, "peak_torch_bytes": peak,
                                 "engine_device_bytes": engine_device_bytes(model),
                                 "results_sha256": _array_hash(observed),
                                 "max_abs_from_first": _differences(observed, ref)})

    # Stage synchronisation affects the run, so this pass cannot supply the timings above.
    for arm, settings in SCHEDULES.items():
        runs, stats = pimd(boxes, model, steps=steps, return_stats=True, **kw, **settings)
        observed = check(runs, arm, steps)
        profiles[arm] = _profile(stats, steps, graphs)
        profiles[arm]["max_abs_from_first"] = _differences(observed, references[arm])
    arms = {}
    for arm, rows in samples.items():
        times = timing_stats([row["wall_s"] for row in rows], bead_atoms * steps, walkers * steps)
        arms[arm] = {**SCHEDULES[arm], "samples": rows, "profile": profiles[arm],
                     "median_ms_per_step": 1e3 * times["median_seconds"] / steps,
                     "mad_ms_per_step": 1e3 * times["mad_seconds"] / steps,
                     "bead_atom_steps_per_s": times["atoms_per_second"],
                     "repeats_bitwise_equal": len({row["results_sha256"] for row in rows}) == 1}
    return {"orders": orders, "arms": arms, "bead_atoms": bead_atoms, "process_peak_rss_bytes": _peak_rss_bytes(),
            "comparisons": {f"{b}_vs_{a}": _paired(samples[a], samples[b]) for a, b in
                            (("beads", "modes"), ("modes", "joined"), ("beads", "joined"))},
            # Joined PILE draws a different noise sequence. Only the other two share a path.
            "modes_vs_beads_max_abs": _differences(references["modes"], references["beads"]),
            "structure_sha256": _array_hash(dict(numbers=box.numbers, positions=box.positions, cell=box.cell.array))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="exported .tmace file")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    p.add_argument("--molecules", type=int, default=64, help="waters per periodic box")
    p.add_argument("--walkers", type=int, default=1)
    p.add_argument("--beads", type=int, default=32)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--rounds", type=int, default=1, help="six orders of three timed trajectories per round")
    p.add_argument("--log-interval", type=int, default=1 << 30)
    p.add_argument("--skin", type=float, default=.5)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if min(args.molecules, args.walkers, args.beads, args.steps, args.warmup, args.rounds, args.log_interval) < 1:
        p.error("all counts must be positive")
    if not np.isfinite(args.skin) or args.skin < 0:
        p.error("--skin must be finite and non-negative")
    if os.environ.get("TM_PROFILE", "") not in ("", "0"):
        p.error("unset TM_PROFILE to keep profiling out of timed trajectories")

    import torch
    import turbomace
    from turbomace import _core

    config = {k: v for k, v in vars(args).items() if k not in ("model", "precision", "output")}
    meta = {**config, "model": args.model, "precision": args.precision, "model_sha256": _file_hash(args.model),
            "schedule_sha256": _file_hash(__file__), "source": _source_metadata(),
            "runtime": _runtime_metadata(torch, _core, args.device),
            "environment": {k: os.environ.get(k) for k in ("TM_PIMD_SYNC", "TM_PIMD_GRAPH", "TM_PIMD_CENTROID",
                                                           "TM_CONV_ATOMIC", "TM_DETERMINISTIC")}}
    if args.device == "cuda":
        uuid = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "uuid", None)
        meta["gpu_uuid"] = None if uuid is None else str(uuid)
    model = turbomace.load(args.model, device=args.device, precision=args.precision)
    report = {"meta": meta, **compare(model, **config)}
    for name, arm in report["arms"].items():
        print(f"{name:6s}  {arm['median_ms_per_step']:.3f} ms/step  "
              f"{arm['bead_atom_steps_per_s']:.1f} bead-atom steps/s  "
              f"repeatable={arm['repeats_bitwise_equal']}  "
              f"diagnostic propagation {arm['profile']['stage_ms_per_step']['propagation']:.3f} ms/step")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
