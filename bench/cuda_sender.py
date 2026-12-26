"""Qualify the two-layer fp32 CUDA sender reductions on an unshared GPU (#1062).

Each timing covers one compute_graph call with a resident graph and host
energy, forces and virial. The reference is an eager fp64 row reduction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from .cuda_spline_tables import Sampler, _gpu_uuid
from .suite import _file_hash, _peak_rss_bytes

SIZES = {8: (1, 1, 1), 1000: (5, 5, 5), 20480: (10, 16, 16), 32768: (16, 16, 16)}
OBSERVABLES = ("energy_ev_atom", "force_ev_a", "stress_ev_a3")
PATHS = ("rows", "fixed", "atomic", "other")
COUNTERS = ("cuda_graph_captures", "cuda_graph_replays", "cuda_sender_overflows",
            *("cuda_sender_" + path for path in PATHS))
FIELDS = (*COUNTERS, "tile_rows_active", "conv_gh_edge", "conv_gx")


def _switches(mode, replay):
    return {"TM_DETERMINISTIC": "0" if mode == "atomic" else "1",
            "TM_CONV_ATOMIC": "1" if mode == "atomic" else "0",
            "TM_CONV_FIXED": "1" if mode == "fixed" else "0", "TM_GRAPH": str(int(replay))}


def _check_path(mode, replay, warmup, repeats, before, after):
    """A fresh two-layer engine dispatches one sender per eager call or capture."""
    path = "rows" if mode == "fp64" else mode
    failures = []
    for phase, counts, calls in (("warmup", before, warmup), ("total", after, warmup + repeats)):
        if counts["tile_rows_active"] or counts["cuda_sender_overflows"]:
            failures.append(f"{phase} used tiling or overflow fallback")
        captures, launches = counts["cuda_graph_captures"], counts["cuda_graph_replays"]
        if (captures, launches) != ((1, calls - 2) if replay else (0, 0)):
            failures.append(f"unexpected {phase} capture or replay count")
        for name in PATHS:
            if counts["cuda_sender_" + name] != (calls - launches if name == path else 0):
                failures.append(f"unexpected {phase} {name} dispatch count")
        if (counts["conv_gh_edge"] > 0, counts["conv_gx"] > 0) != (path == "rows", path == "fixed"):
            failures.append(f"unexpected {phase} sender buffers")
    return failures


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def _run(tm, dg, volume, spec, reference):
    n, mode = spec["atoms"], spec["mode"]
    warm, repeats = spec["warmup"], spec["repeats"]
    ref = None
    shapes = ((1,), (n, 3), (1, 3, 3))
    if mode != "fp64":
        with np.load(reference, allow_pickle=False) as data:
            ref = [data[k] for k in OBSERVABLES]
        if any(a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all()
               for a, shape in zip(ref, shapes)):
            raise ValueError("invalid fp64 reference")
    wall, errors, digests = [], np.zeros(3), []
    for i in range(warm + repeats):
        start = time.perf_counter()
        out = tm.compute_graph(dg, forces=True, virial=True)
        wall.append(time.perf_counter() - start)
        raw = [out[k] for k in ("energy", "forces", "dE_dstrain")]
        for a, shape in zip(raw, shapes):
            if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError(f"invalid output for {mode}, call {i + 1}, expected finite float64 {shape}")
        digests.append(_digest(*raw))
        vals = [raw[0] / n, raw[1], raw[2] / volume]
        if ref is None:
            ref = [a.copy() for a in vals]
            np.savez(reference, **dict(zip(OBSERVABLES, ref)))
        errors = np.maximum(errors, [np.abs(a - b).max() for a, b in zip(vals, ref)])
        if i + 1 == warm:
            before = tm.engine.memory_report()
    after = tm.engine.memory_report()
    failures = _check_path(mode, spec["replay"], warm, repeats, before, after)
    if mode != "atomic" and len(set(digests)) != 1:
        failures.append("deterministic calls differ bit for bit")
    elapsed = median(wall[warm:])
    return dict(warmup_s=wall[:warm], wall_s=wall[warm:], median_s=elapsed, atom_steps_s=n / elapsed,
                max_abs_error=dict(zip(OBSERVABLES, errors.tolist())), first_output_sha256=digests[0],
                distinct_outputs=len(set(digests)), dispatch=[{k: m[k] for k in FIELDS} for m in (before, after)],
                failures=failures)


def _child(spec):
    import torch
    from ase.build import bulk
    from turbomace import _core, load
    from turbomace.neighbors import build_graph
    from turbomace_doctor.info import read_build_info

    uuid = _gpu_uuid(torch.cuda.get_device_properties(0).uuid)
    if uuid != spec["uuid"] or _file_hash(spec["model"]) != spec["sha256"]:
        raise RuntimeError("device or model changed between workers")
    precision = "fp64" if spec["mode"] == "fp64" else "fp32"
    tm = load(spec["model"], device="cuda:0", precision=precision, radial=spec["radial"])
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * SIZES[spec["atoms"]]
    atoms.rattle(0.04, seed=42)
    atoms.set_cell(atoms.cell * spec["scale"], scale_atoms=True)
    g, _, _ = build_graph([atoms], tm.r_max, tm.species_of)
    key = _digest(g.positions, g.species, g.sender, g.receiver, g.shifts)
    dg = tm.device_graph(g, repeated=False)
    row = _run(tm, dg, atoms.get_volume(), spec, spec["reference"])
    retained = time.time()
    time.sleep(0.1)  # sample retained allocations even for the eight-atom smoke test
    end = time.time()
    return dict(**row, peak_rss_bytes=_peak_rss_bytes(), edges=len(g.sender), graph_sha256=key,
                build=read_build_info(_core.__file__), core_sha256=_file_hash(_core.__file__),
                cuda=torch.version.cuda, torch=str(torch.__version__), retained=retained, end=end)


def _measure(spec, sampler):
    # The receiver JIT and the planner cache several environment settings.
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("TM_") or k in ("TM_KERNEL_CACHE", "TM_NVRTC_LIBRARY")}
    switches = _switches(spec["mode"], spec["replay"])
    start = time.time()
    proc = subprocess.run([sys.executable, "-m", "bench.cuda_sender", "--worker", json.dumps(spec)],
                          env={**env, **switches}, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"worker {spec['mode']} failed ({proc.returncode})\n{proc.stderr[-3000:]}")
    row = json.loads(proc.stdout.splitlines()[-1])
    retained, end = row.pop("retained"), row.pop("end")
    time.sleep(0.1)  # allow nvidia-smi to flush the worker's final samples
    samples = [m for t, m in sampler.samples if start <= t <= end]
    held = [m for t, m in sampler.samples if retained <= t <= end]
    if not samples or not held:
        raise RuntimeError(f"missing memory samples for {sampler.uuid}")
    return dict(**row, switches=switches, peak_mib=max(samples), retained_mib=median(held), samples=len(samples),
                mode=spec["mode"], replay=spec["replay"], atoms=spec["atoms"])


def _compare(rows):
    """One size, identical inputs, both launch modes in separate processes."""
    ref = rows[0]
    failures, comparisons = [], []
    for row in rows:
        label = f"{row['mode']} ({'replay' if row['replay'] else 'eager'})"
        failures.extend(f"{label} {f}" for f in row["failures"])
        for key in ("graph_sha256", "core_sha256"):
            if row[key] != ref[key]:
                failures.append(f"{label} changed {key}")
    for mode in ("fixed", "rows"):
        if len({r["first_output_sha256"] for r in rows if r["mode"] == mode}) > 1:
            failures.append(f"{mode} outputs differ between workers")
    for replay in (False, True):
        by_mode = {r["mode"]: r for r in rows if r["replay"] == replay and r["mode"] != "fp64"}
        fixed, control = by_mode["fixed"], by_mode["rows"]
        for key in OBSERVABLES:
            if fixed["max_abs_error"][key] > control["max_abs_error"][key]:
                failures.append(f"fixed error exceeds rows for {key} (replay={replay})")
        comparisons.append(dict(replay=replay, rows_over_fixed=control["median_s"] / fixed["median_s"],
                                atomic_over_fixed=by_mode["atomic"]["median_s"] / fixed["median_s"],
                                rows_minus_fixed_mib=control["peak_mib"] - fixed["peak_mib"]))
    return dict(atoms=ref["atoms"], failures=failures, comparisons=comparisons if not failures else [],
                fixed_faster=None if failures else all(c["rows_over_fixed"] > 1 for c in comparisons))


def _study(args, sampler):
    time.sleep(0.2)
    if not sampler.samples:
        raise RuntimeError(f"no GPU memory samples for {sampler.uuid}")
    report = dict(model=str(args.model), sha256=_file_hash(args.model), uuid=sampler.uuid, device=sampler.name,
                  sampler=sampler.method, baseline_mib=min(m for _, m in sampler.samples), radial=args.radial,
                  scale=args.scale, repeats=args.repeats, warmup=args.warmup, sizes=args.sizes,
                  rows=[], summary=[], complete=False)
    with TemporaryDirectory() as tmp:
        for n in args.sizes:
            trials = []
            # One reference, then reverse the order for the second schedule.
            plans = [(False, "fp64"), (False, "rows"), (False, "fixed"), (False, "atomic"),
                     (True, "atomic"), (True, "fixed"), (True, "rows")]
            for replay, mode in plans:
                spec = {k: report[k] for k in ("model", "sha256", "uuid", "radial", "scale", "repeats", "warmup")}
                spec.update(reference=str(Path(tmp) / f"{n}.npz"), atoms=n, replay=replay, mode=mode)
                row = _measure(spec, sampler)
                trials.append(row)
                report["rows"].append(row)
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            report["summary"].append(_compare(trials))
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for case in report["summary"]:
        print(json.dumps(case, allow_nan=False))
    return int(any(case["failures"] for case in report["summary"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="trusted two-interaction Si .tmace program")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=[1000, 20480, 32768])
    parser.add_argument("--radial", choices=("spline", "exact"), default="spline")
    parser.add_argument("--scale", type=float, default=1.0, help="isotropic cell scale, e.g. 0.74")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    if not args.model.is_file() or args.model.suffix != ".tmace":
        parser.error("supply a local .tmace program")
    if args.output.exists():
        parser.error("choose a new output path")
    if args.warmup < 3 or args.repeats < 2 or not np.isfinite(args.scale) or args.scale <= 0:
        parser.error("need warmup >= 3, repeats >= 2 and a finite positive scale")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        parser.error("requires a CUDA device and CUDA-enabled PyTorch")
    sampler = Sampler()
    try:
        return _study(args, sampler)
    finally:
        sampler.stop()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(_child(json.loads(sys.argv[2])), allow_nan=False))
    else:
        raise SystemExit(main())
