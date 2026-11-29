"""Time native displacement batches against serial ASE phonons with the same model, corrections and device (#487).

Each round runs the native and the ASE series in fresh spawned processes, alternating which goes first. Within a
process every displacement size is measured ``--samples`` times and the first sample of each size is dropped, so the
reported wall time is the minimum over the remaining samples of all rounds. Memory is each process's peak RSS and, on
macOS, its peak physical footprint (which includes Metal buffers). No accuracy reference is computed: use
``bench.phonon_sweep`` for that. Take the shared GPU timing lock around this command yourself.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import tempfile

import numpy as np

from bench.phonon_sweep import CORRECTIONS, errors, run_series
from bench.suite import _command, _file_hash

FRONTENDS = ("native", "ase")


def measure(args):
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        processes = {name: [] for name in FRONTENDS}
        for round_index in range(args.rounds):
            order = FRONTENDS if round_index % 2 == 0 else FRONTENDS[::-1]
            for frontend in order:
                directory = root / f"{frontend}-{round_index}"
                directory.mkdir()
                with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
                    run = pool.submit(run_series, args, args.device, args.precision, args.radial, frontend,
                                      directory).result()
                processes[frontend].append(dict(run, round=round_index, order=order.index(frontend)))
        last = args.rounds - 1
        summary = []
        for i, delta in enumerate(args.delta):
            row = dict(delta_A=delta, native_vs_ase=errors(root / f"ase-{last}" / f"{i}.npz",
                                                            root / f"native-{last}" / f"{i}.npz"))
            for frontend, runs in processes.items():
                row[f"{frontend}_min_wall_seconds"] = min(t for run in runs for t in run["rows"][i]["wall_seconds"][1:])
            row["native_speedup"] = row["ase_min_wall_seconds"] / row["native_min_wall_seconds"]
            summary.append(row)
        memory = {frontend: {key: [run[key] for run in runs] for key in (
            "process_peak_rss_bytes", "process_peak_footprint_bytes", "torch_allocator_peak_bytes")}
            for frontend, runs in processes.items()}
        return dict(model=str(args.model), model_sha256=_file_hash(args.model), structure=str(args.structure),
                    structure_sha256=_file_hash(args.structure), source_commit=_command(["git", "rev-parse", "HEAD"]),
                    supercell=args.supercell, corrections=CORRECTIONS, device=args.device, precision=args.precision,
                    radial=args.radial, max_batch=args.max_batch, spline_tol=args.spline_tol, rounds=args.rounds,
                    samples=args.samples, summary=summary, memory=memory, processes=processes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="exported .tmace model")
    parser.add_argument("--structure", type=Path, required=True, help="relaxed periodic ASE-readable input cell")
    parser.add_argument("--delta", nargs="+", type=float, default=[.01], help="displacement sizes in Angstrom")
    parser.add_argument("--supercell", nargs=3, type=int, default=[2, 2, 2])
    parser.add_argument("--device", default="cpu", help="cpu, cuda[:index] or metal")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--radial", choices=("spline", "exact"), default="spline")
    parser.add_argument("--spline-tol", type=float, default=1e-7, help="requested radial table tolerance")
    parser.add_argument("--max-batch", type=int, default=8, help="native displaced structures per submission")
    parser.add_argument("--samples", type=int, default=3, help="per size and process; the first is dropped")
    parser.add_argument("--rounds", type=int, default=2, help="alternating native/ASE process pairs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not np.isfinite(args.spline_tol) or args.spline_tol <= 0:
        parser.error("spline-tol must be finite and positive")
    if not all(np.isfinite(d) and d > 0 for d in args.delta):
        parser.error("displacement sizes must be positive and finite")
    if min(*args.supercell, args.max_batch, args.rounds) <= 0 or args.samples < 2:
        parser.error("supercell, max-batch and rounds must be positive and samples at least 2")
    report = measure(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
