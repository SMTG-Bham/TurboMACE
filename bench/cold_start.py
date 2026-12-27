"""Cold start: what a fresh process pays before the first result, per backend.

Each repeat is a new Python process that times, in order: ``import turbomace`` (``import_s``), loading the model
(``setup_s``, as the plan harness defines it: building the model object), the first evaluation (``first_call_s``:
neighbour list, spline tables, kernel compiles, graph capture) and a second evaluation of the same structure with
jittered positions (``second_call_s``, the warm cost for comparison). The process's own wall time
(``process_s``, including the interpreter start) is measured from outside. Energy, forces and stress of a rattled
SrTiO3 supercell (the model must cover Sr, Ti and O).

    python -m bench.cold_start --model omat.tmace --device cpu --cells 2 --repeats 3 --output cold.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

WORKER = r"""
import json, sys, time
t0 = time.perf_counter()
import turbomace
import_s = time.perf_counter() - t0
import numpy as np
from ase import Atoms

model, device, precision, cells = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
             cell=np.eye(3) * 3.905, pbc=True)
atoms = unit * (cells, cells, cells)
atoms.rattle(0.02, seed=0)


def sync():
    if device.startswith("cuda"):
        import torch
        torch.cuda.synchronize(device)


t0 = time.perf_counter()
tm = turbomace.load(model, device=device, precision=precision)
setup_s = time.perf_counter() - t0
t0 = time.perf_counter()
first = tm.compute([atoms])
sync()
first_call_s = time.perf_counter() - t0
atoms.rattle(0.005, seed=1)
t0 = time.perf_counter()
second = tm.compute([atoms])
sync()
second_call_s = time.perf_counter() - t0
energy = float(np.sum(first["energy"]))
ok = bool(np.isfinite(energy) and np.isfinite(np.asarray(first["forces"])).all())
print("COLDSTART " + json.dumps(dict(import_s=import_s, setup_s=setup_s, first_call_s=first_call_s,
                                     second_call_s=second_call_s, atoms=len(atoms), energy=energy, finite=ok)))
"""


def one(args):
    t0 = time.perf_counter()
    run = subprocess.run([sys.executable, "-c", WORKER, args.model, args.device, args.precision, str(args.cells)],
                         capture_output=True, text=True, timeout=args.timeout)
    process_s = time.perf_counter() - t0
    line = next((l for l in run.stdout.splitlines() if l.startswith("COLDSTART ")), None)
    if run.returncode != 0 or line is None:
        raise SystemExit(f"cold-start worker failed (exit {run.returncode}):\n{(run.stdout + run.stderr)[-3000:]}")
    return dict(json.loads(line[len("COLDSTART "):]), process_s=process_s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a .tmace file that covers Sr, Ti and O")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, metal or hip:0 (default cpu)")
    ap.add_argument("--precision", default="fp32", choices=("fp32", "fp64"))
    ap.add_argument("--cells", type=int, default=2, help="SrTiO3 repeats per direction (default 2: 40 atoms)")
    ap.add_argument("--repeats", type=int, default=3, help="fresh processes (default 3)")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    runs = [one(args) for _ in range(max(1, args.repeats))]
    keys = ("process_s", "import_s", "setup_s", "first_call_s", "second_call_s")
    summary = {k: statistics.median(r[k] for r in runs) for k in keys}
    print(f"{args.device} {args.precision}, {runs[0]['atoms']} atoms, median of {len(runs)} fresh processes:")
    for k in keys:
        print(f"  {k:14s} {summary[k]:8.3f} s   (min {min(r[k] for r in runs):.3f})")
    report = {"args": vars(args), "host": platform.node(), "python": sys.version.split()[0], "median": summary,
              "runs": runs}
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(report, fh, indent=2)
    return 0 if all(r["finite"] for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
