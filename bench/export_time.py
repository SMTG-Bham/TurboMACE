"""Export cost: ``turbomace-export`` time and output size for mace-torch checkpoints, and loading the result.

Each checkpoint is exported in a fresh process (``turbomace.export.cli.main``, as the ``turbomace-export`` command
runs it), timed inside the process (``export_s``) and from outside (``process_s``, including the interpreter, torch
and mace-torch imports). The exported file is then loaded in another fresh process (``load_s``: ``turbomace.load`` on
the CPU). Pass trusted local checkpoints; nothing is downloaded.

    python -m bench.export_time build/models/mace-omat-0-medium.model build/models/mace-mp-0-medium.model --output export.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

EXPORT = r"""
import sys, time
t0 = time.perf_counter()
from turbomace.export.cli import main
code = main([sys.argv[1], "-o", sys.argv[2], *sys.argv[3:]])
print("EXPORT_S", time.perf_counter() - t0)
sys.exit(code or 0)
"""
LOAD = r"""
import sys, time
import turbomace
t0 = time.perf_counter()
tm = turbomace.load(sys.argv[1], device="cpu")
print("LOAD_S", time.perf_counter() - t0, len(tm.species_of) if hasattr(tm, "species_of") else -1)
"""


def _value(out, tag):
    line = next((l for l in out.splitlines() if l.startswith(tag + " ")), None)
    return None if line is None else float(line.split()[1])


def one(checkpoint, extra, timeout):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, os.path.splitext(os.path.basename(checkpoint))[0] + ".tmace")
        t0 = time.perf_counter()
        run = subprocess.run([sys.executable, "-c", EXPORT, checkpoint, out, *extra], capture_output=True, text=True,
                             timeout=timeout)
        process_s = time.perf_counter() - t0
        if run.returncode != 0 or not os.path.isfile(out):
            raise SystemExit(f"export of {checkpoint} failed (exit {run.returncode}):\n{(run.stdout + run.stderr)[-3000:]}")
        load = subprocess.run([sys.executable, "-c", LOAD, out], capture_output=True, text=True, timeout=timeout)
        if load.returncode != 0:
            raise SystemExit(f"loading the export of {checkpoint} failed:\n{(load.stdout + load.stderr)[-3000:]}")
        return {"checkpoint": os.path.basename(checkpoint), "checkpoint_bytes": os.path.getsize(checkpoint),
                "tmace_bytes": os.path.getsize(out), "export_s": _value(run.stdout, "EXPORT_S"),
                "process_s": process_s, "load_s": _value(load.stdout, "LOAD_S")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="trusted local mace-torch .model files (or metatrain .ckpt)")
    ap.add_argument("--repeats", type=int, default=1, help="fresh exports per checkpoint (default 1)")
    ap.add_argument("--export-args", default="", help="extra turbomace-export options, e.g. '--head omat_pbe'")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    extra = args.export_args.split()
    rows = []
    for ckpt in args.checkpoints:
        runs = [one(ckpt, extra, args.timeout) for _ in range(max(1, args.repeats))]
        row = dict(runs[0], **{k: statistics.median(r[k] for r in runs) for k in ("export_s", "process_s", "load_s")},
                   repeats=len(runs))
        rows.append(row)
        print(f"{row['checkpoint']:40s} export {row['export_s']:7.2f} s (process {row['process_s']:7.2f} s), "
              f"{row['checkpoint_bytes'] / 2**20:7.1f} MiB -> {row['tmace_bytes'] / 2**20:7.1f} MiB, load {row['load_s']:6.2f} s")
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump({"args": vars(args), "host": platform.node(), "rows": rows}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
