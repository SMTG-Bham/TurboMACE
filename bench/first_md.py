"""First native MD trajectory in fresh processes: per-process, per-instance and cold-compilation costs (#1025, #896).

Every repeat is a new Python process that times, in order: the imports, CUDA context creation, and then for each of
``--instances`` model instances loaded one after another from the same file: the model load, the first 500-step NVE
trajectory and four warm repeats of it from the same initial state (512 Si atoms, 300 K velocities from seed 1405,
1 fs, centre-of-mass projection off, logging at both ends, final outputs retrieved). "Extra" is the first trajectory
less the median warm one. The second instance separates what a process pays once (lazy libraries, module loads) from
what every new model pays.

Cache modes (``--modes``), alternating between processes:

* ``warm``: the kernel cache as configured (``TM_KERNEL_CACHE`` or ``~/.cache/turbomace/kernels``, on the home
  filesystem by default);
* ``local``: a copy of that cache on the job's local disk (``--local-cache``), to expose shared-filesystem stalls;
* ``cold``: a new, empty cache directory per process, so every kernel compiles (NVRTC) inside the timed phases. The
  CUDA driver's own JIT cache (``CUDA_CACHE_PATH``) stays as it is;
* ``coldest``: as ``cold`` and ``CUDA_CACHE_DISABLE=1``, so the driver also compiles every module.

    python -m bench.first_md --model mpa0.tmace --precision fp32 mixed --modes warm local cold --output first_md.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

WORKER = r"""
import json, resource, statistics, sys, time
t0 = time.perf_counter()
import torch
import turbomace
from turbomace.md import MD, NVE
import_s = time.perf_counter() - t0
from ase.build import bulk

path, precision, steps, instances = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
t0 = time.perf_counter()
torch.zeros(1, device="cuda")
torch.cuda.synchronize()
context_s = time.perf_counter() - t0
atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (4, 4, 4)
out = {"import_s": import_s, "context_s": context_s, "instances": []}
for k in range(instances):
    t0 = time.perf_counter()
    model = turbomace.load(path, device="cuda", precision=precision)
    load_s = time.perf_counter() - t0
    md = MD(model, ensemble=NVE(), timestep=1.0, seed=1405, fix_com=False, log_interval=steps)
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = md.run([atoms], steps=steps, temperature=300.0)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    warm = statistics.median(times[1:])
    out["instances"].append({"load_ms": 1e3 * load_s, "first_ms": 1e3 * times[0], "warm_ms": 1e3 * warm,
                             "extra_ms": 1e3 * (times[0] - warm)})
out["max_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
print("RESULT " + json.dumps(out))
"""


def default_cache():
    v = os.environ.get("TM_KERNEL_CACHE")
    if v:
        return v
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "turbomace", "kernels")


def run(model, precision, steps, instances, env):
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-c", WORKER, model, precision, str(steps), str(instances)],
                       env={**os.environ, **env}, capture_output=True, text=True, timeout=1800)
    wall = time.perf_counter() - t0
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode or not line:
        raise RuntimeError(p.stderr[-2000:])
    res = json.loads(line[-1][7:])
    res["process_s"] = wall
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", nargs="+", required=True, help="one or more .tmace files covering Si")
    ap.add_argument("--precision", nargs="+", default=["fp32", "mixed"], choices=("fp32", "mixed", "fp64"))
    ap.add_argument("--modes", nargs="+", default=["warm", "local", "cold"], choices=("warm", "local", "cold", "coldest"))
    ap.add_argument("--repeats", type=int, default=4, help="processes per model, precision and warm mode")
    ap.add_argument("--cold-repeats", type=int, default=2)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--instances", type=int, default=2)
    ap.add_argument("--local-cache", default=None,
                    help="where to copy the kernel cache for the local mode (default: a new directory under $TMPDIR)")
    ap.add_argument("--output")
    args = ap.parse_args(argv)

    source = default_cache()
    scratch = tempfile.mkdtemp(prefix="tm-first-md-", dir=os.environ.get("TMPDIR"))
    local = args.local_cache or os.path.join(scratch, "kernels")
    if "local" in args.modes and not os.path.isdir(local):
        shutil.copytree(source, local)
    rows = []
    try:
        for r in range(max(args.repeats, args.cold_repeats)):
            for model in args.model:
                for precision in args.precision:
                    modes = args.modes if r % 2 == 0 else args.modes[::-1]
                    for mode in modes:
                        cold = mode in ("cold", "coldest")
                        if cold and r >= args.cold_repeats or not cold and r >= args.repeats:
                            continue
                        env = {}
                        if mode == "local":
                            env["TM_KERNEL_CACHE"] = local
                        elif cold:
                            env["TM_KERNEL_CACHE"] = tempfile.mkdtemp(prefix="cold-", dir=scratch)
                            if mode == "coldest":
                                env["CUDA_CACHE_DISABLE"] = "1"
                        res = run(model, precision, args.steps, args.instances, env)
                        row = {"model": os.path.basename(model), "precision": precision, "mode": mode, "repeat": r,
                               **{k: v for k, v in res.items() if k != "instances"}}
                        for k, inst in enumerate(res["instances"]):
                            row.update({f"i{k}_{key}": v for key, v in inst.items()})
                        rows.append(row)
                        print(json.dumps(row), flush=True)
                        if cold:
                            shutil.rmtree(env["TM_KERNEL_CACHE"], ignore_errors=True)
                        if args.output:
                            with open(args.output, "w") as f:
                                json.dump(rows, f, indent=1)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    for model in args.model:
        for precision in args.precision:
            for mode in args.modes:
                sel = [r for r in rows if (r["model"], r["precision"], r["mode"]) == (os.path.basename(model), precision, mode)]
                if not sel:
                    continue
                med = lambda key: statistics.median(r[key] for r in sel)
                print(f"{os.path.basename(model):24s} {precision:5s} {mode:5s} n={len(sel)} import {med('import_s'):.2f} s "
                      f"context {1e3 * med('context_s'):.0f} ms | first instance: load {med('i0_load_ms'):.0f} "
                      f"first {med('i0_first_ms'):.0f} warm {med('i0_warm_ms'):.0f} extra {med('i0_extra_ms'):.0f} ms"
                      + (f" | second: load {med('i1_load_ms'):.0f} extra {med('i1_extra_ms'):.0f} ms"
                         if "i1_load_ms" in sel[0] else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
