"""Cost of storing CUDA spline grid hints on a shared filesystem against the search they save (#1024, from #929).

The SM100 device table builder keeps the interval counts of a fresh Agnesi search as a small ``.grid`` file in the
kernel cache (``TM_KERNEL_CACHE``) and validates them on the next preparation instead of searching again. Six-pair
fp64 tables (MPA-0 BaTiO3, an Al/Ni/Cu alloy) are eligible since #929. For each case and each cache directory
(``--dirs name=path``, for example the home filesystem and the job's local disk) this script runs fresh processes,
one model load each, in three arms:

* ``off``: ``TM_TABLE_CACHE=0`` (search, no lookup, no store);
* ``write``: no ``.grid`` file in the directory (search, failed lookup, store);
* ``hit``: the ``.grid`` file the ``write`` arm left (lookup and validation, no search).

Each directory is primed first with the compiled kernels (an untimed process that also checks, under ``TM_DEBUG``,
that the second preparation reports ``validated cached grid``). The timer covers the first ``compute`` with energy,
forces and stress and the device synchronisation; it excludes imports and the model load. The arms rotate between
rounds and the directories alternate. ``--micro`` also times the store and lookup system calls alone (unique
temporary file, write, close, rename; open, read, close) with the size of the real ``.grid`` file.

    python -m bench.grid_hint_store $TM_REPEATED_MPA0 --dirs home=$HOME/.cache/tm-hints local=$TMPDIR/tm-hints
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

ARMS = ("off", "write", "hit")
CASES = ("bto20480", "alloy4096")


def atoms_for(case: str):
    """The #929 inputs: BaTiO3 20,480 or the Si 4,096 geometry with atomic numbers 13, 28, 29 in turn."""
    import numpy as np

    from bench.compare_native import _reference_atoms

    at = _reference_atoms("bto20480" if case == "bto20480" else "si4096")
    if case == "alloy4096":
        at.numbers[:] = np.resize([13, 28, 29], len(at))
    rng = np.random.default_rng(159)
    at.positions += rng.uniform(-0.003, 0.003, at.positions.shape)
    return at


def child(spec: dict) -> dict:
    import torch  # noqa: F401  (import order under CUDA)

    from turbomace import load

    at = atoms_for(spec["case"])
    t0 = time.perf_counter()
    model = load(spec["model"], device="cuda", precision="fp64")
    t_load = time.perf_counter() - t0
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.compute(at, forces=True, stress=True)
    torch.cuda.synchronize()
    t_first = time.perf_counter() - t0
    return {"load_s": t_load, "first_ms": 1e3 * t_first, "energy": float(out["energy"]),
            "spline_error": float(model.spline_error)}


def run(spec: dict, env: dict) -> dict:
    e = {**os.environ, **{k: str(v) for k, v in env.items()}}
    p = subprocess.run([sys.executable, "-m", "bench.grid_hint_store", "--child", json.dumps(spec)], env=e,
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    res = json.loads(p.stdout.strip().splitlines()[-1])
    res["stderr"] = p.stderr
    return res


def grids(path: str) -> list:
    return sorted(f for f in os.listdir(path) if f.endswith(".grid"))


MARKER = ".grid-hint-store"


def prime(spec: dict, path: str) -> dict:
    """Compile the kernels into ``path``, then check that a second preparation validates the stored grid."""
    if os.path.exists(path):
        if not os.path.exists(os.path.join(path, MARKER)):  # never wipe a real kernel cache
            raise SystemExit(f"{path} exists and was not made by this script; pass a new directory")
        shutil.rmtree(path)
    os.makedirs(path)
    open(os.path.join(path, MARKER), "w").close()
    first = run(spec, {"TM_KERNEL_CACHE": path, "TM_DEBUG": 1})
    stored = grids(path)
    second = run(spec, {"TM_KERNEL_CACHE": path, "TM_DEBUG": 1})
    return {"stored": stored, "bytes": [os.path.getsize(os.path.join(path, f)) for f in stored],
            "first_search": "validated cached grid" not in first["stderr"],
            "second_hit": "validated cached grid" in second["stderr"]}


def micro(path: str, size: int, n: int) -> dict:
    """Median microseconds of the store (unique temporary file, write, close, rename) and of a lookup."""
    payload = os.urandom(size)
    store, look = [], []
    for i in range(n):
        dst = os.path.join(path, f"micro-{i}.grid")
        tmp = f"{dst}.tmp.{os.getpid()}.{i}"
        t0 = time.perf_counter()
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
        os.write(fd, payload)
        os.close(fd)
        os.rename(tmp, dst)
        store.append(time.perf_counter() - t0)
    for i in range(n):
        t0 = time.perf_counter()
        fd = os.open(os.path.join(path, f"micro-{i}.grid"), os.O_RDONLY | os.O_CLOEXEC)
        os.read(fd, size + 64)
        os.close(fd)
        look.append(time.perf_counter() - t0)
    for i in range(n):
        os.unlink(os.path.join(path, f"micro-{i}.grid"))
    q = lambda xs: (1e6 * statistics.median(xs), 1e6 * sorted(xs)[int(0.95 * (len(xs) - 1))])
    (sm, s95), (lm, l95) = q(store), q(look)
    return {"store_us": sm, "store_p95_us": s95, "lookup_us": lm, "lookup_p95_us": l95, "n": n, "bytes": size}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("model", nargs="?", help="MPA-0 medium .tmace (TM_REPEATED_MPA0)")
    ap.add_argument("--dirs", nargs="+", default=[], metavar="NAME=PATH",
                    help="kernel cache directories to compare: new, or made by an earlier run (then recreated)")
    ap.add_argument("--cases", nargs="+", default=list(CASES), choices=CASES)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--micro", type=int, default=0, help="also time N store and lookup system calls per directory")
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
        return 0
    if not args.model or not args.dirs:
        ap.error("a model and at least one --dirs NAME=PATH are required")
    dirs = dict(d.split("=", 1) for d in args.dirs)
    out = {"model": os.path.basename(args.model), "dirs": {}, "rows": []}
    for case in args.cases:
        spec = {"case": case, "model": args.model}
        for name, path in dirs.items():
            facts = prime(spec, path)
            out["dirs"][f"{case} {name}"] = facts
            print(f"{case} {name}: primed {facts}", flush=True)
            if not (facts["stored"] and facts["first_search"] and facts["second_hit"]):
                raise SystemExit(f"{case} {name}: the grid was not stored and reused: {facts}")
            if args.micro:
                facts["micro"] = micro(path, facts["bytes"][0], args.micro)
                print(f"{case} {name}: micro {facts['micro']}", flush=True)
        for r in range(args.rounds):
            order = ARMS if r % 2 == 0 else ("write", "hit", "off")
            names = list(dirs) if r % 2 == 0 else list(dirs)[::-1]
            for name in names:
                path = dirs[name]
                for arm in order:
                    if arm == "write":
                        for f in grids(path):
                            os.unlink(os.path.join(path, f))
                    env = {"TM_KERNEL_CACHE": path, **({"TM_TABLE_CACHE": 0} if arm == "off" else {})}
                    res = run(spec, env)
                    res.pop("stderr")
                    present = bool(grids(path))
                    row = {"case": case, "dir": name, "arm": arm, "round": r, "grid_after": present, **res}
                    out["rows"].append(row)
                    print(json.dumps(row), flush=True)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(out, f, indent=1)
    for case in args.cases:
        for name in dirs:
            med = {a: statistics.median(x["first_ms"] for x in out["rows"]
                                        if (x["case"], x["dir"], x["arm"]) == (case, name, a)) for a in ARMS}
            print(f"{case:10s} {name:8s} off {med['off']:8.2f}  write {med['write']:8.2f}  hit {med['hit']:8.2f} ms  "
                  f"write-off {med['write'] - med['off']:+7.2f}  off-hit {med['off'] - med['hit']:+7.2f} ms", flush=True)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
