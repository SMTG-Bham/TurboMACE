#!/usr/bin/env python
"""#301 bound: time one SrTiO3 supercell with its atoms passed in a chosen order (graph mode, E + F + virial).

build_graph_host keeps the input order within a species, so the order the atoms are passed in is the engine's
node order within each species range. One process times one (size, precision, order); threads come from
OMP_NUM_THREADS. Orders:
  natural   ase's `unit * (n, n, n)` order: cells lexicographic (last axis fastest), 5 atoms per cell
  shuffled  a random permutation (seed 7)
  morton    sorted by a Morton (Z-order) key of the wrapped fractional coordinates, 10 bits per axis
  block     a 3x3x3 cell (135 atoms) shuffled, then repeated: blocks of 3x3x3 unit cells in lexicographic order,
            atoms shuffled inside each block (independent shuffle per block; partial blocks at the edge
            when 3 does not divide n)
Prints one "RESULT {json}" line, and with --profile one "PROFILE {json}" line and a top-N table.
--save DIR writes energy and the forces mapped back to natural order (DIR/<size>-<prec>-<order>.npz).
"""
import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, "<project>/scratch/2026-11/supervisor")
import cpu_case_bench as ccb  # noqa: E402  (srtio3, stats, Stderr, aggregate_profile)


def spread10(x):
    import numpy as np

    x = x.astype(np.uint64) & np.uint64(0x3FF)
    x = (x | (x << np.uint64(16))) & np.uint64(0x30000FF)
    x = (x | (x << np.uint64(8))) & np.uint64(0x300F00F)
    x = (x | (x << np.uint64(4))) & np.uint64(0x30C30C3)
    x = (x | (x << np.uint64(2))) & np.uint64(0x9249249)
    return x


def order_perm(at, n_atoms, order):
    import numpy as np

    N = len(at)
    if order == "natural":
        return np.arange(N)
    if order == "shuffled":
        return np.random.default_rng(7).permutation(N)
    if order == "morton":
        f = at.get_scaled_positions(wrap=True)
        q = np.clip(np.floor(f * 1024.0), 0, 1023).astype(np.int64)
        key = spread10(q[:, 0]) | (spread10(q[:, 1]) << np.uint64(1)) | (spread10(q[:, 2]) << np.uint64(2))
        return np.argsort(key, kind="stable")
    if order == "block":
        n = round((n_atoms / 5) ** (1 / 3))
        cell = np.arange(N) // 5
        m0, m1, m2 = np.unravel_index(cell, (n, n, n))
        nb = (n + 2) // 3
        blk = np.ravel_multi_index((m0 // 3, m1 // 3, m2 // 3), (nb, nb, nb))
        r = np.random.default_rng(11).random(N)
        return np.lexsort((r, blk))
    raise SystemExit(f"unknown order {order}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--order", choices=("natural", "shuffled", "morton", "block"), required=True)
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--top", type=int, default=14)
    p.add_argument("--save", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--model", default=os.environ.get("TM_BENCH_MODEL", ccb.DEFAULT_MODEL))
    a = p.parse_args()
    if a.profile:
        os.environ["TM_PROFILE"] = "1"
    import numpy as np
    import turbomace
    from turbomace import _isa, next_graph_version
    from turbomace.neighbors import build_graph

    threads = int(_isa.cpu.num_threads())
    model = turbomace.load(a.model, device="cpu", precision=a.precision)
    nat = ccb.srtio3(a.size)
    perm = order_perm(nat, a.size, a.order)
    at = nat[perm]
    tn = time.perf_counter()
    g, _, _ = build_graph([at], model.r_max, model.species_of)
    nl_ms = (time.perf_counter() - tn) * 1e3
    g.version = next_graph_version()

    def call():
        return model.compute_graph(g, forces=True, virial=True)

    reps = a.repeats or ccb.default_repeats(a.size)
    warm = a.warmup if a.warmup is not None else (3 if a.size < 5000 else 1)
    cap = ccb.Stderr() if a.profile else None
    if cap:
        cap.__enter__()  # captures first and warm-up calls too; aggregate takes medians over all of them
    try:
        tf = time.perf_counter()
        res = call()
        first_ms = (time.perf_counter() - tf) * 1e3
        for _ in range(warm):
            call()
        ts = []
        for _ in range(reps):
            t1 = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t1)
    finally:
        if cap:
            cap.__exit__(None, None, None)
    energy = float(np.atleast_1d(res["energy"])[0])
    if a.save:
        os.makedirs(a.save, exist_ok=True)
        f = np.asarray(res["forces"], dtype=np.float64).reshape(-1, 3)
        fn = np.empty_like(f)
        fn[perm] = f
        np.savez(os.path.join(a.save, f"{a.size}-{a.precision}-{a.order}.npz"), energy=energy, forces=fn,
                 virial=np.asarray(res["dE_dstrain"], dtype=np.float64))
    case = f"SrTiO3-{a.size}-{a.precision}-t{threads}-{a.order}"
    out = {"case": case, "atoms": a.size, "edges": int(len(g.sender)), "precision": a.precision, "threads": threads,
           "order": a.order, "isa": _isa.name, "tag": a.tag, "first_ms": first_ms, "nl_ms": nl_ms, "warmup": warm,
           "profiled": a.profile, "energy": energy, "energy_per_atom": energy / a.size, **ccb.stats(ts),
           "maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0,
           "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID")}
    print("RESULT " + json.dumps(out), flush=True)
    if a.profile:
        agg = ccb.aggregate_profile(cap.text, 1 + warm + reps)
        if agg:
            agg.update({"case": case, "order": a.order, "wall_median_ms": out["median_ms"], "tag": a.tag})
            print("PROFILE " + json.dumps(agg), flush=True)
            print(f"# {case}: wall {out['median_ms']:.3f} ms, ops {agg['ops_sum_median_ms']:.3f} ms")
            for k, v in sorted(agg["by_name"].items(), key=lambda kv: -kv[1])[:a.top]:
                print(f"#   {k:<20s} {v:10.3f} ms {100 * v / out['median_ms']:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
