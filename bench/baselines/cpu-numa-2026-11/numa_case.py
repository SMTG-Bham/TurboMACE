#!/usr/bin/env python
"""#298 quick test: one process of a NUMA placement case (timing, optional op profile, page placement per region).

Threads, binding and memory policy come from the environment and numactl. Per size: graph build, first call,
warm-up, `reps` timed calls (graph mode: compute_graph on a cached graph, energy + forces + virial), then with
--profile the same number of calls with the engine's time record, then the resident pages per NUMA node: the
process total from /proc/self/numa_maps and, when TM_NUMA_MAP names a file (a throwaway engine build that writes
its arena / graph / table address ranges there), the node of every page of each range from move_pages(2).

--sync DIR --rank r --nranks n: n processes started together (one per socket) wait for each other before the timed
calls of each size and keep calling until all have finished them, so every timed call runs with the other socket
busy as well. Prints one line "CASE <json>" per size.
"""
import argparse
import ctypes
import json
import os
import statistics as st
import sys
import time

SUP = os.path.expandvars("$TM_PROJECT/scratch/2026-11/supervisor")  # cpu_case_bench.py: SrTiO3 builder, statistics
sys.path.insert(0, SUP)
import cpu_case_bench as cb  # noqa: E402

SIZE_REPS = {10985: 8, 98415: 3}
PAGE = 4096
SYS_move_pages = 279  # x86_64


def numa_total():
    tot = {}
    with open("/proc/self/numa_maps") as f:
        for line in f:
            parts = line.split()
            kb = 4
            for p in parts:
                if p.startswith("kernelpagesize_kB="):
                    kb = int(p.split("=")[1])
            for p in parts:
                if p.startswith("N") and "=" in p and p[1].isdigit():
                    node, cnt = p[1:].split("=")
                    tot[node] = tot.get(node, 0) + int(cnt) * kb
    return {k: round(v / 1048576, 3) for k, v in sorted(tot.items())}


def pages_by_node(addr, nbytes, max_pages=200000):
    """Fraction of the sampled pages of [addr, addr + nbytes) on each node (move_pages with nodes=NULL)."""
    libc = ctypes.CDLL(None, use_errno=True)
    first = (addr + PAGE - 1) // PAGE * PAGE
    n = max(0, (addr + nbytes - first) // PAGE)
    if n == 0:
        return {}
    step = max(1, n // max_pages)
    idx = range(0, n, step)
    cnt = len(idx)
    pages = (ctypes.c_void_p * cnt)(*[first + i * PAGE for i in idx])
    status = (ctypes.c_int * cnt)()
    r = libc.syscall(SYS_move_pages, 0, ctypes.c_ulong(cnt), pages, None, status, 0)
    if r != 0:
        return {"err": ctypes.get_errno()}
    out = {}
    for s in status:
        k = f"N{s}" if s >= 0 else "absent"
        out[k] = out.get(k, 0) + 1
    return {k: round(v / cnt, 4) for k, v in sorted(out.items())}


def regions():
    path = os.environ.get("TM_NUMA_MAP")
    if not path or not os.path.exists(path):
        return None
    groups, detail = {}, {}
    with open(path) as f:
        for i, line in enumerate(f):
            name, a, b = line.split()
            a, b = int(a, 16), int(b)
            grp = name.split(".")[0]
            d = pages_by_node(a, b)
            g = groups.setdefault(grp, {"bytes": 0, "w": {}})
            g["bytes"] += b
            for k, v in d.items():
                if k != "err":
                    g["w"][k] = g["w"].get(k, 0) + v * b
            detail[f"{i}:{name}"] = {"MB": round(b / 1e6, 1), **d}
    out = {grp: {"GB": round(g["bytes"] / 1e9, 3), **{k: round(v / g["bytes"], 3) for k, v in sorted(g["w"].items())}}
           for grp, g in groups.items()}
    out["detail"] = detail
    return out


def barrier(d, tag, rank, n, timeout=900):
    if not d:
        return
    open(os.path.join(d, f"{tag}.{rank}"), "w").close()
    t0 = time.time()
    while not all(os.path.exists(os.path.join(d, f"{tag}.{r}")) for r in range(n)):
        if time.time() - t0 > timeout:
            print(f"# barrier {tag} timed out", flush=True)
            return
        time.sleep(0.05)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    p.add_argument("--sizes", default="10985,98415")
    p.add_argument("--tag", default="")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--hash", action="store_true")
    p.add_argument("--reps", type=int, default=0)
    p.add_argument("--sync", default="")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--nranks", type=int, default=1)
    p.add_argument("--model", default=os.environ.get("TM_BENCH_MODEL", cb.DEFAULT_MODEL))
    args = p.parse_args()
    import turbomace
    from turbomace import next_graph_version
    from turbomace.neighbors import build_graph

    prov = cb.provenance()
    aff = sorted(os.sched_getaffinity(0))
    T = prov["engine_threads"]
    model = turbomace.load(args.model, device="cpu", precision=args.precision)
    eng = model.engine
    for n_atoms in [int(s) for s in args.sizes.split(",") if s]:
        at = cb.srtio3(n_atoms)
        g, _, _ = build_graph([at], model.r_max, model.species_of)
        g.version = next_graph_version()

        def call():
            return model.compute_graph(g, forces=True, virial=True)

        reps = args.reps or SIZE_REPS.get(n_atoms) or cb.default_repeats(n_atoms)
        res = call()
        try:
            e = float(res["energy"][0])
        except Exception:  # noqa: BLE001
            e = None
        digest = None
        if args.hash:  # energy, forces, virial and per-atom energies, byte for byte
            import hashlib
            import numpy as np
            r = model.compute_graph(g, forces=True, virial=True, node_energy=True)
            h = hashlib.sha256()
            for k in ("energy", "forces", "dE_dstrain", "node_energy"):
                v = r[k]
                v = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
                h.update(np.ascontiguousarray(v).tobytes())
            digest = h.hexdigest()
        call()  # warm-up
        barrier(args.sync, f"ready-{n_atoms}", args.rank, args.nranks)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t)
        ops = None
        if args.profile:
            eng.set_profiling(True)
            tabs = []
            for _ in range(reps):
                eng.reset_profile()
                call()
                rec = eng.profile()
                d = {f"stage {k}": v for k, v in dict(rec["stages"]).items()}
                for op in rec["ops"]:
                    for kk, f in (("fwd", "forward_ms"), ("bwd", "backward_ms")):
                        key = f"{kk} {op['name']}"
                        d[key] = d.get(key, 0.0) + op[f]
                d["total"] = rec["total_ms"]
                tabs.append(d)
            eng.set_profiling(False)
            eng.reset_profile()
            ops = {k: round(st.median(t[k] for t in tabs), 3) for k in tabs[0]}
        if args.sync:  # keep the other socket busy until every rank has finished its timed calls
            open(os.path.join(args.sync, f"done-{n_atoms}.{args.rank}"), "w").close()
            t0 = time.time()
            while not all(os.path.exists(os.path.join(args.sync, f"done-{n_atoms}.{r}")) for r in range(args.nranks)):
                if time.time() - t0 > 900:
                    break
                call()
        if os.environ.get("TM_NUMA_MAP"):
            call()  # the dump describes the previous call's buffers
        out = {"atoms": n_atoms, "edges": int(len(g.sender)), "precision": args.precision, "threads": T,
               "tag": args.tag, "rank": args.rank, "nranks": args.nranks, "reps": reps, "energy": e, "hash": digest,
               "unprofiled": cb.stats(ts), "ops": ops, "numa_gb": numa_total(), "regions": regions(),
               "numactl": os.environ.get("TM_NUMA", ""), "aff": [aff[0], aff[-1], len(aff)],
               "commit": prov["commit"], "host": prov["host"], "isa": prov["isa"]}
        print("CASE " + json.dumps(out), flush=True)
        u = out["unprofiled"]
        print(f"# {args.tag} r{args.rank} {args.precision} {n_atoms} t{T}: med {u['median_ms']:.1f} ms "
              f"(min {u['min_ms']:.1f} max {u['max_ms']:.1f}) numa {out['numa_gb']}", flush=True)


if __name__ == "__main__":
    main()
