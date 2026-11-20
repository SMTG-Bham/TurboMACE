#!/usr/bin/env python
"""Thread-scaling case for #285: timing, engine time record, CPU time, clock and page placement in one process.

Run with the worktree's venv python; threads, pinning and memory policy come from the environment / numactl.
Per size: the first call (graph build + spline tables) profiled on its own, warm-up, `reps` unprofiled timed calls
(wall and process CPU time from getrusage), then `reps` profiled calls one by one with the clock sampler running
(per-stage and per-op medians), then the process's resident pages per NUMA node (/proc/self/numa_maps).
Prints one line "CASE <json>" per size.
"""
import argparse
import json
import os
import resource
import signal
import statistics as st
import subprocess
import sys
import tempfile
import time

SUP = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/supervisor"
sys.path.insert(0, SUP)
import cpu_case_bench as cb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE_REPS = {1080: 10, 10985: 4, 98415: 3}


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def numa_pages():
    """Resident bytes per NUMA node of this process (GB), from /proc/self/numa_maps."""
    tot = {}
    try:
        with open("/proc/self/numa_maps") as f:
            for line in f:
                kb = 4
                parts = line.split()
                for p in parts:
                    if p.startswith("kernelpagesize_kB="):
                        kb = int(p.split("=")[1])
                for p in parts:
                    if p.startswith("N") and "=" in p and p[1].isdigit():
                        node, cnt = p[1:].split("=")
                        tot[node] = tot.get(node, 0) + int(cnt) * kb
    except OSError:
        return None
    return {k: v / 1048576 for k, v in sorted(tot.items())}


def profile_table(record, wall_ns):
    stages = dict(record["stages"])
    ops = {}
    for op in record["ops"]:
        ops[f"fwd {op['name']}"] = ops.get(f"fwd {op['name']}", 0.0) + op["forward_ms"]
        ops[f"bwd {op['name']}"] = ops.get(f"bwd {op['name']}", 0.0) + op["backward_ms"]
    return {"wall_ms": wall_ns * 1e-6, "engine_ms": record["total_ms"], "stages": stages, "ops": ops}


def med(tables):
    out = {"wall_ms": st.median(t["wall_ms"] for t in tables), "engine_ms": st.median(t["engine_ms"] for t in tables)}
    out["stages"] = {k: st.median(t["stages"][k] for t in tables) for k in tables[0]["stages"]}
    out["ops"] = {k: st.median(t["ops"][k] for t in tables) for k in tables[0]["ops"]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    p.add_argument("--sizes", default="1080,10985")
    p.add_argument("--mode", choices=("graph", "compute"), default="graph")
    p.add_argument("--tag", default="")
    p.add_argument("--noprofile", action="store_true")
    p.add_argument("--model", default=os.environ.get("TM_BENCH_MODEL", cb.DEFAULT_MODEL))
    args = p.parse_args()
    import numpy as np  # noqa: F401
    import turbomace
    from turbomace import next_graph_version
    from turbomace.neighbors import build_graph

    prov = cb.provenance()
    prov["affinity"] = sorted(os.sched_getaffinity(0))
    prov["numactl"] = os.environ.get("TM_NUMA", "")
    T = prov["engine_threads"]
    t0 = time.perf_counter()
    model = turbomace.load(args.model, device="cpu", precision=args.precision)
    load_ms = (time.perf_counter() - t0) * 1e3
    eng = model.engine
    for n_atoms in [int(s) for s in args.sizes.split(",") if s]:
        at = cb.srtio3(n_atoms)
        g, _, _ = build_graph([at], model.r_max, model.species_of)
        g.version = next_graph_version()
        if args.mode == "graph":
            def call():
                return model.compute_graph(g, forces=True, virial=True)
        else:
            def call():
                return model.compute([at], forces=True, stress=True)

        def profiled():
            eng.reset_profile()
            t = time.perf_counter_ns()
            call()
            w = time.perf_counter_ns() - t
            return profile_table(eng.profile(), w)

        reps = SIZE_REPS.get(n_atoms) or cb.default_repeats(n_atoms)
        warm = 3 if n_atoms < 5000 else 1
        eng.set_profiling(True)
        first = profiled()
        eng.set_profiling(False)
        eng.reset_profile()
        for _ in range(warm):
            call()
        ts, cs = [], []
        for _ in range(reps):
            c = cpu_s()
            t = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t)
            cs.append(cpu_s() - c)
        out = {"atoms": n_atoms, "edges": int(len(g.sender)), "precision": args.precision, "mode": args.mode,
               "threads": T, "tag": args.tag, "reps": reps, "load_ms": load_ms,
               "first_call": {"wall_ms": first["wall_ms"], "graph_ms": first["stages"].get("graph"),
                              "prepare_ms": first["stages"].get("prepare")},
               "unprofiled": cb.stats(ts),
               "cpu_per_call_s": st.median(cs), "util": st.median(c / (w * T) for c, w in zip(cs, ts))}
        if not args.noprofile:
            fd, clk = tempfile.mkstemp(prefix="clk-", suffix=".json", dir=os.environ.get("TMPDIR"))
            os.close(fd)
            sp = subprocess.Popen([sys.executable, os.path.join(HERE, "clock_sampler.py"), clk, "0.5"])
            eng.set_profiling(True)
            tables = [profiled() for _ in range(reps)]
            eng.set_profiling(False)
            eng.reset_profile()
            if n_atoms < 5000:  # keep the sampler window at least a few samples long
                tend = time.time() + 2.0
                eng.set_profiling(False)
                while time.time() < tend:
                    call()
            sp.send_signal(signal.SIGTERM)
            sp.wait(timeout=30)
            try:
                with open(clk) as f:
                    c = json.load(f)
            except (OSError, ValueError):
                c = None
            os.unlink(clk)
            out["profiled"] = med(tables)
            if c:
                busy = {int(k): v for k, v in c["busy"].items()}
                mhz = {int(k): v for k, v in c["mhz"].items()}
                act = [k for k, v in busy.items() if v > 0.5]
                out["clock"] = {"samples": c["samples"], "seconds": c["seconds"], "busy_cpus": len(act),
                                "mhz_busy_mean": st.mean(mhz[k] for k in act) if act else None,
                                "mhz_busy_min": min(mhz[k] for k in act) if act else None,
                                "busy_mean_affinity": st.mean(busy.get(k, 0) for k in prov["affinity"][:T]),
                                "pkg_watts": c["pkg_watts"],
                                "mhz": {k: round(v) for k, v in sorted(mhz.items())},
                                "busy": {k: round(v, 3) for k, v in sorted(busy.items())}}
        out["numa_gb"] = numa_pages()
        out["prov"] = prov
        print("CASE " + json.dumps(out), flush=True)
        u = out["unprofiled"]
        ck = out.get("clock") or {}
        print(f"# {args.tag} {args.precision} {args.mode} {n_atoms} t{T}: med {u['median_ms']:.2f} ms "
              f"(q1 {u['q1_ms']:.2f} q3 {u['q3_ms']:.2f}) util {out['util']:.3f} "
              f"MHz {ck.get('mhz_busy_mean') or 0:.0f} busy_cpus {ck.get('busy_cpus')} numa {out['numa_gb']}",
              flush=True)


if __name__ == "__main__":
    main()
