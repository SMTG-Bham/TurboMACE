#!/usr/bin/env python
"""Engine time record (#284) of MACE-OMAT-0 medium on SrTiO3 supercells: per-op and per-stage times.

Run with the worktree's venv python, threads and pinning from the environment (as cpu_case_bench.py). Per size:
the first call (graph build and spline tables) profiled on its own, warm-up, `reps` unprofiled timed calls, then
`reps` profiled calls one by one (compute_graph on the cached graph, energy + forces + virial). Prints one line
"PROF <json>" per case with the per-call medians of every stage and op and of the call's wall time.
"""
import argparse
import json
import os
import statistics as st
import sys
import time

SUP = "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/supervisor"
sys.path.insert(0, SUP)
import cpu_case_bench as cb  # noqa: E402


def med_table(tables):
    """Per-key medians of per-call profile tables (bench.suite.profile_table with calls=1)."""
    t0 = tables[0]
    out = {k: st.median(t[k] for t in tables)
           for k in ("wall_ms", "engine_ms", "recorded_ms", "coverage", "outside_engine_ms", "op_forward_ms",
                     "op_backward_ms")}
    out["coverage_min"] = min(t["coverage"] for t in tables)
    out["engine_coverage"] = st.median(t["recorded_ms"] / t["engine_ms"] for t in tables)
    out["stages_ms"] = {k: st.median(t["stages_ms"][k] for t in tables) for k in t0["stages_ms"]}
    out["ops"] = [{"index": op["index"], "name": op["name"],
                   "forward_ms": st.median(t["ops"][i]["forward_ms"] for t in tables),
                   "backward_ms": st.median(t["ops"][i]["backward_ms"] for t in tables)}
                  for i, op in enumerate(t0["ops"])]
    parts = {}
    for t in tables:
        for p in t["parts"]:
            parts.setdefault((p["op"], p["part"]), []).append(p["ms"])
    out["parts"] = [{"op": k[0], "part": k[1], "ms": st.median(v)} for k, v in sorted(parts.items())]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    p.add_argument("--sizes", default="40,320,1080,10985")
    p.add_argument("--reps", type=int, default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--model", default=os.environ.get("TM_BENCH_MODEL", cb.DEFAULT_MODEL))
    args = p.parse_args()
    import numpy as np
    import turbomace
    from turbomace import next_graph_version
    from turbomace.neighbors import build_graph

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(turbomace.__file__))))
    sys.path.insert(0, root)
    from bench.suite import profile_table

    prov = cb.provenance()
    model = turbomace.load(args.model, device="cpu", precision=args.precision)
    eng = model.engine
    for n_atoms in [int(s) for s in args.sizes.split(",") if s]:
        at = cb.srtio3(n_atoms)
        g, _, _ = build_graph([at], model.r_max, model.species_of)
        g.version = next_graph_version()

        def call():
            return model.compute_graph(g, forces=True, virial=True)

        def profiled():
            eng.reset_profile()
            t = time.perf_counter_ns()
            call()
            w = time.perf_counter_ns() - t
            return profile_table(eng.profile(), [w], 1)

        reps = args.reps or cb.default_repeats(n_atoms)
        warm = 3 if n_atoms < 5000 else 1
        eng.set_profiling(True)
        first = profiled()
        eng.set_profiling(False)
        eng.reset_profile()
        for _ in range(warm):
            call()
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t)
        eng.set_profiling(True)
        tables = [profiled() for _ in range(reps)]
        eng.set_profiling(False)
        eng.reset_profile()
        out = {"case": f"SrTiO3-{n_atoms}-{args.precision}-t{prov['engine_threads']}", "atoms": n_atoms,
               "edges": int(len(g.sender)), "precision": args.precision, "threads": prov["engine_threads"],
               "isa": prov["isa"], "tag": args.tag, "reps": reps, "unprofiled": cb.stats(ts),
               "profiled": med_table(tables), "first_call": first, "prov": prov}
        print("PROF " + json.dumps(out), flush=True)
        q = out["profiled"]
        print(f"# {out['case']} {args.tag}: unprofiled {out['unprofiled']['median_ms']:.3f} ms, profiled wall "
              f"{q['wall_ms']:.3f} engine {q['engine_ms']:.3f} recorded {q['recorded_ms']:.3f} "
              f"coverage {100 * q['coverage']:.2f}% (min {100 * q['coverage_min']:.2f}%)", flush=True)
    del np


if __name__ == "__main__":
    main()
