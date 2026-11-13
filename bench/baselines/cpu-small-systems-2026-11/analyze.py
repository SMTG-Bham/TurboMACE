#!/usr/bin/env python
"""Tables for #286 from the sweep's JSON lines. Usage: analyze.py sweep-<job>.jsonl > tables.md"""
import json
import statistics as st
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for r in rows:
    r["stage"], _, r["label"] = r["tag"].partition(":")
    r["ms"] = r["unprofiled"]["median_ms"]
SIZES = [5, 10, 20, 40, 80, 135, 200]
SR = lambda r: r["case"].startswith("SrTiO3")  # noqa: E731


def med(v):
    return float(st.median(v))


def rng(v):
    return f"{min(v):.3f}-{max(v):.3f}"


def out(s=""):
    print(s)


def table(header, body):
    out("| " + " | ".join(header) + " |")
    out("|" + "|".join("---" for _ in header) + "|")
    for b in body:
        out("| " + " | ".join(str(x) for x in b) + " |")
    out()


A = [r for r in rows if r["stage"] == "A"]
threads = sorted({r["threads"] for r in A})

# ---- T1 median of per-process medians -------------------------------------------------------------------
out("## A1. Call time, median of the per-process medians (ms); n = number of fresh processes\n")
for prec in ("fp64", "fp32"):
    for mode in ("graph", "compute", "ase"):
        out(f"### {prec}, {mode}\n")
        hdr = ["case", "atoms", "edges"] + [f"{t} thr" for t in threads] + ["best", "t16/best"]
        body = []
        cases = []
        for r in A:
            if r["case"] not in cases:
                cases.append(r["case"])
        for c in cases:
            sel = [r for r in A if r["case"] == c and r["precision"] == prec and r["mode"] == mode]
            if not sel:
                continue
            cells, best = [], None
            for t in threads:
                v = [r["ms"] for r in sel if r["threads"] == t]
                if v:
                    cells.append(f"{med(v):.3f} ({len(v)})")
                    if best is None or med(v) < best[1]:
                        best = (t, med(v))
                else:
                    cells.append("-")
            v16 = [r["ms"] for r in sel if r["threads"] == 16]
            body.append([c, sel[0]["atoms"], sel[0]["edges"]] + cells +
                        [f"{best[0]}" if best else "-", f"{med(v16) / best[1]:.2f}" if v16 and best else "-"])
        table(hdr, body)

# ---- T2 engine shares ------------------------------------------------------------------------------------
out("## A2. Engine time record (graph mode, SrTiO3): per-stage and per-op share of the wall time of the call\n")
for prec in ("fp64", "fp32"):
    for t in (16, 1):
        out(f"### {prec}, {t} threads (median over processes of the per-process medians; ms)\n")
        names = None
        body = []
        for n in SIZES:
            sel = [r for r in A if SR(r) and r["atoms"] == n and r["precision"] == prec and r["threads"] == t
                   and r["mode"] == "graph" and "profile" in r]
            if not sel:
                continue
            P = [r["profile"] for r in sel]
            wall = med([p["wall_ms"] for p in P])
            eng = med([p["engine_ms"] for p in P])
            stages = {k: med([p["stages_ms"].get(k, 0) for p in P]) for k in P[0]["stages_ms"]}
            fw = {k: med([p["fwd_ms"].get(k, 0) for p in P]) for k in P[0]["fwd_ms"]}
            bw = {k: med([p["bwd_ms"].get(k, 0) for p in P]) for k in P[0]["bwd_ms"]}
            body.append((n, wall, eng, stages, fw, bw))
        if not body:
            continue
        opn = sorted({k for b in body for k in list(b[4]) + list(b[5])})
        stn = [k for k in body[0][3] if any(b[3][k] > 0 for b in body)]
        hdr = ["atoms", "profiled call", "engine", "outside engine"] + [f"{k} F+B" for k in opn] + stn
        rows_ = []
        for n, wall, eng, stages, fw, bw in body:
            rows_.append([n, f"{wall:.3f}", f"{eng:.3f}", f"{wall - eng:.3f} ({100 * (wall - eng) / wall:.1f}%)"] +
                         [f"{fw.get(k, 0) + bw.get(k, 0):.3f} ({100 * (fw.get(k, 0) + bw.get(k, 0)) / wall:.0f}%)"
                          for k in opn] + [f"{stages[k]:.3f} ({100 * stages[k] / wall:.1f}%)" for k in stn])
        table(hdr, rows_)

# ---- T3 fixed cost: fit time vs atoms / edges ------------------------------------------------------------
out("## A3. Fit time = a + b * atoms (graph mode, SrTiO3 5-200 atoms; a = cost that does not scale with size)\n")
body = []
for prec in ("fp64", "fp32"):
    for t in threads:
        pts = []
        for n in SIZES:
            v = [r["ms"] for r in A if SR(r) and r["atoms"] == n and r["precision"] == prec and r["threads"] == t
                 and r["mode"] == "graph"]
            e = [r["edges"] for r in A if SR(r) and r["atoms"] == n][:1]
            if v:
                pts.append((n, e[0], med(v)))
        if len(pts) < 4:
            continue
        x = np.array([p[0] for p in pts], float)
        ed = np.array([p[1] for p in pts], float)
        y = np.array([p[2] for p in pts])
        b, a = np.polyfit(x, y, 1)
        be, ae = np.polyfit(ed, y, 1)
        res = y - (a + b * x)
        body.append([prec, t, f"{a:.3f}", f"{b * 1e3:.2f}", f"{ae:.3f}", f"{be * 1e3:.3f}", f"{np.abs(res).max():.3f}",
                     f"{100 * a / y[0]:.0f}% of 5 atoms, {100 * a / y[3]:.0f}% of 40 atoms"])
table(["prec", "threads", "a (ms) vs atoms", "b (us/atom)", "a (ms) vs edges", "b (us/edge)", "max |resid| (ms)",
       "fixed share"], body)

out("### A3b. Intercept a (ms) of the fit of each engine stage and op group against atoms (graph mode)\n")
for prec in ("fp64", "fp32"):
    for t in (16, 1):
        series = defaultdict(list)
        for n in SIZES:
            sel = [r["profile"] for r in A if SR(r) and r["atoms"] == n and r["precision"] == prec
                   and r["threads"] == t and r["mode"] == "graph" and "profile" in r]
            if not sel:
                continue
            for k in sel[0]["stages_ms"]:
                series["stage " + k].append((n, med([p["stages_ms"][k] for p in sel])))
            for k in sel[0]["fwd_ms"]:
                series["op " + k].append((n, med([p["fwd_ms"][k] + p["bwd_ms"][k] for p in sel])))
            series["engine total"].append((n, med([p["engine_ms"] for p in sel])))
            series["outside engine"].append((n, med([p["wall_ms"] - p["engine_ms"] for p in sel])))
        body = []
        for k, v in series.items():
            if len(v) < 4:
                continue
            x = np.array([q[0] for q in v], float)
            y = np.array([q[1] for q in v])
            b, a = np.polyfit(x, y, 1)
            body.append([k, f"{a:+.4f}", f"{b * 1e3:.2f}", f"{y[0]:.4f}", f"{y[3]:.4f}"])
        out(f"{prec}, {t} threads\n")
        table(["item", "a (ms)", "b (us/atom)", "ms at 5 atoms", "ms at 40 atoms"], sorted(body, key=lambda r: -abs(float(r[1]))))

# ---- T4 compute/ase pieces -------------------------------------------------------------------------------
out("## A4. compute() and ASE: where the call goes (ms, median over processes of per-process medians)\n")
for prec in ("fp64", "fp32"):
    for t in (16, 4, 1):
        for mode in ("compute", "ase"):
            body = []
            for c in ["SrTiO3-5", "SrTiO3-20", "SrTiO3-40", "SrTiO3-135", "SrTiO3-200", "ZnO-32", "C6H6"]:
                sel = [r for r in A if r["case"] == c and r["precision"] == prec and r["threads"] == t
                       and r["mode"] == mode and "pieces_ms" in r and "profile" in r]
                if not sel:
                    continue
                g = [r for r in A if r["case"] == c and r["precision"] == prec and r["threads"] == t
                     and r["mode"] == "graph"]
                wall = med([r["ms"] for r in sel])
                eng = med([r["profile"]["engine_ms"] for r in sel])
                pc = {k: med([r["pieces_ms"].get(k, 0) for r in sel]) for k in sorted({k for r in sel for k in r["pieces_ms"]})}
                cg = pc.get("compute_graph", 0)
                body.append([c, f"{wall:.3f}", f"{med([r['ms'] for r in g]):.3f}" if g else "-", f"{eng:.3f}",
                             f"{cg - eng:.3f}", " ".join(f"{k}={v:.3f}" for k, v in pc.items() if k != "compute_graph"),
                             f"{wall - cg:.3f}"])
            if body:
                out(f"### {prec}, {t} threads, {mode}\n")
                table(["case", "call", "graph-mode call", "engine", "binding+alloc (compute_graph - engine)",
                       "other pieces (ms)", "call - compute_graph"], body)

# ---- T7 regions ------------------------------------------------------------------------------------------
out("## D. OpenMP parallel regions per call (LD_PRELOAD count of GOMP_parallel*, barriers)\n")
body = []
for r in rows:
    if r["stage"] == "D" and "gomp_per_call" in r:
        g = r["gomp_per_call"]
        body.append([r["precision"], r["threads"], r["case"], r["mode"], r["atoms"], r["edges"], int(g["parallel"]),
                     int(g["parallel_loop"]), int(g["barrier"]), int(g["loop_end"])])
table(["prec", "thr", "case", "mode", "atoms", "edges", "parallel", "parallel_loop", "barrier", "loop_end"], body)

# ---- T5 bimodality ---------------------------------------------------------------------------------------
out("## B. 40-atom call, graph mode, per fresh process (median of 100 calls, ms), by variant\n")
B = [r for r in rows if r["stage"] == "B" and r["mode"] == "graph"]
for prec in ("fp64", "fp32"):
    body = []
    allv = sorted(r["ms"] for r in B if r["precision"] == prec and r["label"] == "default")
    for lab in dict.fromkeys(r["label"] for r in B):
        v = [r["ms"] for r in B if r["precision"] == prec and r["label"] == lab]
        if not v:
            continue
        body.append([lab, len(v), " ".join(f"{x:.2f}" for x in sorted(v)), f"{min(v):.3f}", f"{med(v):.3f}", f"{max(v):.3f}",
                     f"{100 * (max(v) / min(v) - 1):.1f}%"])
    out(f"### {prec}\n")
    table(["variant", "n", "sorted per-process medians", "min", "median", "max", "max/min-1"], body)

out("### B2. Default variant: process median against the CPUs the threads ended on and the per-stage/op times\n")
for prec in ("fp64", "fp32"):
    sel = sorted([r for r in B if r["precision"] == prec and r["label"] == "default"], key=lambda r: r["ms"])
    body = []
    for r in sel:
        p = r.get("profile", {})
        top = sorted(((v, k) for k, v in {**{"F " + k: v for k, v in p.get("fwd_ms", {}).items()},
                                           **{"B " + k: v for k, v in p.get("bwd_ms", {}).items()}}.items()), reverse=True)[:4]
        body.append([r["pid"], f"{r['ms']:.3f}", f"{r['unprofiled']['min_ms']:.3f}", f"{r['first_ms']:.2f}",
                     f"{p.get('engine_ms', 0):.3f}", " ".join(f"{k}:{v:.2f}" for v, k in top),
                     ",".join(str(c) for c in r["cpus"]["threads"])])
    out(f"{prec}\n")
    table(["pid", "median", "min", "first call", "engine (profiled)", "top ops", "thread cpus (last)"], body)

# ---- T6 wait policy --------------------------------------------------------------------------------------
out("## C. Wait policy / spin count: median of per-process medians (ms) and change against default\n")
C = [r for r in rows if r["stage"] == "C"]
for r in C:
    r["var"] = r["label"].rsplit("-r", 1)[0]
for prec in ("fp64", "fp32"):
    for t in (16, 4):
        for mode in ("graph", "ase"):
            body = []
            vars_ = list(dict.fromkeys(r["var"] for r in C))
            for c in ["SrTiO3-5", "SrTiO3-20", "SrTiO3-40", "SrTiO3-135", "SrTiO3-200"]:
                base = [r["ms"] for r in C if r["var"] == "default" and r["case"] == c and r["precision"] == prec
                        and r["threads"] == t and r["mode"] == mode]
                if not base:
                    continue
                cells = []
                for v in vars_:
                    x = [r["ms"] for r in C if r["var"] == v and r["case"] == c and r["precision"] == prec
                         and r["threads"] == t and r["mode"] == mode]
                    cells.append(f"{med(x):.3f} ({100 * (med(x) / med(base) - 1):+.1f}%)" if x else "-")
                body.append([c] + cells)
            if body:
                out(f"### {prec}, {t} threads, {mode}\n")
                table(["case"] + vars_, body)
