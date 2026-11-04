"""Plots for the plan-2026-11 benchmark records. Usage: python -m bench.plan.plots [outdir]"""
import glob, json, os, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baselines", "plan-2026-11")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, "plots")
os.makedirs(OUT, exist_ok=True)
# Okabe-Ito (colour-blind safe), fixed per package so colour follows the entity
COL = {"tm": "#0072B2", "tm-tiled": "#56B4E9", "sx-cap": "#D55E00", "sx-thr": "#E69F00",
       "mt": "#999999", "mt-cueq": "#009E73", "vesin": "#CC79A7", "matscipy": "#999999",
       "ase": "#000000", "torch-sim": "#009E73", "ts-tm": "#56B4E9", "ts-mt": "#009E73", "ase-tm": "#0072B2", "ase-mt": "#000000"}
LAB = {"tm": "TurboMACE", "tm-tiled": "TurboMACE (tiled)", "sx-cap": "Symmetrix\ncapacity", "sx-thr": "Symmetrix\nthroughput",
       "mt": "mace-torch", "mt-cueq": "mace-torch + cuEquivariance", "vesin": "vesin", "matscipy": "matscipy",
       "ase": "ASE", "torch-sim": "torch-sim", "ts-tm": "torch-sim + TurboMACE", "ts-mt": "torch-sim + mace-torch",
       "ase-tm": "ASE + TurboMACE", "ase-mt": "ASE + mace-torch"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 150})


def load(row, pkg=None):
    out = []
    for f in sorted(glob.glob(f"{D}/{row}-*.jsonl")):
        name = os.path.basename(f)[len(row) + 1:-6]
        if "invalid" in name or "misclass" in name: continue
        if pkg and name != pkg: continue
        for l in open(f):
            if l.strip():
                r = json.loads(l); r["_f"] = name; out.append(r)
    return out


def series(recs, key="atoms"):
    d = {}
    for r in recs: d[r[key]] = r  # later records win
    return sorted(d.items())


def spd(r): return r["metric"].get("atom_steps_per_s")


def line_plot(ax, recs, pk=lambda r: r["package"], x=lambda r: r["atoms"]):
    g = defaultdict(list)
    for r in recs:
        if r["status"] == "ok" and spd(r): g[pk(r)].append(r)
    for p, rs in g.items():
        pts = sorted({x(r): spd(r) for r in rs}.items())
        ax.plot(*zip(*pts), "o-", ms=4, lw=1.6, color=COL.get(p, "k"), label=LAB.get(p, p))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylabel("atom-steps/s"); ax.legend(fontsize=8, frameon=False)


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("wrote", name)


# 1. GPU P1: speed vs size
for prec in ("fp32", "fp64"):
    rs = [r for r in load("P1") if r["device"].startswith("A100") and r["precision"] == prec and r["outputs"] == "efs"
          and (r["package"] != "tm" or r["scope"] == "graph") and r["scope"] in ("graph", "ase")]
    if rs:
        fig, ax = plt.subplots(figsize=(6.5, 4.2)); line_plot(ax, rs); ax.set_xlabel("atoms")
        ax.set_title(f"A100-80GB, OMAT-0 medium, SrTiO3, E+F+S, {prec}"); save(fig, f"p1_gpu_{prec}")

# 2. capacity
caps = {}
for r in load("C1"):
    if r["status"] == "ok": caps[(r["_f"], r["precision"])] = max(caps.get((r["_f"], r["precision"]), 0), r["atoms"])
if caps:
    pk = [p for p in ("mt", "mt-cueq", "sx-thr", "sx-cap", "tm", "tm-tiled") if any(k[0] == p for k in caps)]
    fig, ax = plt.subplots(figsize=(6.5, 4)); w = .38
    for i, prec in enumerate(("fp32", "fp64")):
        xs = [j + (i - .5) * w for j in range(len(pk))]
        ys = [caps.get((p, prec), 0) for p in pk]
        ax.bar(xs, ys, w - .04, color=[COL[p] for p in pk], alpha=1 if i == 0 else .55, label=prec)
        for x_, y_ in zip(xs, ys):
            if y_: ax.text(x_, y_ * 1.15, f"{y_/1e6:.2f}M" if y_ >= 1e6 else f"{y_/1e3:.0f}k", ha="center", fontsize=7)
    ax.set_xticks(range(len(pk))); ax.set_xticklabels([LAB[p].replace(" (", "\n(").replace(" + ", "\n+ ") for p in pk], fontsize=7)
    ax.set_yscale("log"); ax.set_ylabel("largest atoms (E+F+S)"); ax.set_title("Capacity, A100-80GB (solid fp32, light fp64)")
    ax.grid(axis="x", visible=False); save(fig, "c1_capacity")

# 3. memory per atom (C2)
rs = [r for r in load("C2") if r["status"] == "ok" and r["metric"].get("peak_mem_mb")]
if rs:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    g = defaultdict(dict)
    for r in rs: g[r["_f"]][r["atoms"]] = r["metric"]["peak_mem_mb"]
    for p, d in g.items():
        pts = sorted(d.items()); ax.plot(*zip(*pts), "o-", ms=4, color=COL.get(p, "k"), label=LAB.get(p, p))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("atoms"); ax.set_ylabel("peak device memory (MB)")
    ax.legend(fontsize=8, frameon=False); ax.set_title("Memory vs size (C2, A100-80GB)"); save(fig, "c2_memory")

# 4. batched throughput P2
rs = [r for r in load("P2") if r["status"] == "ok" and spd(r)]
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    sizes = sorted({r["atoms"] for r in rs})[:2]
    for ax, n in zip(axs, sizes):
        line_plot(ax, [r for r in rs if r["atoms"] == n and r["precision"] == "fp32"], x=lambda r: r["batch"])
        ax.set_title(f"{n} atoms per structure"); ax.set_xlabel("batch size")
    save(fig, "p2_batch")

# 5. CPU P1 (ASE scope, 16 threads); the dashed TurboMACE line is main after the skin-edge fix
# (bench/cpu_vs_sx, CPU-SPEEDUP.md table, ms per call -> atom-steps/s)
CPU_VS_SX = {"fp64": {40: (9.25, 11.8, 11.4), 135: (20.7, 25.4, 22.1), 1000: (116.8, 118.2, 101.2),
                      4000: (459.7, 461.9, 386.8), 10000: (1153.7, 1144.1, 957.9)},
             "fp32": {40: (6.81, 7.4, 6.95), 135: (12.5, 14.9, 12.5), 1000: (60.5, 66.9, 56.4),
                      4000: (226.0, 255.2, 211.5), 10000: (562.7, 632.0, 522.6)}}
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, prec in zip(axs, ("fp64", "fp32")):
    rs = [r for r in load("P1") if r["device"] == "IceLake" and r["precision"] == prec and r["scope"] == "ase"]
    line_plot(ax, rs); ax.set_xlabel("atoms"); ax.set_title(f"Ice Lake, 16 threads, ASE scope, {prec}")
    n = sorted(CPU_VS_SX[prec])
    ax.plot(n, [k * 1000 / CPU_VS_SX[prec][k][2] for k in n], "o--", ms=4, color=COL["tm"], label="TurboMACE (skin-edge fix)")
    ax.legend(fontsize=8, frameon=False)
save(fig, "p1_cpu")

# 6. CPU strong scaling S1 (fp64, 4000 atoms)
rs = [r for r in load("S1") if r["status"] == "ok" and r["precision"] == "fp64"]
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for n, ax in zip((1000, 4000), axs):
        g = defaultdict(dict)
        for r in rs:
            if r["atoms"] == n: g[r["package"]][r["threads"]] = spd(r)
        for p, d in g.items():
            pts = sorted(d.items()); ax.plot(*zip(*pts), "o-", color=COL.get(p, "k"), label=LAB.get(p, p))
        ts = [1, 2, 4, 8, 16]; base = max((g[p].get(1, 0) for p in g), default=0)
        ax.plot(ts, [base * t for t in ts], "k:", lw=1, label="ideal (best 1-thread)")
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("threads"); ax.set_ylabel("atom-steps/s")
        ax.set_title(f"Strong scaling, {n} atoms, fp64"); ax.legend(fontsize=8, frameon=False)
    save(fig, "s1_cpu_scaling")

# 7. neighbour lists K8
rs = [r for r in load("K8") if r["status"] == "ok" and r["metric"].get("ms_per_call") and "cubic" in r.get("structure", "") and not r.get("skin")]
if rs:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    g = defaultdict(dict)
    for r in rs: g[r["package"]][r["atoms"]] = r["metric"]["ms_per_call"]
    for p, d in g.items():
        pts = sorted(d.items()); ax.plot(*zip(*pts), "o-", ms=4, color=COL.get(p, "k"), label=LAB.get(p, p))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("atoms"); ax.set_ylabel("ms per build")
    ax.legend(fontsize=8, frameon=False); ax.set_title("Neighbour list, cutoff 6 A, 16 threads"); save(fig, "k8_neighbour_list")


# ---------------------------------------------------------------- G1 rows (D1-D5, U2, F1)
def vv(r): return r.get("variant") or {}


# D5 interface overhead
rs = [r for r in load("D5") if r["status"] == "ok" and r["precision"] == "fp32"]
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    g = defaultdict(dict)
    for r in rs: g[(r["package"], r["scope"])][r["atoms"]] = r["metric"]["ms_per_call"]
    for (p, sc), d in sorted(g.items()):
        pts = sorted(d.items())
        axs[0].plot(*zip(*pts), "o-" if sc != "graph" else "s--", ms=4, color=COL.get(p, "k"), label=f"{LAB.get(p, p)} ({sc})")
    axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("atoms"); axs[0].set_ylabel("ms per call")
    axs[0].legend(fontsize=7, frameon=False); axs[0].set_title("A100-80GB, OMAT-0, SrTiO3, fp32, E+F+S")
    base = g.get(("tm", "graph"), {})
    for (p, sc), d in sorted(g.items()):
        if (p, sc) == ("tm", "graph"): continue
        pts = sorted((n, (t - base[n]) * 1e3) for n, t in d.items() if n in base)
        if pts: axs[1].plot(*zip(*pts), "o-", ms=4, color=COL.get(p, "k"), label=f"{LAB.get(p, p)} ({sc})")
    axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("atoms"); axs[1].set_ylabel("overhead over TurboMACE graph scope (us)")
    axs[1].set_title("Interface overhead per call"); axs[1].legend(fontsize=7, frameon=False)
    save(fig, "d5_interface_overhead")

# D1 MD throughput
rs = [r for r in load("D1") if r["status"] == "ok" and r["precision"] == "fp32" and spd(r)]
if rs:
    ens = [e for e in ("nve", "nvt_langevin", "nvt_bussi", "npt_bussi") if any(vv(r)["ensemble"] == e for r in rs)]
    fig, axs = plt.subplots(1, len(ens), figsize=(3.6 * len(ens), 4), sharey=True, squeeze=False)
    for ax, e in zip(axs[0], ens):
        line_plot(ax, [r for r in rs if vv(r)["ensemble"] == e], pk=lambda r: r["package"]); ax.set_xlabel("atoms"); ax.set_title(e)
    save(fig, "d1_md_throughput")

# D2 MD breakdown
rs = [r for r in load("D2") if r["status"] == "ok" and r["metric"].get("breakdown") and vv(r)["ensemble"] == "nve"]
if rs:
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = sorted({(r["atoms"], r["package"]) for r in rs}, key=lambda k: (k[0], k[1]))
    comps = [("model_ms", "model", "#0072B2"), ("model_forward_ms", "model forward (incl. cached list)", "#0072B2"),
             ("neighbour_ms", "neighbour list", "#E69F00"), ("integrator_other_ms", "integrator, host sync, other", "#999999")]
    bottoms = [0] * len(keys); seen = set()
    for key, lab, c in comps:
        vals = []
        for k in keys:
            r = [x for x in rs if (x["atoms"], x["package"]) == k][-1]
            b = r["metric"]["breakdown"]; tot = b["total_ms"]
            vals.append(100 * b.get(key, 0) / tot)
        if not any(vals): continue
        ax.bar(range(len(keys)), vals, bottom=bottoms, color=c, alpha=.9 if key != "model_forward_ms" else .6, label=lab)
        bottoms = [a + b for a, b in zip(bottoms, vals)]
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([f"{LAB.get(p, p).replace(' + ', chr(10) + '+ ')}\n{n}" for n, p in keys], fontsize=6)
    ax.set_ylabel("% of MD step (NVE, fp32)"); ax.legend(fontsize=7, frameon=False); ax.grid(axis="x", visible=False)
    ax.set_title("MD step cost breakdown (components timed separately, remainder = integrator)"); save(fig, "d2_md_breakdown")

# D3 relaxation
rs = [r for r in load("D3") if r["status"] == "ok" and vv(r).get("policy", "default") == "default"]
if rs:
    ns = sorted({vv(r)["n"] for r in rs})[-2:]
    fig, axs = plt.subplots(1, len(ns), figsize=(5.5 * len(ns), 4), squeeze=False)
    for ax, n in zip(axs[0], ns):
        sub = [r for r in rs if vv(r)["n"] == n and vv(r)["fmax"] == 0.05]
        cfg = sorted({(vv(r)["optimizer"], vv(r)["cell"]) for r in sub})
        pk = [p for p in ("tm", "ts-tm", "ts-mt", "ase-tm", "ase-mt") if any(r["package"] == p for r in sub)]
        w = .8 / max(len(pk), 1)
        for i, p in enumerate(pk):
            ys = []
            for c in cfg:
                x = [r for r in sub if r["package"] == p and (vv(r)["optimizer"], vv(r)["cell"]) == c]
                ys.append(x[-1]["metric"]["wall_s"] if x else float("nan"))
            ax.bar([j + (i - len(pk) / 2 + .5) * w for j in range(len(cfg))], ys, w * .95, color=COL.get(p, "k"), label=LAB.get(p, p))
        ax.set_xticks(range(len(cfg))); ax.set_xticklabels([f"{o}\n{'cell' if c else 'fixed'}" for o, c in cfg], fontsize=7)
        ax.set_yscale("log"); ax.set_ylabel("wall time (s)"); ax.set_title(f"{n} structures, fmax 0.05 (fp32, A100)"); ax.legend(fontsize=7, frameon=False)
    save(fig, "d3_relaxation")

# D4 batching policy
rs = [r for r in load("D4") if r["status"] == "ok"]
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    lab = [(r["package"], vv(r)["policy"]) for r in rs]
    for ax, key, yl in ((axs[0], "wall_s", "wall time (s)"), (axs[1], "gpu_util_pct", "mean GPU utilisation (%)")):
        ax.bar(range(len(rs)), [r["metric"].get(key) or 0 for r in rs], color=[COL.get(r["package"], "k") for r in rs])
        ax.set_xticks(range(len(rs))); ax.set_xticklabels([f"{LAB.get(p, p)}\n{q}" for p, q in lab], fontsize=5, rotation=60, ha="right")
        ax.set_ylabel(yl); ax.grid(axis="x", visible=False)
    axs[0].set_title("Mixed-size queue (500 structures, 2-120 atoms), L-BFGS + cell"); save(fig, "d4_batching")

# U2 dispersion
rs = [r for r in load("U2") if r["status"] == "ok" and r["scope"] == "e2e"]
if rs:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["tm", "tm-d3", "tm-d3-atm", "tm-d4", "tm-d4-atm"]
    sizes = sorted({r["atoms"] for r in rs}); w = .8 / len(names)
    for i, nm in enumerate(names):
        ys = []
        for n in sizes:
            x = [r for r in rs if r["atoms"] == n and vv(r).get("name") == nm]
            ys.append(x[-1]["metric"]["ms_per_call"] if x else float("nan"))
        ax.bar([j + (i - len(names) / 2 + .5) * w for j in range(len(sizes))], ys, w * .95, label=nm.replace("tm", "MACE", 1) if nm == "tm" else "MACE + " + nm[3:].upper())
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels(sizes); ax.set_xlabel("atoms"); ax.set_yscale("log"); ax.set_ylabel("ms per call (e2e)")
    ax.legend(fontsize=7, frameon=False); ax.set_title("TurboMACE native dispersion, A100, fp32 (pbe parameters)"); save(fig, "u2_dispersion")

# F1 Pareto
rs = [r for r in load("F1") if r["status"] == "ok" and r["metric"] and (r.get("fidelity") or {}).get("F") is not None and r["atoms"] == 1080]
if rs:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rs:
        v_ = vv(r); p = r["package"]
        mk = "o" if r["precision"] == "fp64" else "s"
        ax.scatter(r["metric"]["ms_per_call"], max(r["fidelity"]["F"], 1e-9), marker=mk, color=COL.get(p, "k"), s=28, alpha=.85)
        if p == "tm" and v_.get("spline_tol"): ax.annotate(f"{v_['spline_tol']:.0e}", (r["metric"]["ms_per_call"], max(r["fidelity"]["F"], 1e-9)), fontsize=5, xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("ms per call (1080 atoms, E+F+S)"); ax.set_ylabel("max force error vs mace-torch fp64 (eV/A)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color=COL[p], label=LAB[p].replace("\n", " ")) for p in ("tm", "mt", "mt-cueq", "sx-cap", "sx-thr")]
              + [Line2D([], [], marker="o", ls="", color="gray", label="fp64"), Line2D([], [], marker="s", ls="", color="gray", label="fp32")], fontsize=7, frameon=False)
    ax.set_title("F1 accuracy against speed (A100-80GB, OMAT-0; tm labels: spline tolerance)"); save(fig, "f1_pareto")
