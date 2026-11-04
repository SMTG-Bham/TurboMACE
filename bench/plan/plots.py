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
       "ase": "#000000", "torch-sim": "#009E73"}
LAB = {"tm": "TurboMACE", "tm-tiled": "TurboMACE (tiled)", "sx-cap": "Symmetrix\ncapacity", "sx-thr": "Symmetrix\nthroughput",
       "mt": "mace-torch", "mt-cueq": "mace-torch + cuEquivariance", "vesin": "vesin", "matscipy": "matscipy",
       "ase": "ASE", "torch-sim": "torch-sim"}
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

# 5. CPU P1 (ASE scope, 16 threads)
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, prec in zip(axs, ("fp64", "fp32")):
    rs = [r for r in load("P1") if r["device"] == "IceLake" and r["precision"] == prec and r["scope"] == "ase"]
    line_plot(ax, rs); ax.set_xlabel("atoms"); ax.set_title(f"Ice Lake, 16 threads, ASE scope, {prec}")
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

# 8. CPU TurboMACE vs Symmetrix after the skin-edge fix (ASE scope, 16 threads). Ice Lake, ms per call, from
# bench/cpu_vs_sx (CPU-SPEEDUP.md table: Symmetrix capacity profile, TM before and after the skip).
CPU_VS_SX = {"fp64": {40: (9.25, 11.8, 11.4), 135: (20.7, 25.4, 22.1), 1000: (116.8, 118.2, 101.2),
                      4000: (459.7, 461.9, 386.8), 10000: (1153.7, 1144.1, 957.9)},
             "fp32": {40: (6.81, 7.4, 6.95), 135: (12.5, 14.9, 12.5), 1000: (60.5, 66.9, 56.4),
                      4000: (226.0, 255.2, 211.5), 10000: (562.7, 632.0, 522.6)}}
fig, ax = plt.subplots(figsize=(6.5, 4))
for prec, ls in (("fp64", "-"), ("fp32", "--")):
    n = sorted(CPU_VS_SX[prec])
    ax.plot(n, [CPU_VS_SX[prec][k][0] / CPU_VS_SX[prec][k][1] for k in n], "o" + ls, color="#999999", label=f"{prec} before fix")
    ax.plot(n, [CPU_VS_SX[prec][k][0] / CPU_VS_SX[prec][k][2] for k in n], "o" + ls, color=COL["tm"], label=f"{prec} after fix")
ax.axhline(1, color="k", lw=.8); ax.axhline(2, color="k", lw=.8, ls=":")
ax.text(40, 2.03, "target 2x", fontsize=8); ax.set_xscale("log"); ax.set_xlabel("atoms")
ax.set_ylabel("speed of TurboMACE / Symmetrix"); ax.set_ylim(0, 2.3); ax.legend(fontsize=8, frameon=False)
ax.set_title("CPU vs Symmetrix, ASE scope, 16 threads"); save(fig, "cpu_vs_sx")
