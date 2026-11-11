"""Paper figures 3 (speed vs size) and 4 (capacity) from the plan-2026-11 records.
Usage: python -m bench.plan.paper_figs [outdir]   (default bench/paper_figs; PDF + PNG)"""
import os
import sys

from bench.plan.records import read_jsonl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "baselines", "plan-2026-11")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "paper_figs")
os.makedirs(OUT, exist_ok=True)
# Okabe-Ito for Symmetrix and cuEquivariance, logo green for TurboMACE; package order: Symmetrix, mace + cuEquivariance, TurboMACE
BASE = {"sx": "#D55E00", "cueq": "#0072B2", "tm": "#23883F"}  # TurboMACE: the logo green (landing figure)
MARK = {"sx": "s", "cueq": "^", "tm": "o"}  # shapes keep series apart without colour
NAME = {"sx": "Symmetrix-XL", "cueq": r"MACE + cuEquivariance", "tm": "TurboMACE"}
ORDER = ["sx", "cueq", "tm"]


def tint(c, f):  # f=0 the colour, f=1 white
    return tuple(a + (1 - a) * f for a in to_rgb(c))


DARK = {k: tint(v, 0.0) for k, v in BASE.items()}   # fp32
LIGHT = {k: tint(v, 0.55) for k, v in BASE.items()}  # fp64
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "figure.dpi": 200, "pdf.fonttype": 42, "font.family": "sans-serif"})


def load(row, name):
    p = f"{D}/{row}-{name}.jsonl"
    return list(read_jsonl(p)) if os.path.exists(p) else []


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig); print("wrote", name)


# ---- Fig. 3: speed vs size ---------------------------------------------------------------------------
SRC = {"sx": ("sx-cap", "ase"), "cueq": ("mt-cueq", "graph"), "tm": ("tm", "graph")}


def series(pkg, prec):
    name, scope = SRC[pkg]
    d = {}
    for r in load("P1", name):
        if (r["device"].startswith("A100") and r["precision"] == prec and r["outputs"] == "efs" and r["scope"] == scope
                and r["status"] == "ok" and r["metric"].get("atom_steps_per_s")):
            fid = (r.get("fidelity") or {}).get("ok")
            d[r["atoms"]] = (r["metric"]["atom_steps_per_s"], fid is False)
    return sorted(d.items())


fig, ax = plt.subplots(figsize=(5.2, 3.6))
for pkg in ORDER:
    for prec, ls, col in (("fp32", "-", DARK[pkg]), ("fp64", "--", LIGHT[pkg])):
        s = series(pkg, prec)
        if not s: continue
        x = [a for a, _ in s]; y = [v for a, (v, _) in s]
        ax.plot(x, y, ls, color=col, lw=1.6, zorder=3 if prec == "fp32" else 2)
        for a, (v, bad) in s:  # open marker: failed the fidelity gate
            ax.plot(a, v, MARK[pkg], ms=3.8, mfc="white" if bad else col, mec=col, zorder=4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("atoms"); ax.set_ylabel("atom-steps / s")
h = [Line2D([], [], color=DARK[p], lw=2, label=NAME[p]) for p in ORDER]
h += [Line2D([], [], color="0.3", lw=1.6, ls="-", label="fp32 (dark)"), Line2D([], [], color="0.3", lw=1.6, ls="--", label="fp64 (light)"),
      Line2D([], [], color="0.3", marker="o", mfc="white", ls="", ms=4, label="failed fidelity gate")]
ax.legend(handles=h, fontsize=7, frameon=False, loc="lower right")
save(fig, "fig3_speed_vs_size")

# ---- Fig. 4: capacity --------------------------------------------------------------------------------
CAPF = {"sx": ["sx-cap"], "cueq": ["mt-cueq"], "tm": ["tm", "tm-tiled"]}
caps = {}
for key, names in CAPF.items():
    for nm in names:
        for r in load("C1", nm):
            if r["status"] == "ok":
                k = (nm, r["precision"]); caps[k] = max(caps.get(k, 0), r["atoms"])
bars = [("sx", "sx-cap", "Symmetrix-XL\n(untiled)"), ("cueq", "mt-cueq", "MACE +\ncuEquivariance"),
        ("tm", "tm", "TurboMACE\n(untiled)"), ("tm", "tm-tiled", "TurboMACE\n(tiled)")]
fig, ax = plt.subplots(figsize=(5.2, 3.3)); w = 0.38
for i, (pkg, nm, lab) in enumerate(bars):
    for j, (prec, col) in enumerate((("fp32", DARK[pkg]), ("fp64", LIGHT[pkg]))):
        v = caps.get((nm, prec), 0)
        if not v: continue
        x = i + (j - .5) * w
        ax.bar(x, v, w * .92, color=col, edgecolor="white", lw=.6)
        ax.text(x, v * 1.12, f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k", ha="center", fontsize=6.5)
ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[2] for b in bars], fontsize=7.5)
ax.set_yscale("log"); ax.set_ylabel("largest system (atoms)"); ax.set_ylim(3e3, 6e7); ax.grid(axis="x", visible=False)
ax.legend(handles=[Line2D([], [], color="0.3", lw=6, label="fp32 (dark)"), Line2D([], [], color="0.75", lw=6, label="fp64 (light)")],
          fontsize=7, frameon=False, loc="upper left")
save(fig, "fig4_capacity")

# ---- Fig. 5: batching (grouped bars in the style of torch-sim's README) --------------------------------
PINK = "#CC79A7"
BAR = [("sx-cap", "Symmetrix-XL (serial)", BASE["sx"], None), ("mt-cueq", "MACE + cuEquivariance", BASE["cueq"], None),
       ("tm", "TurboMACE", BASE["tm"], None), ("ts-mt", "torch-sim + MACE", PINK, None),
       ("ts-tm", "torch-sim + TurboMACE", BASE["tm"], "///")]
SIZES = [5, 40, 135]; BATCH = [1, 8, 64, 512]


def p2(name):
    d = {}
    for r in load("P2", name):
        if (r["device"].startswith("A100") and r["precision"] == "fp32" and r["outputs"] == "efs" and r["atoms"] in SIZES
                and r["batch"] in BATCH and r["status"] in ("ok", "oom")):
            if r["status"] == "ok" and r["scope"] not in ("graph", "ase", "md", "torchsim"): continue
            d[(r["atoms"], r["batch"])] = r["metric"].get("atom_steps_per_s") if r["status"] == "ok" else 0
    return d


data = {k: p2(k) for k, *_ in BAR}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
w = 0.16
for ax, n in zip(axs, SIZES):
    for i, (k, lab, col, hatch) in enumerate(BAR):
        for j, b in enumerate(BATCH):
            v = data[k].get((n, b))
            x = j + (i - 2) * w
            if v is None: continue
            if v == 0:
                ax.text(x, 1.3e1, "×", ha="center", va="center", fontsize=8, color=col); continue
            ax.bar(x, v, w * .92, color=col, hatch=hatch, edgecolor="white" if not hatch else "white", lw=.4)
    ax.set_yscale("log"); ax.set_ylim(10, 1e6); ax.set_xticks(range(len(BATCH))); ax.set_xticklabels(BATCH)
    ax.set_xlabel("batch size"); ax.set_title(f"{n} atoms per structure", fontsize=8); ax.grid(axis="x", visible=False)
axs[0].set_ylabel("atom-steps / s")
fig.legend(handles=[matplotlib.patches.Patch(facecolor=c, hatch=h, edgecolor="white", label=l) for _, l, c, h in BAR] +
           [Line2D([], [], color="0.3", marker="x", ls="", ms=5, label="out of memory")],
           ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.17, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/fig5_batching.{ext}")
plt.close(fig); print("wrote fig5_batching")
