"""plot_fixed.py -- #120: strong scaling with fixed memory modes (6.66M tiled, jobs 2292630/1) and where the gap to
ideal goes at 3 GPUs (measurement job 2292645). Writes figs/gap.{png,pdf}."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8})
blue, green, orange, grey, red = "#1f6fb2", "#1f9e6e", "#e07b24", "#9a9a9a", "#c0392b"

# (a) speed-up t1 / tN; 6.66M tiled fixed (mean of 3 runs), 345k and 29k from 2292645 (overlap + copy-engine P2P)
s66 = {1: (23953.69 + 23957.72 + 23961.61) / 3, 2: (12041.59 + 12038.68 + 12038.55) / 3,
       3: (8005.49 + 8010.64 + 8002.47) / 3}
strong = {
    "6.66M atoms (tiled)": (dict(color=green, marker="s"), {g: s66[1] / t for g, t in s66.items()}),
    "345k atoms": (dict(color=blue, marker="o"), {1: 1.0, 3: 747.21 / 262.5}),
    "29k atoms": (dict(color=orange, marker="^"), {1: 1.0, 3: 63.9 / 29.13}),
}

# (b) 3-GPU step time as % of ideal (1-GPU time / 3); overlap off split by --prof (mean over ranks)
cases = ["29k", "345k", "6.66M"]
ideal = {"29k": 63.9 / 3, "345k": 747.21 / 3, "6.66M": s66[1] / 3}
off = {"29k": dict(engine=21.376, exchange=9.332, step=34.71),
       "345k": dict(engine=247.197, exchange=40.348, step=294.77)}
on = {"29k": 29.13, "345k": 262.5, "6.66M": s66[3]}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax.plot([1, 3], [1, 3], "k--", lw=1, label="ideal")
for lab, (st, d) in strong.items():
    g = sorted(d)
    ax.plot(g, [d[k] for k in g], lw=1.6, ms=6, label=lab, **st)
    ax.annotate(f"{100 * d[3] / 3:.0f}%", (3, d[3]), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=9, color=st["color"])
ax.set(xlabel="GPUs (one node)", ylabel="speed-up $t_1/t_N$", xticks=[1, 2, 3], xlim=(0.8, 3.45), ylim=(0.8, 3.2))
ax.set_title("(a) strong scaling", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

w = 0.36
for i, c in enumerate(cases):
    if c in off:
        e, x = 100 * off[c]["engine"] / ideal[c], 100 * off[c]["exchange"] / ideal[c]
        r = 100 * off[c]["step"] / ideal[c] - e - x
        bx.bar(i - w / 2, e, w, color=grey, label="engine" if i == 0 else None)
        bx.bar(i - w / 2, x, w, bottom=e, color=red, label="halo exchange" if i == 0 else None)
        bx.bar(i - w / 2, r, w, bottom=e + x, color="#d9b38c", label="rest (rebuilds, updates)" if i == 0 else None)
        bx.text(i - w / 2, e + x + r + 2, f"{e + x + r:.0f}%", ha="center", fontsize=8.5)
    v = 100 * on[c] / ideal[c]
    bx.bar(i + w / 2 if c in off else i, v, w, color=green, label="overlap + CE P2P" if i == 0 else None)
    bx.text(i + w / 2 if c in off else i, v + 2, f"{v:.0f}%", ha="center", fontsize=8.5)
bx.axhline(100, color="k", ls="--", lw=1)
bx.set_xticks(range(len(cases)), [f"{c} atoms" for c in cases])
bx.set(ylabel="3-GPU step time, % of ideal", ylim=(0, 180))
bx.set_title("(b) where the gap goes (left bar: overlap off)", loc="left", fontsize=10)
bx.legend(frameon=False, fontsize=8, loc="upper right")
for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "figs", f"gap.{ext}"), dpi=200)
