"""plot_fixed_modes.py -- #120 Sulis scaling and capacity in fixed engine memory modes (18-19 Nov 2026).

Data: the DD and CAPSEARCH lines of jobs 2292630/1, 2292731/2 (fixed-mode scaling, 1-3 GPUs, hx-site-w build, halo
overlap + copy-engine P2P), 2295043/4 (the same cases on 6 and 9 GPUs, 23 Nov; they replace the single 9-GPU run of
2292633, which they match within 0.3%), 2293307 and 2293317/8 (host offload, ho-site), 2293308, 2293465 (counts-only,
cg-site), 2293597 (untiled). Means over the repeats where there are several. Weak-scaling efficiency is
per-GPU throughput (atoms / step time / GPUs) relative to 1 GPU. Writes figs/scaling_fixed.{png,pdf} and
figs/capacity_fixed.{png,pdf}."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8})
blue, orange, green, purple, grey = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#898781"


def mean(*x):
    return sum(x) / len(x)


# strong scaling: atoms, {gpus: ms per step}
strong = {
    "345k atoms, untiled": (dict(color=orange, marker="o"), {
        1: mean(751.52, 753.28, 755.4), 2: mean(406.09, 413.51, 409.66), 3: mean(264.43, 264.22, 265.04),
        6: mean(149.54, 149.42, 149.63), 9: mean(108.5, 109.12, 108.95)}),
    "6.66M atoms, tiled (recompute)": (dict(color=blue, marker="s"), {
        1: mean(23953.69, 23957.72, 23961.61), 2: mean(12041.59, 12038.68, 12038.55),
        3: mean(8005.49, 8010.64, 8002.46), 6: mean(4068.43, 4064.9, 4056.11), 9: mean(2734.64, 2726.45, 2728.65)}),
}
# weak scaling: {gpus: (atoms, ms per step)}
weak = {
    "170k atoms/GPU, untiled": (dict(color=orange, marker="o"), {
        1: (163840, mean(352.15, 359.39, 355.33)), 2: (344605, mean(408.02, 415.31, 404.45)),
        3: (519115, mean(396.79, 397.38, 398.51)), 6: (1026895, mean(413.5, 413.41, 413.67)),
        9: (1503815, mean(412.25, 412.88, 412.3))}),
    "1M atoms/GPU, tiled-keep (engine default)": (dict(color=blue, marker="s"), {
        1: (975560, mean(2655.94, 2655.0, 2672.7)), 2: (2026120, mean(2923.46, 2924.49, 2937.99)),
        3: (2963520, mean(2879.33, 2876.73, 2897.33)), 6: (5955080, mean(2939.86, 2943.54, 2943.44)),
        9: (8857805, mean(2930.07, 2932.86, 2934.12))}),
    "1M atoms/GPU, recompute (capacity mode)": (dict(color=green, marker="D"), {
        1: (975560, 3434.04), 3: (2963520, 3531.92), 6: (5955080, 3653.44), 9: (8857805, 3616.31)}),
    "1M atoms/GPU, host offload (no overlap)": (dict(color=purple, marker="^"), {
        1: (975560, 3478.03), 3: (2963520, 3591.85), 6: (5955080, 3913.38), 9: (8857805, 3897.72)}),
}

G = [1, 2, 3, 6, 9]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.1))
for a in (ax, bx):  # 6 and 9 GPUs span 2 and 3 nodes; 1-3 GPUs share one node
    a.axvspan(4.5, 10, color="#f1f0ed", zorder=0, lw=0)
ax.text(4.7, 9.5, "across nodes (IB)", fontsize=8, color="#6b6a66", va="top")
bx.text(4.7, 101.6, "across nodes (IB)", fontsize=8, color="#6b6a66", va="top")
ax.plot([1, 9], [1, 9], "k--", lw=1, label="ideal")
for lab, (st, d) in strong.items():
    g = sorted(d)
    s = [d[1] / d[k] for k in g]
    ax.plot(g, s, lw=1.6, ms=6, label=lab, **st)
    ax.annotate(f"{100 * s[-1] / g[-1]:.1f}%", (g[-1], s[-1]), xytext=(6, -3), textcoords="offset points", fontsize=9,
                color=st["color"])
ax.set(xlabel="GPUs (3 per node)", ylabel="speed-up $t_1/t_N$", xticks=G, xlim=(0.5, 10), ylim=(0.5, 9.8))
ax.set_title("(a) strong scaling", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

bx.axhline(100, color="k", ls="--", lw=1)
for lab, (st, d) in weak.items():
    g = sorted(d)
    base = d[1][0] / d[1][1]
    e = [100 * (d[k][0] / d[k][1]) / (k * base) for k in g]
    bx.plot(g, e, lw=1.6, ms=6, label=lab, **st)
bx.set(xlabel="GPUs (3 per node)", ylabel="weak-scaling efficiency (%)", xticks=G, xlim=(0.5, 9.5), ylim=(85, 102))
bx.set_title("(b) weak scaling, per-GPU throughput vs 1 GPU", loc="left", fontsize=10)
bx.legend(frameon=False, fontsize=8.5, loc="lower left")
for a in (ax, bx):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "figs", f"scaling_fixed.{ext}"), dpi=200)

# capacity: largest system that fits, atoms per GPU (and the first size that failed)
cap = {
    "tiled + host offload, counts-only graph": (dict(color=purple, marker="^"), {1: 10485760, 3: 28676695 / 3}),
    "tiled + host offload": (dict(color=green, marker="D"), {1: 8640000, 3: 25001055 / 3, 6: 50388480 / 6,
                                                            9: 76264960 / 9}),
    "tiled, counts-only graph": (dict(color=blue, marker="s", mfc="white"), {1: 7024640, 3: 20866405 / 3}),
    "tiled": (dict(color=blue, marker="s"), {1: 6838155, 3: 20098395 / 3, 6: 40603005 / 6, 9: 60835000 / 9}),
    "untiled": (dict(color=orange, marker="o"), {1: 519115, 3: 1373125 / 3}),
}
fig, (cx, dx) = plt.subplots(1, 2, figsize=(10.4, 4.1))
for lab, (st, d) in cap.items():
    g = sorted(d)
    cx.plot(g, [d[k] * k / 1e6 for k in g], lw=1.6, ms=6, label=lab, **st)
    xs = [1 + 0.1 * i for i in range(81)]  # (ideal N x 1 GPU: many points, since the y axis is logarithmic)
    cx.plot(xs, [x * d[1] / 1e6 for x in xs], ls=":", lw=0.9, color=st["color"])
    dx.plot(g, [100 * d[k] / d[1] for k in g], lw=1.6, ms=6, label=lab, **st)
cx.set(xlabel="GPUs (3 per node)", ylabel="largest system (million atoms)", xticks=G, xscale="linear", yscale="log",
       xlim=(0.5, 9.5))
cx.set_title("(a) capacity, 40 GB A100s (dotted: ideal)", loc="left", fontsize=10)
cx.legend(frameon=False, fontsize=8, loc="lower right")
dx.axhline(100, color="k", ls="--", lw=1)
dx.set(xlabel="GPUs (3 per node)", ylabel="atoms per GPU, % of 1 GPU", xticks=G, xlim=(0.5, 9.5), ylim=(80, 104))
dx.set_title("(b) capacity per GPU against 1 GPU", loc="left", fontsize=10)
for a in (cx, dx):
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "figs", f"capacity_fixed.{ext}"), dpi=200)
print("written")
