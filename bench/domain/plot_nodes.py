"""plot_nodes.py [RECORDS] -- #120: what crossing nodes costs, fixed memory modes on 1-9 GPUs (3 A100-PCIe per node).

From the records of bench/baselines/sulis-dd-2026-11 (dd_records.py): the DD and HALO records of jobs 2292630/1
(6.66M strong, 1-3 GPUs), 2292731/2 (345k strong, 170k and 1M weak, 1-3 GPUs) and 2295043/4 (all four series on 6
and 9 GPUs, 23 Nov); every point is the mean of 3 repeats.
(a) parallel efficiency: strong t1 / (N tN); weak per-GPU throughput (atoms / tN / N) against 1 GPU.
(b) halo time not hidden by the overlap (TM_HALO_TIME: forward + backward exposed wait per step), as % of the step:
    line = mean over ranks, band = fastest to slowest rank. Waiting on a slower neighbour counts as exposed too.
Writes figs/nodes.{png,pdf} and prints the plotted values."""
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dd_records

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = {"2292630", "2292631", "2292731", "2292732", "2295043", "2295044"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8})
blue, orange, ink, muted = "#2a78d6", "#eb6834", "#2b2a27", "#6b6a66"

# colour + marker: problem size (untiled small / tiled large, as in scaling_fixed); line style: strong / weak
SERIES = {
    "s345k": ("345k atoms, strong (untiled)", dict(color=orange, marker="o", ls="-"), "strong"),
    "s6M": ("6.66M atoms, strong (tiled)", dict(color=blue, marker="s", ls="-"), "strong"),
    "w170k": ("170k atoms/GPU, weak (untiled)", dict(color=orange, marker="o", ls="--", mfc="white"), "weak"),
    "w1M": ("1M atoms/GPU, weak (tiled-keep)", dict(color=blue, marker="s", ls="--", mfc="white"), "weak"),
}


step, halo = dd_records.runs(dd_records.load(sys.argv[1] if len(sys.argv) > 1 else dd_records.DEFAULT), JOBS,
                             spread=True)  # (series, gpus) -> [(atoms, ms)], [(mean, fastest, slowest) halo %]

G = [1, 2, 3, 6, 9]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.3))
for a in (ax, bx):
    a.axvspan(4.5, 9.9, color="#f1f0ed", zorder=0, lw=0)
    a.set_xticks(G, ["1", "2", "3", "6\n2 nodes", "9\n3 nodes"])
    a.set(xlim=(0.6, 9.9), xlabel="GPUs (3 per node)")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e4e3df", lw=0.6)
    a.set_axisbelow(True)
ax.text(4.7, 101.6, "across nodes (InfiniBand)", fontsize=8, color=muted, va="top")
bx.text(4.7, 15.6, "across nodes (InfiniBand)", fontsize=8, color=muted, va="top")
ax.axhline(100, color="k", ls=":", lw=0.9)

print(f"{'series':7} {'GPUs':>4} {'ms/step':>9} {'eff %':>6} {'halo % (fastest-slowest)':>26}")
for key, (label, sty, kind) in SERIES.items():
    t = {g: st.mean(ms for _, ms in step[(key, g)]) for g in G}
    n = {g: step[(key, g)][0][0] for g in G}
    if kind == "strong":
        eff = {g: 100 * t[1] / (g * t[g]) for g in G}
    else:
        eff = {g: 100 * (n[g] / t[g] / g) / (n[1] / t[1]) for g in G}
    ax.plot(G, [eff[g] for g in G], lw=1.6, ms=6, mew=1.4, label=label, **sty)
    ax.annotate(f"{eff[9]:.1f}%", (9, eff[9]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5,
                color=ink)
    hm = {g: st.mean(x[0] for x in halo[(key, g)]) for g in G}
    lo = {g: st.mean(x[1] for x in halo[(key, g)]) for g in G}
    hi = {g: st.mean(x[2] for x in halo[(key, g)]) for g in G}
    bx.fill_between(G, [lo[g] for g in G], [hi[g] for g in G], color=sty["color"], alpha=0.12, lw=0)
    bx.plot(G, [hm[g] for g in G], lw=1.6, ms=6, mew=1.4, **sty)
    for g in G:
        print(f"{key:7} {g:>4} {t[g]:9.2f} {eff[g]:6.1f} {hm[g]:8.2f} ({lo[g]:.2f}-{hi[g]:.2f})")
for key in ("s345k", "w170k"):  # the two series the exposed halo costs most; the tiled pair sits at 3% and below
    v = st.mean(x[0] for x in halo[(key, 9)])
    bx.annotate(f"{v:.1f}%", (9, v), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5, color=ink)

ax.set(ylabel="parallel efficiency (%)", ylim=(70, 102))
ax.set_title("(a) efficiency against 1 GPU", loc="left", fontsize=10)
bx.set(ylabel="halo not hidden, % of step", ylim=(0, 16))
bx.set_title("(b) halo wait per step (band: fastest to slowest rank)", loc="left", fontsize=10)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, "figs", f"nodes.{ext}"), dpi=200)
print("written figs/nodes.{png,pdf}")
