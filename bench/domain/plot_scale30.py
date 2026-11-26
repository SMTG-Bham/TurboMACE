"""plot_scale30.py [RECORDS] -- #120: fixed-mode scaling, capacity and the 2-GPU overlap test on 1-30 A100s (Sulis,
3 per node), from the records of bench/baselines/sulis-dd-2026-11 (collect.py's output; dd_records.py reads them).

- scaling: DD and HALO records of 2292630/1 and 2292731/2 (1-3 GPUs), 2295043/4 (6, 9 GPUs) and 2297407-13 (12-30
  GPUs, 24-26 Nov); 3 repeats per point. Strong: t1 / (N tN); weak: per-GPU throughput against 1 GPU. Two series have
  no 1-GPU run in these jobs: 2.03M strong is shown against 12 GPUs, and 1M/GPU recompute ("tiled") takes its 1-9
  GPU points from the host-offload jobs 2293307 and 2293317/8 (ho-site build, one run each; 12-30 GPUs are
  hx-site-w). Halo: TM_HALO_TIME exposed wait (forward + backward) per step as % of the step, mean over ranks.
- capacity: CAPSEARCH records of 2297418-24 (slurm/capacity_multi.slurm, cg-site build); the bar runs from the largest
  system that ran to the smallest that failed, so the limit lies on it.
- overlap: DD records of 2297806 (slurm/overlap_ab.slurm, one node, 24 Nov): TM_HALO_OVERLAP 0 (off), 2
  (interior/boundary tiles, no overlap) and 1 (on).
Writes figs/scale30, figs/speedup30, figs/capacity30 and figs/overlap_ab (.png and .pdf) and prints the plotted
values."""
import collections
import os
import re
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dd_records

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.linewidth": 0.8})
blue, orange, green, purple, grey = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#898781"
ink, muted, shade, grid = "#2b2a27", "#6b6a66", "#f1f0ed", "#e4e3df"
G = [1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]
SCALE_JOBS = {"2292630", "2292631", "2292731", "2292732", "2295043", "2295044", "2297407", "2297408", "2297409",
              "2297410", "2297411", "2297412", "2297413"}
RECOMPUTE_1_9 = {"2293307", "2293317", "2293318"}  # w1M-tiled on 1, 3, 6 and 9 GPUs (ho-site build)
CAP_JOBS = {"2297418", "2297419", "2297420", "2297421", "2297422", "2297423", "2297424"}

records = dd_records.load(sys.argv[1] if len(sys.argv) > 1 else dd_records.DEFAULT)
step, halo = dd_records.runs(records, SCALE_JOBS)
s1, h1 = dd_records.runs(records, RECOMPUTE_1_9, keep={"w1M-tiled"})
for d, e in ((step, s1), (halo, h1)):
    for k, v in e.items():
        d.setdefault(k, v)

STRONG = [("s345k", "345k atoms, untiled", dict(color=orange, marker="o")),
          ("s2M", "2.03M atoms, tiled (vs 12 GPUs)", dict(color=green, marker="^")),
          ("s6M", "6.66M atoms, tiled", dict(color=blue, marker="s"))]
WEAK = [("w170k", "170k atoms/GPU, untiled", dict(color=orange, marker="o")),
        ("w1M", "1M atoms/GPU, tiled-keep", dict(color=purple, marker="D")),
        ("w1M-tiled", "1M atoms/GPU, tiled (recompute)*", dict(color=blue, marker="s"))]


def curve(key, kind):
    pts = {g: (step[(key, g)][0][0], st.mean(t for _, t in step[(key, g)])) for g in G if (key, g) in step}
    g0 = min(pts)
    n0, t0 = pts[g0]
    out = {}
    for g, (n, t) in sorted(pts.items()):
        out[g] = 100 * t0 * g0 / (g * t) if kind == "strong" else 100 * (n / t / g) / (n0 / t0 / g0)
    return out


def frame(a, ylabel):
    a.axvspan(0.3, 3.5, color=shade, zorder=0, lw=0)
    a.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30])
    a.set(xlim=(0.3, 33.5), xlabel="GPUs (3 per node)", ylabel=ylabel)
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color=grid, lw=0.6)
    a.set_axisbelow(True)


# ---- scaling to 30 GPUs: efficiency (top), exposed halo (bottom); strong left, weak right
fig, axs = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True)
for col, (kind, spec) in enumerate((("strong", STRONG), ("weak", WEAK))):
    ea, ha = axs[0, col], axs[1, col]
    frame(ea, "parallel efficiency (%)")
    frame(ha, "halo not hidden, % of step")
    ea.axhline(100, color="k", ls=":", lw=0.9)
    print(f"== {kind}")
    for key, label, sty in spec:
        e = curve(key, kind)
        ea.plot(list(e), list(e.values()), lw=1.6, ms=5.5, label=label, **sty)
        ea.annotate(f"{e[30]:.1f}%", (30, e[30]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=ink)
        h = {g: st.mean(halo[(key, g)]) for g in G if halo.get((key, g))}
        ha.plot(list(h), list(h.values()), lw=1.6, ms=5.5, **sty)
        dy = {"w1M": 5, "w1M-tiled": -5}.get(key, 0)  # the two 1M series end 0.3 points apart
        ha.annotate(f"{h[30]:.1f}%", (30, h[30]), xytext=(6, dy), textcoords="offset points", va="center",
                    fontsize=8.5, color=ink)
        for g in e:
            print(f"  {key:9} {g:>2} eff {e[g]:5.1f}%  halo {h.get(g, float('nan')):5.2f}%  "
                  f"n={len(step.get((key, g), []))}")
    ea.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.1, 0))
    ea.text(1.9, 0.015, "1 node", transform=ea.get_xaxis_transform(), fontsize=8, color=muted, ha="center",
            va="bottom")
    ha.text(1.9, 0.985, "1 node", transform=ha.get_xaxis_transform(), fontsize=8, color=muted, ha="center",
            va="top")
axs[0, 0].set_ylim(40, 103)
axs[0, 1].set_ylim(80, 102)
axs[1, 0].set_ylim(0, 33)
axs[1, 1].set_ylim(0, 11)
axs[0, 0].set_title("(a) strong scaling", loc="left", fontsize=10)
axs[0, 1].set_title("(b) weak scaling, per-GPU throughput vs 1 GPU", loc="left", fontsize=10)
axs[1, 0].set_title("(c) strong: halo wait per step (rank mean)", loc="left", fontsize=10)
axs[1, 1].set_title("(d) weak: halo wait per step (rank mean)", loc="left", fontsize=10)
fig.text(0.01, 0.005, "* 1-9 GPUs from the host-offload jobs' recompute runs (other build, one run each); "
         "every other point is the mean of 3 runs.", fontsize=7.5, color=muted)
fig.tight_layout(rect=(0, 0.02, 1, 1))
os.makedirs(FIGS, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGS, f"scale30.{ext}"), dpi=200)

# ---- speed-up on log-log axes (strong: t1 / tN; weak: per-step throughput N atoms / tN against 1 GPU)
fig, (sa, wa) = plt.subplots(1, 2, figsize=(10, 4.4))
TICKS = [1, 2, 3, 6, 12, 24, 30]
for a, kind, spec, title in ((sa, "strong", [STRONG[0], STRONG[2]], "Fixed total system size"),
                             (wa, "weak", [WEAK[0], WEAK[1]], "Fixed atoms per GPU")):
    a.plot([1, 30], [1, 30], ls=":", color=grey, lw=1.2, label="Ideal")
    print(f"== {kind} speed-up")
    for key, label, sty in spec:
        e = curve(key, kind)  # efficiency in %, so speed-up = N x efficiency
        g = list(e)
        s = [k * e[k] / 100 for k in g]
        a.plot(g, s, lw=1.6, ms=5.5, label=label.replace(" (vs 12 GPUs)", ""), **sty)
        dy = {"w1M": 6, "w170k": -6}.get(key, 0)  # the weak pair ends 0.4x apart
        a.annotate(f"{s[-1]:.1f}x", (g[-1], s[-1]), xytext=(6, dy), textcoords="offset points", va="center",
                   fontsize=8.5, color=ink)
        print("  " + key + " " + ", ".join(f"{k}: {v:.2f}" for k, v in zip(g, s)))
    a.set_xscale("log", base=2)
    a.set_yscale("log", base=2)
    a.set_xticks(TICKS, [str(t) for t in TICKS])
    a.set_yticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    a.minorticks_off()
    a.set(xlim=(0.85, 38), ylim=(0.85, 38), xlabel="GPU count (3 A100 per node)")
    a.grid(color=grid, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    a.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
sa.set_ylabel("Strong-scaling speed-up")
wa.set_ylabel("Weak-scaling throughput speed-up")
for a, letter in ((sa, "a"), (wa, "b")):
    a.text(-0.13, 1.06, letter, transform=a.transAxes, fontsize=11, fontweight="bold", va="bottom")
fig.suptitle("Distributed MACE-OMAT-0 medium MD scaling, TurboMACE domain decomposition (Sulis)", fontsize=11,
             fontweight="bold")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGS, f"speedup30.{ext}"), dpi=200)

# ---- capacity to 30 GPUs
cap = dd_records.capacity(records, CAP_JOBS)
CAP =[("offload", "tiled + host offload", dict(color=green, marker="D")),
       ("tiled", "tiled", dict(color=blue, marker="s")),
       ("untiled", "untiled", dict(color=orange, marker="o"))]
fig, (cx, dx) = plt.subplots(1, 2, figsize=(11, 4.3))
print("== capacity (M atoms: ran / first failed; per GPU)")
for mode, label, sty in CAP:
    d = cap[mode]
    g = sorted(d)
    cx.plot(g, [d[k][0] / 1e6 for k in g], lw=1.6, ms=5.5, label=label, **sty)
    xs = [1 + 0.25 * i for i in range(117)]  # N x 1 GPU: a curve on a log y axis over linear x, so many points
    cx.plot(xs, [x * d[1][0] / 1e6 for x in xs], ls=":", lw=0.9, color=sty["color"])
    cx.annotate(f"{d[30][0] / 1e6:.0f}M" if d[30][0] > 2e7 else f"{d[30][0] / 1e6:.1f}M", (30, d[30][0] / 1e6),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=ink)
    lo = [d[k][0] / k / 1e6 for k in g]
    hi = [d[k][1] / k / 1e6 for k in g]
    dx.vlines(g, lo, hi, color=sty["color"], lw=5, alpha=0.25)
    dx.plot(g, lo, lw=1.4, ms=5.5, label=label, **sty)
    for k in g:
        print(f"  {mode:8} {k:>2} {d[k][0] / 1e6:8.2f} / {d[k][1] / 1e6:8.2f}  per GPU {d[k][0] / k / 1e6:5.2f}")
for a in (cx, dx):
    frame(a, "")
cx.set(yscale="log", ylabel="largest system that ran (million atoms)")
cx.set_title("(a) capacity, 40 GB A100s (dotted: N x 1 GPU)", loc="left", fontsize=10)
cx.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.1, 1))
dx.set(ylabel="million atoms per GPU", ylim=(0, 12))
dx.set_title("(b) per GPU: point = ran, bar up to the first size that failed", loc="left", fontsize=10)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGS, f"capacity30.{ext}"), dpi=200)

# ---- the 2-GPU overlap test (one node)
ab = collections.defaultdict(list)
for r in records:
    if r["job"] == "2297806" and r["kind"] == "DD":
        ab[re.sub(r"-r\d+$", "", r["data"]["tag"])].append((r["data"]["atoms"], r["data"]["ms_per_step"]))
ROWS = [("1", "overlap on", blue), ("2", "tiles split, no overlap", orange), ("0", "overlap off", grey)]
fig, axs = plt.subplots(2, 2, figsize=(10, 4.6))
print("== overlap test (ms per step: mean, min-max)")
for r, (ser, name) in enumerate((("w170k", "170k atoms/GPU weak"), ("s345k", "345k atoms strong"))):
    n1, t1 = ab[f"{ser}-ov1-g1"][0][0], st.mean(t for _, t in ab[f"{ser}-ov1-g1"])
    for c, g in enumerate((2, 3)):
        a = axs[r, c]
        rows = [x for x in ROWS if f"{ser}-ov{x[0]}-g{g}" in ab]
        n = ab[f"{ser}-ov1-g{g}"][0][0]
        ideal = t1 * n / n1 / g  # the 1-GPU time per atom times the atoms per rank
        a.axvline(ideal, color="k", ls=":", lw=0.9)
        a.text(ideal, len(rows) - 0.45, " ideal", fontsize=8, color=muted, va="bottom")
        for y, (ov, lab, col) in enumerate(rows):
            ts = [t for _, t in ab[f"{ser}-ov{ov}-g{g}"]]
            m = st.mean(ts)
            a.hlines(y, min(ts), max(ts), color=col, lw=3, alpha=0.35)
            a.plot(m, y, "o", color=col, ms=7)
            a.annotate(f"{m:.1f} ms", (max(ts), y), xytext=(6, 0), textcoords="offset points", va="center",
                       fontsize=8.5, color=ink)
            print(f"  {ser} g{g} ov{ov} {m:8.2f} ({min(ts):.2f}-{max(ts):.2f})  ideal {ideal:.1f}")
        a.set_yticks(range(len(rows)), [x[1] for x in rows])
        a.set_ylim(-0.6, len(rows) - 0.2)
        lo = min(ideal, *(t for x in rows for _, t in ab[f"{ser}-ov{x[0]}-g{g}"]))
        hi = max(t for x in rows for _, t in ab[f"{ser}-ov{x[0]}-g{g}"])
        a.set_xlim(lo - 0.02 * hi, hi + 0.09 * hi)
        a.set_title(f"{name}, {g} GPUs", loc="left", fontsize=10)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.grid(axis="x", color=grid, lw=0.6)
        a.set_axisbelow(True)
for a in axs[1]:
    a.set_xlabel("ms per MD step (dot: mean of 3, bar: range)")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIGS, f"overlap_ab.{ext}"), dpi=200)
print("written figs/scale30, speedup30, capacity30, overlap_ab")
