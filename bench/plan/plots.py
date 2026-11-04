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
       "ase": "#000000", "torch-sim": "#009E73", "tm-old": "#0072B2"}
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
    fig.tight_layout(rect=getattr(fig, "_rect", (0, 0, 1, 1))); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("wrote", name)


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

# 5. CPU P1 (16 threads): ASE scope for all packages; TurboMACE graph scope dashed; TurboMACE before the skin-edge fix
# (run 1, kernel-opt) dotted. Run-2 records (tag "run2") are on main with the fix.
def cpu_groups(recs):
    g = defaultdict(dict)
    for r in recs:
        if r["status"] != "ok" or not spd(r): continue
        run2 = "run2" in r.get("tag", "")
        if r["package"] == "tm":
            k = ("tm", "graph") if r["scope"] == "graph" else (("tm", "ase") if run2 else ("tm-old", "ase"))
        else:
            k = (r["package"], "ase")
        g[k][r["atoms"]] = spd(r)  # later records win
    return g


STY = {("tm", "ase"): ("-", "TurboMACE (ASE)"), ("tm", "graph"): ("--", "TurboMACE (graph)"),
       ("tm-old", "ase"): (":", "TurboMACE before skin-edge fix (run 1)")}
for prec_rows in (("fp64", "fp32"),):
    rs_all = [r for r in load("P1") if r["device"] == "IceLake"]
    if not rs_all: break
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, prec in zip(axs, prec_rows):
        g = cpu_groups([r for r in rs_all if r["precision"] == prec])
        for (p, sc), d in g.items():
            ls, lab = STY.get((p, sc), ("-", LAB.get(p, p)))
            pts = sorted(d.items())
            ax.plot(*zip(*pts), "o" + ls, ms=3.5, lw=1.6, color=COL.get(p.replace("-old", ""), "k"), alpha=.55 if p == "tm-old" else 1,
                    label=lab.replace("\n", " "))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("atoms"); ax.set_ylabel("atom-steps/s")
        ax.set_title(f"Ice Lake, 16 threads, OMAT-0, {prec}"); ax.legend(fontsize=7, frameon=False)
    save(fig, "p1_cpu")

# 6. CPU strong scaling S1 (OMAT-0 SrTiO3, ASE scope): rows fp64/fp32, columns 1000 / 10000 atoms
rs = [r for r in load("S1") if r["status"] == "ok" and r["device"] == "IceLake"]
if rs:
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5))
    for ri, prec in enumerate(("fp64", "fp32")):
        for ci, n in enumerate((1000, 10000)):
            ax = axs[ri][ci]; g = defaultdict(dict)
            for r in rs:
                if r["atoms"] == n and r["precision"] == prec: g[r["package"]][r["threads"]] = spd(r)
            for p, d in g.items():
                pts = sorted(d.items()); ax.plot(*zip(*pts), "o-", ms=4, color=COL.get(p, "k"), label=LAB.get(p, p).replace("\n", " "))
            ts = [1, 2, 4, 8, 16, 32, 64]; base = max((g[p].get(1, 0) for p in g), default=0)
            if base: ax.plot(ts, [base * t for t in ts], "k:", lw=1, label="ideal (best 1-thread)")
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(ts); ax.set_xticklabels(ts)
            ax.set_xlabel("threads"); ax.set_ylabel("atom-steps/s"); ax.set_title(f"{n} atoms, {prec}")
            if ri == 0 and ci == 0: ax.legend(fontsize=8, frameon=False)
    fig.suptitle("CPU strong scaling, Ice Lake 8360Y (2 x 36 cores), OMAT-0, ASE scope")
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

# 8. F3 ablations: slowdown of each switch off, per model (tm CPU, 16 threads)
recs = [r for r in load("F3") if r["device"] == "IceLake" and r["status"] == "ok"]
if recs:
    models = sorted({r["model"] for r in recs})
    fig, axs = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.2), squeeze=False)
    for ax, m in zip(axs[0], models):
        sw = []
        for r in recs:
            if r["model"] == m and r["tag"] != "DEFAULT" and r["tag"] not in sw: sw.append(r["tag"])
        for i, pr in enumerate(("fp64", "fp32")):
            rr = [r for r in recs if r["model"] == m and r["precision"] == pr]
            dflt = [r["metric"]["ms_per_call"] for r in rr if r["tag"] == "DEFAULT"][-2:]
            if not dflt: continue
            base = sum(dflt) / len(dflt)
            ys = [next((r["metric"]["ms_per_call"] / base for r in reversed(rr) if r["tag"] == t), float("nan")) for t in sw]
            ax.barh([j + (i - .5) * .38 for j in range(len(sw))], ys, .36, color=COL["tm"], alpha=1 if i == 0 else .5, label=pr)
        ax.axvline(1, color="k", lw=.8); ax.set_yticks(range(len(sw))); ax.set_yticklabels([t.replace("=0", " off").replace("TM_", "") for t in sw], fontsize=7)
        ax.set_xlabel("time / default (bars start at 0.9)"); ax.set_xlim(0.9, 1.25); ax.set_title(f"{m}, 16 threads")
    axs[0][0].legend(fontsize=8, frameon=False, loc="lower right"); fig.tight_layout()
    save(fig, "f3_ablation")

# 9. K9 ISA levels: ms/call relative to v3 per case
recs = [r for r in load("K9") if r["device"] == "IceLake" and r["status"] == "ok"]
if recs:
    cases = sorted({(r["model"], r["atoms"], r["precision"]) for r in recs})
    isas = ["base", "v3", "v4", "auto"]; d = {}
    for r in recs: d[(r["model"], r["atoms"], r["precision"], r["tag"])] = r["metric"]["ms_per_call"]
    fig, ax = plt.subplots(figsize=(1.4 * len(cases) + 2, 4)); w = .2
    for i, isa in enumerate(isas):
        ys = [d.get(c + (f"isa={isa}",), float("nan")) / d.get(c + ("isa=v3",), float("nan")) for c in cases]
        ax.bar([j + (i - 1.5) * w for j in range(len(cases))], ys, w - .02, label=isa, color=["#999999", "#0072B2", "#56B4E9", "#E69F00"][i])
    ax.axhline(1, color="k", lw=.8); ax.set_xticks(range(len(cases))); ax.set_xticklabels([f"{m}\n{n}\n{p}" for m, n, p in cases], fontsize=7)
    ax.set_ylabel("ms/call relative to v3"); ax.set_title("TurboMACE CPU ISA levels, 16 threads"); ax.set_ylim(0, 1.55); ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center")
    save(fig, "k9_isa")

# 10. P6 CPU structure kinds (atom-steps/s, ~1000 atoms, fp32 and fp64)
latest = {}
for r in load("P6"):
    if r["device"] == "IceLake" and r["status"] == "ok" and r["scope"] == "ase": latest[(r["package"], r["precision"], r["structure"])] = r
if latest:
    kinds = sorted({k[2] for k in latest}); pk = [p for p in ("tm", "sx-cap", "sx-thr", "mt") if any(k[0] == p for k in latest)]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, prec in zip(axs, ("fp64", "fp32")):
        w = .8 / len(pk)
        for i, p in enumerate(pk):
            ax.bar([j + (i - (len(pk) - 1) / 2) * w for j in range(len(kinds))],
                   [spd(latest[(p, prec, k)]) if (p, prec, k) in latest else 0 for k in kinds], w - .02, color=COL[p], label=LAB[p].replace("\n", " "))
        ax.set_xticks(range(len(kinds))); ax.set_xticklabels(kinds); ax.set_yscale("log"); ax.set_title(f"~1000 atoms, 16 threads, {prec}")
        ax.set_ylabel("atom-steps/s"); ax.grid(axis="x", visible=False)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=8, frameon=False, ncol=len(pk), loc="lower center")
    fig._rect = (0, 0.07, 1, 1); save(fig, "p6_cpu_structures")

# 11. U1 setup: seconds to first call (fresh process), stacked import / export-or-load / first call
recs = [r for r in load("U1") if r["device"] == "IceLake" and r["status"] == "ok" and "run2" in r.get("tag", "")]
if recs:
    fig, ax = plt.subplots(figsize=(10, 4.2)); labels = []; parts = {"import": [], "export/load": [], "first call": []}
    for r in recs:
        st = r["provenance"].get("setup", {}); labels.append(f"{r['package']}\n{r['precision']}\n{r['tag'].replace('run2', '').replace('cold_jit_cache_fresh_dir', 'cold JIT').replace('warm_jit_cache_same_dir', 'warm JIT').replace('source=', '').strip()}")
        parts["import"].append(st.get("import_s", 0)); parts["export/load"].append(st.get("export_s", 0) + st.get("extract_s", 0) + st.get("load_s", 0))
        parts["first call"].append(st.get("first_call_s", 0))
    b = [0] * len(recs)
    for (k, v), c in zip(parts.items(), ("#999999", "#0072B2", "#E69F00")):
        ax.bar(range(len(recs)), v, bottom=b, color=c, label=k); b = [x + y for x, y in zip(b, v)]
    ax.set_xticks(range(len(recs))); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("seconds"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("Setup cost on OMAT-0 (fresh process; Symmetrix cold = empty JIT cache)"); save(fig, "u1_setup")

# 12. D1 CPU MD throughput
recs = {}
for r in load("D1"):
    if r["status"] == "ok": recs[(r["driver"], r["ensemble"], r["precision"])] = r
if recs:
    drv = ["tm_md", "ase_tm", "ase_sx"]; cl = {"tm_md": COL["tm"], "ase_tm": COL["tm-tiled"], "ase_sx": COL["sx-thr"]}
    nm = {"tm_md": "turbomace.md", "ase_tm": "ASE + TurboMACE", "ase_sx": "ASE + Symmetrix"}
    cases = [(e, p) for e in ("nve", "langevin") for p in ("fp64", "fp32")]
    fig, ax = plt.subplots(figsize=(7, 4)); w = .27
    for i, dname in enumerate(drv):
        ax.bar([j + (i - 1) * w for j in range(len(cases))], [recs[(dname,) + c]["metric"]["atom_steps_per_s"] if (dname,) + c in recs else 0 for c in cases],
               w - .02, color=cl[dname], label=nm[dname])
    ax.set_xticks(range(len(cases))); ax.set_xticklabels([f"{e}\n{p}" for e, p in cases]); ax.set_ylabel("atom-steps/s")
    ax.set_title("CPU MD, 1000 atoms SrTiO3, OMAT-0, 16 threads, dt 1 fs"); ax.legend(fontsize=8, frameon=False); ax.grid(axis="x", visible=False)
    save(fig, "d1_cpu_md")
