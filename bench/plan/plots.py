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
COL = {"tm": "#23883F", "tm-tiled": "#7FBF8E", "sx-cap": "#D55E00", "sx-thr": "#E69F00",
       "mt": "#999999", "mt-cueq": "#0072B2", "vesin": "#CC79A7", "matscipy": "#999999",
       "ase": "#000000", "torch-sim": "#CC79A7", "ts-tm": "#7FBF8E", "ts-mt": "#56B4E9", "ase-tm": "#23883F", "ase-mt": "#000000",
       "tm-old": "#23883F"}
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
        if "invalid" in name or "misclass" in name or name == "check": continue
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


# 8. kernel micro-benchmarks K1-K7 (bench/plan/kernels.py), A100 GPU 0, one figure per row
def kload(row):
    out = [r for r in load(row) if r["status"] == "ok" and r.get("metric") and not r["kernel"].startswith("call_total")]
    for r in out:
        p = r["params"]
        r["_p"] = p
    return out


def kpts(recs, kernel, prec, x, flt, pkg, field="us", col=None):
    d = {}
    for r in recs:
        p = r["params"]
        if r["kernel"] != kernel or r["precision"] != prec or r["package"] != pkg or not flt(p) or r["metric"].get(field) is None:
            continue
        if col and col(r) is False:
            continue
        d[x(p)] = r["metric"][field]
    return sorted(d.items())


def kline(ax, recs, kernel, x, flt, field="us", precs=("fp32", "fp64"), pkgs=("tm", "mt", "mt-cueq"), col=None, logy=True):
    for pkg in pkgs:
        for prec in precs:
            pts = kpts(recs, kernel, prec, x, flt, pkg, field, col)
            if pts:
                ax.plot(*zip(*pts), "o-" if prec == "fp32" else "s--", ms=4, lw=1.4, color=COL[pkg], alpha=1 if prec == "fp32" else .6,
                        label=f"{LAB[pkg]} {prec}")
    ax.set_yscale("log" if logy else "linear")


# K1: convolution fwd+bwd
rs = kload("K1")
if rs:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    kline(axs[0], rs, "conv", lambda p: p["edges"], lambda p: p["C"] == 128 and p["lmax"] == 3 and p["variant"] == "residual", "tflops")
    axs[0].set_xscale("log"); axs[0].set_xlabel("edges"); axs[0].set_ylabel("TFLOP/s (nominal, fwd+bwd)")
    axs[0].axhline(19.5, color="k", ls=":", lw=1); axs[0].text(1.2e4, 21, "fp32 peak 19.5", fontsize=7)
    axs[0].axhline(9.7, color="k", ls=":", lw=1); axs[0].text(1.2e4, 10.5, "fp64 peak 9.7", fontsize=7)
    axs[0].set_title("C=128, l_max=3"); axs[0].legend(fontsize=7, frameon=False)
    kline(axs[1], rs, "conv", lambda p: p["lmax"], lambda p: p["C"] == 64 and p["n"] == 7 and p["variant"] == "residual")
    axs[1].set_xlabel("l_max"); axs[1].set_ylabel("us per call (fwd+bwd, both layers)"); axs[1].set_title("C=64, ~1.3e5 edges")
    kline(axs[2], rs, "conv", lambda p: p["C"], lambda p: p["lmax"] == 3 and p["n"] == 7 and p["variant"] == "residual")
    axs[2].set_xscale("log", base=2); axs[2].set_xlabel("channels"); axs[2].set_title("l_max=3, ~1.3e5 edges")
    fig.suptitle("K1 convolution (gather, tensor product, scatter) fwd+bwd, A100-80, MACE hidden C x 0e + C x 1o")
    save(fig, "k1_conv")

# K2: symmetric contraction
rs = kload("K2")
if rs:
    fig, axs = plt.subplots(1, 4, figsize=(17, 4))
    ok = lambda p: p.get("r_max") == 3.0
    kline(axs[0], rs, "symcon", lambda p: p["atoms"], lambda p: ok(p) and p["C"] == 128 and p["lmax"] == 3 and p["corr"] == 3)
    axs[0].set_xscale("log"); axs[0].set_xlabel("nodes"); axs[0].set_ylabel("us per call (fwd+bwd, both layers)"); axs[0].set_title("C=128, l_max=3, corr 3")
    axs[0].legend(fontsize=7, frameon=False)
    kline(axs[1], rs, "symcon", lambda p: p["corr"], lambda p: ok(p) and p["C"] == 64 and p["lmax"] == 3 and 5e4 < p["atoms"] < 2e5)
    axs[1].set_xlabel("correlation order"); axs[1].set_title("C=64, l_max=3, 1e5 nodes"); axs[1].set_xticks([2, 3, 4])
    kline(axs[2], rs, "symcon", lambda p: p["lmax"], lambda p: ok(p) and p["C"] == 64 and p["corr"] == 3 and 5e4 < p["atoms"] < 2e5)
    axs[2].set_xlabel("l_max"); axs[2].set_title("C=64, corr 3, 1e5 nodes"); axs[2].set_xticks([1, 2, 3])
    kline(axs[3], rs, "symcon", lambda p: p["C"], lambda p: ok(p) and p["lmax"] == 3 and p["corr"] == 3 and 5e4 < p["atoms"] < 2e5)
    axs[3].set_xscale("log", base=2); axs[3].set_xlabel("channels"); axs[3].set_title("l_max=3, corr 3, 1e5 nodes")
    fig.suptitle("K2 symmetric contraction fwd+bwd, A100-80")
    save(fig, "k2_symcon")

# K3: radial exact MLP versus splines
rs = kload("K3")
if rs:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    cols = {("tm", "exact", None): "#0072B2", ("tm", "spline", 1e-5): "#56B4E9", ("tm", "spline", 1e-7): "#009E73",
            ("tm", "spline", 1e-10): "#D55E00", ("mt", None, None): "#999999"}
    names = {("tm", "exact", None): "TurboMACE exact MLP", ("tm", "spline", 1e-5): "TurboMACE spline 1e-5",
             ("tm", "spline", 1e-7): "TurboMACE spline 1e-7", ("tm", "spline", 1e-10): "TurboMACE spline 1e-10", ("mt", None, None): "mace-torch MLP"}
    for ax, prec in zip(axs[:2], ("fp64", "fp32")):
        for key, c in cols.items():
            d = {}
            for r in rs:
                p = r["params"]
                k = (r["package"], p.get("radial"), p.get("spline_tol")) if r["package"] == "tm" else ("mt", None, None)
                if k == key and r["kernel"] == "radial+conv" and r["precision"] == prec and p.get("nb", 8) == 8:
                    d[p["edges"]] = r["metric"]["edges_per_s"]
            if d:
                ax.plot(*zip(*sorted(d.items())), "o-", ms=4, color=c, label=names[key])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("edges"); ax.set_ylabel("edges/s (radial + conv, fwd+bwd)")
        ax.set_title(prec + ", C=128, 8 Bessel functions"); ax.legend(fontsize=7, frameon=False)
    # table build cost vs tolerance (fp64, 8e5 edges): load + first call (spline tables are built at the first call)
    xs, ld = [], []
    for lab, mode, tol in (("exact", "exact", None), ("1e-5", "spline", 1e-5), ("1e-7", "spline", 1e-7), ("1e-10", "spline", 1e-10)):
        for r in rs:
            p = r["params"]
            if r["package"] == "tm" and p.get("radial") == mode and p.get("spline_tol") == tol and r["precision"] == "fp64" and p.get("n") == 13 \
                    and p.get("nb", 8) == 8 and r["kernel"] == "radial":
                xs.append(lab); ld.append(r["extra"].get("load_s", 0) + r["extra"].get("first_call_s", 0))
    if xs:
        axs[2].bar(xs, ld, color="#56B4E9"); axs[2].set_ylabel("load + first call (s)"); axs[2].set_xlabel("radial mode / spline tolerance")
        axs[2].set_title("Table build cost (first call), fp64, C=128")
    fig.suptitle("K3 radial functions: exact MLP versus splines, A100-80")
    save(fig, "k3_radial")

# K4: linear / element-linear against the number of elements
rs = kload("K4")
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kern in zip(axs, ("linear", "elem_linear")):
        kline(ax, rs, kern, lambda p: len(p["zs"]) if p.get("zs") else 3, lambda p: p["C"] == 128 and p["lmax"] == 3 and p["n"] == 7 and p["variant"] == "residual")
        ax.set_xscale("log"); ax.set_xlabel("elements in the model"); ax.set_ylabel("us per call (fwd+bwd)"); ax.set_title(kern + ", C=128, 135x... 1715 atoms")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("K4 linear and element-linear (channel mixing), A100-80")
    save(fig, "k4_linear")

# K5: density
rs = kload("K5")
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, kern in zip(axs, ("edge_sum", "node_div")):
        kline(ax, rs, kern, lambda p: p["edges"], lambda p: True, pkgs=("tm", "mt"))
        ax.set_xscale("log"); ax.set_xlabel("edges"); ax.set_ylabel("us per call (fwd+bwd)"); ax.set_title(kern)
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("K5 density normalisation, C=128 l_max=3, A100-80")
    save(fig, "k5_density")

# K6: nonlinear / attention / readout / embedding bars at ~1.3e5 edges, graph-replay gain
rs = kload("K6")
allk6 = load("K6")
if rs or allk6:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
    ks = ["gate", "edge_mlp", "readout", "embedding"]
    w = 0.2
    for i, pkg in enumerate(("tm", "mt")):
        vals = []
        for k in ks:
            v = [r["metric"]["us"] for r in rs if r["package"] == pkg and r["kernel"] == k and r["precision"] == "fp32" and r["params"]["n"] == 7]
            if not v:
                v = [r["metric"]["us"] for r in rs if r["package"] == pkg and r["kernel"] == k and r["precision"] == "fp32" and r["params"]["n"] == 3]
            vals.append(v[0] if v else float("nan"))
        axs[0].bar([j + (i - .5) * 2 * w for j in range(len(ks))], vals, 2 * w, color=COL[pkg], label=LAB[pkg])
    axs[0].set_xticks(range(len(ks))); axs[0].set_xticklabels(["nonlinear gate\n(n=7)", "attention edge MLP\n(n=7)", "multihead readout\n(n=3)", "embedding\n(n=3)"], fontsize=8)
    axs[0].set_yscale("log"); axs[0].set_ylabel("us per call (fwd+bwd; embedding fwd)"); axs[0].legend(fontsize=8, frameon=False)
    axs[0].set_title("fp32, C=128 (tm gate = fused node_div+add+gate; tm readout not isolable)")
    g = defaultdict(dict)
    for r in allk6:
        if r["kernel"].startswith("call_total_graph") and r["status"] == "ok" and r["precision"] == "fp32":
            g[r["kernel"][-1]][r["atoms"]] = r["metric"]["ms_per_call"]
    for k, c, nm in (("0", "#56B4E9", "no graph replay"), ("1", "#0072B2", "CUDA graph replay")):
        if g[k]:
            axs[1].plot(*zip(*sorted(g[k].items())), "o-", color=c, label=nm)
    axs[1].set_xlabel("atoms"); axs[1].set_ylabel("ms per call (energy+forces)"); axs[1].set_title("Graph replay, TurboMACE fp32 C=128"); axs[1].legend(fontsize=8, frameon=False)
    fig.suptitle("K6 architecture-specific kernels, A100-80")
    save(fig, "k6_arch")

# K7: pair terms. tm: ZBL op, and the transform's cost = radial op with the transform minus the radial op of the ZBL-only model (exact
# MLP mode, where a transform would show; with splines it is folded into the tables). mt: the ZBL module and the transform module.
rs = kload("K7")
if rs:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    def g(pkg, kern, ne, var=None, mode=None):
        v = [r["metric"]["us"] for r in rs if r["package"] == pkg and r["kernel"] == kern and r["precision"] == "fp32"
             and len(r["params"].get("zs") or [0, 0, 0]) == ne and r["params"]["n"] == 13 and (var is None or r["params"]["variant"] == var)
             and (mode is None or r["params"].get("radial") == mode)]
        return v[-1] if v else float("nan")
    for ax, ne in zip(axs, (3, 8)):
        tm_z = g("tm", "zbl", ne, "agnesi", "spline"); mt_z = g("mt", "zbl", ne, "agnesi", "spline")
        base = g("tm", "radial_op", ne, "zbl", "exact")
        tm_t = [max(g("tm", v, ne, v, "exact") - base, 0.0) for v in ("agnesi", "soft")]
        mt_t = [g("mt", v, ne, v, "spline") for v in ("agnesi", "soft")]
        for i, (pkg, vals) in enumerate((("tm", [tm_z] + tm_t), ("mt", [mt_z] + mt_t))):
            ax.bar([j + (i - .5) * .4 for j in range(3)], vals, .4, color=COL[pkg], label=LAB[pkg])
        ax.set_xticks(range(3)); ax.set_xticklabels(["ZBL", "Agnesi transform", "Soft transform"]); ax.set_yscale("log"); ax.set_ylabel("us per call (fwd+bwd)")
        ax.set_title(f"{ne} elements, ~8e5 edges, fp32 (tm transform = exact-MLP radial op minus ZBL-only model; zero = below 1 us)", fontsize=7)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("K7 pair terms (ZBL; Agnesi/Soft distance transforms), A100-80")
    save(fig, "k7_pair")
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
    if r["status"] == "ok" and "driver" in r: recs[(r["driver"], r["ensemble"], r["precision"])] = r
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
rs = [r for r in load("D1") if r["status"] == "ok" and "driver" not in r and r["precision"] == "fp32" and spd(r)]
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
