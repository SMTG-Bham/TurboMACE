"""Benchmark report: tables and plots for the docs, generated from an archived result set.

An archived set is a directory under ``bench/baselines/`` with the result JSONs of
``bench/compare_relax.py``, ``sweep_relax.py``, ``compare_md.py`` and ``sweep_md.py`` and a
``manifest.json`` that gives every file its kind, job, commit and hardware. This script turns it into

* ``docs/_generated/benchmarks.md``: every table, included by ``docs/workflow/performance.md``;
* ``docs/_static/benchmarks/{relax,md}_vs_size.svg``: time per structure against size, per tool;
* the block between ``<!-- benchmarks:start -->`` and ``<!-- benchmarks:end -->`` in ``README.md``.

Nothing is copied by hand, so the README, the docs and the archived data cannot drift apart.
Regenerate after archiving a new set; ``--check`` fails if the committed Markdown is out of date.

    python -m bench.report
    python -m bench.report --set bench/baselines/a100-relax-md-2026-10 --check
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SET = os.path.join(ROOT, "bench", "baselines", "a100-relax-md-2026-10")
GENERATED = os.path.join(ROOT, "docs", "_generated", "benchmarks.md")
FIGURES = os.path.join(ROOT, "docs", "_static", "benchmarks")
README = os.path.join(ROOT, "README.md")
MARK = ("<!-- benchmarks:start -->", "<!-- benchmarks:end -->")

RELAX_TOOLS = [("turbomace", "turbomace.relax"), ("turbomace-torchsim", "torch-sim + TurboMACE"),
               ("mace-torchsim", "torch-sim + mace-torch"), ("mace-ase", "ASE + mace-torch")]
MD_TOOLS = [("turbomace", "turbomace.md"), ("turbomace-torchsim", "torch-sim + TurboMACE"),
            ("mace-torchsim", "torch-sim + mace-torch"), ("turbomace-ase", "ASE + TurboMACE"),
            ("mace-ase", "ASE + mace-torch")]
ENSEMBLES = {"nve": "NVE", "nvt_langevin": "Langevin", "nvt_bussi": "Bussi"}


# ---------------------------------------------------------------- formatting

def sec(x):
    """Seconds with three significant figures, no exponent."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    if x >= 1:
        return f"{x:.2f}"
    return f"{x:.3g}"


def times(r):
    """A ratio as a multiple: 1.0×, 9.8×, 24×, 1192×."""
    return f"{r:.1f}×" if r < 10 else f"{r:.0f}×"


def kilo(x):
    return f"{x / 1000:.0f}k"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def prec_of(name):
    return "fp32" if "-fp32-" in name else "fp64"


# ---------------------------------------------------------------- loading

def load_set(path):
    manifest = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
    data = {}
    for name, meta in manifest["files"].items():
        payload = json.load(open(os.path.join(path, name), encoding="utf-8"))
        data.setdefault(meta["kind"], []).append({"name": name, "prec": prec_of(name), "meta": meta, **payload})
    for kind in data:
        data[kind].sort(key=lambda d: (d["prec"] != "fp64", d["name"]))
    return manifest, data


def per_size(rows, key="s_per_structure_1000"):
    """{atoms: {tool: row}}; for turbomace the default-settings row (else the fastest)."""
    out = {}
    for r in rows:
        if r.get("error") or r.get(key) is None or (isinstance(r[key], float) and math.isnan(r[key])):
            continue
        cur = out.setdefault(r["atoms"], {}).get(r["tool"])
        default = r["tool"] != "turbomace" or (
            str(r.get("refill", "auto")) == "auto" and r.get("batching", "auto") in ("auto", "batched")
            and r.get("log_interval", 10) == 10 and r.get("skin", 0.5) == 0.5)
        if cur is None or (default and not cur["_default"]) or (default == cur["_default"] and r[key] < cur[key]):
            out[r["atoms"]][r["tool"]] = {**r, "_default": default}
    return out


def failed_tools(rows):
    return {(r["atoms"], r["tool"]) for r in rows if r.get("error")}


# ---------------------------------------------------------------- sections

def tools_table(sets, tools, key, unit_note):
    """Rows: size x precision; cells: seconds and multiple of the TurboMACE driver."""
    head = ["Atoms × structures", "Prec"] + [label for _, label in tools]
    rows = []
    for d in sets:
        sizes = per_size(d["rows"], key)
        fails = failed_tools(d["rows"])
        for atoms in sorted(sizes):
            t = sizes[atoms]
            ours = t.get("turbomace")
            if ours is None:
                continue
            cells = [f"{atoms} × {ours['count']}", d["prec"]]
            for tool, _ in tools:
                r = t.get(tool)
                if tool == "turbomace":
                    cells.append(f"**{sec(ours[key])}**")
                elif r is not None:
                    cells.append(f"{sec(r[key])} ({times(r[key] / ours[key])})")
                else:
                    cells.append("fails" if (atoms, tool) in fails else "–")
            rows.append(cells)
    return table(head, rows) + f"\n{unit_note}\n"


def relax_strained(sets):
    n = sets[0]["args"]["count"] if sets else 0
    head = ["Optimiser", "Cell", "Prec", "turbomace.relax (s)", "torch-sim + TurboMACE (s)", "Speedup",
            f"Converged of {n} (ours / torch-sim)", "Different minimum"]
    names = {"lbfgs": "L-BFGS", "fire": "FIRE", "bfgs": "BFGS", "fire2": "FIRE 2.0", "abc_fire": "ABC-FIRE"}
    rows = []
    for d in sets:
        ts = {(r["optimizer"], r["cell"]): r for r in d["rows"] if r["tool"] == "torchsim"}
        for r in d["rows"]:
            if r["tool"] != "turbomace":
                continue
            o = ts.get((r["optimizer"], r["cell"]), {})
            if o.get("error"):
                other, speed, conv, diff = "out of memory" if "memory" in o["error"] else "fails", "–", f"{r['converged']} / –", "–"
            else:
                other = sec(o.get("wall_s"))
                speed = times(o["wall_s"] / r["wall_s"]) if o.get("wall_s") else "–"
                conv = f"{r['converged']} / {o.get('converged', '–')}"
                diff = r.get("other_minimum", "–")
            rows.append([names.get(r["optimizer"], r["optimizer"]), r["cell"], d["prec"],
                         sec(r["wall_s"]), other, speed, conv, diff])
    return table(head, rows)


def batched_vs_serial(gpu_small, gpu_large, cpu):
    head = ["Atoms × structures", "Device", "Prec", "Batched (s per structure)", "One at a time", "Batched is faster by"]
    rows = []

    def add(d, device, label_count=True):
        by = {}
        for r in d["rows"]:
            if r.get("refill") != "auto" or r.get("batching") not in ("batched", "serial"):
                continue
            by.setdefault((r["atoms"], r["count"]), {})[r["batching"]] = r["s_per_structure"]
        for (atoms, count), v in sorted(by.items()):
            if "batched" in v and "serial" in v:
                rows.append([f"{atoms} × {count}", device, d["prec"], sec(v["batched"]), sec(v["serial"]),
                             times(v["serial"] / v["batched"])])

    for d in gpu_small + gpu_large:
        add(d, "A100")
    for d in cpu:
        add(d, "Xeon 8480CL, 16 threads")
    notes = sorted({f"job {d['meta']['job']}: {d['meta']['note']}" for d in gpu_small + gpu_large + cpu
                    if d["meta"].get("note")})
    return table(head, rows) + "".join(f"\nRows from {n}.\n" for n in notes)


def mixed_queue(sets):
    head = ["Device", "Prec", "Batching", "s per structure", "Relative to best"]
    names = {"auto": "`auto` (cost model)", "serial": "one at a time"}
    rows = []
    for d in sets:
        device = "A100" if d["meta"]["hardware"] == "gpu" else "Xeon 8480CL"
        best = min(r["s_per_structure"] for r in d["rows"])
        for r in d["rows"]:
            b = r["batching"]
            label = names.get(b, f"`auto`, `serial_atoms={b.split('@')[1]}`" if "@" in b else b)
            rows.append([device, d["prec"], label, sec(r["s_per_structure"]), f"{r['s_per_structure'] / best:.2f}"])
    queues = "; ".join(f"{'A100' if d['meta']['hardware'] == 'gpu' else 'Xeon 8480CL'} {d['prec']}: "
                       f"{d['args']['sizes'].replace(',', ', ')} atoms" for d in sets)
    return table(head, rows) + f"\nOne shuffled queue of MgO cells per run ({queues}).\n"


def refill_policy(sets):
    head = ["Setting", "Prec", "Atoms", "`auto`", "`eager`", "`0.5`"]
    rows = []
    for d in sets:
        by = {}
        for r in d["rows"]:
            if r.get("batching") == "batched":
                by.setdefault(r["atoms"], {})[str(r["refill"])] = r["s_per_structure"]
        for atoms, v in sorted(by.items()):
            best = min(v.values())
            rows.append([d["meta"].get("label", ""), d["prec"], atoms]
                        + [f"{v[p] / best:.2f}" if p in v else "–" for p in ("auto", "eager", "0.5")])
    return table(head, rows) + "\nTime per structure relative to the best of the three policies at each size.\n"


def md_strained(sets):
    head = ["Ensemble", "Prec", "turbomace.md (s)", "atom-steps/s", "torch-sim + TurboMACE (s)", "ASE + TurboMACE",
            "Accuracy"]
    rows = []
    for d in sets:
        by = {}
        for r in d["rows"]:
            if r["tool"] == "turbomace":
                cur = by.setdefault(r["ensemble"], {}).get("turbomace")
                if cur is None or r["wall_s"] < cur["wall_s"]:
                    by[r["ensemble"]]["turbomace"] = r
            else:
                by.setdefault(r["ensemble"], {})[r["tool"]] = r
        for ens, t in by.items():
            ours, ts, ase = t["turbomace"], t.get("torchsim", {}), t.get("ase", {})
            ts_cell = f"{sec(ts['wall_s'])} ({times(ts['wall_s'] / ours['wall_s'])})" if ts.get("wall_s") else "fails"
            ase_cell = (f"{times((ase['wall_s'] / ase['count']) / (ours['wall_s'] / ours['count']))} per structure"
                        if ase.get("wall_s") else "fails")
            ase_nve = [r for r in d["rows"] if r.get("ase_dpos_100") is not None and r["ensemble"] == ens]
            if ens == "nve":
                acc = f"drift ≤ {ours['drift_eV_atom_ps']:.1e} eV/atom/ps"
                if ase_nve:
                    acc += f"; largest Δr from ASE VelocityVerlet after 100 steps {ase_nve[0]['ase_dpos_100']:.0e} Å"
            else:
                acc = f"T = {ours['T_mean']:.0f} K over the second half"
            if ts.get("dEpot_sigma") is not None:
                acc += f"; ⟨E_pot⟩ − torch-sim = {ts['dEpot_sigma']:.2f} σ"
            rows.append([ENSEMBLES.get(ens, ens), d["prec"], sec(ours["wall_s"]), kilo(ours["atom_steps_per_s"]),
                         ts_cell, ase_cell, acc])
    a = sets[0]["args"] if sets else {}
    note = (f"\n{sets[0]['rows'][0]['count'] if sets else ''} structures of 2–24 atoms, {a.get('steps')} steps of "
            f"{a.get('timestep')} fs at {a.get('temperature')} K; wall time for the whole set. ASE runs the first "
            f"{a.get('slow_count')} structures one at a time.\n")
    return table(head, rows) + note


def md_variants(sets):
    head = ["Atoms", "Fastest (s per structure per 1000 steps)", "Budget 2048 / 8192 / 32768", "Log every 1 / 10 / 100",
            "Skin 0.3 / 0.5 / 1.0 Å", "One at a time"]
    rows = []
    for d in sets:
        by = {}
        for r in d["rows"]:
            by.setdefault(r["atoms"], []).append(r)
        for atoms, rs in sorted(by.items()):
            best = min(r["s_per_structure_1000"] for r in rs)

            def rel(key, values):
                out = []
                for v in values:
                    sel = [r["s_per_structure_1000"] for r in rs if r.get(key) == v and r.get("batching") == "batched"]
                    out.append(f"{min(sel) / best:.2f}" if sel else "–")
                return " / ".join(out)

            serial = [r["s_per_structure_1000"] for r in rs if r.get("batching") == "serial"]
            rows.append([atoms, sec(best), rel("max_atoms", (2048, 8192, 32768)), rel("log_interval", (1, 10, 100)),
                         rel("skin", (0.3, 0.5, 1.0)), times(min(serial) / best) if serial else "–"])
    return table(head, rows) + "\nEach column: the fastest run with that setting, relative to the fastest run overall.\n"


def provenance(manifest, data):
    env = next(iter(next(iter(data.values()))))["environment"]
    jobs = sorted({(m["job"], m["commit"]) for m in manifest["files"].values()})
    lines = [f"- **Hardware:** {manifest['hardware']['gpu']}; CPU runs: {manifest['hardware']['cpu']}.",
             f"- **Model:** {manifest['model']}.",
             f"- **Software:** Python {env.get('python')}, torch {env.get('torch')}, mace-torch {env.get('mace-torch')}, "
             f"torch-sim {env.get('torch-sim-atomistic')}, TurboMACE {env.get('turbomace_version')}.",
             "- **Jobs and commits:** " + ", ".join(f"{j} ({c})" for j, c in jobs) + ".",
             f"- **Status:** {manifest['status']}."]
    return "\n".join(lines) + "\n"


def generate(path):
    manifest, data = load_set(path)
    rel_set = os.path.relpath(path, ROOT)
    g = data.get
    parts = [
        "<!-- Generated by `python -m bench.report` from " + rel_set + ". Do not edit by hand. -->\n",
        "### Data\n", provenance(manifest, data),
        f"\nRaw results: `{rel_set}/` (one JSON per run, with the arguments and the software environment).\n",
        "\n### Relaxation against structure size\n",
        "Rattled (0.05 Å), strained (2%) MgO rocksalt supercells, about 8192 atoms of structures per size; FIRE, "
        "`fmax` 0.02 eV/Å, variable cell, at most 500 steps; the same structures for every tool.\n\n",
        "![Relaxation time per structure against size](../_static/benchmarks/relax_vs_size.svg)\n\n",
        tools_table(g("relax_tools", []), RELAX_TOOLS, "s_per_structure",
                    "Seconds per structure; brackets: how many times longer than `turbomace.relax` (default settings). "
                    "The ASE tool runs the first 16 structures of each size one at a time."),
        "\n### Relaxation of small, varied cells\n",
        "256 rattled, strained cells of 2–24 atoms (NaCl, Si, Cu, MgO, fluorite TiO2: 7 elements), `fmax` 0.01 eV/Å, "
        "at most 1500 steps. Wall time for the whole set. Every final structure is re-evaluated with a fresh "
        "calculator, so both tools are judged by one convergence rule; *different minimum* counts structures "
        "whose final energies differ by more than 1 meV/atom.\n\n",
        relax_strained(g("relax_strained", [])),
        "\nCaveat: torch-sim's time includes one radial spline-table build for the 7 elements (its engine is "
        "new); `turbomace.relax` reused tables built in the warm-up. torch-sim's BFGS runs out of memory "
        "(its autobatcher does not budget the dense Hessians).\n",
        "\n### Batched against one structure at a time (`turbomace.relax`)\n",
        batched_vs_serial(g("relax_serial_gpu", []), g("relax_large", []), g("relax_serial_cpu", [])),
        "\n### Mixed-size queue (`turbomace.relax`)\n", mixed_queue(g("relax_mixed", [])),
        "\n### Refill policy (`turbomace.relax`)\n", refill_policy(g("relax_policy", [])),
        "\n### Molecular dynamics against structure size\n",
        "Rattled MgO rocksalt supercells, about 8192 atoms of structures per size (one structure above that), "
        "Langevin NVT at 300 K, 1 fs, 200 steps; the same structures for every tool.\n\n",
        "![MD time per structure against size](../_static/benchmarks/md_vs_size.svg)\n\n",
        tools_table(g("md_tools", []), MD_TOOLS, "s_per_structure_1000",
                    "Seconds per structure per 1000 steps; brackets: how many times longer than `turbomace.md` "
                    "(default settings). The ASE tools run the first 4 structures of each size one at a time; "
                    "*fails*: torch-sim's autobatcher (mace-torch, 4096 atoms and above) or mace-torch through ASE "
                    "raised an error."),
        "\n### Molecular dynamics of small, varied cells\n", md_strained(g("md_strained", [])),
        "\nCaveat: torch-sim and ASE ran on new engines, so their time includes one radial spline-table build "
        "for the elements of the set; `turbomace.md` reused tables built in the warm-up. The NVT temperature is "
        "the mean over the second half of a 1 ps run of structures still relaxing from strained starts; Bussi "
        "reaches 300.7 ± 2.8 K over 2–4 ps (`bench/diagnose_md_thermostat.py`).\n",
        "\n### `turbomace.md` settings\n", md_variants(g("md_variants", [])),
    ]
    return "".join(parts), data


def readme_block(data):
    """A short headline table for the README (fp64 / fp32 multiples at three sizes per driver)."""
    def ratios(kind, tools, key, sizes):
        sets = {d["prec"]: per_size(d["rows"], key) for d in data.get(kind, [])}
        rows = []
        for atoms in sizes:
            ours = {p: s.get(atoms, {}).get("turbomace") for p, s in sets.items()}
            if not all(ours.values()):
                continue
            cells = [atoms, " / ".join(sec(ours[p][key]) for p in ("fp64", "fp32"))]
            for tool, _ in tools[1:]:
                vals = []
                for p in ("fp64", "fp32"):
                    r = sets[p].get(atoms, {}).get(tool)
                    vals.append(times(r[key] / ours[p][key]) if r else "fails")
                cells.append(" / ".join(vals))
            rows.append(cells)
        return rows

    relax = ratios("relax_tools", RELAX_TOOLS, "s_per_structure", (8, 512, 1728))
    md = ratios("md_tools", MD_TOOLS, "s_per_structure_1000", (8, 512, 13824))
    return ("Batched drivers on one A100-80GB, MACE-OMAT-0 medium, rattled MgO supercells (fp64 / fp32). The first "
            "data column is seconds per structure (relaxation: FIRE to 0.02 eV/Å with the cell; MD: per 1000 "
            "Langevin steps); the others are how many times longer each tool takes. Single runs on a shared "
            "cluster: indicative. Full tables, plots and method: `docs/workflow/performance.md` "
            "(generated by `python -m bench.report`).\n\n"
            + table(["Atoms", "turbomace.relax (s)"] + [l for _, l in RELAX_TOOLS[1:]], relax) + "\n"
            + table(["Atoms", "turbomace.md (s)"] + [l for _, l in MD_TOOLS[1:]], md))


def figures(data, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["svg.hashsalt"] = "turbomace"
    os.makedirs(out, exist_ok=True)
    for kind, tools, key, ylabel, name in (
            ("relax_tools", RELAX_TOOLS, "s_per_structure", "seconds per structure", "relax_vs_size.svg"),
            ("md_tools", MD_TOOLS, "s_per_structure_1000", "seconds per structure per 1000 steps", "md_vs_size.svg")):
        sets = data.get(kind, [])
        fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 4.0), sharey=True)
        axes = [axes] if len(sets) == 1 else axes
        for ax, d in zip(axes, sets):
            sizes = per_size(d["rows"], key)
            for i, (tool, label) in enumerate(tools):
                pts = sorted((a, t[tool][key]) for a, t in sizes.items() if tool in t)
                if pts:
                    ax.plot(*zip(*pts), marker="o", lw=2.2 if tool == "turbomace" else 1.4, label=label,
                            color=f"C{i}", zorder=3 if tool == "turbomace" else 2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("atoms per structure")
            ax.set_title(d["prec"])
            ax.grid(True, which="major", alpha=0.3)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(os.path.join(out, name), metadata={"Date": None})
        plt.close(fig)


def update_readme(text, block):
    start, end = MARK
    if start not in text or end not in text:
        raise SystemExit(f"README.md has no {start} ... {end} block")
    return re.sub(re.escape(start) + ".*?" + re.escape(end), lambda _: f"{start}\n{block}{end}", text, flags=re.S)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", default=DEFAULT_SET, help="archived result set (default: %(default)s)")
    p.add_argument("--check", action="store_true", help="fail if the committed Markdown is out of date")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)
    page, data = generate(os.path.abspath(args.set))
    readme = update_readme(open(README, encoding="utf-8").read(), readme_block(data))
    if args.check:
        stale = [f for f, new in ((GENERATED, page), (README, readme))
                 if not os.path.exists(f) or open(f, encoding="utf-8").read() != new]
        if stale:
            print("out of date (run python -m bench.report):", ", ".join(os.path.relpath(f, ROOT) for f in stale))
            return 1
        print("benchmark tables are up to date")
        return 0
    os.makedirs(os.path.dirname(GENERATED), exist_ok=True)
    open(GENERATED, "w", encoding="utf-8").write(page)
    open(README, "w", encoding="utf-8").write(readme)
    if not args.no_figures:
        figures(data, FIGURES)
    print("wrote", os.path.relpath(GENERATED, ROOT), "README.md", "" if args.no_figures else os.path.relpath(FIGURES, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
