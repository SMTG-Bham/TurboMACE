"""Benchmark report: tables and plots for the docs, generated from an archived result set.

An archived set is a directory under ``bench/baselines/`` of TurboMACE-data-store with the result JSONs of
``bench/compare_relax.py``, ``sweep_relax.py``, ``compare_md.py`` and ``sweep_md.py`` and a
``manifest.json`` that gives every file its kind, job, commit and hardware. This script turns it into

* ``docs/_generated/benchmarks.md``: every table, included by ``docs/performance.md``;
* ``docs/_static/benchmarks/{relax,md}_vs_size.svg``: time per structure against size, per tool;
* the block between ``<!-- benchmarks:start -->`` and ``<!-- benchmarks:end -->`` in ``README.md``.

A second set (``--cpu-set``) holds the CPU engine: one ``bench.suite`` report (``<run>/base.json``) per run of
``scripts/cluster/cpu_gate.slurm`` and a ``manifest.json`` that names the runs, the ISA module of each, the run
the main table comes from and an optional reference report (an earlier set) to compare with. It becomes
``docs/_generated/cpu.md`` (included by ``docs/performance.md``) and the CPU line of the README block.

The README block is a summary: one fp32 table of the batched drivers at ``README_ATOMS`` and one sentence on the CPU
engine at ``README_CPU_ATOMS``; every other size and precision is in the generated docs pages.

Nothing is copied by hand, so the README, the docs and the archived data cannot drift apart.
Regenerate after archiving a new set; ``--check`` fails if the committed Markdown is out of date.
The published sets are copied into ``tests/fixtures/benchmarks/`` (the defaults below), so the check runs
without the data store.

    python -m bench.report
    python -m bench.report --set tests/fixtures/benchmarks/a100-relax-md-2026-10 --check
    python -m bench.report --cpu-set tests/fixtures/benchmarks/icelake-cpu-controlled-2026-11-15 --check
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BL = os.path.join(ROOT, "tests", "fixtures", "benchmarks")  # copies of the published sets of TurboMACE-data-store
DEFAULT_SET = os.path.join(BL, "a100-relax-md-2026-10")
DEFAULT_CPU_SETS = [os.path.join(BL, d) for d in ("icelake-cpu-controlled-2026-11-15",
                                                  "sapphire-rapids-cpu-controlled-2026-11-15",
                                                  "emerald-rapids-cpu-controlled-2026-11-15")]
DEFAULT_CODES_SET = os.path.join(BL, "icelake-cpu-codes-2026-11-15")
DEFAULT_CPU_RELAX = os.path.join(BL, "sapphire-rapids-cpu-controlled-2026-11-15", "relax")
GENERATED = os.path.join(ROOT, "docs", "_generated", "benchmarks.md")
CPU_GENERATED = os.path.join(ROOT, "docs", "_generated", "cpu.md")
CPU_NAMES = {"icelake-cpu-controlled-2026-11-15": "Xeon Platinum 8360Y (Ice Lake)",
             "sapphire-rapids-cpu-controlled-2026-11-15": "Xeon Platinum 8480CL (Sapphire Rapids)",
             "emerald-rapids-cpu-controlled-2026-11-15": "Xeon Platinum 8570 (Emerald Rapids)"}
CODES_GENERATED = os.path.join(ROOT, "docs", "_generated", "cpu_codes.md")
DISP_GENERATED = os.path.join(ROOT, "docs", "_generated", "cpu_dispersion.md")
DEFAULT_DISPERSION_SET = os.path.join(BL, "icelake-cpu-dispersion-2026-11-24")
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


# ---------------------------------------------------------------- CPU engine (cpu_gate reports)

def ms(seconds):
    """Milliseconds with three significant figures, no exponent."""
    x = seconds * 1000.0
    if x >= 1000:
        return f"{x:,.0f}"
    if x >= 100:
        return f"{x:.0f}"
    if x >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def rate(x):
    """Atom-steps per second: 823, 8.16k, 21.4k."""
    return f"{x:.0f}" if x < 1000 else f"{x / 1000:.3g}k"


def span(values, fmt="{:.2f}"):
    lo, hi = min(values), max(values)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)}-{fmt.format(hi)}"


def gate_cases(report):
    """{(precision, atoms, threads): result} of a bench.suite report written by bench/cpu_gate.py."""
    out = {}
    for r in report["results"]:
        if r.get("status") != "success":
            continue
        c = r["case"]
        t = r["timing"]
        out[(c["precision"], r["atoms"], c["threads"])] = {
            "s": t["median_seconds"], "spread": t.get("round_spread_fraction", 0.0),
            "rate": r["atoms"] / t["median_seconds"], "name": c["name"],
            "first": t.get("first_call_seconds")}
    return out


def load_cpu_set(path):
    """The manifest of one CPU set and the cases of every run it lists ({run: {key: case}})."""
    manifest = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
    runs = {name: gate_cases(json.load(open(os.path.join(path, name, "base.json"), encoding="utf-8")))
            for name in manifest["runs"] if os.path.exists(os.path.join(path, name, "base.json"))}
    ref = manifest.get("reference")
    if ref:
        runs["_reference"] = gate_cases(json.load(open(os.path.join(ROOT, ref["report"]), encoding="utf-8")))
    manifest["_path"] = os.path.relpath(path, ROOT).replace(os.sep, "/")
    return manifest, runs


def cpu_time_table(cases, noisy):
    head = ["Atoms", "Threads", "fp64 ms", "fp64 atom-steps/s", "fp32 ms", "fp32 atom-steps/s", "fp32 / fp64 time"]
    rows = []
    for atoms, thr in sorted({(k[1], k[2]) for k in cases}):
        a, b = cases.get(("fp64", atoms, thr)), cases.get(("fp32", atoms, thr))
        if not a or not b:
            continue
        mark = lambda c: "*" if c["spread"] > noisy else ""  # noqa: E731
        rows.append([atoms, thr, ms(a["s"]) + mark(a), rate(a["rate"]), ms(b["s"]) + mark(b), rate(b["rate"]),
                     f"{b['s'] / a['s']:.2f}"])
    return table(head, rows)


def cpu_types_table(sets, sizes=(1080, 10985)):
    """One row per CPU type: default-module ms per call at the given sizes, 16 and 1 threads (fp64 / fp32)."""
    head = ["CPU", "Module"] + [f"{n} atoms, {t} thr. (ms, fp64 / fp32)" for n in sizes for t in (16, 1)]
    rows = []
    for manifest, runs in sets:
        main = runs[manifest["table_run"]]
        cells = [manifest["cpu_name"], f"`{manifest['modules'][0][1]}`"]
        for n in sizes:
            for t in (16, 1):
                a, b = main.get(("fp64", n, t)), main.get(("fp32", n, t))
                cells.append(f"{ms(a['s'])} / {ms(b['s'])}" if a and b else "–")
        rows.append(cells)
    return table(head, rows)


def cpu_modules_table(sets):
    """Rows: precision x size x threads; per CPU type the other modules' time relative to the default one."""
    head = ["Prec", "Atoms", "Threads"]
    cols = []
    for manifest, runs in sets:
        mods = manifest["modules"]
        for run, label in mods[1:]:
            if run in runs:
                head.append(f"{manifest['cpu_short']}: {label} / {mods[0][1]}")
                cols.append((runs[mods[0][0]], runs[run]))
    keys = sorted({k for main, _ in cols for k in main}, key=lambda k: (k[0] != "fp64", k[1], k[2]))
    rows = []
    for k in keys:
        cells = [k[0], k[1], k[2]]
        for main, other in cols:
            cells.append(f"{other[k]['s'] / main[k]['s']:.2f}" if k in main and k in other else "–")
        rows.append(cells)
    return table(head, rows)


def cpu_first_call_table(sets, atoms=40):
    head = ["CPU", "1 thread (s, fp64 / fp32)", "16 threads (s, fp64 / fp32)"]
    rows = []
    for manifest, runs in sets:
        main = runs[manifest["table_run"]]
        cells = [manifest["cpu_name"]]
        for t in (1, 16):
            a, b = main.get(("fp64", atoms, t)), main.get(("fp32", atoms, t))
            cells.append(f"{a['first']:.2f} / {b['first']:.2f}" if a and b and a["first"] and b["first"] else "–")
        rows.append(cells)
    return table(head, rows)


def cpu_exact_table(manifest, runs):
    main, exact = runs[manifest["table_run"]], runs[manifest["exact_run"]]
    head = ["Prec", "Atoms", "Threads", "spline ms", "exact ms", "exact / spline"]
    rows = []
    for k in sorted(exact, key=lambda k: (k[0] != "fp64", k[1], k[2])):
        if k in main:
            rows.append([k[0], k[1], k[2], ms(main[k]["s"]), ms(exact[k]["s"]), f"{exact[k]['s'] / main[k]['s']:.2f}"])
    return table(head, rows)


def cpu_against_reference(now, ref):
    head = ["Prec", "Atoms", "Threads", "Then (ms)", "Now (ms)", "Change", "Speed-up"]
    rows = []
    for k in sorted(now, key=lambda k: (k[0] != "fp64", k[1], k[2])):
        if k not in ref:
            continue
        r, n = ref[k]["s"], now[k]["s"]
        rows.append([k[0], k[1], k[2], ms(r), ms(n), f"{100 * (n / r - 1):+.1f}%", f"{r / n:.2f}×"])
    return table(head, rows)


def cpu_summary(manifest, runs):
    """Ratios quoted in the prose of the docs, computed from one set (so the prose can cite one place)."""
    main = runs[manifest["table_run"]]
    name = manifest["cpu_short"]
    pairs = [(main[("fp32", a, t)]["s"] / main[("fp64", a, t)]["s"]) for (p, a, t) in main
             if p == "fp64" and ("fp32", a, t) in main]
    lines = [f"- **{name}, fp32 against fp64** (default module): fp32 takes {span(pairs)} of the fp64 time "
             f"({span([1 / x for x in pairs], '{:.2f}')}× as fast)."]
    mods = manifest.get("modules", [])
    for run, label in mods[1:]:
        other = runs.get(run, {})
        for prec in ("fp64", "fp32"):
            r = [other[k]["s"] / main[k]["s"] for k in main if k[0] == prec and k in other]
            if r:
                lines.append(f"- **{name}, `{label}` against `{mods[0][1]}`, {prec}:** {span(r)} times the time.")
    if manifest.get("exact_run") in runs:
        exact = runs[manifest["exact_run"]]
        r = [exact[k]["s"] / main[k]["s"] for k in exact if k in main]
        lines.append(f"- **{name}, `radial=\"exact\"` against splines:** {span(r)} times the time "
                     f"({min(k[1] for k in exact)}-{max(k[1] for k in exact)} atoms).")
    ref = runs.get("_reference")
    if ref:
        for prec in ("fp64", "fp32"):
            r = [ref[k]["s"] / main[k]["s"] for k in main if k[0] == prec and k in ref]
            if r:
                lines.append(f"- **{name}, against {manifest['reference']['short']}, {prec}:** {span(r)}× as fast.")
    return "\n".join(lines) + "\n"


def generate_cpu(paths):
    """docs/_generated/cpu.md from one or more CPU sets (the first is the main one, with the reference)."""
    have = [p for p in paths if os.path.exists(os.path.join(p, "manifest.json"))]
    missing = [CPU_NAMES.get(os.path.basename(os.path.normpath(p)), os.path.basename(os.path.normpath(p)))
               for p in paths if p not in have]
    if not have:
        return ("<!-- Generated by `python -m bench.report`. Do not edit by hand. -->\n\nThe CPU sets of the present engine "
                "are being measured; their tables follow.\n"), []
    sets = [load_cpu_set(os.path.abspath(p)) for p in have]
    first, first_runs = sets[0]
    noisy = first.get("noisy_spread", 0.03)
    parts = ["<!-- Generated by `python -m bench.report` from "
             + ", ".join(m["_path"] for m, _ in sets) + ". Do not edit by hand. -->\n",
             "\n**Data.** MACE-OMAT-0 medium on cubic SrTiO3 supercells, energy, forces and stress on a prebuilt graph; "
             f"{first['method']}\n\n"]
    for m, _ in sets:
        parts.append(f"- **{m['cpu_name']}:** {m['hardware']}; main `{m['commit'][:8]}`, {m['date']}; "
                     f"{m['jobs']}; {m['software']}. "
                     + (f"{m['same_engine'][0].upper()}{m['same_engine'][1:]}. " if m.get("same_engine") else "")
                     + f"Raw reports: `{m['_path']}/`.\n")
    parts += ["\n**CPU types,** default module (median of the three round medians):\n\n", cpu_types_table(sets)]
    if missing:
        parts.append(f"\nNot yet measured on this engine: {', '.join(missing)}. Their sets are being measured and "
                     "follow; until then this page gives no figures for them.\n")
    for m, runs in sets:
        main = runs[m["table_run"]]
        flagged = sorted(f"{k[1]} atoms {k[0]} t{k[2]}" for k in main if main[k]["spread"] > noisy)
        parts += [f"\n**{m['cpu_name']}, time per call,** default module (`{m['modules'][0][1]}`); atom-steps/s is "
                  "atoms divided by the time per call:\n\n", cpu_time_table(main, noisy)]
        if flagged:
            parts.append(f"\n`*`: the three round medians spread by more than {100 * noisy:.0f}% "
                         f"({', '.join(flagged)}).\n")
    parts += ["\n**ISA modules** (`TM_ISA`; time relative to the default module, above 1 is slower):\n\n",
              cpu_modules_table(sets),
              "\n**First call** (40 atoms; spline tables built in the call, a fresh process, default module):\n\n",
              cpu_first_call_table(sets)]
    if first.get("exact_run") in first_runs:
        parts += [f"\n**`radial=\"exact\"` against splines** ({first['cpu_name']}):\n\n", cpu_exact_table(first, first_runs)]
    if first.get("reference"):
        parts += [f"\n**Against {first['reference']['label']}** (same configuration, procedure and node type):\n\n",
                  cpu_against_reference(first_runs[first["table_run"]], first_runs["_reference"])]
    parts += ["\n**Summary.**\n\n"] + [cpu_summary(m, runs) for m, runs in sets]
    return "".join(parts), sets


README_CPU_ATOMS = 1080


def readme_cpu(sets):
    """The CPU line of the README block: one 16-thread call of the default module at one size, over the CPU types."""
    mains = [(m["cpu_short"], runs[m["table_run"]]) for m, runs in sets]
    found = [(name, main.get(("fp32", README_CPU_ATOMS, 16)), main.get(("fp64", README_CPU_ATOMS, 16)))
             for name, main in mains]
    found = [(name, a, b) for name, a, b in found if a and b]
    if not found:
        return ""

    def span(rows):
        lo, hi = min(r["s"] for r in rows), max(r["s"] for r in rows)
        return f"{ms(lo)} ms" if ms(lo) == ms(hi) else f"{ms(lo)}-{ms(hi)} ms"

    return (f"\nOn the CPU, one 16-thread socket evaluates {README_CPU_ATOMS:,} atoms of SrTiO3 (MACE-OMAT-0 medium, "
            f"prebuilt graph) in {span([a for _, a, _ in found])} in fp32 and {span([b for _, _, b in found])} in fp64 "
            f"({', '.join(name for name, _, _ in found)}).\n")


# ---------------------------------------------------------------- other codes on the CPU (xcode_cpu.py rows)

CODE_LABELS = {"tm": "TurboMACE", "sxc": "Symmetrix-XL capacity", "sxs": "Symmetrix-XL speed", "mt": "mace-torch"}


def load_codes_set(path):
    manifest = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
    rows = [json.loads(line) for line in open(os.path.join(path, manifest["rows"]), encoding="utf-8") if line.strip()]
    files = manifest["fidelity"] if isinstance(manifest["fidelity"], list) else [manifest["fidelity"]]
    fid = [f for name in files for f in json.load(open(os.path.join(path, name), encoding="utf-8"))]
    by = {}
    for r in rows:
        by.setdefault((r["pkg"], r["scope"], r["precision"], r["atoms"], r["threads"]), []).append(r["median_ms"] / 1e3)
    med = {k: (statistics.median(v), (max(v) - min(v)) / statistics.median(v), len(v)) for k, v in by.items()}
    manifest["_path"] = os.path.relpath(path, ROOT).replace(os.sep, "/")
    return manifest, med, fid


def codes_table(med, scope, threads, pkgs, spread_note):
    atoms = sorted({k[3] for k in med if k[1] == scope and k[4] == threads})
    head = ["Atoms", "Prec"] + [CODE_LABELS[p] + (" (ms)" if p == "tm" else "") for p in pkgs]
    rows = []
    worst = 0.0
    for prec in ("fp64", "fp32"):
        for n in atoms:
            ours = med.get(("tm", scope, prec, n, threads))
            if not ours:
                continue
            worst = max(worst, ours[1])
            cells = [n, prec, f"**{ms(ours[0])}**"]
            for p in pkgs[1:]:
                o = med.get((p, scope, prec, n, threads))
                if o:
                    worst = max(worst, o[1])
                cells.append(f"{ms(o[0])} ms ({o[0] / ours[0]:.2f}×)" if o else "–")
            rows.append(cells)
    return table(head, rows) + spread_note.format(spread=100 * worst)


def generate_codes(path):
    if not os.path.exists(os.path.join(path, "manifest.json")):
        return ("<!-- Generated by `python -m bench.report`. Do not edit by hand. -->\n\nThe comparison with Symmetrix-XL "
                "and mace-torch on the present engine is being measured; its table follows.\n")
    manifest, med, fid = load_codes_set(os.path.abspath(path))
    fails = [f for f in fid if not f["ok"]]
    groups = {}
    for f in fails:
        g = groups.setdefault((f["pkg"], f["scope"], f["precision"]), {"atoms": set(), "dE": 0.0, "dF": 0.0})
        g["atoms"].add(f["atoms"])
        g["dE"], g["dF"] = max(g["dE"], f["dE_atom"]), max(g["dF"], f["dF_max"])
    fid_text = ("every package and size passed the fidelity check against mace-torch fp64" if not fails else
                "outside the fidelity gate against mace-torch fp64: " + "; ".join(
                    f"{CODE_LABELS.get(p, p)}, {s} scope, {q} ({', '.join(str(n) for n in sorted(g['atoms']))} atoms; "
                    f"up to {g['dE']:.1e} eV/atom and {g['dF']:.1e} eV/Å)" for (p, s, q), g in sorted(groups.items()))
                + "; their times are reported as measured")
    note = ("\nIn brackets: the time relative to TurboMACE's (above 1: slower than TurboMACE). Each time is the median "
            "of three rounds (a fresh process per case and round); the round medians spread by at most {spread:.0f}%.\n")
    parts = ["<!-- Generated by `python -m bench.report` from " + manifest["_path"] + ". Do not edit by hand. -->\n",
             f"\n**Data.** {manifest['hardware']}; {manifest['model']}; {manifest['settings']}. Versions: "
             f"{manifest['versions']}. TurboMACE main `{manifest['commit'][:8]}`, {manifest['date']}, job "
             f"{manifest['job']}; {fid_text}. "
             + (f"{manifest['same_engine'][0].upper()}{manifest['same_engine'][1:]}. " if manifest.get("same_engine") else "")
             + f"Raw rows: `{manifest['_path']}/`.\n",
             "\n**ASE scope, 16 threads** (calculator call after a fresh displacement: neighbour list, transfers and "
             "the Python layer included):\n\n",
             codes_table(med, "ase", 16, ["tm", "sxc", "sxs", "mt"], note),
             "\n**Graph scope, 16 threads** (TurboMACE on a cached graph; mace-torch's model on a prebuilt batch; "
             "Symmetrix-XL has no graph entry point):\n\n",
             codes_table(med, "graph", 16, ["tm", "mt"], note)]
    if any(k[4] == 1 for k in med):
        parts += ["\n**ASE scope, one thread:**\n\n", codes_table(med, "ase", 1, ["tm", "sxc", "sxs", "mt"], note)]
    if manifest.get("notes"):
        parts.append("\n" + manifest["notes"] + "\n")
    return "".join(parts)


# ---------------------------------------------------------------- host dispersion on the CPU (bench/dispersion_cpu.py rows)

DISP_COLS = [("mace_cpu_ms", "MACE step"), ("d3_ms", "D3"), ("d3_atm_ms", "D3 + ATM"), ("d4_noatm_ms", "D4"),
             ("d4_ms", "D4 + ATM")]


def generate_dispersion(path):
    mpath = os.path.join(path, "manifest.json")
    stub = "<!-- Generated by `python -m bench.report`. Do not edit by hand. -->\n\n"
    if not os.path.exists(mpath) or "dispersion" not in json.load(open(mpath, encoding="utf-8")):
        return stub + "The host dispersion timings of the present engine are being measured; their table follows.\n"
    meta = json.load(open(mpath, encoding="utf-8"))["dispersion"]
    rows = [json.loads(line) for line in open(os.path.join(path, meta["rows"]), encoding="utf-8") if line.strip()]
    by = {}
    for r in rows:
        for key, _ in DISP_COLS:
            if isinstance(r.get(key), (int, float)):
                by.setdefault((r["atoms"], r["threads"], key), []).append(r[key])
    head = ["Atoms", "Threads"] + [label + " (ms)" for _, label in DISP_COLS]
    out = []
    for n, t in sorted({(a, t) for a, t, _ in by}):
        out.append([n, t] + [sec(statistics.median(by[(n, t, k)])) if (n, t, k) in by else "–" for k, _ in DISP_COLS])
    rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
    return (stub.replace("`python -m bench.report`", f"`python -m bench.report` from {rel}") + meta["caption"] + "\n\n"
            + table(head, out) + f"\nRaw rows: `{rel}/{meta['rows']}`.\n")


def replace_cpu_rows(manifest, data, path):
    """Replace the CPU rows of the relax/MD set (kinds relax_serial_cpu and relax_mixed on the CPU) by the runs
    archived in ``path`` (its own manifest.json lists them, as the set's does)."""
    old = {n for n, m in manifest["files"].items() if m.get("hardware") == "cpu"}
    manifest["files"] = {n: m for n, m in manifest["files"].items() if n not in old}
    for kind in list(data):
        data[kind] = [d for d in data[kind] if d["name"] not in old]
    if not os.path.exists(os.path.join(path, "manifest.json")):
        # the CPU rows of the present engine are being measured: none are shown
        manifest["hardware"] = {**manifest["hardware"],
                                "cpu": manifest["hardware"]["cpu"] + " (being measured on the present engine)"}
        return False
    cpu_manifest, cpu_data = load_set(path)
    rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
    manifest["files"].update({f"{rel}/{n}": m for n, m in cpu_manifest["files"].items()})
    for kind, rows in cpu_data.items():
        data.setdefault(kind, []).extend(rows)
        data[kind].sort(key=lambda d: (d["prec"] != "fp64", d["name"]))
    return True


def generate(path, cpu_relax=None):
    manifest, data = load_set(path)
    cpu_note = ""
    if cpu_relax and not replace_cpu_rows(manifest, data, os.path.abspath(cpu_relax)):
        cpu_note = ("\nThe CPU rows (Xeon 8480CL) of these tables are being measured on the present engine and "
                    "follow; the earlier ones are not shown.\n")
    rel_set = os.path.relpath(path, ROOT).replace(os.sep, "/")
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
        batched_vs_serial(g("relax_serial_gpu", []), g("relax_large", []), g("relax_serial_cpu", [])), cpu_note,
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


README_ATOMS = 512
README_OTHERS = [("turbomace-torchsim", "torch-sim + TurboMACE"), ("mace-torchsim", "torch-sim + mace-torch"),
                 ("turbomace-ase", "ASE + TurboMACE"), ("mace-ase", "ASE + mace-torch")]


def readme_block(data, cpu=None):
    """The README's batched-driver table (fp32, one size: TurboMACE's seconds and how many times longer each other
    tool takes), then a one-line CPU summary. The full tables are in docs/_generated/benchmarks.md."""
    rows = []
    for kind, label, key in (("relax_tools", "Relaxation", "s_per_structure"),
                             ("md_tools", "MD, 1000 steps", "s_per_structure_1000")):
        sizes = next((per_size(d["rows"], key) for d in data.get(kind, []) if d["prec"] == "fp32"), {})
        at = sizes.get(README_ATOMS, {})
        ours = at.get("turbomace")
        if not ours:
            continue
        cells = [label, sec(ours[key])]
        for tool, _ in README_OTHERS:
            r = at.get(tool)
            cells.append(times(r[key] / ours[key]) if r else "–")
        rows.append(cells)
    return (f"Batched relaxation and MD of {README_ATOMS}-atom rattled MgO cells with MACE-OMAT-0 medium on one "
            "A100-80GB (fp32): seconds per structure with TurboMACE's own drivers, and how many times longer the same "
            "work takes through other tools (single runs on a shared cluster: indicative).\n\n"
            + table(["Driver", "TurboMACE (s)"] + [l for _, l in README_OTHERS], rows)
            + (readme_cpu(cpu) if cpu else ""))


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
    p.add_argument("--cpu-set", action="append", default=None,
                   help="archived CPU engine set of cpu_gate reports, repeatable, the first is the main one (default: "
                        "the Ice Lake, Sapphire Rapids and Emerald Rapids sets); 'none' leaves them out")
    p.add_argument("--codes-set", default=DEFAULT_CODES_SET,
                   help="archived CPU comparison with other codes (default: %(default)s); 'none' leaves it out")
    p.add_argument("--dispersion-set", default=DEFAULT_DISPERSION_SET,
                   help="archived host dispersion timings; its manifest names the rows (default: %(default)s)")
    p.add_argument("--cpu-relax", default=DEFAULT_CPU_RELAX,
                   help="directory with the CPU relaxation JSONs that replace the CPU rows of --set "
                        "(default: %(default)s); 'none' keeps those of --set")
    p.add_argument("--check", action="store_true", help="fail if the committed Markdown is out of date")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)
    cpu_sets = args.cpu_set or DEFAULT_CPU_SETS
    page, data = generate(os.path.abspath(args.set), None if args.cpu_relax == "none" else args.cpu_relax)
    outputs = [(GENERATED, page)]
    cpu = None
    if cpu_sets != ["none"]:
        cpu_page, cpu = generate_cpu(cpu_sets)
        outputs.append((CPU_GENERATED, cpu_page))
    if args.codes_set != "none":
        outputs.append((CODES_GENERATED, generate_codes(args.codes_set)))
    outputs.append((DISP_GENERATED, generate_dispersion(args.dispersion_set)))
    readme = update_readme(open(README, encoding="utf-8").read(), readme_block(data, cpu))
    outputs.append((README, readme))
    if args.check:
        stale = [f for f, new in outputs if not os.path.exists(f) or open(f, encoding="utf-8").read() != new]
        if stale:
            print("out of date (run python -m bench.report):", ", ".join(os.path.relpath(f, ROOT) for f in stale))
            return 1
        print("benchmark tables are up to date")
        return 0
    os.makedirs(os.path.dirname(GENERATED), exist_ok=True)
    for f, text in outputs:
        open(f, "w", encoding="utf-8", newline="\n").write(text)
    if not args.no_figures:
        figures(data, FIGURES)
    print("wrote", ", ".join(os.path.relpath(f, ROOT) for f, _ in outputs),
          "" if args.no_figures else os.path.relpath(FIGURES, ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
