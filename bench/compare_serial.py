"""Speedup over serial mace-torch: mace-torch, symmetrix-xl and TurboMACE on the same weights.

One structure per call through ASE calculators (what a user runs in MD), energy + forces + stress after a
small random displacement each step. mace-torch is the baseline; every other row reports its speedup over
it, the throughput in atom-steps/s and its agreement with mace-torch on the unperturbed structure.

Examples::

    # no downloads: seeded 128-channel synthetic model, 8-1728 atoms, CPU tools (+ GPU tools if present),
    # printed both as a multiple of serial mace-torch and as atom-steps/s
    python -m bench.compare_serial

    # only the speedup table, with a plot
    python -m bench.compare_serial --metric speedup --plot bench/results/serial.png

    # a trained model, specific tools and sizes
    python -m bench.compare_serial --model MACE-MP-0b3-medium.model --sizes 216,512 \\
        --tools mace:cpu,symmetrix:cpu,turbomace:cpu,turbomace:gpu --output bench/results/serial.json

symmetrix needs its Python package and ``symmetrix_extract_mace`` (run with the environment that has it);
its fast kernels are compiled at run time with ``$CXX`` (a Homebrew g++ on macOS, picked automatically).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time

DEFAULT_SIZES = "8,64,216,512,1000,1728"  # diamond cells of 1..6 conventional cells per side


@contextlib.contextmanager
def default_dtype(precision):
    import torch

    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32 if precision == "fp32" else torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:large",
                   help="path of a pickled mace-torch model, or synthetic:small|medium|large (default)")
    p.add_argument("--sizes", default=DEFAULT_SIZES,
                   help="comma-separated atom counts, a series of cell sizes (rounded to 8 n^3 diamond cells)")
    p.add_argument("--metric", choices=["both", "speedup", "atom-steps"], default="both",
                   help="print speedup over the baseline (a multiple of mace-torch), throughput in atom-steps/s, "
                        "or both")
    p.add_argument("--plot", default=None, help="write a PNG of the metric against system size (needs matplotlib)")
    p.add_argument("--tools", default="auto",
                   help="comma-separated name[:device[:precision]]; names mace, symmetrix, turbomace; "
                        "device cpu|gpu; precision fp64|fp32. 'auto' = every tool on the CPU, plus mace and "
                        "turbomace on the GPU if there is one")
    p.add_argument("--steps", type=int, default=10, help="timed steps per tool and size")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--jitter", type=float, default=0.002, help="random displacement per step (A)")
    p.add_argument("--threads", type=int, default=None,
                   help="CPU threads (OMP_NUM_THREADS and torch); default: all cores")
    p.add_argument("--baseline", default=None, help="label of the baseline tool (default: the first mace tool)")
    p.add_argument("--output", default=None, help="write the results as JSON")
    p.add_argument("--max-seconds", type=float, default=600.0,
                   help="skip larger sizes of a tool once one step takes longer than this")
    return p


def expand_tools(arg, parse_tool, gpu_kind):
    """``auto``: mace-torch and TurboMACE on the CPU, symmetrix if installed, and the tools that have a backend
    for this machine's GPU (mace-torch cannot run on the Apple GPU; only Symmetrix-XL built on macOS has a Metal
    backend)."""
    if arg != "auto":
        return [t for t in arg.split(",") if t]
    import importlib.util

    tools = ["mace:cpu"]
    if importlib.util.find_spec("symmetrix") is not None:
        tools.append("symmetrix:cpu")
    tools.append("turbomace:cpu")
    kind = gpu_kind()
    if kind == "cuda":
        tools += ["mace:gpu", "turbomace:gpu"]
        if importlib.util.find_spec("symmetrix") is not None:
            tools.append("symmetrix:gpu")
    elif kind == "mps":
        tools.append("turbomace:gpu")
    return tools


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import numpy as np
    import torch

    from bench import compare_common as cc

    if args.threads:
        torch.set_num_threads(args.threads)
    model = cc.load_mace_model(args.model)
    elements = cc.model_elements(model)
    specs = []
    for token in expand_tools(args.tools, cc.parse_tool, cc.gpu_kind):
        try:
            specs.append(cc.parse_tool(token, "cpu", None))
        except (RuntimeError, ValueError) as exc:
            print(f"skipping {token}: {exc}", file=sys.stderr)
    baseline = args.baseline or next((s["label"] for s in specs if s["name"] == "mace"), None)

    def build(spec, atomic_numbers):
        with default_dtype("fp64"):
            if spec["name"] == "mace":
                return cc.mace_calculator(model, spec)
            if spec["name"] == "turbomace":
                return cc.turbomace_calculator(model, spec)
            if spec["name"] == "symmetrix":
                return cc.symmetrix_calculator(model, spec, atomic_numbers)
        raise ValueError(f"unknown tool {spec['name']}")

    calcs, dead, rows = {}, {}, []
    for size in [int(s) for s in args.sizes.split(",")]:
        atoms = cc.make_structures(size, 1, elements)[0]
        n = len(atoms)
        present = sorted({int(z) for z in atoms.numbers})
        print(f"\n== {n} atoms ({len(present)} elements) ==", flush=True)
        reference, size_rows = None, []
        for spec in specs:
            label = spec["label"]
            row = {"tool": label, "atoms": n, "status": "ok"}
            if label in dead:
                row["status"] = dead[label]
                size_rows.append(row)
                continue
            try:
                if label not in calcs:
                    t0 = time.perf_counter()
                    calcs[label] = build(spec, present)
                    row["setup_s"] = round(time.perf_counter() - t0, 2)
                precision = "fp32" if (spec["name"] == "mace" and spec["precision"] == "fp32") else "fp64"
                with default_dtype(precision):
                    out = cc.evaluate(atoms, calcs[label])
                    times = cc.time_calculator(atoms, calcs[label], args.steps, args.warmup, args.jitter)
                row.update(cc.summarize(times))
                row["atom_steps_per_s"] = n / row["median_s"]
                if label == baseline:
                    reference = out
                row["_out"] = out
            except Exception as exc:  # a tool that cannot run must not hide the others
                row["status"] = f"failed: {type(exc).__name__}: {str(exc)[:80]}"
            size_rows.append(row)
            if row["status"] == "ok" and row["median_s"] > args.max_seconds:
                dead[label] = f"skipped (a step took {row['median_s']:.0f} s)"
            print(f"  {label:<28s} {row.get('median_s', float('nan')) * 1e3:10.1f} ms/step  {row['status']}", flush=True)
        base = next((r for r in size_rows if r["tool"] == baseline and r["status"] == "ok"), None)
        for row in size_rows:
            out = row.pop("_out", None)
            if base is not None and row["status"] == "ok":
                row["speedup_vs_baseline"] = base["median_s"] / row["median_s"]
            if reference is not None and out is not None:
                row.update(cc.agreement(reference, out, n))
        rows += size_rows

    ok = [r for r in rows if r["status"] == "ok"]
    by_status = {(r["atoms"], r["tool"]): r["status"] for r in rows}
    cell = lambda r, f: f(r) if r["status"] == "ok" else r["status"].split(":")[0]  # noqa: E731
    sizes_seen = sorted({r["atoms"] for r in rows})
    if args.metric in ("both", "speedup") and baseline is not None:
        print(f"\nSpeedup over serial {baseline} (x; higher is faster)")
        print(cc.pivot(rows, lambda r: r["atoms"], lambda r: r["tool"],
                       lambda r: cell(r, lambda q: f"{q['speedup_vs_baseline']:.1f}x" if "speedup_vs_baseline" in q else "-"),
                       "atoms"))
    if args.metric in ("both", "atom-steps"):
        print("\nThroughput (atom-steps/s; energy + forces + stress)")
        print(cc.pivot(rows, lambda r: r["atoms"], lambda r: r["tool"],
                       lambda r: cell(r, lambda q: f"{q['atom_steps_per_s']:,.0f}"), "atoms"))
    if any("max_abs_force" in r for r in rows):
        print(f"\nAgreement with {baseline}: max |dF| (eV/A) on the unperturbed structure")
        print(cc.pivot([r for r in rows if "max_abs_force" in r], lambda r: r["atoms"], lambda r: r["tool"],
                       lambda r: f"{r['max_abs_force']:.1e}", "atoms"))
    print(f"\nbaseline: {baseline} (serial, one structure per call); energy + forces + stress per step, median of "
          f"{args.steps} steps after {args.warmup} warm-up steps; sizes {sizes_seen}")
    if args.plot:
        if args.metric == "atom-steps" or baseline is None:
            cc.maybe_plot(args.plot, ok, lambda r: r["atoms"], lambda r: r["tool"], lambda r: r["atom_steps_per_s"],
                          "atom-steps/s", "throughput vs atoms per cell")
        else:
            cc.maybe_plot(args.plot, ok, lambda r: r["atoms"], lambda r: r["tool"],
                          lambda r: r.get("speedup_vs_baseline"), f"speedup over serial {baseline} (x)",
                          "speedup vs atoms per cell")
    payload = {"benchmark": "compare_serial", "model": args.model, "baseline": baseline, "steps": args.steps,
               "warmup": args.warmup, "environment": cc.environment(), "results": rows}
    if args.output:
        print("wrote", cc.write_json(args.output, payload))
    return payload


if __name__ == "__main__":
    main()
