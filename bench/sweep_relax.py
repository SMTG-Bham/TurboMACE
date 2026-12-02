"""Relaxation speed against structure size: turbomace.relax, torch-sim and mace-torch.

For each structure size (rattled, strained MgO rocksalt supercells of 8, 64, 216, 512, 1000, 1728 atoms,
about ``--total-atoms`` atoms per size, so the work per size is comparable) every tool relaxes the same
set with the same optimiser and ``fmax``:

* ``turbomace``           ``turbomace.relax`` (one row per ``--refill`` policy and ``--batching`` mode)
* ``turbomace-torchsim``  torch-sim's ``optimize`` driving TurboMACE's ``TorchSimModel``
* ``mace-torchsim``       torch-sim's ``optimize`` driving mace-torch's ``MaceTorchSimModel``
* ``mace-ase``            ASE optimiser + mace-torch ``MACECalculator``, one structure at a time

torch-sim and mace-torch are used through their public APIs. The slow tools can be limited to the
first ``--slow-count`` structures of each size; every row reports seconds per structure, and speedups
are ratios of seconds per structure. ``turbomace`` rows also report optimiser steps per structure,
refills and the atom-steps per second of the batch.

The refill sweep answers "which in-flight policy suits which size": a frozen large structure wastes
much more engine time per step than a small one, while a refill costs a neighbour-list rebuild and
the engine's graph preparation.

``--mixed`` puts every size into one shuffled queue instead (``--total-atoms`` atoms per size), the
case where the serial/batched choice matters. ``--batching`` takes ``auto``, ``batched``, ``serial``
and ``auto@N`` (``auto`` with ``serial_atoms=N``, the old fixed threshold).

Examples::

    python -m bench.sweep_relax --model build/models/mace-omat-0-medium.model --device gpu --precision fp32
    python -m bench.sweep_relax --sizes 8,216,1000 --tools turbomace --refill eager,auto,0.5 \\
        --batching auto,batched,serial
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

TOOLS = ("turbomace", "turbomace-torchsim", "mace-torchsim", "mace-ase")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:small")
    p.add_argument("--head", default=None)
    p.add_argument("--sizes", default="8,64,216,512,1000,1728", help="atoms per structure (MgO: 8 r^3)")
    p.add_argument("--total-atoms", type=int, default=8192, help="atoms per size (sets the structure count)")
    p.add_argument("--max-count", type=int, default=1024)
    p.add_argument("--slow-count", type=int, default=16, help="structures per size for mace-ase")
    p.add_argument("--tools", default=",".join(TOOLS))
    p.add_argument("--optimizer", default="fire", choices=["fire", "lbfgs", "bfgs"])
    p.add_argument("--cell", choices=["variable", "fixed"], default="variable")
    p.add_argument("--refill", default="eager,auto,0.5")
    p.add_argument("--batching", default="auto", help="auto, batched, serial or auto@N (serial_atoms=N)")
    p.add_argument("--mixed", action="store_true", help="all sizes in one shuffled queue")
    p.add_argument("--max-atoms", type=int, default=None,
                   help="atom budget of turbomace.relax; below --total-atoms structures queue for in-flight refill")
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--precision", choices=["fp64", "fp32"], default="fp64")
    p.add_argument("--fmax", type=float, default=0.02)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spline-budget", type=float, default=None,
                   help="radial spline table budget in MB (default: 4096 on GPU, the engine default on CPU)")
    p.add_argument("--output", default=None)
    return p


def structures_of(n_atoms, count, seed, elements=None):
    """``count`` strained, rattled MgO cells of about ``n_atoms`` atoms (strains seeded with ``seed + n_atoms``)."""
    from bench.structures import mgo

    r = max(1, round((n_atoms / 8) ** (1 / 3)))
    structures = mgo((r, r, r), count, seed, rng_seed=seed + n_atoms)
    if elements and not {8, 12} <= set(elements):
        import numpy as np

        for atoms in structures:
            atoms.numbers = np.where(atoms.numbers == 12, elements[0], elements[1 % len(elements)])
    return structures


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as np
    import torch

    from bench.compare_common import environment, load_mace_model, table, warmup_ase, warmup_torchsim, write_json
    from bench.compare_relax import TS_OPTIMIZERS, model_factory, turbomace_relax_args

    tools = args.tools.split(",")
    cell = args.cell == "variable"
    dev = "cuda" if args.device == "gpu" else "cpu"
    make_model, elements = model_factory(argparse.Namespace(model=args.model, head=args.head, device=args.device,
                                                     precision=args.precision, spline_budget=args.spline_budget))
    tm = make_model()  # turbomace.relax; turbomace-torchsim gets a new engine per size
    mace = None
    if any(t.startswith("mace") for t in tools):
        mace = load_mace_model(args.model)
        mace = mace.float() if args.precision == "fp32" else mace.double()
    refills = [r if r in ("auto", "eager") else float(r) for r in args.refill.split(",")]
    rows = []

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def ts_optimize(structs, model):
        import torch_sim as ts

        init = {"cell_filter": ts.CellFilter.frechet} if cell else {}
        warmup_torchsim(model, structs)
        t = time.perf_counter()
        ts.optimize(structs, model, optimizer=getattr(ts.Optimizer, TS_OPTIMIZERS[args.optimizer]),
                    max_steps=args.steps, init_kwargs=init, autobatcher=dev == "cuda",
                    convergence_fn=ts.generate_force_convergence_fn(args.fmax, include_cell_forces=cell))
        sync()
        return time.perf_counter() - t

    def run_other(tool, fn, base, count):
        """Time a reference tool; a failure (e.g. out of memory) is recorded, not fatal."""
        try:
            wall = fn()
            rows.append({**base, "tool": tool, "s_per_structure": wall / count, "wall_s": wall})
        except Exception as exc:
            rows.append({**base, "tool": tool, "s_per_structure": float("nan"),
                         "error": f"{type(exc).__name__}: {exc}"[:200]})
        if dev == "cuda":  # release the tool's engine and caches before the next tool sizes its batches
            gc.collect()
            torch.cuda.empty_cache()
        print(rows[-1], flush=True)

    sizes = [int(s) for s in args.sizes.split(",")]
    if args.mixed:
        tools = [t for t in tools if t == "turbomace"]
        mixed = [a for size in sizes
                 for a in structures_of(size, max(1, min(args.max_count, args.total_atoms // size)), args.seed, elements)]
        order = np.random.default_rng(args.seed).permutation(len(mixed))
        runs = [("mixed", [mixed[i] for i in order])]
    else:
        runs = [(size, structures_of(size, max(1, min(args.max_count, args.total_atoms // size)), args.seed, elements))
                for size in sizes]
    for size, structs in runs:
        count = len(structs)
        n = size if size == "mixed" else len(structs[0])
        base = {"atoms": n, "count": count}
        print(f"\n== {n} atoms x {count} structures")
        if "turbomace" in tools:
            from turbomace.relax import Relaxation

            Relaxation._run_with_options(structs[:2], tm, **turbomace_relax_args(args.optimizer, cell), fmax=args.fmax, steps=5)  # warm-up
            for batching in args.batching.split(","):
                mode, _, serial_atoms = batching.partition("@")
                for refill in refills:
                    sync()
                    t = time.perf_counter()
                    res, st = Relaxation._run_with_options(structs, tm, **turbomace_relax_args(args.optimizer, cell), fmax=args.fmax, steps=args.steps, refill=refill, batching=mode, return_stats=True, max_atoms=args.max_atoms, serial_atoms=int(serial_atoms) if serial_atoms else None)
                    sync()
                    wall = time.perf_counter() - t
                    atom_steps = sum(r.steps * len(r.atoms) for r in res)
                    rows.append({**base, "tool": "turbomace", "refill": refill, "batching": batching,
                                 "s_per_structure": wall / count, "wall_s": wall,
                                 "steps_mean": round(float(np.mean([r.steps for r in res])), 1),
                                 "converged": sum(r.converged for r in res), "refills": st.refills,
                                 "rebuilds": st.rebuilds, "atom_steps_per_s": round(atom_steps / wall),
                                 "syncs_per_step": round(st.host_syncs / max(st.steps, 1), 2),
                                 "max_atoms": st.max_atoms, "batch_steps": st.steps,
                                 "step_us_per_atom": round(st.step_time_per_atom * 1e6, 3),
                                 "step_ms_fixed": round(st.step_overhead * 1e3, 2),
                                 "refill_ms": round(1e3 * float(np.median(st.refill_costs)), 1)
                                 if st.refill_costs else None})
                    print(table([rows[-1]], list(rows[-1])))
        if "turbomace-torchsim" in tools:
            from turbomace.torchsim import TorchSimModel

            run_other("turbomace-torchsim", lambda: ts_optimize(structs, TorchSimModel(make_model())), base, count)
        if "mace-torchsim" in tools:
            from mace.calculators.mace_torchsim import MaceTorchSimModel

            dtype = torch.float32 if args.precision == "fp32" else torch.float64
            run_other("mace-torchsim", lambda: ts_optimize(
                structs, MaceTorchSimModel(mace, device=torch.device(dev), dtype=dtype)), base, count)
        if "mace-ase" in tools:
            from ase.filters import FrechetCellFilter
            from ase.optimize import BFGS, FIRE, LBFGS
            from mace.calculators import MACECalculator

            calc = MACECalculator(models=mace, device=dev,
                                  default_dtype="float32" if args.precision == "fp32" else "float64")
            cls = {"fire": FIRE, "lbfgs": LBFGS, "bfgs": BFGS}[args.optimizer]
            sub = structs[:args.slow_count]

            def ase_loop():
                warmup_ase(calc, sub)
                t = time.perf_counter()
                for a in sub:
                    b = a.copy()
                    b.calc = calc
                    cls(FrechetCellFilter(b) if cell else b, logfile=None).run(fmax=args.fmax, steps=args.steps)
                return time.perf_counter() - t

            run_other("mace-ase", ase_loop, {**base, "count": len(sub)}, len(sub))

    # speedups: best turbomace row per size against each other tool, in seconds per structure
    for size in sorted({r["atoms"] for r in rows}, key=str):
        ours = [r for r in rows if r["atoms"] == size and r["tool"] == "turbomace"]
        if not ours:
            continue
        best = min(ours, key=lambda r: r["s_per_structure"])
        import math
        for r in rows:
            if r["atoms"] == size:
                ratio = r["s_per_structure"] / best["s_per_structure"]
                r["speedup_of_best_turbomace"] = None if math.isnan(ratio) else round(ratio, 2)
                r["best"] = r is best
    for r in rows:
        r["s_per_structure"] = round(r["s_per_structure"], 4)
    cols = ["atoms", "count", "tool", "batching", "refill", "s_per_structure", "speedup_of_best_turbomace",
            "steps_mean", "converged", "refills", "rebuilds", "atom_steps_per_s", "syncs_per_step", "max_atoms",
            "step_us_per_atom", "step_ms_fixed", "refill_ms", "best", "error"]
    print()
    print(table(rows, cols))
    if args.output:
        write_json(args.output, {"args": vars(args), "environment": environment(), "rows": rows})
        print("wrote", args.output)


if __name__ == "__main__":
    main()
