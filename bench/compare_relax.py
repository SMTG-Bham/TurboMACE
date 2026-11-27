"""Relaxation: ``turbomace.relax`` against torch-sim's ``optimize`` driving ``TorchSimModel``.

Both tools relax the same structures with the same TurboMACE model, optimiser, cell treatment and
force threshold; torch-sim is used through its public API only. For every optimiser and cell mode the
script reports wall time, structures per second, optimiser steps (``turbomace.relax``), host syncs
per step, and the accuracy of the final structures: every final structure (from both tools) is
re-evaluated with a fresh TurboMACE calculator, so convergence is judged by one rule (largest atomic
force, and for a variable cell the largest stress component times volume per atom, below ``fmax``),
and the energy per atom of each structure is compared between the tools (mean and max ``|dE|``,
number of structures more than 1 meV/atom apart, i.e. in a different minimum, and the largest
cell-length difference).

Structure sets:

* ``strained``: rattled, strained supercells (2-24 atoms) of NaCl, Si, Cu, MgO and fluorite TiO2
  (needs a model with those elements), or diamond cells of the model's elements for a synthetic model.
* ``airss``: raw AIRSS ``.cell`` starts from ``--airss-dir`` (one subdirectory per composition).

Examples::

    python -m bench.compare_relax --model synthetic:small --count 32 --optimizers lbfgs,fire
    python -m bench.compare_relax --model ~/.cache/mace/macemh1model --head matpes_r2scan \\
        --set airss --airss-dir path/to/airss_structures --count 600 \\
        --device gpu --precision fp32 --output bench/results/relax_airss.json
    python -m bench.compare_relax ... --refill eager,auto,0.5 --tools turbomace   # refill sweep
"""

from __future__ import annotations

import argparse
import gc
import glob
import os
import sys
import time

TOOLS = ("turbomace", "torchsim")
TS_OPTIMIZERS = {"fire": "fire", "lbfgs": "lbfgs", "bfgs": "bfgs"}  # torch-sim has no FIRE 2.0 / ABC-FIRE


def turbomace_relax_args(opt, variable_cell):
    """``optimizer`` and ``cell`` objects of turbomace.relax for a benchmark label (``lbfgs``, ``fire``, ``fire2``,
    ``abc_fire``, ``bfgs``) and a fixed or variable cell."""
    from turbomace.relax import ExpCell, NoCell
    from turbomace.relax.optimizers import make_optimizer

    return dict(optimizer=make_optimizer(opt), cell=ExpCell() if variable_cell else NoCell())


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:small",
                   help="mace-torch checkpoint, .tmace program, or synthetic:small|medium|large")
    p.add_argument("--head", default=None, help="head of a multihead checkpoint")
    p.add_argument("--set", choices=["strained", "airss"], default="strained")
    p.add_argument("--airss-dir", default=None)
    p.add_argument("--count", type=int, default=64, help="number of structures")
    p.add_argument("--optimizers", default="lbfgs,fire,bfgs,fire2,abc_fire")
    p.add_argument("--cell", choices=["variable", "fixed", "both"], default="variable")
    p.add_argument("--tools", default="turbomace,torchsim")
    p.add_argument("--refill", default="auto", help="comma-separated refill policies for turbomace")
    p.add_argument("--max-atoms", default=None, help="comma-separated atom budgets for turbomace")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--precision", choices=["fp64", "fp32"], default="fp64")
    p.add_argument("--fmax", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--spline-budget", type=float, default=None,
                   help="radial spline table budget in MB (default: 4096 on GPU, the engine default on CPU)")
    p.add_argument("--output", default=None, help="write the results as JSON")
    return p


def strained_set(count, elements, seed):
    import numpy as np
    from ase.build import bulk

    protos = [("NaCl", lambda: bulk("NaCl", "rocksalt", a=5.64)), ("Si", lambda: bulk("Si", "diamond", a=5.43)),
              ("Cu", lambda: bulk("Cu", "fcc", a=3.61)), ("MgO", lambda: bulk("MgO", "rocksalt", a=4.21)),
              ("TiO2", lambda: bulk("TiO2", "fluorite", a=4.85))]
    usable = [(n, f) for n, f in protos if set(f().numbers) <= set(elements)]
    rng = np.random.default_rng(seed)
    repeats = [(1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2)]
    out = []
    for i in range(count):
        if usable:
            at = usable[i % len(usable)][1]() * repeats[(i // len(usable)) % len(repeats)]
        else:  # synthetic model: diamond cells of its elements
            at = bulk("C", "diamond", a=3.57) * repeats[i % len(repeats)]
            at.numbers = rng.choice(elements[:3], size=len(at))
        at.set_cell(at.cell @ (np.eye(3) + rng.normal(scale=0.03, size=(3, 3))), scale_atoms=True)
        at.rattle(0.08, seed=seed + i)
        out.append(at)
    return out


def airss_set(directory, count, seed):
    import numpy as np
    from ase.io import read

    files = sorted(glob.glob(os.path.join(directory, "*", "*.cell")) or glob.glob(os.path.join(directory, "*.cell")))
    if not files:
        raise SystemExit(f"no .cell files under {directory}")
    pick = np.random.default_rng(seed).permutation(len(files))[:count]
    return [read(files[i]) for i in sorted(pick)]


def model_factory(args):
    """``(make, elements)``: ``make()`` returns a new TurboMACE engine for the model, so every tool gets
    its own (one tool's out-of-memory probing cannot leave state behind for the next). The model is
    exported or read once. ``elements`` are the model's atomic numbers."""
    import turbomace
    from bench.compare_common import load_mace_model

    dev = "cuda" if args.device == "gpu" else "cpu"
    budget = getattr(args, "spline_budget", None)
    if budget is None and dev == "cuda":
        budget = 4096  # MB: the 512 MB engine default is too small for many-element sets on pair-radial models
    if args.model.endswith(".tmace"):
        program = turbomace.Program.load(args.model)
        elements = list(program.meta["atomic_numbers"])
    else:
        from turbomace.export.mace_export import export_model

        mace = load_mace_model(args.model)
        elements = [int(z) for z in mace.atomic_numbers]
        heads = list(getattr(mace, "heads", ["Default"]))
        head = args.head or (("omat_pbe" if "omat_pbe" in heads else heads[0]) if len(heads) > 1 else None)
        print(f"model {args.model}, heads {heads}, using {head}")
        program = export_model(mace, head=head)

    def make():
        tm = turbomace.load(program, device=dev, precision=args.precision, head=args.head)
        if budget is not None:
            tm.engine.set_options(True, tm.spline_tol, int(budget * (1 << 20)))
        return tm

    return make, elements


def check(results, tm, fmax, cell):
    """Energy per atom, convergence (one rule for both tools) and cells of the final structures."""
    import numpy as np
    from turbomace.ase import TurboMACECalculator

    calc = TurboMACECalculator(tm)
    out = []
    for at in results:
        if at is None:
            out.append(None)
            continue
        b = at.copy()
        b.calc = calc
        e = b.get_potential_energy() / len(b)
        f = float(np.linalg.norm(b.get_forces(), axis=1).max())
        s = float(np.abs(b.get_stress()).max() * b.get_volume() / len(b)) if cell else 0.0
        out.append({"e": e, "conv": f < fmax and s < fmax, "lengths": b.cell.cellpar()[:3]})
    return out


def run_turbomace(structures, tm, opt, cell, refill, max_atoms, args):
    from turbomace.relax import Relaxation

    t = time.perf_counter()
    res, st = Relaxation._run_with_options(structures, tm, **turbomace_relax_args(opt, cell), fmax=args.fmax, steps=args.steps, refill=refill, max_atoms=max_atoms, return_stats=True)
    wall = time.perf_counter() - t
    import numpy as np

    steps = np.array([r.steps for r in res])
    extra = {"steps_median": float(np.median(steps)), "steps_p95": float(np.percentile(steps, 95)),
             "syncs_per_step": st.host_syncs / max(st.steps, 1), "batch_steps": st.steps,
             "refills": st.refills, "rebuilds": st.rebuilds, "failed": int(sum(r.failed for r in res)),
             "max_atoms": st.max_atoms}
    return [None if r.failed else r.atoms for r in res], wall, extra


def run_torchsim(structures, tm, opt, cell, args):
    import torch
    import torch_sim as ts
    from turbomace.torchsim import TorchSimModel
    from bench.compare_common import warmup_torchsim

    model = TorchSimModel(tm)
    init = {"cell_filter": ts.CellFilter.frechet} if cell else {}
    warmup_torchsim(model, structures)
    t = time.perf_counter()
    state = ts.optimize(structures, model, optimizer=getattr(ts.Optimizer, TS_OPTIMIZERS[opt]),
                        max_steps=args.steps, init_kwargs=init,
                        convergence_fn=ts.generate_force_convergence_fn(args.fmax, include_cell_forces=cell),
                        autobatcher=args.device == "gpu")
    if state.positions.is_cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t
    return state.to_atoms(), wall, {}


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as np
    import torch

    from bench.compare_common import environment, table, warmup_structures, write_json

    if args.threads:
        torch.set_num_threads(args.threads)
    make_model, elements = model_factory(args)
    tm = make_model()  # turbomace.relax and the final-structure checks; torch-sim gets its own engines
    if args.set == "airss":
        if not args.airss_dir:
            raise SystemExit("--set airss needs --airss-dir")
        structures = airss_set(args.airss_dir, args.count, args.seed)
    else:
        structures = strained_set(args.count, elements or [6, 14], args.seed)
    n_atoms = sum(len(a) for a in structures)
    print(f"{len(structures)} structures, {n_atoms} atoms, device {args.device}, {args.precision}")
    tools = args.tools.split(",")
    if "turbomace" in tools:
        tm.compute(warmup_structures(structures))  # prepare before the first timed relaxation
    cells = {"variable": [True], "fixed": [False], "both": [True, False]}[args.cell]
    budgets = [int(x) for x in args.max_atoms.split(",")] if args.max_atoms else [None]
    refills = [r if r in ("auto", "eager") else float(r) for r in args.refill.split(",")]
    rows = []
    for cell in cells:
        for opt in args.optimizers.split(","):
            ref = None
            reference_wall = None
            if "torchsim" in tools and opt in TS_OPTIMIZERS:
                try:
                    atoms, wall, extra = run_torchsim(structures, make_model(), opt, cell, args)
                except Exception as exc:  # record and go on with the other tools
                    print(f"torchsim {opt} failed: {type(exc).__name__}: {exc}")
                    rows.append({"tool": "torchsim", "optimizer": opt, "cell": "variable" if cell else "fixed",
                                 "error": f"{type(exc).__name__}: {exc}"[:200]})
                    atoms = None
                if args.device == "gpu":  # release the torch-sim engine before turbomace sizes its batches
                    gc.collect()
                    torch.cuda.empty_cache()
                if atoms is not None:
                    reference_wall = wall
                    ref = check(atoms, tm, args.fmax, cell)
                    rows.append({"tool": "torchsim", "optimizer": opt, "cell": "variable" if cell else "fixed",
                             "refill": "-", "max_atoms": "-", "wall_s": wall,
                                 "structures_per_s": round(len(structures) / wall, 2),
                                 "converged": sum(bool(r and r["conv"]) for r in ref), **extra})
            if "turbomace" not in tools:
                continue
            for refill in refills:
                for budget in budgets:
                    atoms, wall, extra = run_turbomace(structures, tm, opt, cell, refill, budget, args)
                    ours = check(atoms, tm, args.fmax, cell)
                    row = {"tool": "turbomace", "optimizer": opt, "cell": "variable" if cell else "fixed",
                           "refill": refill, "wall_s": wall,
                           "structures_per_s": round(len(structures) / wall, 2),
                           "converged": sum(bool(r and r["conv"]) for r in ours), **extra}
                    if ref is not None:
                        pairs = [(a, b) for a, b in zip(ours, ref) if a and b]
                        de = np.array([abs(a["e"] - b["e"]) for a, b in pairs])
                        dl = np.array([np.abs(a["lengths"] - b["lengths"]).max() for a, b in pairs])
                        row.update(dE_mean=float(de.mean()) if len(de) else None,
                                   dE_max=float(de.max()) if len(de) else None,
                                   other_minimum=int((de > 1e-3).sum()),
                                   dcell_max=float(dl.max()) if len(dl) else None,
                                   speedup_vs_torchsim=round(reference_wall / wall, 2))
                    rows.append(row)
                    print(table([row], list(row)))
    cols = ["tool", "optimizer", "cell", "refill", "max_atoms", "wall_s", "structures_per_s", "converged",
            "steps_median", "steps_p95", "syncs_per_step", "refills", "failed", "dE_mean", "dE_max",
            "other_minimum", "dcell_max", "speedup_vs_torchsim", "error"]
    print()
    print(table(rows, cols))
    if args.output:
        write_json(args.output, {"args": vars(args), "environment": environment(), "n_structures": len(structures),
                                 "n_atoms": n_atoms, "rows": rows})
        print("wrote", args.output)


if __name__ == "__main__":
    main()
