"""MD speed against structure size: turbomace.md, torch-sim and ASE, with TurboMACE and mace-torch.

For each structure size (rattled MgO rocksalt supercells of 8, 64, 216, 512, 1000, 1728 atoms, about
``--total-atoms`` atoms per size, so the work per size is comparable) every tool runs the same
structures for ``--steps`` steps of the same ensemble:

* ``turbomace``           ``turbomace.md`` (one row per ``--max-atoms``, ``--log-interval`` and
                          ``--skin`` value, plus ``--serial`` for one structure at a time)
* ``turbomace-torchsim``  torch-sim's ``integrate`` driving TurboMACE's ``TorchSimModel``
* ``mace-torchsim``       torch-sim's ``integrate`` driving mace-torch's ``MaceTorchSimModel``
* ``turbomace-ase``       ASE's MD class with ``TurboMACECalculator``, one structure at a time
* ``mace-ase``            ASE's MD class with mace-torch's ``MACECalculator``, one structure at a time

torch-sim, ASE and mace-torch are used through their public APIs. The ASE tools only run the first
``--slow-count`` structures of each size. Every row reports seconds per structure per 1000 steps
and atom-steps per second; ``speedup_of_best_turbomace`` is how many times slower a row is than
the fastest ``turbomace`` row of its size.

Examples::

    python -m bench.sweep_md --model build/models/mace-omat-0-medium.model --device gpu --precision fp32
    python -m bench.sweep_md --sizes 64,512 --tools turbomace --max-atoms 2048,8192,32768 \\
        --log-interval 1,10,100 --skin 0.3,0.5,1.0 --serial
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time

TOOLS = ("turbomace", "turbomace-torchsim", "mace-torchsim", "turbomace-ase", "mace-ase")
LARGE = "4096,8000,13824"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:small")
    p.add_argument("--head", default=None)
    p.add_argument("--sizes", default="8,64,216,512,1000,1728", help="atoms per structure (MgO: 8 r^3)")
    p.add_argument("--large", action="store_true", help=f"also run {LARGE} atoms")
    p.add_argument("--total-atoms", type=int, default=8192, help="atoms per size (sets the structure count)")
    p.add_argument("--max-count", type=int, default=1024)
    p.add_argument("--slow-count", type=int, default=4, help="structures per size for the ASE tools")
    p.add_argument("--tools", default=",".join(TOOLS))
    p.add_argument("--ensemble", default="nvt_langevin", choices=["nve", "nvt_langevin", "nvt_bussi"])
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--timestep", type=float, default=1.0, help="fs")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--friction", type=float, default=0.01, help="Langevin friction, 1/fs")
    p.add_argument("--tau", type=float, default=100.0, help="Bussi time constant, fs")
    p.add_argument("--max-atoms", default=None, help="comma-separated atom budgets for turbomace")
    p.add_argument("--log-interval", default="10", help="comma-separated log intervals for turbomace")
    p.add_argument("--skin", default="0.5", help="comma-separated Verlet skins (A) for turbomace")
    p.add_argument("--serial", action="store_true", help="also run turbomace one structure at a time")
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--precision", choices=["fp64", "fp32"], default="fp64")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spline-budget", type=float, default=None,
                   help="radial spline table budget in MB (default: 4096 on GPU, the engine default on CPU)")
    p.add_argument("--output", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as np
    import torch

    from bench.compare_common import environment, load_mace_model, table, write_json
    from bench.compare_md import TS_INTEGRATORS, turbomace_ensemble
    from bench.compare_relax import model_factory
    from bench.sweep_relax import structures_of

    tools = args.tools.split(",")
    dev = "cuda" if args.device == "gpu" else "cpu"
    make_model, elements = model_factory(argparse.Namespace(model=args.model, head=args.head, device=args.device,
                                                     precision=args.precision, spline_budget=args.spline_budget))
    tm = make_model()  # turbomace.md; the other TurboMACE tools get a new engine per size
    mace = None
    if any(t.startswith("mace") for t in tools):
        mace = load_mace_model(args.model)
        mace = mace.float() if args.precision == "fp32" else mace.double()
    budgets = [int(x) for x in args.max_atoms.split(",")] if args.max_atoms else [None]
    log_intervals = [int(x) for x in args.log_interval.split(",")]
    skins = [float(x) for x in args.skin.split(",")]
    sizes = [int(s) for s in args.sizes.split(",")] + ([int(s) for s in LARGE.split(",")] if args.large else [])
    md_kw = dict(ensemble=turbomace_ensemble(args.ensemble, args.friction, args.tau), temperature=args.temperature,
                 timestep=args.timestep, seed=args.seed)
    rows = []

    def sync():
        if dev == "cuda":
            torch.cuda.synchronize()

    def ts_integrate(structs, model):
        import torch_sim as ts

        kw = {"gamma": args.friction * 1e3} if args.ensemble == "nvt_langevin" else \
            {"tau": args.tau * 1e-3} if args.ensemble == "nvt_bussi" else {}
        t = time.perf_counter()
        ts.integrate(structs, model, integrator=getattr(ts.Integrator, TS_INTEGRATORS[args.ensemble]),
                     n_steps=args.steps, temperature=args.temperature, timestep=args.timestep * 1e-3,
                     autobatcher=dev == "cuda", **kw)
        sync()
        return time.perf_counter() - t

    def ase_loop(structs, calc):
        from ase import units
        from ase.md.bussi import Bussi
        from ase.md.langevin import Langevin
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        from ase.md.verlet import VelocityVerlet

        dt = args.timestep * units.fs
        t = time.perf_counter()
        for i, a in enumerate(structs):
            b = a.copy()
            b.calc = calc
            MaxwellBoltzmannDistribution(b, temperature_K=args.temperature, rng=np.random.default_rng([args.seed, i]))
            rng = np.random.default_rng([args.seed, i, 1])
            dyn = (VelocityVerlet(b, timestep=dt) if args.ensemble == "nve" else
                   Langevin(b, timestep=dt, temperature_K=args.temperature, friction=args.friction / units.fs, rng=rng)
                   if args.ensemble == "nvt_langevin" else
                   Bussi(b, timestep=dt, temperature_K=args.temperature, taut=args.tau * units.fs, rng=rng))
            dyn.run(args.steps)
        return time.perf_counter() - t

    def add(base, tool, wall, count, **extra):
        per = wall / count * 1000 / args.steps
        rows.append({**base, "tool": tool, "count": count, "s_per_structure_1000": per, "wall_s": round(wall, 2),
                     "atom_steps_per_s": round(base["atoms"] * count * args.steps / wall), **extra})

    def run_other(tool, fn, base, count):
        """Time a reference tool; a failure (e.g. out of memory) is recorded, not fatal."""
        try:
            add(base, tool, fn(), count)
        except Exception as exc:
            rows.append({**base, "tool": tool, "count": count, "s_per_structure_1000": float("nan"),
                         "error": f"{type(exc).__name__}: {exc}"[:200]})
        if dev == "cuda":  # release the tool's engine and caches before the next tool sizes its batches
            gc.collect()
            torch.cuda.empty_cache()
        print(rows[-1], flush=True)

    from turbomace.md import md

    for size in sizes:
        count = max(1, min(args.max_count, args.total_atoms // size))
        structs = structures_of(size, count, args.seed)
        if elements and not {8, 12} <= set(elements):  # e.g. a synthetic model: its own elements on MgO sites
            for a in structs:
                a.numbers = np.where(a.numbers == 12, elements[0], elements[1 % len(elements)])
        n = len(structs[0])
        base = {"atoms": n}
        print(f"\n== {n} atoms x {count} structures")
        if "turbomace" in tools:
            md(structs[:2], tm, steps=3, **md_kw)  # warm-up
            variants = [(b, li, sk, None) for b in budgets for li in log_intervals for sk in skins]
            if args.serial:
                variants.append((budgets[0], log_intervals[0], skins[0], 1))
            for budget, log_every, skin, cap in variants:
                sync()
                t = time.perf_counter()
                res, st = md(structs, tm, steps=args.steps, max_atoms=budget, max_systems=cap,
                             log_interval=log_every, skin=skin, return_stats=True, **md_kw)
                sync()
                wall = time.perf_counter() - t
                add(base, "turbomace", wall, count, batching="serial" if cap == 1 else "batched",
                    max_atoms=st.max_atoms, log_interval=log_every, skin=skin, batches=st.batches,
                    rebuilds=st.rebuilds, syncs_per_step=round(st.host_syncs / max(st.steps, 1), 3),
                    failed=int(sum(r.failed for r in res)))
                print(table([rows[-1]], list(rows[-1])), flush=True)
        if "turbomace-torchsim" in tools:
            from turbomace.torchsim import TorchSimModel

            run_other("turbomace-torchsim", lambda: ts_integrate(structs, TorchSimModel(make_model())), base, count)
        if "mace-torchsim" in tools:
            from mace.calculators.mace_torchsim import MaceTorchSimModel

            dtype = torch.float32 if args.precision == "fp32" else torch.float64
            run_other("mace-torchsim", lambda: ts_integrate(
                structs, MaceTorchSimModel(mace, device=torch.device(dev), dtype=dtype)), base, count)
        sub = structs[:args.slow_count]
        if "turbomace-ase" in tools:
            from turbomace.ase import TurboMACECalculator

            run_other("turbomace-ase", lambda: ase_loop(sub, TurboMACECalculator(make_model())), base, len(sub))
        if "mace-ase" in tools:
            from mace.calculators import MACECalculator

            calc = MACECalculator(models=mace, device=dev,
                                  default_dtype="float32" if args.precision == "fp32" else "float64")
            run_other("mace-ase", lambda: ase_loop(sub, calc), base, len(sub))

    # speedups: best turbomace row per size against every row, in seconds per structure
    for size in sorted({r["atoms"] for r in rows}):
        ours = [r for r in rows if r["atoms"] == size and r["tool"] == "turbomace"]
        if not ours:
            continue
        best = min(ours, key=lambda r: r["s_per_structure_1000"])
        for r in rows:
            if r["atoms"] == size:
                ratio = r["s_per_structure_1000"] / best["s_per_structure_1000"]
                r["speedup_of_best_turbomace"] = None if math.isnan(ratio) else round(ratio, 2)
                r["best"] = r is best
    for r in rows:
        if isinstance(r.get("s_per_structure_1000"), float) and not math.isnan(r["s_per_structure_1000"]):
            r["s_per_structure_1000"] = round(r["s_per_structure_1000"], 4)
    cols = ["atoms", "count", "tool", "batching", "max_atoms", "log_interval", "skin", "s_per_structure_1000",
            "atom_steps_per_s", "speedup_of_best_turbomace", "batches", "rebuilds", "syncs_per_step", "failed",
            "best", "error"]
    print()
    print(table(rows, cols))
    if args.output:
        write_json(args.output, {"args": vars(args), "environment": environment(), "rows": rows})
        print("wrote", args.output)


if __name__ == "__main__":
    main()
