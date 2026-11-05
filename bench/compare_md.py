"""Molecular dynamics: ``turbomace.md`` against torch-sim's ``integrate`` and ASE's MD classes.

Every tool runs the same structures (single-atom cells are skipped: with the centre of mass fixed they
have no thermal motion) with the same TurboMACE model, ensemble, temperature, time step and number of
steps; torch-sim (driving ``TorchSimModel``) and ASE (driving ``TurboMACECalculator``)
are used through their public APIs only. ASE runs one structure at a time, so it only runs the
first ``--slow-count`` structures; speedups compare seconds per structure.

Speed: wall time, structures per second, atom-steps per second, milliseconds per step, host syncs
per step and neighbour-list rebuilds (``turbomace.md``), one row per ``--max-atoms`` budget.

Accuracy:

* NVE: total-energy drift per atom per ps and its RMS fluctuation (``turbomace.md`` logs), and the
  largest position and energy difference from ASE's ``VelocityVerlet`` after 100 steps from the
  same start (deterministic, so the two must agree to round-off).
* NVT: the mean temperature of the second half of the run against the target (``turbomace.md``
  logs), and for every tool the potential energy per atom at the last step averaged over the
  structures, with its standard error. Thermostat noise differs between tools, so NVT runs are
  compared on averages, not trajectories: ``dEpot_sigma`` is the difference from ``turbomace`` in
  units of the combined standard error.

Examples::

    python -m bench.compare_md --model synthetic:small --count 16 --steps 200
    python -m bench.compare_md --model build/models/mace-omat-0-medium.model --device gpu \\
        --precision fp32 --count 256 --ensembles nve,nvt_langevin,nvt_bussi --output bench/results/md.json
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

TOOLS = ("turbomace", "torchsim", "ase")
TS_INTEGRATORS = {"nve": "nve", "nvt_langevin": "nvt_langevin", "nvt_bussi": "nvt_vrescale"}


def turbomace_ensemble(name, friction=0.01, tau=100.0):
    """The turbomace.md ensemble object of a benchmark label (``nve``, ``nvt_langevin``, ``nvt_bussi``)."""
    from turbomace.md import NVE, NVT, Bussi, Langevin

    if name == "nve":
        return NVE()
    if name == "nvt_langevin":
        return NVT(Langevin(friction=friction))
    if name == "nvt_bussi":
        return NVT(Bussi(tau=tau))
    raise ValueError(f"unknown ensemble label {name!r}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:small",
                   help="mace-torch checkpoint, .tmace program, or synthetic:small|medium|large")
    p.add_argument("--head", default=None, help="head of a multihead checkpoint")
    p.add_argument("--set", choices=["strained", "airss"], default="strained")
    p.add_argument("--airss-dir", default=None)
    p.add_argument("--count", type=int, default=64, help="number of structures")
    p.add_argument("--slow-count", type=int, default=8, help="structures for ASE (one at a time)")
    p.add_argument("--ensembles", default="nve,nvt_langevin,nvt_bussi")
    p.add_argument("--tools", default=",".join(TOOLS))
    p.add_argument("--temperature", type=float, default=300.0, help="K")
    p.add_argument("--timestep", type=float, default=1.0, help="fs")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--friction", type=float, default=0.01, help="Langevin friction, 1/fs")
    p.add_argument("--tau", type=float, default=100.0, help="Bussi time constant, fs")
    p.add_argument("--max-atoms", default=None, help="comma-separated atom budgets for turbomace")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--precision", choices=["fp64", "fp32"], default="fp64")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--spline-budget", type=float, default=None,
                   help="radial spline table budget in MB (default: 4096 on GPU, the engine default on CPU)")
    p.add_argument("--output", default=None, help="write the results as JSON")
    return p


def final_epot(energies, sizes):
    """Mean and standard error over structures of the final potential energy per atom."""
    import numpy as np

    e = np.asarray(energies, dtype=float) / np.asarray(sizes, dtype=float)
    e = e[np.isfinite(e)]
    if not len(e):
        return float("nan"), float("nan")
    return float(e.mean()), float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else float("nan")


def run_turbomace(structures, tm, ensemble, budget, args):
    import numpy as np

    from turbomace.md import md

    t = time.perf_counter()
    res, st = md(structures, tm, ensemble=turbomace_ensemble(ensemble, args.friction, args.tau),
                 temperature=args.temperature, timestep=args.timestep, steps=args.steps, seed=args.seed,
                 max_atoms=budget,
                 log_interval=args.log_interval, return_stats=True)
    _sync(tm)
    wall = time.perf_counter() - t
    sizes = [len(a) for a in structures]
    row = {"wall_s": round(wall, 2), "atom_steps_per_s": round(st.atom_steps / wall),
           "ms_per_step": round(1e3 * wall / max(args.steps, 1), 3),
           "syncs_per_step": round(st.host_syncs / max(st.steps, 1), 3), "rebuilds": st.rebuilds,
           "batches": st.batches, "max_atoms": st.max_atoms, "failed": int(sum(r.failed for r in res))}
    ok = [r for r in res if not r.failed]
    if ensemble == "nve":
        ps = args.steps * args.timestep * 1e-3
        drift = [abs((r.log["energy"][-1] + r.log["kinetic"][-1]) - (r.log["energy"][0] + r.log["kinetic"][0]))
                 / len(r.atoms) / ps for r in ok]
        fluct = [np.std(r.log["energy"] + r.log["kinetic"]) / len(r.atoms) for r in ok]
        row.update(drift_eV_atom_ps=float(np.max(drift)) if drift else None,
                   fluct_eV_atom=float(np.max(fluct)) if fluct else None)
    else:
        temps = [r.log["temperature"][r.log["step"] >= args.steps // 2].mean() for r in ok]
        row.update(T_mean=round(float(np.mean(temps)), 2) if temps else None,
                   T_rel_err=round(float(np.mean(temps)) / args.temperature - 1, 4) if temps else None)
    row["epot_mean"], row["epot_sem"] = final_epot([r.energy for r in res], sizes)
    row["_epot"] = [r.energy / len(r.atoms) for r in res]  # per structure, for subset comparisons
    return row


def run_torchsim(structures, tm, ensemble, args):
    import torch_sim as ts
    from turbomace.torchsim import TorchSimModel

    kw = {}
    if ensemble == "nvt_langevin":
        kw["gamma"] = args.friction * 1e3  # 1/ps
    elif ensemble == "nvt_bussi":
        kw["tau"] = args.tau * 1e-3  # ps
    t = time.perf_counter()
    state = ts.integrate(structures, TorchSimModel(tm), integrator=getattr(ts.Integrator, TS_INTEGRATORS[ensemble]),
                         n_steps=args.steps, temperature=args.temperature, timestep=args.timestep * 1e-3,
                         autobatcher=args.device == "gpu", **kw)
    _sync(tm)
    wall = time.perf_counter() - t
    row = {"wall_s": round(wall, 2), "atom_steps_per_s": round(sum(len(a) for a in structures) * args.steps / wall),
           "ms_per_step": round(1e3 * wall / max(args.steps, 1), 3)}
    atoms = state.to_atoms()
    row["epot_mean"], row["epot_sem"] = final_epot(state.energy.detach().cpu().numpy(), [len(a) for a in atoms])
    return row


def run_ase(structures, tm, ensemble, args):
    import numpy as np
    from ase import units
    from ase.md.bussi import Bussi
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet
    from turbomace.ase import TurboMACECalculator

    calc = TurboMACECalculator(tm)
    dt = args.timestep * units.fs
    energies = []
    t = time.perf_counter()
    for i, a in enumerate(structures):
        b = a.copy()
        b.calc = calc
        MaxwellBoltzmannDistribution(b, temperature_K=args.temperature, rng=np.random.default_rng([args.seed, i]))
        Stationary(b, preserve_temperature=False)  # a 1-atom cell has no thermal motion left to rescale
        if ensemble == "nve":
            dyn = VelocityVerlet(b, timestep=dt)
        elif ensemble == "nvt_langevin":
            dyn = Langevin(b, timestep=dt, temperature_K=args.temperature, friction=args.friction / units.fs,
                           rng=np.random.default_rng([args.seed, i, 1]))
        else:
            dyn = Bussi(b, timestep=dt, temperature_K=args.temperature, taut=args.tau * units.fs,
                        rng=np.random.default_rng([args.seed, i, 1]))
        dyn.run(args.steps)
        energies.append(b.get_potential_energy())
    wall = time.perf_counter() - t
    row = {"wall_s": round(wall, 2), "atom_steps_per_s": round(sum(len(a) for a in structures) * args.steps / wall),
           "ms_per_step": round(1e3 * wall / max(args.steps, 1), 3)}
    row["epot_mean"], row["epot_sem"] = final_epot(energies, [len(a) for a in structures])
    return row


def ase_agreement(structures, tm, args, n_steps=100):
    """Largest position (A) and energy (eV/atom) difference between turbomace.md and ASE's
    VelocityVerlet driving the TurboMACE calculator, after ``n_steps`` NVE steps from the same start."""
    import numpy as np
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.md.verlet import VelocityVerlet
    from turbomace.ase import TurboMACECalculator
    from turbomace.md import md

    starts = []
    for i, a in enumerate(structures):
        b = a.copy()
        MaxwellBoltzmannDistribution(b, temperature_K=args.temperature, rng=np.random.default_rng([args.seed, i]))
        Stationary(b, preserve_temperature=False)  # a 1-atom cell has no thermal motion left to rescale
        starts.append(b)
    ours = md(starts, tm, ensemble=turbomace_ensemble("nve"), timestep=args.timestep, steps=n_steps,
              log_interval=n_steps)
    dpos = de = 0.0
    for b, r in zip(starts, ours):
        ref = b.copy()
        ref.calc = TurboMACECalculator(tm)
        VelocityVerlet(ref, timestep=args.timestep * units.fs).run(n_steps)
        dpos = max(dpos, float(np.abs(ref.positions - r.atoms.positions).max()))
        de = max(de, abs(ref.get_potential_energy() - r.energy) / len(b))
    return dpos, de


def _sync(tm):
    import torch

    if getattr(tm, "is_cuda", False):
        torch.cuda.synchronize()


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.threads:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import torch

    from bench.compare_common import environment, table, write_json
    from bench.compare_relax import airss_set, model_factory, strained_set

    if args.threads:
        torch.set_num_threads(args.threads)
    make_model, elements = model_factory(args)
    tm = make_model()  # turbomace.md; torch-sim and ASE get their own engines
    if args.set == "airss":
        if not args.airss_dir:
            raise SystemExit("--set airss needs --airss-dir")
        structures = airss_set(args.airss_dir, args.count, args.seed)
    else:
        structures = strained_set(args.count, elements or [6, 14], args.seed)
    single = sum(len(a) < 2 for a in structures)
    if single:  # with the centre of mass fixed a 1-atom cell has no thermal motion (ASE and torch-sim reject it)
        structures = [a for a in structures if len(a) >= 2]
        print(f"skipped {single} single-atom structures")
    n_atoms = sum(len(a) for a in structures)
    print(f"{len(structures)} structures, {n_atoms} atoms, device {args.device}, {args.precision}, "
          f"{args.steps} steps of {args.timestep} fs at {args.temperature} K")
    tools = args.tools.split(",")
    budgets = [int(x) for x in args.max_atoms.split(",")] if args.max_atoms else [None]
    rows = []

    def record(row):
        rows.append(row)
        shown = {k: v for k, v in row.items() if not k.startswith("_")}
        print(table([shown], list(shown)), flush=True)

    def other(tool, fn, base, count):
        try:
            row = {**base, "tool": tool, "count": count, **fn()}
        except Exception as exc:  # record and go on with the other tools
            row = {**base, "tool": tool, "count": count, "error": f"{type(exc).__name__}: {exc}"[:200]}
        if args.device == "gpu":  # release the tool's engine before the next tool sizes its batches
            gc.collect()
            torch.cuda.empty_cache()
        record(row)

    from turbomace.md import md

    md(structures, tm, ensemble=turbomace_ensemble("nve"), steps=3)  # warm-up: spline tables for every element, kernels
    for ensemble in args.ensembles.split(","):
        base = {"ensemble": ensemble}
        if "turbomace" in tools:
            for budget in budgets:
                record({**base, "tool": "turbomace", "count": len(structures),
                        **run_turbomace(structures, tm, ensemble, budget, args)})
            if ensemble == "nve" and "ase" in tools:
                dpos, de = ase_agreement(structures[:args.slow_count], tm, args)
                rows[-1].update(ase_dpos_100=dpos, ase_dE_100=de)
                print(f"  vs ASE VelocityVerlet after 100 steps: max |dr| {dpos:.2e} A, |dE| {de:.2e} eV/atom")
        if "torchsim" in tools:
            other("torchsim", lambda: run_torchsim(structures, make_model(), ensemble, args), base, len(structures))
        if "ase" in tools:
            sub = structures[:args.slow_count]
            other("ase", lambda: run_ase(sub, make_model(), ensemble, args), base, len(sub))
    # speedups and energy agreement against the best turbomace row of each ensemble
    import math

    for ensemble in args.ensembles.split(","):
        ours = [r for r in rows if r["ensemble"] == ensemble and r["tool"] == "turbomace" and "wall_s" in r]
        if not ours:
            continue
        best = min(ours, key=lambda r: r["wall_s"] / r["count"])
        for r in rows:
            if r["ensemble"] != ensemble or "wall_s" not in r:
                continue
            r["speedup_of_best_turbomace"] = round((r["wall_s"] / r["count"]) / (best["wall_s"] / best["count"]), 2)
            if r["tool"] != "turbomace" and r.get("epot_sem") is not None:
                # against turbomace on the same structures (ASE runs only the first --slow-count)
                ours_mean, ours_sem = final_epot(best["_epot"][:r["count"]], [1] * r["count"])
                se = math.hypot(r["epot_sem"], ours_sem)
                r["dEpot_sigma"] = round((r["epot_mean"] - ours_mean) / se, 2) if se > 0 else None
    for r in rows:
        r.pop("_epot", None)
    cols = ["ensemble", "tool", "count", "max_atoms", "wall_s", "atom_steps_per_s", "ms_per_step",
            "speedup_of_best_turbomace", "syncs_per_step", "rebuilds", "batches", "failed", "drift_eV_atom_ps",
            "fluct_eV_atom", "ase_dpos_100", "ase_dE_100", "T_mean", "T_rel_err", "epot_mean", "epot_sem",
            "dEpot_sigma", "error"]
    print()
    print(table(rows, cols))
    if args.output:
        write_json(args.output, {"args": vars(args), "environment": environment(), "rows": rows})
        print("wrote", args.output)


if __name__ == "__main__":
    main()
