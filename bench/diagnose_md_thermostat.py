"""Thermostat diagnostic: where does a mean temperature away from the target come from?

Runs ``turbomace.md`` on the strained set of ``bench/compare_md.py`` (single-atom cells skipped) with
several thermostat settings and reports, for the second half of each run:

* ``T_struct``: the mean over structures of each structure's mean temperature (what compare_md reports),
  with the standard error over structures;
* ``T_pooled``: total kinetic energy over total degrees of freedom (dominated by the larger cells);
* occupancy of the ten canonical kinetic-energy deciles and effective samples per wall second
  for potential and kinetic energy. The deciles and temperatures include every logged frame
  at or after the halfway point. Autocorrelations use only the regular five-step grid, excluding
  an off-grid final frame. Effective counts and rates are null when any retained trajectory
  has fewer than two regularly spaced observations;
* ``T`` per composition, to see whether one material runs hot;
* the centre-of-mass kinetic energy left at the end (as a fraction of the kinetic energy) and the
  largest net force on a structure: forces that do not sum to zero feed centre-of-mass motion, which
  the temperature (``3n - 3`` degrees of freedom) wrongly counts;

and the same on 2x2x2 supercells of every structure (many more degrees of freedom per structure).

    python -m bench.diagnose_md_thermostat --model build/models/mace-omat-0-medium.model --device gpu
"""

from __future__ import annotations

import argparse
import os
import sys
import time


LOG_INTERVAL = 5


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="synthetic:small")
    p.add_argument("--head", default=None)
    p.add_argument("--count", type=int, default=256)
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--precision", choices=["fp64", "fp32"], default="fp64")
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spline-budget", type=float, default=None)
    p.add_argument("--case", help="only run settings whose label contains this text")
    p.add_argument("--max-steps", type=int, help="cap each selected run for a short diagnostic")
    p.add_argument("--long", action="store_true",
                   help="run the long equilibrated settings instead (Bussi tau 100 fs and Langevin: 20 ps on the set, "
                        "10 ps on the 2x2x2 cells; the second half of each is the sample)")
    p.add_argument("--output", help="write per-setting distributions, timings and effective sample counts to JSON")
    return p


def energy_statistics(logs, dofs, temperature, wall):
    """Pool canonical percentiles across cell sizes and count effective draws within each independent run."""
    import numpy as np
    from ase import units
    from scipy.special import gammainc
    from turbomace.pimd.statistics import statistical_inefficiency

    # K/(kB T) is Gamma(dof/2, 1). Its CDF is uniform for every cell size in a canonical ensemble.
    percentiles = np.concatenate([gammainc(dof / 2, log["kinetic"] / (units.kB * temperature))
                                  for log, dof in zip(logs, dofs)])
    counts, _ = np.histogram(percentiles, bins=np.linspace(0., 1., 11))
    regular = [log[log["step"] % LOG_INTERVAL == 0] for log in logs]
    enough = all(len(log) >= 2 and np.all(np.diff(log["step"]) == LOG_INTERVAL) for log in regular)
    effective = {name: sum(len(log) / statistical_inefficiency(log[field]) for log in regular) if enough else None
                 for name, field in (("potential", "energy"), ("kinetic", "kinetic"))}
    rates = {name: None if count is None else count / wall for name, count in effective.items()}
    # Occupancy relative to uniform, and its expected 1-sigma scatter for a canonical ensemble given the effective
    # kinetic samples: sqrt((1 - p) / (p n_eff)) with p = 0.1. Approximate, since the decile indicators decorrelate
    # at about the rate of the kinetic energy itself.
    relative = (counts / counts.mean()).tolist() if counts.sum() else None
    n_eff = effective["kinetic"]
    scatter = float(np.sqrt(0.9 / (0.1 * n_eff))) if n_eff else None
    return dict(frames=len(percentiles), regular_frames=sum(map(len, regular)), log_interval=LOG_INTERVAL,
                kinetic_decile_counts=counts.tolist(), kinetic_decile_relative=relative,
                kinetic_decile_expected_scatter=scatter, effective_samples=effective, effective_samples_per_s=rates)


def analyse(label, structures, res, steps, T0, fix_com, wall):
    import numpy as np
    from ase import units

    half = (steps + 1) // 2  # first integer step at or after the exact midpoint
    t_struct, k_sum, dof_sum, groups, com_frac, fnet = [], 0.0, 0.0, {}, [], []
    logs, dofs = [], []
    for a, r in zip(structures, res):
        if r.failed:
            continue
        sel = r.log["step"] >= half
        retained = r.log[sel]
        t = retained["temperature"].mean()
        t_struct.append(t)
        dof = 3 * len(a) - 3 * int(fix_com)
        logs.append(retained)
        dofs.append(dof)
        k_sum += retained["kinetic"].mean()
        dof_sum += dof
        groups.setdefault("".join(sorted(set(a.get_chemical_symbols()))), []).append(t)
        m = a.get_masses()
        v = r.atoms.get_velocities()
        p = (m[:, None] * v).sum(0)
        k_com = 0.5 * (p @ p) / m.sum()
        k = 0.5 * (m[:, None] * v * v).sum()
        com_frac.append(k_com / k if k > 0 else 0.0)
        fnet.append(float(np.linalg.norm(r.atoms.get_forces().sum(0))))
    if not logs:
        raise RuntimeError(f"{label}: all MD structures failed")
    t_struct = np.array(t_struct)
    pooled = 2 * k_sum / (dof_sum * units.kB)
    sem = t_struct.std(ddof=1) / np.sqrt(len(t_struct)) if len(t_struct) > 1 else float("nan")
    stats = energy_statistics(logs, dofs, T0, wall)
    grp = "  ".join(f"{g}:{np.mean(v):.0f}({len(v)})" for g, v in sorted(groups.items()))
    print(f"{label:34s} T_struct {t_struct.mean():6.1f} +- {sem:4.1f}"
          f" ({t_struct.mean() / T0 - 1:+.3f})  T_pooled {pooled:6.1f} ({pooled / T0 - 1:+.3f})"
          f"  com_K/K max {max(com_frac):.1e}  |sum F| max {max(fnet):.1e}", flush=True)
    print(f"{'':34s} by composition: {grp}", flush=True)
    rel, scatter = stats["kinetic_decile_relative"], stats["kinetic_decile_expected_scatter"]
    span = "" if rel is None else f" (x mean: {min(rel):.3f}-{max(rel):.3f}"
    span += "" if rel is None else ")" if scatter is None else f", canonical scatter ~{scatter:.3f})"
    print(f"{'':34s} kinetic deciles {stats['kinetic_decile_counts']}{span}, "
          f"effective samples/s {stats['effective_samples_per_s']}", flush=True)
    return dict(setting=label, steps=steps, wall_s=wall, retained_from_step=half, fix_com=fix_com,
                structures=len(res), failed=len(res)-len(logs), mean_temperature_K=float(t_struct.mean()),
                pooled_temperature_K=float(pooled), **stats)


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bench.compare_common import environment, write_json
    from bench.compare_relax import model_factory, strained_set
    from turbomace.md import MD

    make_model, elements = model_factory(args)
    tm = make_model()
    structures = [a for a in strained_set(args.count, elements or [6, 14], args.seed) if len(a) >= 2]
    big = [a * (2, 2, 2) for a in structures]
    print(f"{len(structures)} structures ({sum(len(a) for a in structures)} atoms), {args.precision}, "
          f"target {args.temperature} K")
    from turbomace.md import NVE, NVT, Bussi, Langevin

    b100, b20, lang = NVT(Bussi(tau=100.0)), NVT(Bussi(tau=20.0)), NVT(Langevin(friction=0.01))
    runs = [  # label, structures, ensemble, timestep (fs), steps, extra
        ("bussi tau100 dt1 1ps", structures, b100, 1.0, 1000, {}),
        ("langevin g0.01 dt1 1ps", structures, lang, 1.0, 1000, {}),
        ("bussi tau100 dt1 1ps seed 1", structures, b100, 1.0, 1000, {"seed": 1}),
        ("bussi tau100 dt1 4ps", structures, b100, 1.0, 4000, {}),
        ("langevin g0.01 dt1 4ps", structures, lang, 1.0, 4000, {}),
        ("bussi tau100 dt0.5 1ps", structures, b100, 0.5, 2000, {}),
        ("bussi tau20 dt1 1ps", structures, b20, 1.0, 1000, {}),
        ("bussi tau100 dt1 1ps no fix_com (3n)", structures, b100, 1.0, 1000, {"fix_com": False}),
        ("bussi 2x2x2 tau100 dt1 1ps", big, b100, 1.0, 1000, {}),
        ("langevin 2x2x2 g0.01 dt1 1ps", big, lang, 1.0, 1000, {}),
    ]
    if args.long:  # #489: equilibrated runs, the first half discarded as in every setting
        runs = [
            ("bussi tau100 dt1 20ps", structures, b100, 1.0, 20000, {}),
            ("langevin g0.01 dt1 20ps", structures, lang, 1.0, 20000, {}),
            ("bussi 2x2x2 tau100 dt1 10ps", big, b100, 1.0, 10000, {}),
            ("langevin 2x2x2 g0.01 dt1 10ps", big, lang, 1.0, 10000, {}),
        ]
    if args.case is not None:
        runs = [case for case in runs if args.case in case[0]]
    if not runs or (args.max_steps is not None and args.max_steps < 2):
        raise ValueError("select a matching case and at least two steps")
    MD(tm, ensemble=NVE()).run(structures, steps=2)  # warm-up: spline tables for every element
    rows = []
    for label, structs, ens, dt, steps, extra in runs:
        if args.max_steps is not None and args.max_steps < steps:
            steps = args.max_steps
            label += f" (capped at {steps} steps)"
        kw = {"seed": args.seed, **extra}
        start = time.perf_counter()
        res = MD(tm, ensemble=ens, timestep=dt, log_interval=LOG_INTERVAL, **kw).run(structs, temperature=args.temperature, steps=steps)
        wall = time.perf_counter() - start
        row = analyse(label, structs, res, steps, args.temperature, kw.get("fix_com", True), wall)
        rows.append(dict(row, timestep_fs=dt, seed=kw["seed"]))
    if args.output:
        write_json(args.output, dict(args=vars(args), environment=environment(), runs=rows))


if __name__ == "__main__":
    main()
