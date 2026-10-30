"""Thermostat diagnostic: where does a mean temperature away from the target come from?

Runs ``turbomace.md`` on the strained set of ``bench/compare_md.py`` (single-atom cells skipped) with
several thermostat settings and reports, for the second half of each run:

* ``T_struct``: the mean over structures of each structure's mean temperature (what compare_md reports),
  with the standard error over structures;
* ``T_pooled``: total kinetic energy over total degrees of freedom (dominated by the larger cells);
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
    return p


def analyse(label, structures, res, steps, T0):
    import numpy as np
    from ase import units

    half = steps // 2
    t_struct, k_sum, dof_sum, groups, com_frac, fnet = [], 0.0, 0.0, {}, [], []
    for a, r in zip(structures, res):
        if r.failed:
            continue
        sel = r.log["step"] >= half
        t = r.log["temperature"][sel].mean()
        t_struct.append(t)
        dof = 3 * len(a) - 3
        k_sum += r.log["kinetic"][sel].mean()
        dof_sum += dof
        groups.setdefault("".join(sorted(set(a.get_chemical_symbols()))), []).append(t)
        m = a.get_masses()
        v = r.atoms.get_velocities()
        p = (m[:, None] * v).sum(0)
        k_com = 0.5 * (p @ p) / m.sum()
        k = 0.5 * (m[:, None] * v * v).sum()
        com_frac.append(k_com / k if k > 0 else 0.0)
        fnet.append(float(np.linalg.norm(r.atoms.get_forces().sum(0))))
    t_struct = np.array(t_struct)
    pooled = 2 * k_sum / (dof_sum * units.kB)
    grp = "  ".join(f"{g}:{np.mean(v):.0f}({len(v)})" for g, v in sorted(groups.items()))
    print(f"{label:34s} T_struct {t_struct.mean():6.1f} +- {t_struct.std(ddof=1) / np.sqrt(len(t_struct)):4.1f}"
          f" ({t_struct.mean() / T0 - 1:+.3f})  T_pooled {pooled:6.1f} ({pooled / T0 - 1:+.3f})"
          f"  com_K/K max {max(com_frac):.1e}  |sum F| max {max(fnet):.1e}", flush=True)
    print(f"{'':34s} by composition: {grp}", flush=True)


def main(argv=None):
    args = build_parser().parse_args(argv)
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from bench.compare_relax import model_factory, strained_set
    from turbomace.md import md

    make_model, elements = model_factory(args)
    tm = make_model()
    structures = [a for a in strained_set(args.count, elements or [6, 14], args.seed) if len(a) >= 2]
    big = [a * (2, 2, 2) for a in structures]
    print(f"{len(structures)} structures ({sum(len(a) for a in structures)} atoms), {args.precision}, "
          f"target {args.temperature} K")
    md(structures, tm, ensemble="nve", steps=2)  # warm-up: spline tables for every element
    runs = [  # label, structures, ensemble, timestep (fs), steps, extra
        ("bussi tau100 dt1 1ps", structures, "nvt_bussi", 1.0, 1000, {"tau": 100.0}),
        ("langevin g0.01 dt1 1ps", structures, "nvt_langevin", 1.0, 1000, {"friction": 0.01}),
        ("bussi tau100 dt1 1ps seed 1", structures, "nvt_bussi", 1.0, 1000, {"tau": 100.0, "seed": 1}),
        ("bussi tau100 dt1 4ps", structures, "nvt_bussi", 1.0, 4000, {"tau": 100.0}),
        ("langevin g0.01 dt1 4ps", structures, "nvt_langevin", 1.0, 4000, {"friction": 0.01}),
        ("bussi tau100 dt0.5 1ps", structures, "nvt_bussi", 0.5, 2000, {"tau": 100.0}),
        ("bussi tau20 dt1 1ps", structures, "nvt_bussi", 1.0, 1000, {"tau": 20.0}),
        ("bussi tau100 dt1 1ps no fix_com (3n)", structures, "nvt_bussi", 1.0, 1000, {"tau": 100.0, "fix_com": False}),
        ("bussi 2x2x2 tau100 dt1 1ps", big, "nvt_bussi", 1.0, 1000, {"tau": 100.0}),
        ("langevin 2x2x2 g0.01 dt1 1ps", big, "nvt_langevin", 1.0, 1000, {"friction": 0.01}),
    ]
    for label, structs, ens, dt, steps, extra in runs:
        kw = {"seed": args.seed, **extra}
        res = md(structs, tm, ensemble=ens, temperature=args.temperature, timestep=dt, steps=steps,
                 log_interval=5, **kw)
        analyse(label, structs, res, steps, args.temperature)


if __name__ == "__main__":
    main()
