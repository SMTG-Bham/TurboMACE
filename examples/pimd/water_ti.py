"""Takahashi-Imada reweighting for liquid water (#136): energies at P = 8 and 16 against plain P = 64, and the
effective sample size of the weights against system size.

A box of water at 1 g/cm^3 and 300 K (``_common.water_box``) is run with PILE-L at 0.25 fs for ``--beads`` bead
counts. Per run and molecule, the plain potential, primitive and centroid-virial kinetic energies and their
Takahashi-Imada (TI) reweighted forms, with correlation-aware errors over the walkers. The radius of gyration
is reported in Angstrom for both path ensembles. The TI weights ``exp(-beta dV)`` grow uneven with
the number of atoms (Ceriotti, Brain, Riordan and Manolopoulos, Proc. R. Soc. A 468, 2 (2012)): the second part
reports Kish's effective sample fraction for ``--ess-molecules`` boxes.

    python examples/pimd/water_ti.py --out build/water_ti.json                    # about 20 min on an A100 (fp64)
    python examples/pimd/water_ti.py --synthetic --molecules 4 --ps 0.1 --beads 4 8 --ess-molecules 1 4 --ess-ps 0.05
"""

import json
import time

import numpy as np

from _common import load_model, parser, water_box
from turbomace.pimd import PILE, pimd
from turbomace.pimd.estimators import takahashi_imada
from turbomace.pimd.statistics import effective_sample_fraction

p = parser(__doc__.splitlines()[0], steps=0)
p.add_argument("--molecules", type=int, default=32)
p.add_argument("--walkers", type=int, default=8)
p.add_argument("--walker-batch", type=int, help="maximum walkers to run concurrently (default: all)")
p.add_argument("--ps", type=float, default=2.0, help="length of each walker's run (ps)")
p.add_argument("--discard", type=float, default=0.5, help="equilibration left out (ps)")
p.add_argument("--beads", type=int, nargs="+", default=[8, 16, 64])
p.add_argument("--ess-molecules", type=int, nargs="*", default=[1, 8, 32, 64])
p.add_argument("--ess-beads", type=int, nargs="*", default=[8, 16])
p.add_argument("--ess-ps", type=float, default=0.5)
p.add_argument("--out", default=None, help="JSON file for the results")
args = p.parse_args()
batch = args.walkers if args.walker_batch is None else args.walker_batch
if min(args.walkers, batch, args.molecules, *args.beads, *args.ess_molecules, *args.ess_beads) < 1:
    p.error("walker, molecule and bead counts must be positive")
if not 0 <= args.discard < args.ps or args.ess_ps <= 0:
    p.error("require 0 <= discard < ps and a positive ess-ps")
model = load_model(args)
T, DT = 300.0, 0.25
FIELDS = (("potential", None), ("kinetic_cv", None), ("kinetic_prim", None), ("energy", None),
          ("potential", "ti"), ("kinetic_prim", "ti"), ("kinetic_cv", "ti"), ("energy", "ti"),
          ("rgyr", None), ("rgyr", "ti"))


def run(box, beads, ps, walkers, seed):
    steps = int(round(ps * 1000 / DT))
    t0 = time.time()
    res = []
    for first in range(0, walkers, batch):
        ids = list(range(first, min(first + batch, walkers)))
        group = pimd([box] * len(ids), model, beads=beads, temperature=T, timestep=DT, steps=steps,
                     thermostat=PILE(tau=100.0), init="classical", log_interval=4, seed=seed, structure_ids=ids)
        if any(r.failed or r.steps != steps for r in group):
            raise RuntimeError(f"water run at P={beads} stopped before step {steps}")
        res.extend(group)
    return res, time.time() - t0, steps


def replica(res, name, reweight, n_mol):
    """Mean and error over independent walkers, in meV/molecule for energy or Angstrom for radius."""
    stats = [r.mean(name, args.discard * 1000, reweight=reweight) for r in res]
    scale = 1.0 if name == "rgyr" else 1000.0 / n_mol
    m = float(np.mean([s[0] for s in stats])) * scale
    e = float(np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)) * scale
    return m, e


def ess(res):
    return [effective_sample_fraction(takahashi_imada(r.log[r.log["time"] >= args.discard * 1000], "potential", T)[1])
            for r in res]


out = {"model": args.model if not args.synthetic else "synthetic", "precision": args.precision, "T": T,
       "timestep_fs": DT, "molecules": args.molecules, "walkers": args.walkers, "ps": args.ps,
       "discard_ps": args.discard, "walker_batch": min(batch, args.walkers),
       "units": {"energies": "meV per molecule", "rgyr": "angstrom"}, "runs": {}, "ess": {}}
box = water_box(model, args.molecules, T)
for P in args.beads:
    res, wall, steps = run(box, P, args.ps, args.walkers, seed=100 + P)
    row = {f"{n}{'_ti' if rw else ''}": replica(res, n, rw, args.molecules) for n, rw in FIELDS}
    row.update(beads=P, steps=steps, wall_s=wall, ess_fraction=ess(res))
    out["runs"][f"P{P}"] = row
    print(f"P={P}: " + ", ".join(f"{k} {v[0]:.1f} +- {v[1]:.1f}" for k, v in row.items() if isinstance(v, tuple))
          + f"; ESS fraction {np.mean(row['ess_fraction']):.3f}; {wall:.0f} s", flush=True)
for n in args.ess_molecules:
    small = water_box(model, n, T)
    for P in args.ess_beads:
        res, wall, steps = run(small, P, args.ess_ps + args.discard, args.walkers, seed=200 + P)
        f = ess(res)
        dv = np.concatenate([r.log["ti_correction"][r.log["time"] >= args.discard * 1000] for r in res])
        out["ess"][f"{n}x{P}"] = {"molecules": n, "beads": P, "ess_fraction": f, "ti_correction_meV_per_molecule":
                                  [float(dv.mean() / n * 1000), float(dv.std() / n * 1000)], "wall_s": wall}
        print(f"{n} molecules, P={P}: ESS fraction {np.mean(f):.3f} (min {np.min(f):.3f}); dV "
              f"{dv.mean() / n * 1000:.1f} +- {dv.std() / n * 1000:.1f} meV per molecule (sd)", flush=True)
if args.out:
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
