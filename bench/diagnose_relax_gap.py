"""Why did turbomace.relax and torch-sim's optimize end 0.7 eV/atom apart on the synthetic model?

For each tool and structure: energy per atom re-evaluated by a fresh TurboMACE calculator, the energy
the tool itself reported, final/initial volume, max force, max stress, step count. Then an E(V)
scan of the synthetic model, and ASE (BFGS + FrechetCellFilter, TurboMACE calculator) as a third
opinion.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tests"))
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from support.helpers import make_model

import torch_sim as ts
from turbomace import load
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.relax import Relaxation
from turbomace.relax.optimizers import make_optimizer
from turbomace.torchsim import TorchSimModel

tm = load(export_model(make_model(zs=(6, 14))), radial="exact")
calc = TurboMACECalculator(tm)
st = []
for i in range(3):
    a = bulk("Si", "diamond", a=5.43, cubic=True)
    a.numbers[::3] = 6
    a.rattle(0.03, seed=i)
    st.append(a)


def describe(tag, atoms, start, reported=None, steps=None):
    b = atoms.copy()
    b.calc = calc
    e = b.get_potential_energy() / len(b)
    f = np.linalg.norm(b.get_forces(), axis=1).max()
    s = np.abs(b.get_stress()).max()
    print(f"{tag:22s} E/atom {e:12.6f}  reported {reported if reported is None else round(reported, 6)!s:>12}"
          f"  V/V0 {b.get_volume() / start.get_volume():7.3f}  fmax {f:.2e}  smax {s:.2e}  steps {steps}"
          f"  cell {np.round(b.cell.cellpar(), 3)}")
    return e


print("== E(V) scan of structure 0 (uniform scaling of the cell and positions)")
for scale in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
    b = st[0].copy()
    b.set_cell(b.cell * scale, scale_atoms=True)
    b.calc = calc
    print(f"  scale {scale:4.2f}  E/atom {b.get_potential_energy() / len(b):12.6f}")

for opt, tsopt in (("lbfgs", ts.Optimizer.lbfgs), ("fire", ts.Optimizer.fire), ("bfgs", ts.Optimizer.bfgs)):
    print(f"\n== {opt}")
    res = Relaxation(tm, optimizer=make_optimizer(opt)).run(st, fmax=1e-3, steps=2000)
    for i, r in enumerate(res):
        describe(f"turbomace[{i}] conv={r.converged}", r.atoms, st[i], r.energy / len(r.atoms), r.steps)
    t = time.time()
    out = ts.optimize(st, TorchSimModel(tm), optimizer=tsopt, max_steps=2000,
                      convergence_fn=ts.generate_force_convergence_fn(1e-3, include_cell_forces=True),
                      init_kwargs={"cell_filter": ts.CellFilter.frechet})
    counts = torch.bincount(out.system_idx).cpu().numpy()
    energy_attr = getattr(out, "energy", None)
    print(f"  torch-sim {time.time() - t:.1f}s; state has .energy: {energy_attr is not None}")
    for i, at in enumerate(out.to_atoms()):
        rep = None if energy_attr is None else float(energy_attr[i]) / counts[i]
        describe(f"torchsim[{i}]", at, st[i], rep)
    if opt == "bfgs":
        for i, a in enumerate(st):
            b = a.copy()
            b.calc = calc
            o = BFGS(FrechetCellFilter(b), logfile=None)
            o.run(fmax=1e-3, steps=2000)
            describe(f"ase[{i}] conv={o.converged()}", b, a, None, o.nsteps)
