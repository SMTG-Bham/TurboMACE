"""#613 bound: CUDA-event time of nl_gate and the linear layers on a NonLinear model (TM_PROFILE=1).

Usage: TM_PROFILE=1 python profile_gate.py <tmace> <fp64|fp32> <reps> 2> prof.txt
Rattled SrTiO3 reps^3 cubic cells (5 atoms each); 8 calls of energy + forces + stress, last 5 used.
"""
import sys

import numpy as np
from ase.spacegroup import crystal

import turbomace as tm

path, prec, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
sto = crystal(["Sr", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)], spacegroup=221,
              cellpar=[3.905, 3.905, 3.905, 90, 90, 90])
atoms = sto.repeat((reps, reps, reps))
atoms.positions += np.random.default_rng(0).normal(scale=0.05, size=atoms.positions.shape)
model = tm.load(path, device="cuda", precision=prec)
print(f"atoms {len(atoms)} precision {prec}", file=sys.stderr, flush=True)
for i in range(8):
    print(f"=== call {i}", file=sys.stderr, flush=True)
    model.compute([atoms], forces=True, stress=True)
