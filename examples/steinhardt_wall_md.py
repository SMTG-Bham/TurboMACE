"""Hold a superheated copper crystal in place with a lower wall on Steinhardt Q6 (#963).

The same 256-atom fcc crystal runs at 2,000 K twice, unbiased and with a lower wall on the local Q6 of every atom.
Without the wall the crystal melts and Q6 falls. The wall holds it near its threshold. With MACE-MP-0b2 small, 5,000
steps took Q6 from 0.57 to 0.37 without the wall and to 0.44 with it (9 minutes on four CPU cores). The log columns
hold Q6 and the bias energy.

    python examples/steinhardt_wall_md.py --model mp-0-medium.tmace
    python examples/steinhardt_wall_md.py --synthetic --steps 100   # a small random model: checks the workflow only
"""

import argparse
import os

import numpy as np
import torch
from ase.build import bulk

import turbomace
from turbomace.cv import Steinhardt
from turbomace.md import MD, NVT, Langevin, NativeBias, Wall

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--model", help="a .tmace model covering Cu, such as MACE-MP-0 medium")
p.add_argument("--synthetic", action="store_true", help="a small random MACE model (checks the workflow only)")
p.add_argument("--steps", type=int, default=20000, help="MD steps of 2 fs")
p.add_argument("--temperature", type=float, default=2000.0)
p.add_argument("--wall", type=float, default=0.45, help="lower wall on the mean local Q6")
p.add_argument("--kappa", type=float, default=5000.0, help="wall stiffness in eV")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() and turbomace._core.has_cuda else "cpu"
if args.synthetic:
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    model = turbomace.load(export_model(make_model(seed=1, zs=(29,), r_max=4.5, num_interactions=2)), device=device)
elif args.model:
    model = turbomace.load(args.model, device=device)
else:
    p.error("give --model or --synthetic")

crystal = bulk("Cu", "fcc", a=3.70, cubic=True) * (4, 4, 4)  # expanded towards the hot lattice constant
# First shell (2.6 Å) fully weighted, the switch ends before the second shell (3.7 Å).
q6 = Steinhardt(list(range(len(crystal))), r0=0.3, l=6, d0=2.9, cutoff=3.4)
md = MD(model, ensemble=NVT(Langevin(0.01)), timestep=2.0, seed=11, log_interval=max(1, args.steps // 20))
runs = {}
for label, bias in (("unbiased", NativeBias(Wall(q6, at=args.wall, kappa=0.0, side="lower", name="q6"))),
                    ("wall", NativeBias(Wall(q6, at=args.wall, kappa=args.kappa, side="lower", name="q6")))):
    run = md.run(crystal.copy(), temperature=args.temperature, steps=args.steps, bias=bias)
    if run.failed:
        raise RuntimeError(f"{label} MD stopped at step {run.steps}")
    runs[label] = run

print(f"{'step':>7s} {'Q6 unbiased':>12s} {'Q6 with wall':>13s} {'wall bias (eV)':>15s}")
a, b = runs["unbiased"].log, runs["wall"].log
for i in range(len(a)):
    print(f"{int(a['step'][i]):7d} {a['q6'][i]:12.4f} {b['q6'][i]:13.4f} {b['bias'][i]:15.4f}")
print(f"final Q6: unbiased {a['q6'][-1]:.3f}, with the wall {b['q6'][-1]:.3f} (threshold {args.wall})")
print(f"mean Q6 over the second half: unbiased {np.mean(a['q6'][len(a) // 2:]):.3f}, "
      f"with the wall {np.mean(b['q6'][len(b) // 2:]):.3f}")
