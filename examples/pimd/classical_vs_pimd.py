"""Zero-point motion of a water molecule: classical MD (P = 1) against path-integral MD (P = 32).

The centroid-virial kinetic energy of the quantum nuclei is far above the classical 3N kT/2, and the hydrogens'
ring polymers spread over about 0.15 A (their radius of gyration). Eight replicas run in one batch.

    python examples/pimd/classical_vs_pimd.py                 # MACE-OFF23 small, GPU if available
    python examples/pimd/classical_vs_pimd.py --synthetic --steps 500
"""

import numpy as np
from ase.build import molecule

from _common import load_model, parser
from turbomace import units
from turbomace.pimd import PILE, pimd

args = parser(__doc__.splitlines()[0], steps=8000).parse_args()
model = load_model(args)
water = molecule("H2O")
T = 300.0

for beads, dt in ((1, 0.5), (32, 0.25)):
    res = pimd([water] * 8, model, beads=beads, temperature=T, timestep=dt, steps=args.steps,
               thermostat=PILE(tau=50.0), init="free", log_interval=10, trajectory_interval=10, seed=1)
    discard = args.steps / 8 * dt  # fs: the first eighth of the run (equilibration)
    field = "kinetic_md" if beads == 1 else "kinetic_cv"  # at P = 1 the virial estimator is 3N kT/2 by construction
    k = np.mean([r.mean(field, discard)[0] for r in res])
    err = np.sqrt(np.sum([r.mean(field, discard)[1] ** 2 for r in res])) / len(res)
    rg_h = np.mean([r.rgyr[len(r.rgyr) // 8:, 1:].mean() for r in res])
    print(f"P = {beads:2d}: kinetic energy {k:.4f} +- {err:.4f} eV (classical 3N kT/2 = {4.5 * units.kB * T:.4f}), "
          f"H radius of gyration {rg_h:.3f} A")
