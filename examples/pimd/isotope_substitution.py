"""H2O against D2O: isotope masses change the quantum kinetic energy and the delocalisation, not the potential.

The atomic numbers (and so the MACE potential) stay; only the masses passed to the ring polymers change.

    python examples/pimd/isotope_substitution.py
    python examples/pimd/isotope_substitution.py --synthetic --steps 500
"""

import numpy as np
from ase.build import molecule

from _common import load_model, parser
from turbomace.pimd import PILE, pimd

args = parser(__doc__.splitlines()[0], steps=8000).parse_args()
model = load_model(args)
water = molecule("H2O")
discard = args.steps / 8 * 0.25  # fs: the first eighth of the run (equilibration)

for name, masses in (("H2O", None), ("D2O", {"H": 2.01410178})):
    res = pimd([water] * 8, model, beads=32, temperature=300.0, timestep=0.25, steps=args.steps,
               thermostat=PILE(tau=50.0), masses=masses, init="free", log_interval=10, trajectory_interval=10,
               seed=2)
    k = np.mean([r.mean("kinetic_cv", discard)[0] for r in res])
    v = np.mean([r.mean("potential", discard)[0] for r in res])
    rg = np.mean([r.rgyr[len(r.rgyr) // 8:, 1:].mean() for r in res])
    print(f"{name}: masses {res[0].atoms.get_masses().round(3)}, K_cv = {k:.4f} eV, <V> = {v:.4f} eV, "
          f"H/D radius of gyration {rg:.3f} A")
