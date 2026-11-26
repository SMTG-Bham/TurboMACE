"""Liquid-vapour D/H fractionation of water from one PIMD run per phase (free-energy perturbation, #142).

Each H of the liquid box and of the gas-phase molecule is substituted by D on its own (``isotope_fep(...,
per_atom=True)``), so one run per phase gives every site's ``Delta F = F(D) - F(H)``. The fractionation factor of D
between liquid and vapour is the ratio of their mean site substitution partition ratios. Experiment gives
``1000 ln alpha = 76`` at 298 K (Horita and Wesolowski 1994: the liquid is enriched in D). The classical parts of
``Delta F`` cancel between the phases. Site-group ratios average the substitution weights over equivalent H sites; errors include their correlations.

Earlier per-site free-energy averages (11 November 2026, A100, MACE-OFF23 small fp64, P = 32, 32 molecules; liquid 8 x 3 ps, gas 64 x 3 ps):
liquid -0.09198 +- 0.00013 eV, gas -0.08955 +- 0.00022 eV per site, Delta Delta F = -2.43 +- 0.25 meV, so
``1000 ln alpha = 95 +- 10`` against 76: the sign and magnitude of experiment. Convergence in P and box size was not
checked.

    python examples/pimd/water_fractionation.py                     # about 20 min on an A100 (fp64)
    python examples/pimd/water_fractionation.py --synthetic --steps 400 --replicas 2 --gas-replicas 4 --molecules 8
"""

import time

import numpy as np
from ase.build import molecule

from _common import load_model, parser, water_box
from turbomace import units
from turbomace.pimd import PILE, isotope_fep

p = parser(__doc__.splitlines()[0], steps=12000)
p.add_argument("--beads", type=int, default=32)
p.add_argument("--replicas", type=int, default=8, help="independent walkers of the liquid")
p.add_argument("--gas-replicas", type=int, default=64, help="independent walkers of the gas (cheap, 2 sites)")
p.add_argument("--molecules", type=int, default=32, help="water molecules in the liquid box (1 g/cm^3)")
p.add_argument("--interval", type=int, default=40, help="steps between the frames that are perturbed")
p.add_argument("--method", choices=["sc", "td"], default="sc", help="scaled-coordinate or thermodynamic weights")
p.add_argument("--fourth-order", action="store_true", help="reweight the numerator and denominator with TI")
args = p.parse_args()
model = load_model(args)
T, dt, MD_MASS = 298.15, 0.25, 2.01410178
discard = args.steps * dt / 6  # fs: the first sixth of each run


kt = units.kB * T
sites = {}
for phase, atoms, reps in (("gas", molecule("H2O"), args.gas_replicas),
                           ("liquid", water_box(model, args.molecules, T), args.replicas)):
    t0 = time.time()
    r = isotope_fep(atoms, model, {"H": MD_MASS}, beads=args.beads, temperature=T, replicas=reps,
                    steps=args.steps, discard=discard, trajectory_interval=args.interval, timestep=dt,
                    thermostat=PILE(tau=50.0), init="classical", per_atom=True, seed=7, method=args.method,
                    reweight="ti" if args.fourth_order else None)
    h = np.flatnonzero(atoms.numbers == 1)
    mean, err = r.site_substitution(h)
    sites[phase] = (mean, err)
    print(f"{phase}: {len(h)} H sites, <F(D) - F(H)> = {mean:.5f} +- {err:.5f} eV (mean of individual site free energies "
          f"{np.mean(r.delta_f_atoms[h]):.5f}), {time.time() - t0:.0f} s")

ddf = sites["liquid"][0] - sites["gas"][0]
ddf_err = float(np.hypot(sites["liquid"][1], sites["gas"][1]))
print(f"Delta Delta F (liquid - gas) = {ddf * 1000:.2f} +- {ddf_err * 1000:.2f} meV")
print(f"1000 ln alpha(liquid-vapour, D) = {-1000 * ddf / kt:.0f} +- {1000 * ddf_err / kt:.0f} (experiment: 76 at "
      f"298 K)")
