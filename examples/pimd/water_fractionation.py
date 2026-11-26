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
    python examples/pimd/water_fractionation.py --method both      # paired TD and SC on the same sampled paths
    python examples/pimd/water_fractionation.py --synthetic --steps 400 --replicas 2 --gas-replicas 4 --molecules 8
"""

from time import perf_counter

import numpy as np
from ase.build import molecule

from _common import load_model, parser, water_box
from turbomace import units
from turbomace.pimd import PILE, isotope_fep
from turbomace.pimd.noise import stage_seed

p = parser(__doc__.splitlines()[0], steps=12000)
p.add_argument("--beads", type=int, default=32)
p.add_argument("--replicas", type=int, default=8, help="independent walkers of the liquid")
p.add_argument("--gas-replicas", type=int, default=64, help="independent walkers of the gas (cheap, 2 sites)")
p.add_argument("--molecules", type=int, default=32, help="water molecules in the liquid box (1 g/cm^3)")
p.add_argument("--interval", type=int, default=40, help="steps between the frames that are perturbed")
p.add_argument("--method", choices=["sc", "td", "both"], default="sc", help="estimator(s) on each phase's frames")
p.add_argument("--seed", type=int, default=7, help="base seed for independent gas and liquid streams")
p.add_argument("--equilibration", type=int, default=4000, help="classical liquid preparation steps")
p.add_argument("--fourth-order", action="store_true", help="reweight the numerator and denominator with TI")
args = p.parse_args()
model = load_model(args)
T, dt, MD_MASS = 298.15, 0.25, 2.01410178
discard = args.steps * dt / 6  # fs: the first sixth of each run


kt = units.kB * T
sites = {"gas": {}, "liquid": {}}
paired = {}
liquid_box = water_box(model, args.molecules, T, equilibration=args.equilibration)
for i, (phase, atoms, reps) in enumerate((("gas", molecule("H2O"), args.gas_replicas),
                                          ("liquid", liquid_box, args.replicas))):
    start = perf_counter()
    r = isotope_fep(atoms, model, {"H": MD_MASS}, beads=args.beads, temperature=T, replicas=reps,
                    steps=args.steps, discard=discard, trajectory_interval=args.interval, timestep=dt,
                    thermostat=PILE(tau=50.0), init="classical", per_atom=True, seed=stage_seed(args.seed, i),
                    method=args.method,
                    reweight="ti" if args.fourth_order else None)
    h = np.flatnonzero(atoms.numbers == 1)
    estimates = (r.sc, r.td) if args.method == "both" else (r,)
    for estimate in estimates:
        mean, err = sites[phase][estimate.method] = estimate.site_substitution(h)
        frames = sum(len(x) for x in estimate.delta_v)
        print(f"{phase} {estimate.method}: {len(h)} H sites, F(D) - F(H) = {mean:.5f} +- {err:.5f} eV, "
              f"Kish effective frames {estimate.site_effective_samples(h):.1f}/{frames}, "
              f"{estimate.bead_evaluations} extra bead evaluations, {estimate.analysis_seconds:.3f} s analysis")
    if args.method == "both":
        paired[phase] = r.site_difference(h)
    print(f"{phase} sampling and analysis took {perf_counter() - start:.3f} s")

for method in sites["gas"]:
    liquid, gas = sites["liquid"][method], sites["gas"][method]
    ddf = liquid[0] - gas[0]
    ddf_err = np.hypot(liquid[1], gas[1])
    print(f"{method}: Delta Delta F (liquid - gas) = {ddf * 1000:.2f} +- {ddf_err * 1000:.2f} meV")
    print(f"{method}: 1000 ln alpha(liquid-vapour, D) = {-1000 * ddf / kt:.0f} +- {1000 * ddf_err / kt:.0f} "
          f"(experiment: 76 at 298 K)")
if paired:
    diff = paired["liquid"][0] - paired["gas"][0]
    err = np.hypot(paired["liquid"][1], paired["gas"][1])
    print(f"Paired TD - SC difference in 1000 ln alpha = {-1000 * diff / kt:.2f} +- {1000 * err / kt:.2f}")
