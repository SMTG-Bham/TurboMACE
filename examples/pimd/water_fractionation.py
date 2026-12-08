"""Liquid-vapour D/H fractionation of water from one PIMD run per phase (free-energy perturbation, #142).

Each H of the liquid box and of the gas-phase molecule is substituted by D on its own (``isotope_fep(...,
per_atom=True)``), so one run per phase gives every site's ``Delta F = F(D) - F(H)``. The fractionation factor of D
between liquid and vapour is the ratio of their mean site substitution partition ratios. Experiment gives
``1000 ln alpha = 76`` at 298 K (Horita and Wesolowski 1994: the liquid is enriched in D). The classical parts of
``Delta F`` cancel between the phases. Site-group ratios average the substitution weights over equivalent H sites; errors include their correlations.

Earlier per-site free-energy averages (11 November 2026, A100, MACE-OFF23 small fp64, P = 32, 32 molecules; liquid 8 x 3 ps, gas 64 x 3 ps):
liquid -0.09198 +- 0.00013 eV, gas -0.08955 +- 0.00022 eV per site, Delta Delta F = -2.43 +- 0.25 meV, so
``1000 ln alpha = 95 +- 10`` against 76: the sign and magnitude of experiment. On 29 November (A100, ``--method both``,
same defaults) P = 32 gave 98 +- 11 and P = 64 86 +- 10: no resolved P dependence (-12 +- 15, as large as the gap to
experiment), and P = 64 within one error of experiment (``bench/baselines/pimd-water-fractionation-a100-2026-11-29/``). The TD estimator's weights collapse here
(a few effective frames), so use the default scaled-coordinate one. Box size was not checked.

    python examples/pimd/water_fractionation.py                     # about 20 min on an A100 (fp64)
    python examples/pimd/water_fractionation.py --method both      # paired TD and SC on the same sampled paths
    python examples/pimd/water_fractionation.py --method both --mass-ti-points 4  # independent single-site check
    python examples/pimd/water_fractionation.py --run-dir frac32 --checkpoint-interval 500 --method both
    python examples/pimd/water_fractionation.py --synthetic --steps 400 --replicas 2 --gas-replicas 4 --molecules 8
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from ase.build import molecule
from ase.io import read, write
from filelock import FileLock

from _common import load_model, parser, water_box
from turbomace import units
from turbomace.pimd import PILE, isotope_fep, isotope_free_energy
from turbomace.pimd.checkpoint import driver_record
from turbomace.pimd.config import model_identity
from turbomace.pimd.noise import stage_seed


def phase_fep(args, model, atoms, phase, phase_index, sampling, root):
    """Restore completed mass-perturbation analysis or resume its sampling checkpoint."""
    path = root / f"{phase}-fep.npz" if root else None
    if path and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            return dict(saved)
    start = perf_counter()
    r = isotope_fep(atoms, model, {"H": MD_MASS}, per_atom=True, seed=stage_seed(args.seed, phase_index),
                    method=args.method, reweight="ti" if args.fourth_order else None,
                    run_dir=root / phase / "fep" if root else None, **sampling)
    h = np.flatnonzero(atoms.numbers == 1)
    estimates = (r.sc, r.td) if args.method == "both" else (r,)
    stats = {}
    for estimate in estimates:
        name = estimate.method
        stats[name] = estimate.site_substitution(h)
        if args.mass_ti_points:
            stats[name + "_single_H"] = estimate.site_substitution(h[:1])
        stats[name + "_frames"] = sum(len(x) for x in estimate.delta_v)
        stats[name + "_kish"] = estimate.site_effective_samples(h)
        stats[name + "_extra_beads"] = estimate.bead_evaluations
        stats[name + "_analysis_s"] = estimate.analysis_seconds
    if args.method == "both":
        stats.update(paired=r.site_difference(h), total_beads=r.bead_evaluations, shared_beads=r.shared_bead_evaluations,
                     analysis_s=r.analysis_seconds)
    stats["sampling_and_analysis_s"] = perf_counter() - start
    if path:
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **stats)
        tmp.replace(path)
    return stats


T, dt, MD_MASS = 298.15, 0.25, 2.01410178


def run(args):
    model = load_model(args)
    root = args.run_dir
    if root:
        settings = {k: v for k, v in vars(args).items() if k not in ("run_dir", "model", "checkpoint_interval")}
        driver_record(root, "water_fractionation", dict(settings=settings, model=model_identity(model),
                                                      temperature=T, timestep=dt, isotope_mass=MD_MASS))
    discard = args.steps * dt / 6
    kt = units.kB * T
    sites = {"gas": {}, "liquid": {}}
    paired = {}
    single_site = {}
    box_path = root / "liquid.traj" if root else None
    if box_path and box_path.exists():
        liquid_box = read(box_path)
    else:
        liquid_box = water_box(model, args.molecules, T, equilibration=args.equilibration)
        liquid_box.set_momenta(None)
        if box_path:
            tmp = box_path.with_suffix(".tmp.traj")
            write(tmp, liquid_box)
            tmp.replace(box_path)
    for i, (phase, atoms, reps) in enumerate((("gas", molecule("H2O"), args.gas_replicas),
                                              ("liquid", liquid_box, args.replicas))):
        sampling = dict(beads=args.beads, temperature=T, replicas=reps, steps=args.steps, discard=discard,
                        trajectory_interval=args.interval, timestep=dt, thermostat=PILE(tau=50.0), init="classical",
                        checkpoint_interval=args.checkpoint_interval)
        stats = phase_fep(args, model, atoms, phase, i, sampling, root)
        h = np.flatnonzero(atoms.numbers == 1)
        methods = ("sc", "td") if args.method == "both" else (args.method,)
        for name in methods:
            mean, err = sites[phase][name] = stats[name]
            print(f"{phase} {name}: {len(h)} H sites, F(D) - F(H) = {mean:.5f} +- {err:.5f} eV, "
                  f"Kish effective frames {stats[name+'_kish']:.1f}/{stats[name+'_frames']}, "
                  f"{stats[name+'_extra_beads']} extra bead evaluations, {stats[name+'_analysis_s']:.3f} s analysis")
        if args.method == "both":
            paired[phase] = stats["paired"]
            print(f"{phase} paired analysis: {stats['total_beads']} total bead evaluations "
                  f"({stats['shared_beads']} shared by SC and TD), {stats['analysis_s']:.3f} s")
        print(f"{phase} sampling and analysis took {stats['sampling_and_analysis_s']:.3f} s")
        if args.mass_ti_points:
            # Compare exactly the same H in each method, even in a small unequilibrated box.
            site = h[:1]
            masses = atoms.get_masses()
            masses[site] = MD_MASS
            start = perf_counter()
            ref = isotope_free_energy(atoms, model, masses, points=args.mass_ti_points,
                                      seed=stage_seed(args.seed, i + 2),
                                      run_dir=root / phase / "mass-ti" if root else None, **sampling)
            single_site[phase] = {name: stats[name + "_single_H"] for name in methods}
            single_site[phase]["mass TI"] = ref.delta_f, ref.error
            print(f"{phase} mass TI for atom {site[0]} took {perf_counter() - start:.3f} s "
                  f"({args.mass_ti_points} nodes, {reps} walkers per node)")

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
    if single_site:
        for method in single_site["gas"]:
            liquid, gas = single_site["liquid"][method], single_site["gas"][method]
            print(f"Single H per phase, {method}: 1000 ln alpha = {1000 * (gas[0] - liquid[0]) / kt:.2f} "
                  f"+- {1000 * np.hypot(liquid[1], gas[1]) / kt:.2f} (sampling error)")


def main():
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
    p.add_argument("--mass-ti-points", type=int, default=0,
                   help="independent mass-integration points for the first H in each phase (default: off)")
    p.add_argument("--run-dir", type=Path, help="reuse the prepared liquid and resume phase sampling and FEP analysis")
    p.add_argument("--checkpoint-interval", type=int, default=0, help="save active sampling every N steps")
    args = p.parse_args()
    if args.mass_ti_points < 0:
        p.error("--mass-ti-points must be nonnegative")
    if args.mass_ti_points and args.fourth_order:
        p.error("the mass integration reference uses the primitive action; compare it with primitive FEP")
    if args.checkpoint_interval < 0 or (args.checkpoint_interval and not args.run_dir):
        p.error("--checkpoint-interval needs --run-dir and a nonnegative value")
    if args.run_dir:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.run_dir / "fractionation.lock"), timeout=0):
            run(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
