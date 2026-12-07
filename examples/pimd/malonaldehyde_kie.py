"""Kinetic isotope effect of the intramolecular proton transfer in malonaldehyde (#536): PI-FEP along a collective
variable.

The transferring proton moves between the two oxygens; the reaction coordinate is the bond-distance difference
``xi = r(O1-H) - r(H-O2)`` of the centroid (``DistanceCV``), negative in the reactant enol and zero at the symmetric
barrier. ``kinetic_isotope_effect(..., cv=..., reactant="bound")`` samples the light isotope with ``xi`` held by
RATTLE on a grid from inside the reactant's wall to the barrier, and gives ``k_H / k_D`` for the transferring proton
alone (the C-H hydrogens keep their masses) from the same paths: the light profile from the mean force (blue-moon
reweighted, with the Jacobian term), the heavy one shifted by the mass-perturbation free energy at every node, and the
flux factors' ratio on the dividing surface. One bead gives the classical ratio, which is that prefactor alone.

With MACE-OFF23 small on the CPU (13 nodes x 4 replicas, 4000 steps of 0.25 fs, 300 K): the reactant has
``xi = -0.708`` A and O...O = 2.581 A, the relaxed classical barrier at ``xi = 0`` is 199 meV and the centroid
free-energy barrier of H about 100 meV. ``k_H / k_D`` was 4.79 +- 0.23 at P = 16 (10 min) and 5.64 +- 0.13 at
P = 32 (21 min), against the classical 1.39. On an A100 (``--device cuda``), seven runs at P = 32 to 256 with 4-16
replicas gave 5.27-5.72 with no trend in P: k_H / k_D = 5.5 +- 0.15 (mean and spread), converged from P = 32
(``bench/baselines/pimd-kie-malonaldehyde-a100-2026-11-28/``; P = 256 x 8 replicas took 15 min).
The errors are bootstraps over only 4 replicas per node. The grid's end at ``xi = -1.2`` A lies
3.8 kB T above the reactant minimum (2% of its density), where the isotope shift is flat, so the truncation hardly
changes the ratio.

    python examples/pimd/malonaldehyde_kie.py --model ~/.cache/mace/MACE-OFF23_small.tmace
    python examples/pimd/malonaldehyde_kie.py --synthetic --beads 4 --steps 200     # checks the workflow only

With PLUMED, ``--method umbrella`` samples harmonically restrained light-isotope windows from the
reactant wall to the dividing surface. Each centre starts at its own constrained minimum. The saved
mass perturbations give both PMFs and the bound-reactant QTST ratio through MBAR. The histogram starts
at ``--x-reactant`` and centres a bin on zero. Repeat the command with a higher total step count to
resume from the window checkpoints. Use separate directories for each bead count:

    python examples/pimd/malonaldehyde_kie.py --method umbrella --beads 64 --run-dir malon-64
    python examples/pimd/malonaldehyde_kie.py --method umbrella --beads 96 --run-dir malon-96
    python examples/pimd/malonaldehyde_kie.py --method saved-umbrella --run-dir malon-64 --discard 500 --until 1200

Vary the basin limit and bin width and check the neighbouring windows' overlap, heavy effective sample
counts and stability over independent replicas and increasing sampling times.
"""

import time
from bisect import bisect_left

import numpy as np

from _common import load_model, parser

MD = 2.01410178
#: The symmetric (C2v) barrier geometry: O1, O2, the transferring H, C1, C2, C3 and the C-H hydrogens (A).
TS = [[-1.25, 0.80, 0.0], [1.25, 0.80, 0.0], [0.0, 1.25, 0.0], [-1.20, -0.45, 0.0], [0.0, -1.15, 0.0],
      [1.20, -0.45, 0.0], [-2.15, -0.95, 0.0], [0.0, -2.23, 0.0], [2.15, -0.95, 0.0]]


def relaxed(model, xi=None, fmax=0.005):
    """Malonaldehyde relaxed by BFGS: the reactant enol (proton on O1), or with ``xi`` held at a value."""
    from ase import Atoms
    from ase.constraints import FixInternals
    from ase.optimize import BFGS

    from turbomace.ase import TurboMACECalculator

    a = Atoms("OOHCCCHHH", positions=TS)
    if xi is None:
        a.positions[2] = [-0.45, 1.30, 0.05]  # off the mirror plane, nearer O1
    else:
        a.set_constraint(FixInternals(bondcombos=[[xi, [[0, 2, 1.0], [2, 1, -1.0]]]]))
    a.calc = TurboMACECalculator(model)
    BFGS(a, logfile=None).run(fmax=fmax, steps=1000)
    e = a.get_potential_energy()
    a.set_constraint()
    a.calc = None
    return a, e


def umbrella_rate(args, model, target_masses, barrier, discard):
    from turbomace.pimd import PILE, UmbrellaWindows, umbrella

    # Distinct walker IDs give each replica its own noise stream. Keep replicas of each centre together.
    nodes = np.linspace(args.x_reactant, 0., args.points)
    starts = [relaxed(model, xi=node)[0] for node in nodes[:-1]] + [barrier]
    structures = [start.copy() for start in starts for _ in range(args.replicas)]
    centres = np.repeat(nodes, args.replicas)
    windows = UmbrellaWindows.proton_transfer(0, 2, 1, centres, args.kappa, args.run_dir, stride=args.stride)
    umbrella(structures, model, windows, beads=args.beads, temperature=args.temperature, steps=args.steps,
             timestep=args.timestep, thermostat=PILE(tau=50.), init="classical", seed=args.seed,
             isotope_masses=target_masses, checkpoint_interval=args.checkpoint_interval, max_atoms=args.max_atoms)
    report_windows(args, windows, discard)


def report_windows(args, windows, discard):
    from turbomace.pimd import umbrella_isotope_effect

    # The basin extends from x_reactant through the left half of the dividing bin.
    width = -args.x_reactant / (args.basin_bins + .5)
    edges = width * (np.arange(-args.basin_bins, 2) - .5)
    result = umbrella_isotope_effect(windows, edges, barrier=0., discard=discard, until=args.until, n_bootstrap=args.bootstrap,
                                     seed=args.seed)
    print(f"Umbrella k_QTST(H)/k_QTST(D) = {result.ratio:.3f} +/- {result.error:.3f}, "
          f"flux ratio {result.prefactor:.3f}, activation shift {1000 * result.barrier_shift:.2f} meV")
    print(f"Analysed through {result.last_time:g} fs after discarding {discard:g} fs. "
          f"Dividing bin spans {-width/2:g} to {width/2:g} A.")
    print(f"Disconnected bootstrap draws: {result.bootstrap_disconnected}/{result.bootstrap_draws}")
    # Sum each walker's overlap probabilities over all replicas of the neighbouring centre.
    centres = np.unique(windows.centres)
    overlap = [result.overlap[np.ix_(windows.centres == a, windows.centres == b)].sum(1).mean()
               for a, b in zip(centres[:-1], centres[1:])]
    print("Adjacent-centre overlap (increasing xi):", np.round(overlap, 3))
    print("   xi (A)   F_H (meV)   F_D (meV)   heavy effective samples")
    for x, h, d, ess in zip(result.grid, result.light_pmf, result.heavy_pmf, result.heavy_effective_samples):
        print(f"  {x:7.3f}   {1000*h:9.2f}   {1000*d:9.2f}   {ess:8.1f}")


def main():
    p = parser(__doc__.splitlines()[0], steps=4000)
    p.add_argument("--method", choices=["constrained", "umbrella", "saved-umbrella"], default="constrained")
    p.add_argument("--shooting-steps", type=int, default=None,
                   help="optional paired RPMD shots per barrier replica, in timesteps")
    p.add_argument("--beads", type=int, default=32)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--timestep", type=float, default=0.25, help="fs")
    p.add_argument("--points", type=int, default=13, help="grid nodes from the reactant's wall to the barrier")
    p.add_argument("--replicas", type=int, default=4, help="walkers per node")
    p.add_argument("--x-reactant", type=float, help="the grid's end inside the reactant's wall (A), default "
                   "-1.2 for sampling or the lowest recorded window centre for saved analysis")
    p.add_argument("--run-dir", default=None, help="checkpoint directory (resumes the sampling)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-atoms", type=int, help="atom budget per force microbatch")
    p.add_argument("--discard", type=float, help="equilibration time in fs (default: first quarter, up to 500 fs)")
    p.add_argument("--stride", type=int, default=10, help="steps between saved frames")
    umb = p.add_argument_group("umbrella windows")
    umb.add_argument("--kappa", type=float, default=6., help="window spring constant (eV/A^2)")
    umb.add_argument("--basin-bins", type=int, default=24, help="number of full bins before the dividing bin")
    umb.add_argument("--bootstrap", type=int, default=100, help="paired block bootstrap draws")
    umb.add_argument("--until", type=float, help="last time to include in the umbrella analysis (fs)")
    umb.add_argument("--checkpoint-interval", type=int, default=500, help="steps between window checkpoints")
    args = p.parse_args()
    if args.method != "constrained" and args.run_dir is None:
        p.error("umbrella workflows require --run-dir for the saved windows")
    if args.method != "constrained" and args.shooting_steps is not None:
        p.error("--shooting-steps requires the constrained method")
    if args.method == "saved-umbrella":
        from turbomace.pimd import UmbrellaWindows

        if args.discard is None:
            p.error("supply --discard in fs to select equilibrated saved frames")
        windows = UmbrellaWindows.load(args.run_dir)
        if args.x_reactant is None:
            args.x_reactant = windows.centres.min()
    elif args.x_reactant is None:
        args.x_reactant = -1.2
    if args.method != "constrained" and (not np.isfinite(args.x_reactant) or args.x_reactant >= 0):
        p.error("the bound reactant for the umbrella windows needs a finite negative --x-reactant")
    if args.method != "constrained" and args.bootstrap < 0:
        p.error("--bootstrap must be nonnegative")
    if args.points < 2 or args.replicas < 1 or args.basin_bins < 1 or args.stride < 1:
        p.error("use at least two nodes and positive replicas, bins and stride")
    if args.method == "saved-umbrella":
        report_windows(args, windows, args.discard)
        return
    if args.method == "constrained" and args.until is not None:
        p.error("--until selects frames in an umbrella analysis")
    if not np.isfinite(args.timestep) or args.timestep <= 0:
        p.error("--timestep must be finite and positive")
    discard = min(500., .25 * args.steps * args.timestep) if args.discard is None else args.discard
    if not 0 <= discard <= (args.steps // args.stride) * args.stride * args.timestep:
        p.error("--discard must leave at least one saved frame")
    if args.until is not None:
        if not np.isfinite(args.until) or args.until < discard:
            p.error("--until must be finite and at least --discard")
        saved_steps = range(0, args.steps + 1, args.stride)
        first = bisect_left(saved_steps, discard, key=lambda step: step * args.timestep)
        if saved_steps[first] * args.timestep > args.until:
            p.error("no saved umbrella frames in the requested time range")

    from turbomace import units
    from turbomace.pimd import PILE, DistanceCV, kinetic_isotope_effect

    model = load_model(args)
    cv = DistanceCV([(0, 2), (2, 1)], [1, -1])  # r(O1-H) - r(H-O2)
    reactant, e_r = relaxed(model)
    barrier, e_b = relaxed(model, xi=0.0)
    print(f"reactant: xi = {cv.value(reactant.positions):.3f} A, O...O = "
          f"{np.linalg.norm(reactant.positions[0] - reactant.positions[1]):.3f} A; classical barrier at xi = 0 "
          f"(relaxed): {1e3 * (e_b - e_r):.0f} meV")
    m1 = reactant.get_masses()
    m1[2] = MD  # the transferring proton only
    print(f"P = {args.beads}, {args.temperature} K, {args.points} nodes x {args.replicas} replicas, {args.steps} "
          f"steps of {args.timestep} fs on {model.device}")
    t0 = time.perf_counter()
    if args.method == "umbrella":
        umbrella_rate(args, model, m1, barrier, discard)
        print(f"wall time {time.perf_counter() - t0:.1f} s")
        return
    kw = dict(beads=args.beads, x_reactant=args.x_reactant, x_barrier=0.0, cv=cv, temperature=args.temperature,
              replicas=args.replicas, points=args.points, reactant="bound", steps=args.steps, discard=discard,
              trajectory_interval=args.stride,
              timestep=args.timestep, thermostat=PILE(tau=50.0), init="classical", seed=args.seed)
    if args.max_atoms is not None:
        kw["max_atoms"] = args.max_atoms
    r = kinetic_isotope_effect(reactant, model, m1, run_dir=args.run_dir, shooting_steps=args.shooting_steps, **kw)
    wall = time.perf_counter() - t0
    kt = units.kB * args.temperature
    print(f"wall time {wall:.0f} s")
    print(f"k_H / k_D = {r.ratio:.2f} +- {r.error:.2f} (flux factors' ratio, the classical value: "
          f"{r.prefactor:.3f})")
    print(f"centroid free-energy barrier of H: {1e3 * -r.profile.min():.0f} meV ({-r.profile.min() / kt:.1f} kB T); "
          f"F_D - F_H at the reactant minimum relative to the barrier: "
          f"{1e3 * r.delta_f_profile[np.argmin(r.profile)]:.0f} meV")
    if r.transmission is not None:
        tr = r.transmission
        print(f"At {tr.times[-1]:g} fs: kappa_H={tr.light[-1]:.3f}, kappa_D={tr.heavy[-1]:.3f}, "
              f"RPMD KIE={r.rpmd_ratio[-1]:.2f}, effective heavy samples={tr.heavy_effective_samples:.1f}")
    print("   xi (A)   F_H - F_H(barrier) (meV)   (F_D - F_H) - its barrier value (meV)")
    for x, g, d in zip(r.nodes, r.profile, r.delta_f_profile):
        print(f"  {x:7.3f}   {1e3 * g:10.1f}                {1e3 * d:10.1f}")


if __name__ == "__main__":
    main()
