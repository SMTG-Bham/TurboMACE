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
P = 32 (21 min), against the classical 1.39, so it is **not converged in P** at 32 beads; P = 64 or more is needed
(not run yet). The errors are bootstraps over only 4 replicas per node. The grid's end at ``xi = -1.2`` A lies
3.8 kB T above the reactant minimum (2% of its density), where the isotope shift is flat, so the truncation hardly
changes the ratio.

    python examples/pimd/malonaldehyde_kie.py --model ~/.cache/mace/MACE-OFF23_small.tmace
    python examples/pimd/malonaldehyde_kie.py --synthetic --beads 4 --steps 200     # checks the workflow only
"""

import time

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


def main():
    p = parser(__doc__.splitlines()[0], steps=4000)
    p.add_argument("--shooting-steps", type=int, default=None,
                   help="optional paired RPMD shots per barrier replica, in timesteps")
    p.add_argument("--beads", type=int, default=32)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--timestep", type=float, default=0.25, help="fs")
    p.add_argument("--points", type=int, default=13, help="grid nodes from the reactant's wall to the barrier")
    p.add_argument("--replicas", type=int, default=4, help="walkers per node")
    p.add_argument("--x-reactant", type=float, default=-1.2, help="the grid's end inside the reactant's wall (A)")
    p.add_argument("--run-dir", default=None, help="checkpoint directory (resumes the sampling)")
    args = p.parse_args()

    from turbomace import units
    from turbomace.pimd import PILE, DistanceCV, kinetic_isotope_effect

    model = load_model(args)
    cv = DistanceCV([(0, 2), (2, 1)], [1, -1])  # r(O1-H) - r(H-O2)
    reactant, e_r = relaxed(model)
    _, e_b = relaxed(model, xi=0.0)
    print(f"reactant: xi = {cv.value(reactant.positions):.3f} A, O...O = "
          f"{np.linalg.norm(reactant.positions[0] - reactant.positions[1]):.3f} A; classical barrier at xi = 0 "
          f"(relaxed): {1e3 * (e_b - e_r):.0f} meV")
    m1 = reactant.get_masses()
    m1[2] = MD  # the transferring proton only
    kw = dict(beads=args.beads, x_reactant=args.x_reactant, x_barrier=0.0, cv=cv, temperature=args.temperature,
              replicas=args.replicas, points=args.points, reactant="bound", steps=args.steps,
              discard=min(500.0, 0.25 * args.steps * args.timestep), trajectory_interval=10,
              timestep=args.timestep, thermostat=PILE(tau=50.0), init="classical", seed=1)
    print(f"P = {args.beads}, {args.temperature} K, {args.points} nodes x {args.replicas} replicas, {args.steps} "
          f"steps of {args.timestep} fs on {model.device}")
    t0 = time.perf_counter()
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
