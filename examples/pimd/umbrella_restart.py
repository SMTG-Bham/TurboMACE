"""Proton transfer in malonaldehyde: batched PIMD umbrella windows with PLUMED, interrupted and restarted.

The coordinate is ``d(O1-H) - d(O2-H)``. Every window is one walker of a single batched run, with its own PLUMED
context and files under ``--run-dir``. The run stops halfway (as a crashed or timed-out job would) and is
continued from its checkpoint; then MBAR and WHAM reconstruct the centroid PMF with bootstrap errors and the
windows' overlap. Needs PLUMED (``build_tools/install_plumed.sh``, ``PLUMED_KERNEL``).

    python examples/pimd/umbrella_restart.py --run-dir /tmp/pt
    python examples/pimd/umbrella_restart.py --synthetic --steps 400 --run-dir /tmp/pt-check
    python examples/pimd/umbrella_restart.py --isotope --beads 64 --run-dir /tmp/pt-hd
"""

import numpy as np
from ase import Atoms

from _common import load_model, parser
from turbomace.pimd import PILE, UmbrellaWindows, umbrella, umbrella_isotope_effect, umbrella_pmf
from turbomace.relax import NoCell, Relaxation

p = parser(__doc__.splitlines()[0], steps=6000)
p.add_argument("--run-dir", required=True, help="directory of the windows, their files and checkpoints")
p.add_argument("--beads", type=int, default=16)
p.add_argument("--isotope", action="store_true", help="save D perturbations of the transferring H and analyse its QTST KIE")
args = p.parse_args()
model = load_model(args)

# cis-enol malonaldehyde, planar; atoms O1 (0), O2 (1), the transferring H (2)
mol = Atoms("OOHCCCHHH", positions=[
    [-1.27, 0.95, 0.0], [1.27, 0.95, 0.0], [0.33, 1.30, 0.0],
    [-1.22, -0.30, 0.0], [0.0, -1.00, 0.0], [1.22, -0.30, 0.0],
    [-2.15, -0.88, 0.0], [0.0, -2.08, 0.0], [2.15, -0.88, 0.0]])
mol = Relaxation(model, cell=NoCell()).run(mol, fmax=0.01, steps=500).atoms
T = 300.0
windows = UmbrellaWindows.proton_transfer(0, 2, 1, np.linspace(-0.9, 0.9, 13), kappa=6.0, run_dir=args.run_dir,
                                          stride=10)
kw = dict(beads=args.beads, temperature=T, timestep=0.25, thermostat=PILE(tau=50.0), init="free", seed=5,
          checkpoint_interval=max(1, args.steps // 10), log_interval=100)

if args.isotope:
    target = mol.get_masses()
    target[2] = 2.01410178
    kw["isotope_masses"] = target

half = umbrella(mol, model, windows, steps=args.steps // 2, **kw)          # the "interrupted" job
print(f"stopped at step {half[0].steps}; continuing from {windows.run_dir / 'checkpoint'}")
# a later job needs only the run directory: the windows, their template and the run's settings are on disk
resumed = UmbrellaWindows.load(args.run_dir)
full = umbrella(mol, model, resumed, steps=args.steps, **kw)               # resumes from the checkpoint
print(f"finished at step {full[0].steps}")

for method in ("mbar", "wham"):
    pmf = umbrella_pmf(args.run_dir, method=method, bins=np.linspace(-0.9, 0.9, 25),  # the run's temperature
                       discard=0.1 * args.steps * 0.25, n_bootstrap=100)
    print(f"\n{pmf.label} ({method}), eV:")
    for x, f, e in zip(pmf.grid, pmf.free_energy, pmf.error):
        print(f"  {x:+.3f}  {f:8.4f} +- {e:.4f}")
    print("  neighbour overlap:", np.round(np.diag(pmf.overlap, 1), 3))

if args.isotope:
    isotope = umbrella_isotope_effect(args.run_dir, bins=np.linspace(-0.9375, 0.9375, 26), barrier=0.,
                                      discard=0.1 * args.steps * 0.25)
    print(f"H/D centroid QTST rate ratio {isotope.ratio:.3f} +/- {isotope.error:.3f}")
    print(f"Bootstrap draws with disconnected windows: {isotope.bootstrap_disconnected}/{isotope.bootstrap_draws}")
    print(f"Heavy minus light activation free energy {1e3 * isotope.barrier_shift:.3f} meV")
    print("Heavy-isotope effective samples per bin", np.round(isotope.heavy_effective_samples, 1))
