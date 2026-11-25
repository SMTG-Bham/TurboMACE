"""Hydrogen on a Cu(100) slab with its bottom layers fixed (#527): path-integral MD with fixed atoms.

The two bottom layers are fixed with ASE's ``FixAtoms``: every bead of a fixed atom stays at its input position. The
run reports the adsorbed hydrogen's quantum kinetic energy against the classical ``3 kB T/2``, split into the parts
parallel and perpendicular to the surface (``kinetic_cv_tensors``), its bead spread, and checks that the fixed atoms
never moved and how closely a run interrupted halfway and restarted from its checkpoint follows the uninterrupted
one (bit for bit without neighbour lists; with a trained model the lists are rebuilt at the restart, so it agrees to
rounding, which then grows as the trajectory diverges).

    python examples/pimd/slab_hydrogen.py --model ~/.cache/mace/MACE-MP-0_medium.tmace
    python examples/pimd/slab_hydrogen.py --synthetic      # a random model: checks the workflow only
"""

import argparse
import os
import tempfile
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path.home() / ".cache" / "mace" / "MACE-MP-0_medium.tmace"


def slab(size=3, layers=4, fixed_layers=2):
    from ase.build import add_adsorbate, fcc100
    from ase.constraints import FixAtoms

    s = fcc100("Cu", size=(size, size, layers), vacuum=8.0)
    add_adsorbate(s, "H", 1.0, "hollow")
    s.pbc = True  # fully periodic, with vacuum along z
    s.set_constraint(FixAtoms(mask=s.get_tags() > layers - fixed_layers))  # tags count layers from the top
    return s


def load_model(args):
    import torch

    import turbomace

    device = args.device or ("cuda" if torch.cuda.is_available() and turbomace._core.has_cuda else "cpu")
    if args.synthetic:
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        from turbomace._testing import make_model
        from turbomace.export.mace_export import export_model

        return turbomace.load(export_model(make_model(seed=1, zs=(1, 29), r_max=4.5, num_interactions=2)),
                              device=device, precision=args.precision)
    if not Path(args.model).exists():
        raise SystemExit(f"model {args.model} not found: export MACE-MP-0 with turbomace-export, pass --model, or run "
                         "with --synthetic")
    return turbomace.load(args.model, device=device, precision=args.precision)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="a .tmace model of Cu and H (default: MACE-MP-0)")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda when available)")
    p.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    p.add_argument("--synthetic", action="store_true", help="a small random model instead (needs mace-torch)")
    p.add_argument("--beads", type=int, default=16)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--timestep", type=float, default=0.25, help="fs")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--size", type=int, default=3, help="surface cell (size x size atoms per layer)")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--run-dir", default=None, help="checkpoint directory (default: a temporary one)")
    args = p.parse_args()

    from turbomace import units
    from turbomace.pimd import PILE, pimd

    model = load_model(args)
    atoms = slab(args.size, args.layers)
    mask = np.zeros(len(atoms), dtype=bool)
    mask[atoms.constraints[0].get_indices()] = True
    h = len(atoms) - 1
    kw = dict(beads=args.beads, temperature=args.temperature, timestep=args.timestep, seed=1, init="free",
              thermostat=PILE(tau=100.0), log_interval=20, trajectory_interval=10, kinetic_cv_tensors=True)
    print(f"{len(atoms)} atoms ({mask.sum()} fixed), P = {args.beads}, {args.temperature} K, {args.steps} steps of "
          f"{args.timestep} fs on {model.device}")

    t0 = time.perf_counter()
    whole = pimd(atoms.copy(), model, steps=args.steps, **kw)
    wall = time.perf_counter() - t0
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(args.run_dir or tmp) / "slab"
        pimd(atoms.copy(), model, steps=args.steps // 2, checkpoint_dir=d, checkpoint_interval=args.steps // 4, **kw)
        again = pimd(atoms.copy(), model, steps=args.steps, checkpoint_dir=d, **kw)
    dq = float(np.abs(again.beads - whole.beads).max())
    dk = float(np.abs(again.log["kinetic_cv"] - whole.log["kinetic_cv"]).max())
    still = np.array_equal(whole.beads[:, mask], np.broadcast_to(atoms.positions[mask], whole.beads[:, mask].shape))

    keep = whole.trajectory_steps * args.timestep >= min(500.0, 0.25 * args.steps * args.timestep)
    kt = units.kB * args.temperature
    t = whole.kinetic_cv_tensors[keep, h]
    k_par, k_perp = 0.5 * (t[:, 0, 0] + t[:, 1, 1]).mean(), t[:, 2, 2].mean()
    print(f"wall time {wall:.1f} s ({1e3 * wall / args.steps:.1f} ms/step)")
    print(f"H kinetic energy {whole.kinetic_cv_atoms[keep, h].mean() * 1e3:.1f} meV (classical "
          f"{1.5e3 * kt:.1f}): per parallel axis {k_par * 1e3:.1f}, perpendicular {k_perp * 1e3:.1f} "
          f"(classical {0.5e3 * kt:.1f} each)")
    print(f"H radius of gyration {whole.rgyr[keep, h].mean():.3f} A; fixed atoms' spread "
          f"{whole.rgyr[:, mask].max():.1e} A")
    print(f"fixed atoms never moved: {still}")
    print(f"restart halfway against the uninterrupted run: largest bead difference {dq:.1e} A, largest kinetic_cv "
          f"difference {dk:.1e} eV")


if __name__ == "__main__":
    main()
