"""Run one trusted PLUMED angle wall in classical MD and on ring-polymer centroids, each with its own records."""

from pathlib import Path

from ase.build import molecule

from _common import load_model, parser
from turbomace.md import MD, NVT, Langevin
from turbomace.pimd import PlumedBias, pimd, read_colvar


def main():
    p = parser(__doc__, steps=100)
    p.add_argument("--run-dir", type=Path, required=True, help="a new directory for this run")
    p.add_argument("--backend", choices=["python", "native", "auto"], default="python",
                   help="PLUMED's Python binding, or the optional C++ context (build_tools/README.md)")
    args = p.parse_args()
    model = load_model(args)
    atoms = molecule("H2O")
    args.run_dir.mkdir(parents=True)
    for name in ("classical", "centroid"):
        folder = args.run_dir.resolve() / name
        folder.mkdir()
        dat = folder / "plumed.dat"
        dat.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
angle: ANGLE ATOMS=2,1,3 NOPBC
wall: UPPER_WALLS ARG=angle AT=1.8 KAPPA=2.0
PRINT ARG=angle,wall.bias FILE={folder}/COLVAR STRIDE=1
""")
        bias = PlumedBias(dat, policy="passthrough", backend=args.backend)
        if name == "classical":
            result = MD(model, ensemble=NVT(Langevin()), timestep=0.25).run(
                atoms, temperature=300, steps=args.steps, bias=bias)
        else:
            result = pimd(atoms, model, beads=4, temperature=300, timestep=0.25, steps=args.steps, bias=bias)
        if result.failed:
            raise RuntimeError(f"{name} stopped early: {result.failed}")
        rows = read_colvar(folder / "COLVAR")
        print(f"{name}: {len(rows['time'])} records with the {args.backend} backend; final angle "
              f"{rows['angle'][-1]:.5f} rad, largest wall bias {max(rows['wall.bias']):.5f} eV")


if __name__ == "__main__":
    main()
