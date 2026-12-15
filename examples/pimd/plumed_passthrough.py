"""Run one trusted PLUMED angle restraint in classical MD and on ring-polymer centroids."""

from pathlib import Path

from ase.build import molecule

from _common import load_model, parser
from turbomace.md import MD, NVT, Langevin, PlumedBias
from turbomace.pimd import pimd, read_colvar


def main():
    p = parser(__doc__, steps=100)
    p.add_argument("--run-dir", type=Path, required=True, help="a new directory for this run")
    p.add_argument("--backend", choices=["python", "native", "auto"], default="python")
    p.add_argument("--overlap", action="store_true", help="use the native CUDA overlap path")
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
        bias = PlumedBias(dat, mode="passthrough", backend=args.backend, overlap=args.overlap)
        if name == "classical":
            result = MD(model, ensemble=NVT(Langevin()), timestep=.25).run(
                atoms, temperature=300, steps=args.steps, bias=bias)
        else:
            result = pimd(atoms, model, beads=4, temperature=300, timestep=.25,
                          steps=args.steps, bias=bias)
        if result.failed:
            raise RuntimeError(f"{name} stopped after {result.steps} steps")
        rows = read_colvar(folder / "COLVAR")
        print(f"{name} wrote {len(rows)} records using {bias.backend}. "
              f"Final angle {rows['angle'][-1]:.5f} rad, bias {rows['wall.bias'][-1]:.5f} eV.")


if __name__ == "__main__":
    main()
