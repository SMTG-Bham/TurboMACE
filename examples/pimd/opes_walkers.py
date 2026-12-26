"""Share a PLUMED OPES or metadynamics bias on the water bending angle across MPI ranks."""

from pathlib import Path

from ase.build import molecule
from mpi4py import MPI

from _common import load_model, parser
from turbomace.pimd import PlumedBias, PlumedReplicas


HISTORIES = {
    "opes": "OPES_METAD ARG=angle SIGMA=0.05 PACE=5 BARRIER=0.1 WALKERS_MPI FILE={folder}/KERNELS",
    "metad": "METAD ARG=angle SIGMA=0.05 PACE=5 HEIGHT=0.005 BIASFACTOR=4 WALKERS_MPI FILE={folder}/HILLS",
}


def main():
    p = parser(__doc__, steps=100)
    p.add_argument("--bias", choices=HISTORIES, default="opes", help="metad needs no OPES module")
    p.add_argument("--run-dir", type=Path, required=True, help="new shared directory without spaces")
    p.add_argument("--beads", type=int, default=8)
    args = p.parse_args()
    comm = MPI.COMM_WORLD
    group = PlumedReplicas(comm)
    folder = args.run_dir.resolve()
    if comm.rank == 0:
        folder.mkdir(parents=True)
        (folder / "plumed.dat").write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
angle: ANGLE ATOMS=2,1,3 NOPBC
history: {HISTORIES[args.bias].format(folder=folder)}
PRINT ARG=angle,history.bias FILE={folder}/COLVAR STRIDE=1
""")
    comm.Barrier()
    atoms = molecule("H2O")
    atoms.set_angle(1, 0, 2, 100 + 10 * comm.rank / (comm.size - 1))
    bias = PlumedBias(folder / "plumed.dat", policy="passthrough")
    result = group.run(atoms, load_model(args), bias=bias, beads=args.beads, temperature=300,
                       timestep=0.25, steps=args.steps, seed=23, log_interval=1)
    print(f"Walker {comm.rank} finished step {result.steps} with bias {result.log['bias'][-1]:.6g} eV")


if __name__ == "__main__":
    main()
