"""mkdata.py N OUT -- the SrTiO3 cell of cpu_case_bench (5 n^3 atoms, a = 3.905 A, rattled 0.02 A, seed 1) as a
LAMMPS data file, atom types O Ti Sr: the same structure the bare-engine timings use."""
import sys

sys.path.insert(0, "/rds/projects/s/scanlodo-sse-workflows/TurboMACE/scratch/2026-11/supervisor")
from ase.io import write  # noqa: E402
from cpu_case_bench import srtio3  # noqa: E402

n, out = int(sys.argv[1]), sys.argv[2]
at = srtio3(n)
at.wrap()
write(out, at, format="lammps-data", specorder=["O", "Ti", "Sr"], masses=True)
print(out, len(at))
