"""mkdata.py REP OUT -- SrTiO3 REP^3 x 5 atoms (a = 3.905 A) as a LAMMPS data file, types O Ti Sr (as data.sto.20)."""
import sys
from ase.spacegroup import crystal
from ase.io import write
rep, out = int(sys.argv[1]), sys.argv[2]
at = crystal(["Sr", "Ti", "O"], [(0, 0, 0), (.5, .5, .5), (.5, .5, 0)], spacegroup=221,
             cellpar=[3.905] * 3 + [90] * 3).repeat((rep, rep, rep))
write(out, at, format="lammps-data", specorder=["O", "Ti", "Sr"], masses=True)
print(out, len(at))
