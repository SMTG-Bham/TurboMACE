from ase.build import bulk

import turbomace as tm
from turbomace.phonons import Phonons
from turbomace.relax import ExpCell, Relaxation

model = tm.load("copper.tmace", device="cpu")
crystal = bulk("Cu", "fcc", a=3.6)
relaxed = Relaxation(model, cell=ExpCell(hydrostatic_strain=True)).run(crystal, fmax=0.001)
if relaxed.failed or not relaxed.converged:
    raise RuntimeError("Copper cell relaxation did not converge")

phonons = Phonons(model, supercell=(3, 3, 3), delta=0.01).run(relaxed.atoms)
if phonons.failed:
    raise RuntimeError(phonons.error)
path = relaxed.atoms.cell.bandpath("GXWKG", npoints=100)
bands = phonons.get_band_structure(path)
bands.plot(emin=-0.002, emax=1.1 * bands.energies.max(),
           ylabel="Phonon energy (eV)", filename="copper-phonons.png")
