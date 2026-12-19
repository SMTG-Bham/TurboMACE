from ase.build import bulk
from ase.io import write

import turbomace as tm
from turbomace.md import Langevin, MD, NVT
from turbomace.relax import NoCell, Relaxation

model = tm.load("copper.tmace", device="cpu")
lattice_constants = (3.5, 3.6, 3.7)  # Å
cells = []
for a in lattice_constants:
    atoms = bulk("Cu", "fcc", a=a, cubic=True) * (2, 2, 2)
    atoms.rattle(stdev=0.02, seed=7)
    cells.append(atoms)

relaxed = Relaxation(model, cell=NoCell()).run(cells, fmax=0.02)
for a, result in zip(lattice_constants, relaxed):
    print(f"a = {a:.1f} Å  converged = {result.converged}  steps = {result.steps}")
    if result.failed or not result.converged:
        raise RuntimeError(f"Relaxation stopped for a = {a:.1f} Å")

driver = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, seed=7)
run = driver.run(relaxed[1].atoms, temperature=300, steps=200)
if run.failed:
    raise RuntimeError(f"MD stopped at step {run.steps}")
write("copper-endpoint.extxyz", run.atoms)
