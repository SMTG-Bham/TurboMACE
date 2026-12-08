# Crystal free energies

Compute the Helmholtz free energy of a localized crystal at one volume. Start with a periodic supercell relaxed on the same potential and calculate its full Cartesian Hessian. The reference needs three translational zero modes and stable internal modes. The dense Hessian uses memory proportional to the square of the atom count.

```python
from ase.io import read
import turbomace as tm
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy
from turbomace.vibrations import Vibrations

model = tm.load("model.tmace", radial="exact")
crystal = read("relaxed-supercell.extxyz")
vib = Vibrations(model).run(crystal)
if vib.failed:
    raise RuntimeError(vib.error)
reference = HarmonicCrystal.from_vibrations(vib)
result = crystal_free_energy(
    reference, model, beads=16, temperature=300, points=4, mass_points=6,
    replicas=2, run_dir="phase-I", checkpoint_interval=1000,
)
print(result.free_energy, result.error)  # eV per supercell
```

The calculation integrates from the harmonic reference to the physical potential, then adds the nuclear quantum contribution by mass integration. The error combines the sampling errors of the two stages. Check bead count, quadrature, timestep and supercell size separately. Reuse a run directory to resume the same calculation. Use a separate directory for each phase and convergence setting. Each result describes one labelled basin. Include relevant degeneracies when comparing phases. [Crystal free-energy method](https://pmc.ncbi.nlm.nih.gov/articles/PMC8832981/)

## Mapped energy and heat capacity

Reuse the harmonic reference to collect mapped estimates from a fixed-cell trajectory. Values are per supercell, in eV for energy and eV/K for heat capacity.

```python
from turbomace.pimd import pimd
from turbomace.pimd.hma import HMA

run = pimd(
    crystal, model, beads=16, temperature=300, steps=5000,
    trajectory_interval=20, hma=HMA(reference, discard=500.0),
)
print(run.hma.energy_hma.mean(), run.hma.heat_capacity_hma)
```

Use `HMA(reference, discard=500.0)` to omit the first 500 fs. `run.hma` stores the mapped analysis. The reference sites must remain meaningful throughout sampling. Diffusion or a phase transition breaks that assumption. Check the finite-difference displacement used by the heat-capacity estimator.

## Isotropic Gibbs free energy from a volume grid

For each volume, relax the internal coordinates at fixed cell shape and save the cell. Here `volume-grid.extxyz` contains the relaxed cells in increasing volume order, all with the same atoms in the same order.

```python
from turbomace.pimd.crystal import crystal_gibbs_free_energy

cells = read("volume-grid.extxyz", index=":")
spectra = Vibrations(model).run(cells)
if any(vib.failed for vib in spectra):
    raise RuntimeError("A volume-grid vibration calculation failed")
references = [HarmonicCrystal.from_vibrations(vib) for vib in spectra]
gibbs = crystal_gibbs_free_energy(
    references, model, beads=16, temperature=300, pressure=0.1,
    run_dir="phase-I-volumes", reference_volume=1.0,
)
print(gibbs.free_energy, gibbs.mean_volume)  # eV per supercell, Å³
```

Pressure is in GPa and the reference volume is in Å³. Use the same reference measure for all phases. Extend both ends of the volume grid until their weights are negligible and refine the spacing to check integration error.
