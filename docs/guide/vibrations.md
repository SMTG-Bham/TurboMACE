# Vibrations, phonons and thermochemistry

Use `Vibrations` for the normal modes of a molecule or a selected group of atoms: the independent vibrational motions and their frequencies. Use `Phonons` for the vibrations of a periodic crystal as a function of wavevector. Both build force constants from the forces on slightly displaced copies of the structure, so start from a structure relaxed with the same model.

## Molecular vibrations

```python
from ase.io import read
import turbomace as tm
from turbomace.vibrations import Vibrations

model = tm.load("model.tmace", device="cuda", precision="fp64")
water = read("water-relaxed.xyz")
vib = Vibrations(model, delta=0.01, nfree=2).run(water)
if vib.failed:
    raise RuntimeError(vib.error)
print(vib.get_frequencies())  # cm⁻¹; unstable modes are imaginary
```

`delta` is the displacement in Å. The default two-point stencil (`nfree=2`) displaces each coordinate in both directions; set `nfree=4` for a four-point stencil. Compare more than one displacement when small or imaginary modes affect the interpretation. Masses set on the input structure, such as isotopes, enter the normal modes.

`vib.get_energies()` returns the mode energies in eV and `vib.get_modes()` the Cartesian displacements. `vib.to_ase()` returns an ASE `VibrationsData` for further analysis. Pass a list of structures to `run` to evaluate them together; it returns one result per input. Pass `checkpoint_dir=` to `run` to keep completed force evaluations and resume an interrupted calculation.

For soft modes, also compare with a model loaded in fp64 with `radial="exact"` on CPU or CUDA. The spline force tolerance alone does not bound the error in its derivative.

For an adsorbate, pass `indices=[...]` to `run` to displace only those atoms and keep the rest of the system fixed. Without indices, atoms fixed with ASE `FixAtoms` are excluded, and `FixCartesian`, `FixedLine` and `FixedPlane` restrict displacements to the free directions. Other constraints raise an error. Model inputs such as charge, spin and per-atom features are read from the structure as for single-point calculations.

For infrared intensities, use `vib.get_ir_intensities(becs, units="km/mol")` with Born effective charges from the same model and geometry, in input atom order. See [field response](polar.md#measure-field-response) for its tensor convention.

## Periodic phonons

For a complete example that builds its own crystal and saves the dispersion plot, follow [Plot the phonon bands of copper](../tutorials/copper-phonons.md).

```python
from ase.io import read
import turbomace as tm
from turbomace.phonons import Phonons

model = tm.load("model.tmace", device="cuda", precision="fp64")
crystal = read("crystal-relaxed.extxyz")
calc = Phonons(model, supercell=(3, 3, 3), delta=0.01)
phonons = calc.run(crystal, checkpoint_dir="phonon-checkpoint")
if phonons.failed:
    raise RuntimeError(phonons.error)
bands = phonons.get_band_structure(crystal.cell.bandpath(npoints=100))
dos = phonons.get_dos(kpts=(12, 12, 12))
```

`supercell` gives the number of repeats along each lattice vector. `bands` is an ASE band structure with energies in eV. `dos` is the phonon density of states (DOS), the number of modes per energy, sampled on a 12 × 12 × 12 wavevector grid; its weights sum to three times the number of atoms in the input cell.

Phonons require full periodicity, three positive repeats and unconstrained atoms. Increase the supercell until the branches of interest converge, then check the DOS sampling grid. Repeating the call with compatible input and settings reuses completed displacements from the checkpoint. `max_batch` limits the number of displaced structures evaluated together. `phonons.get_force_constants()` returns the real-space force constants in eV/Å².

In a polar insulator, long-range dipole interactions split longitudinal and transverse optical modes near Γ, the zero-wavevector point. To include this, supply Born effective charges and a clamped-ion relative permittivity as `becs=...` and `dielectric=...` to `get_band_structure` or `get_dos`. For the directional limit at Γ itself, call `phonons.gamma_limit(q_cart, becs=..., dielectric=...)` with a Cartesian direction `q_cart`. The cell must be neutral, and the force constants must represent the short-circuit limit. See [Run a MACE-POLAR model](polar.md) for the response conventions.

## ASE thermochemistry

For the relaxed nonlinear water molecule above, ASE combines the normal modes with translation and rotation to obtain the ideal-gas Gibbs energy in eV.

```python
from ase.thermochemistry import IdealGasThermo

gas = IdealGasThermo(
    vib_energies=vib.get_energies(), potentialenergy=vib.energy, atoms=vib.atoms,
    geometry="nonlinear", symmetrynumber=2, spin=0,
)
print(gas.get_gibbs_energy(temperature=298.15, pressure=101325))  # K, Pa
```

Use the geometry, symmetry number and spin of your molecule. For a localised periodic crystal, [Crystal free energies](crystal-free-energy.md) shows how to build a harmonic reference. The [vibrations API](../reference/modules/vibrations.rst) and [phonons API](../reference/modules/phonons.rst) list every option. For anharmonic phonons and free energies of a crystal at finite temperature, see the [SSCHA API](../reference/modules/sscha.rst).
