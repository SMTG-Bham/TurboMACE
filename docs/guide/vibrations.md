# Vibrations, phonons and thermochemistry

Use `Vibrations` for the normal modes of a molecule or a selected group of atoms. Use `Phonons` for wavevector-dependent bands in a periodic crystal. Both drivers build force constants by displacing atoms. Start from a structure relaxed with the same model.

## Molecular vibrations

```python
from ase.io import read
from turbomace.vibrations import Vibrations

water = read("water-relaxed.xyz")
vib = Vibrations("model.tmace", delta=0.01, nfree=2).run(water)
if vib.failed:
    raise RuntimeError(vib.error)
print(vib.get_frequencies())  # cm⁻¹, imaginary frequencies for unstable modes
```

`delta` is the displacement in Å. The two-point stencil uses both signs. Set `nfree=4` for a four-point stencil. Compare more than one displacement when small or imaginary modes affect the interpretation. Input isotope masses enter the normal modes.

For soft modes, also compare with a model loaded in fp64 with `radial="exact"` on CPU or CUDA. The spline force tolerance alone does not bound the error in its derivative.

For an adsorbate, pass `indices=[...]` to `run` to keep the rest of the system fixed. Per-atom model embeddings are carried through these ASE-input calculations. Without indices, ASE fixed atoms are excluded and Cartesian, line and plane constraints restrict displacements to the free directions.

For infrared intensities, use `vib.get_ir_intensities(becs, units="km/mol")` with Born effective charges from the same model and geometry, in input atom order. See [field response](polar.md#measure-field-response) for its tensor convention.

## Periodic phonons

For a complete example that builds its own crystal and saves the dispersion plot, follow [Plot the phonon bands of copper](../tutorials/copper-phonons.md).

```python
from ase.io import read
from turbomace.phonons import Phonons

crystal = read("crystal-relaxed.extxyz")
calc = Phonons("model.tmace", supercell=(3, 3, 3), delta=0.01)
phonons = calc.run(crystal, checkpoint_dir="phonon-checkpoint")
if phonons.failed:
    raise RuntimeError(phonons.error)
bands = phonons.get_band_structure(crystal.cell.bandpath(npoints=100))
dos = phonons.get_dos(kpts=(12, 12, 12))
```

Phonons require full periodicity, three positive diagonal repeats and unconstrained atoms. Increase the supercell until the branches of interest converge, then check the DOS sampling grid. Repeating the call with compatible input and settings reuses completed displacements from the checkpoint. `max_batch` limits the number of displaced structures evaluated together.

For the directional Γ limit of a neutral insulator, supply Born effective charges and a clamped-ion relative permittivity to `phonons.gamma_limit(q_cart, becs=..., dielectric=...)`. The underlying force constants must represent the short-circuit limit. See [Run a MACE-POLAR model](polar.md) for the response conventions.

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

Use the geometry, symmetry number and spin of your molecule. For a localized periodic crystal, [Crystal free energies](crystal-free-energy.md) shows how to build a harmonic reference. The [vibrations API](../reference/modules/vibrations.rst), [phonons API](../reference/modules/phonons.rst) and [SSCHA API](../reference/modules/sscha.rst) cover spectra, nonanalytic corrections and auxiliary phonons.
