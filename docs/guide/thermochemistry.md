# Thermochemistry from vibrational modes

Use a spectrum once for a temperature sweep. No extra force or energy
evaluations are needed. The thermal functions accept scalar temperatures
and NumPy arrays in K. Energies are in eV and entropy and heat capacity
are in eV/K.

## Harmonic motion at fixed volume

A harmonic treatment suits a bound adsorbate or a group of atoms held
in place by their surroundings. Relax the geometry first. Use the same
constraints and model for the [vibration calculation](vibrations.md).

```python
import numpy as np
from ase.io import read
import turbomace as tm
from turbomace.vibrations import Vibrations

model = tm.load("model.tmace", precision="fp64")
slab = read("relaxed-slab.xyz")
vib = Vibrations(model).run(slab, indices=[len(slab) - 1])
temperatures = np.array([0., 100., 298.15, 500.])
r = vib.harmonic_thermo(temperatures)
print(r.helmholtz_energy, r.internal_energy, r.entropy, r.cv)
print(r.zero_point_energy, r.mode_weight)
```

The potential energy is that of the **whole input structure**. Only the
displaced coordinates contribute to the vibrational correction. Pass
your own mode energies to work with just the correction.

```python
from turbomace.thermochemistry import harmonic_thermo

correction = harmonic_thermo([0.035, 0.060, 0.092], 298.15)
print(correction.helmholtz_energy)
```

For a positive mode energy ε, the zero-point term is ε/2 and the thermal
part of the Helmholtz energy is kBT log(1 − exp(−ε/kBT)). At 0 K the
thermal part, entropy and heat capacity vanish. The implementation
reuses the decaying exponential across properties and splits dense
temperature and mode grids into bounded arrays. Large sweeps with
repeated temperatures share each distinct sum. For example, broadcasting
the temperatures over several pressures need not multiply the work
of summing the vibrational spectrum. Equal mode energies can also share
a sum. Neither operation rounds the inputs.

## From a saddle to a hopping rate

For a hop between two bound configurations, compute the modes of the
minimum and the [saddle](dimer.md) in one run. Use the same model, atom
order, masses, cell and free coordinates. Check both downhill paths first.
For example, for an adsorbate on a slab with the bottom layers fixed,
`minimum` and `transition` below are the stationary ASE structures.

```python
from turbomace.vibrations import Vibrations

vib = Vibrations(model, nfree=4, delta=0.004)
initial, peak = vib.run([minimum, transition])
rates = initial.harmonic_tst(peak, [100, 300, 600, 900])
print(rates.barrier, rates.zero_point_barrier, rates.free_energy_barrier)
print(rates.prefactor, rates.classical_rate, rates.rate, rates.log_rate)
```

The minimum must be stable. The saddle must have exactly one unstable
mode, which is removed from the dividing surface. Use `zero_cutoff` in
eV only after inspecting the near-zero modes. For an unconstrained
periodic system the three rigid translations should be excluded on
both sides. The number of excluded modes must match. A free molecule
also needs rotational and translational partition functions, which
this bound-coordinate rate omits.

The [Vineyard prefactor](https://doi.org/10.1016/0022-3697(57)90059-8)
is the product of ordinary frequencies at the minimum divided by the
product of stable frequencies at the saddle. `classical_rate` multiplies
this by exp(−ΔE / kBT). The harmonic transition-state `rate` uses quantised
stable oscillators and the free-energy barrier ΔF, giving
(kBT / h) exp(−ΔF / kBT). Both rates and the prefactor are in s⁻¹ and
include `multiplicity` equivalent paths, one by default. Both assume unit
transmission. Neither accounts for tunnelling or recrossing.

For existing spectra, call `harmonic_tst(minimum_modes, saddle_modes,
temperature, barrier=...)` with mode energies and a static barrier in eV.
Equal energies cancel before summation. Logarithmic rates stay usable
when the rate itself rounds to zero. Check convergence in both the
stationary-point tolerance and the displacement step.

## An isolated molecule

For an ideal gas, include translation, rotation, vibrational motion and
electronic spin. Start with the unconstrained, relaxed, isolated molecule.

```python
water = read("relaxed-water.xyz")
vib = Vibrations(model, nfree=4, delta=0.003).run(water)
print(vib.get_internal_energies())

gas = vib.ideal_gas_thermo(
    np.array([298.15, 400., 600.])[:, None],
    pressure=np.array([10000., 100000., 101325.]),
    symmetrynumber=2, spin=0,
)
print(gas.gibbs_energy, gas.enthalpy, gas.cp)
```

The rows give temperatures in K and the columns give pressures in Pa.
For a pressure sweep the driver sums the vibrational contributions once
per input temperature. Changing pressure from p to q adds kBT log(q/p)
to the Gibbs energy at fixed temperature.

The vibration method projects mass-weighted translations and rotations
out of the Hessian before diagonalising it. An imaginary internal mode
survives this projection and has a negative signed energy. A nonlinear
molecule retains 3N − 6 internal modes, a linear one 3N − 5 and an atom
none. Supply these internal energies directly to
`ideal_gas_thermo(atoms, energies, temperature, ...)` if they are already
available. A partial Hessian or an external field does not describe a
free molecule.

Check the inferred `gas.geometry` and supply the rotational symmetry
number and electronic spin S of the species. The defaults are 1 and 0.
For example, replacing one hydrogen by deuterium makes the two sites
distinct in the rotor. Update the masses and symmetry number accordingly.
The rigid-rotor approximation assumes thermally populated rotational
states. It can be poor at low temperatures or for light rotors.

## Crystal thermodynamics

For a [phonon calculation](vibrations.md#periodic-phonons), sum the raw
mode weights on a Brillouin-zone mesh. This avoids choosing a broadening
width and preserves the low-energy part of the spectrum.

```python
from turbomace.phonons import Phonons

crystal = read("relaxed-crystal.extxyz")
phonons = Phonons(model, supercell=(3, 3, 3)).run(crystal)
solid = phonons.thermochemistry(temperatures, kpts=(12, 12, 12))
print(solid.helmholtz_energy, solid.cv, solid.mode_weight)
```

The energy reference is the input cell. To work per formula unit, set
`formula_units` to the number of formula units in that cell. This divides
the static and vibrational terms together. The default is one. Check
convergence in the supercell size and the integration mesh independently.
An even mesh avoids sampling the acoustic zeros at Γ. If a mesh includes
those zeros, omitting them changes the retained weight. No other weights
are rescaled to make up the loss.

To inspect the mesh itself, use `phonons.mesh_energies(kpts=(12, 12, 12))`.
The rows follow ASE Monkhorst-Pack order. With real force constants,
opposite wave vectors have conjugate dynamical matrices and equal
frequencies. The default computes one eigenspectrum per pair. A phase
shift on the real-space blocks accounts for the offset of an even mesh
before the FFT. Several lattice sites can contribute to a single grid
point. If the estimated FFT workspace exceeds 64 MiB, the driver sums
lattice phases on smaller panels. It reuses one-dimensional phase
tables when they fit and computes all branches in each panel by matrix
multiplication. Both methods read the upper triangle of the dynamical matrix.

Select `method="ase"` to compare the full mesh against the conventional
band calculation. This path is also automatic for polar corrections and
averaged minimum images. `method="direct"` forces panels and
`method="fft"` forces the full transform regardless of workspace size.
Small numerical differences in squared frequencies are most visible
near acoustic zeros.

For a commensurate phonon result use
`result.thermochemistry(temperatures, weights=weights, potentialenergy=energy)`.
The weights are relative q-point multiplicities and `energy` is the static
energy per input cell in eV. Its default of zero gives only the vibrational
contribution. A line through the band structure generally gives a biased
estimate of the Brillouin-zone integral.

The standalone function accepts three representations.

| Input to `crystal_thermo(energies, temperatures, ...)` | Weights |
| --- | --- |
| One row per q-point, one column per branch | Equal q-point weights by default. Supply relative `weights` for a reduced mesh. |
| Flat array of discrete energies | Absolute `weights` per mode. Raw total DOS weights should sum to 3N for N atoms. |
| Strictly increasing nonnegative energy grid | `dos` in modes per eV per cell. Trapezoidal integration starts at the first retained positive sample. |

These results describe harmonic motion at fixed volume. For anharmonic
effects see [crystal free energies](crystal-free-energy.md).

## Thermal expansion from a volume series

The quasiharmonic approximation uses a new spectrum at each volume.
Supply at least four volumes of the same phase. Relax the internal
coordinates at each imposed volume. For a monatomic cubic solid there
are no internal coordinates to relax.

```python
from ase.build import bulk
from turbomace.scans import equation_of_state
from turbomace.thermochemistry import quasiharmonic_thermo

reference = bulk("Al", "fcc", a=4.04)
static = equation_of_state(model, reference, npoints=9, eps=0.08, eos="birchmurnaghan")
cells = []
for volume in static.v0 * np.linspace(0.95, 1.10, 9):
    a = reference.copy()
    factor = (volume / a.get_volume()) ** (1 / 3)
    a.set_cell(a.cell * factor, scale_atoms=True)
    cells.append(a)

spectra = Phonons(model, supercell=(11, 11, 11), delta=0.005, symmetry=True).run(cells)
series = quasiharmonic_thermo(spectra, temperatures[:, None],
                             pressure_gpa=[0., 1.], kpts=(8, 8, 8))
print(series.volume, series.thermal_expansion, series.cp)
```

Choose the supercell, range of volumes and q-point mesh by convergence
tests on the quantity of interest. A denser mesh can reveal instabilities
between previously sampled points. Investigate the affected volumes
before fitting. A stable fit at one temperature does not guarantee a
minimum inside the same range at all temperatures and pressures.

The [volume fit](scans.md) uses a common cubic basis in inverse length
or inverse length squared for all temperatures. After fitting Helmholtz
energy, the solver adds the exact PV term at the requested pressure in
GPa, positive for compression. It brackets each stable branch separately
and selects the solution with the lowest Gibbs energy inside the scan.
The isothermal bulk modulus B comes from the curvature at the minimum.
The volume derivative of entropy divided by B gives the volumetric
thermal expansion α in K⁻¹. The constant-pressure heat capacity is
Cv + TVBα². Neither derivative needs a second temperature calculation.

If you already have a series of harmonic results, use
`fit_quasiharmonic(volumes, curves, pressure_gpa=...)`. Use volumes per
formula unit with curves per formula unit. The static energy must be
included exactly once. This model assumes one phase with no explicit
temperature dependence in its mode frequencies at fixed volume.

## Check soft and unstable modes

Inspect `vib.get_energies()` before interpreting a free energy. Both
negative signed energies and imaginary frequencies indicate instabilities.
Check the relaxed forces, precision and finite displacement first.

- `zero_cutoff` omits energies of magnitude at or below the specified
  tolerance in eV. `zero_modes` reports how many. Use a tolerance
  appropriate to the numerical noise.
- The default `imaginary="raise"` rejects any remaining instability.
  Choose `imaginary="ignore"` only for a justified exclusion, for example
  a verified single reaction coordinate at a saddle. Check `imaginary_modes`.
- `raise_to` replaces lower retained energies with a fixed floor in eV for
  all properties, including zero-point energy. This changes the model.
  The result reports `raised_modes`.

See the [thermochemistry API](../reference/modules/thermochemistry.rst).
