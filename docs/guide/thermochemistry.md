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
temperature and mode grids into bounded arrays.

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
