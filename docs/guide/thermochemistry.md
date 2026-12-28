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
