# ASE calculator

`TurboMACECalculator` is an ASE calculator backed by a TurboMACE model. It provides `energy`, `free_energy`, `forces`, `stress` and `energies` (per-atom energies).

```python
import turbomace as tm
from turbomace.ase import TurboMACECalculator

model = tm.load("model.tmace", device="cuda")
calc = TurboMACECalculator(model)

atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces().shape)
print(atoms.get_stress())                 # Voigt order, eV/A^3
print(atoms.get_potential_energies())     # per-atom energies
```

## Options

The first argument is a `TurboMACE` instance or a path to a `.tmace` file. Given a path, the calculator loads the model on the CPU, using `radial` and `spline_tol`:

```python
calc = TurboMACECalculator("model.tmace", radial="exact", spline_tol=1e-7)
```

When you pass a path, `radial` and `spline_tol` configure the model that is loaded (on the CPU, in fp64). When you pass an already-loaded `TurboMACE`, leave them unset: a value that differs from how the model was loaded raises `ValueError` instead of being silently ignored, so set them in `tm.load`. To use a GPU or fp32, load the model yourself and pass it in.

## Stress

Stress is computed only when the structure is periodic in all three directions; otherwise it is not requested. ASE's `get_stress()` returns the Voigt 6-vector.

## Caching and features

ASE's own change detection compares positions, cell and numbers. TurboMACE additionally tracks the effective charge and spin features of a model that has them, and recomputes when they change, including when `atoms.info` values are mutated in place or removed. See {doc}`features`.

Neighbour lists are rebuilt on every calculation in this path; there is no Verlet-skin reuse for the ASE calculator (only the torch-sim model has a skin).

## Example

A relaxation is shown in {doc}`../examples/index`.
