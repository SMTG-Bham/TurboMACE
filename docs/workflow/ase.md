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

## Molecular dynamics, NPT and neighbour-list reuse

`TurboMACECalculator` evaluates the model once per geometry. When the cell is periodic in all directions the stress is computed together with the forces, so a barostat that calls `get_forces()` and then `get_stress()` (ASE's NPT integrators do) does not trigger a second evaluation.

The neighbour list is built out to `r_max + skin` (`skin=0.5` Å by default) and reused across calls while no pair can have entered the cutoff, also when the cell changes. The rule is `2u + eps (r_max + skin) < skin`, with `u` the largest displacement relative to the affinely deformed reference positions and `eps` the strain since the last build (see {doc}`torchsim` for its justification). The integer periodic images are stored and the shift vectors recomputed from the current cell. Results are the same as with a fresh list up to summation order. The edges between `r_max` and `r_max + skin` cost a little engine time, so `skin=0` (a fresh list on every call) can be faster for single-point calculations and large steps. `neighbor_backend="vesin"` selects vesin instead of the native list; with the native list sped up (about 3.5 ms for 896 atoms at a 6.5 Å cutoff on one core, against about 5 ms for vesin) the two backends are now within noise of each other. `neighbor_backend="cuda"`, the default for a model loaded on the GPU, builds the list on the GPU (the arrays come back to the host for the engine); for a fresh list on 1080 atoms (SrTiO3, MACE-OMAT-0 medium, fp32, A100) the whole force-and-stress evaluation took 9.5 ms with `"cuda"`, 13.4 ms with `"native"` and 19.0 ms with `"vesin"`. In an NPT run with ASE's `NPTBerendsen` (1080 atoms, MACE-OMAT-0 medium, A100, fp32) the step went from 36.3 to 14.2 ms: the stress no longer needs its own evaluation and the list was built 3 times instead of about 67 (see `PERF_NOTES.md`). With no periodic direction the cell is ignored; with a singular cell and a periodic direction the list is rebuilt on every call.

```python
from ase import units
from ase.md.nptberendsen import NPTBerendsen
from turbomace.ase import TurboMACECalculator

atoms.calc = TurboMACECalculator(model, skin=0.5)
NPTBerendsen(atoms, timestep=1 * units.fs, temperature_K=600, pressure_au=0.0,
             taut=100 * units.fs, taup=1000 * units.fs, compressibility_au=1e-5).run(100)
print(atoms.calc.neighbors.n_builds, "neighbour-list builds")
```

## Stress

Stress is computed only when the structure is periodic in all three directions; otherwise it is not requested. ASE's `get_stress()` returns the Voigt 6-vector.

## Caching and features

ASE's own change detection compares positions, cell and numbers. TurboMACE additionally tracks the effective charge and spin features of a model that has them, and recomputes when they change, including when `atoms.info` values are mutated in place or removed. See {doc}`features`.

Neighbour lists are rebuilt on every calculation in this path; there is no Verlet-skin reuse for the ASE calculator (only the torch-sim model has a skin).

## Example

A relaxation is shown in {doc}`../examples/index`.
