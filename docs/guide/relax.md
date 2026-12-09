# Structure relaxation

Use `Relaxation` to move atoms, and optionally the cell, to the nearest energy minimum. It relaxes one structure or many structures in batched calls on the same model.

## Run a relaxation

This example relaxes a rattled copper crystal, with both the atoms and the cell free to move. The model must contain copper.

```python
import turbomace as tm
from ase.build import bulk
from ase.io import write
from turbomace.relax import ExpCell, LBFGS, Relaxation

model = tm.load("model.tmace", device="cuda", precision="fp32")
atoms = bulk("Cu", a=3.7, cubic=True)
atoms.rattle(0.03, seed=7)

relax = Relaxation(model, optimizer=LBFGS(), cell=ExpCell())
result = relax.run(atoms, fmax=0.01, steps=500)
print(result.converged, result.steps, result.energy)
if result.converged:
    write("relaxed.extxyz", result.atoms)
```

Without a GPU, load the model with `device="cpu"`. You can also pass a `.tmace` path instead of a loaded model; it is then loaded on the CPU in fp64 unless you pass `device` and `precision` to `Relaxation`.

`run` stops when the largest atomic force falls below `fmax` (eV/Å, default 0.01) and, with a variable cell, the largest cell force does too. `steps` caps the optimiser steps per structure (default 1500). The input `atoms` is not modified.

The result holds:

- `converged`: whether the force criterion was met before the step limit;
- `steps`: optimiser steps taken, each followed by one force evaluation;
- `energy`: final potential energy in eV;
- `atoms`: the final structure, with a calculator holding its energy, forces and (variable cell) stress;
- `failed`: whether the run stopped early on non-finite energies or forces, a cell volume change beyond a factor of three, or a lack of device memory. A failed result returns the input geometry.

`LBFGS()` and `ExpCell()` are the defaults, so `Relaxation(model)` behaves the same.

## Fixed or variable cell

A cell filter decides which cell degrees of freedom move. `NoCell()` relaxes positions at a fixed cell. `ExpCell()` relaxes positions and cell together and needs a structure periodic in all three directions.

| System | Cell filter |
| --- | --- |
| Molecule, cluster or fixed simulation box | `NoCell()` |
| Periodic crystal at 10 GPa | `ExpCell(pressure=10 * units.GPa)` with `from ase import units` |
| Periodic crystal with a fixed shape | `ExpCell(hydrostatic_strain=True)` |
| Periodic crystal at fixed volume | `ExpCell(constant_volume=True)` |
| Slab periodic in x and y, vacuum along z | `ExpCell(mask=[1, 1, 0, 0, 0, 1])` |

`pressure` is in eV/Å³, so multiply a value in GPa by `units.GPa`. At finite pressure the optimiser minimises the enthalpy E + pV but `result.energy` reports E. `mask` lists the strain components to relax in Voigt order (xx, yy, zz, yz, xz, xy). A slab or wire needs open axes aligned with Cartesian axes, zero pressure and a mask that fixes every strain involving an open axis.

`FrechetCell`, `UnitCell` and `StrainCell` take the same options with a different cell variable. `StrainCell` keeps fractional coordinates fixed and relaxes only the cell. Use [Constraints and restraints](constraints.md) to hold selected atoms or internal coordinates fixed.

## Choose an optimiser

Import optimisers from `turbomace.relax` and pass an instance as `optimizer`. Each takes its own parameters, for example `LBFGS(maxstep=0.1, memory=10)`, where `maxstep` is the largest step in Å.

| Optimiser | Use |
| --- | --- |
| `LBFGS()` | Default. Low memory; a good first choice. |
| `FIRE()`, `FIRE2()` | Damped dynamics; robust from a poor starting geometry. `FIRE2(abc=True)` gives ABC-FIRE. |
| `BFGS()`, `CellAwareBFGS()` | Dense Hessian per structure; suits small structures. `CellAwareBFGS` adds an elastic estimate for the cell. |
| `PreconLBFGS()`, `PreconFIRE()` | Preconditioned for large or poorly conditioned solids. |
| `LBFGSLineSearch()`, `BFGSLineSearch()`, `ConjugateGradient()` | Line-search methods. Each trial point counts as a step. |

`MDMin`, `GradientDescent`, `GPMin`, `RFO` and `TrustRegionQuasiNewton` are also available. See the [relaxation API](../reference/modules/relax.rst) for every parameter.

<a id="relax-batching"></a>

## Batching

Pass a list to relax several structures in one call. Results come back in input order, each with its own convergence flag, step count and final structure.

```python
cells = [bulk("Cu", a=a, cubic=True) for a in (3.5, 3.6, 3.7)]
results = relax.run(cells)
for initial, final in zip(cells, results):
    print(initial.cell.lengths(), final.atoms.cell.lengths(), final.converged)
```

Structures are evaluated together in batches. As structures converge, the driver adds waiting ones to the batch. On CUDA the batch size follows free device memory. To cap it, pass `max_atoms` (atoms per batch) or `max_systems` (structures per batch) to `Relaxation`. `run(..., return_stats=True)` also returns timing and batching counters.

A `Relaxation` object can be reused: each `run` starts from fresh optimiser state. To spread structures over several GPUs, see [Split independent structures across GPUs](multi-gpu.md). To relax one very large structure over several GPUs, see [Relax across GPUs](large-systems.md#relax-across-gpus).
