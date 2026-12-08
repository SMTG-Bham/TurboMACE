# Structure relaxation

Choose whether the cell can move before starting a relaxation. `NoCell()` relaxes positions at fixed cell. The default `ExpCell()` relaxes positions and cell together and suits a fully periodic crystal.

```python
from ase.build import bulk
from ase.io import write
from turbomace.relax import ExpCell, LBFGS, Relaxation

atoms = bulk("Cu", a=3.7, cubic=True)
atoms.rattle(0.03, seed=7)
relax = Relaxation("model.tmace", optimizer=LBFGS(), cell=ExpCell())
result = relax.run(atoms, fmax=0.01, steps=500)
if result.converged:
    write("relaxed.extxyz", result.atoms)
print(result.converged, result.steps, result.energy)
```

Use a model containing copper for this example. `fmax` is the largest permitted projected atomic or cell force in eV/Å. `energy` is the final potential energy in eV. A result can reach the evaluation limit before converging. Check `failed` for numerical or memory failure, which returns the input geometry.

## Fixed or variable cell

| System | Cell filter |
| --- | --- |
| Molecule, cluster or fixed simulation box | `NoCell()` |
| Periodic crystal at 10 GPa | `ExpCell(pressure=10 * units.GPa)` with `from ase import units` |
| Periodic crystal with a fixed shape | `ExpCell(hydrostatic_strain=True)` |
| Slab periodic in x and y, vacuum along z | `ExpCell(mask=[1, 1, 0, 0, 0, 1])` |

At finite pressure the optimiser minimises enthalpy and reports the potential energy. Partial periodicity requires Cartesian-aligned open axes, zero pressure and a mask that fixes strains involving those axes. Use [Constraints and restraints](constraints.md) to hold selected atoms or internal coordinates fixed.

<a id="relax-batching"></a>

## Batching

Pass a list to relax several structures. Each result has its own convergence flag, step count and final structure. `max_atoms` limits atoms per batch and `max_systems` limits structures. As structures finish, the driver admits more work from the queue.

```python
cells = [bulk("Cu", a=a, cubic=True) for a in (3.5, 3.6, 3.7)]
results, stats = relax.run(cells, return_stats=True)
for initial, final in zip(cells, results):
    print(initial.cell.lengths(), final.atoms.cell.lengths(), final.converged)
```

The same configuration can run successive independent relaxations. For optimiser choices, cell filters and domain support, see the [relaxation API](../reference/modules/relax.rst) and [Split independent structures across GPUs](multi-gpu.md).
