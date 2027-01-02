# Structure relaxation

Use `Relaxation` to move atoms, and optionally the cell, to the nearest energy minimum. It relaxes one structure or many structures in batched calls on the same model.

To find a path between two fixed-cell minima, use a [nudged elastic band](neb.md).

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

`FrechetCell` uses the same log-strain and exact derivative as `ExpCell`. `UnitCell` uses the deformation gradient. `StrainCell` keeps fractional coordinates fixed and relaxes only the symmetric strain. Use [Constraints and restraints](constraints.md) to hold selected atoms or internal coordinates fixed.

### Scale the cell for supercells

For a crystal repeated many times, try `ExpCell(cell_factor="sqrt")`. The default multiplies
the cell variable by the number of atoms $N$. With `"sqrt"` the multiplier is $2\sqrt{N}$,
so a repeated cell has the same stiffness in the optimiser's coordinates. For example,

```python
relax = Relaxation(model, optimizer=LBFGS(maxstep=0.2),
                   cell=ExpCell(cell_factor="sqrt", max_strain=0.05))
results = relax.run(crystals, fmax=0.01)
```

The longest proposed atomic row is limited to 0.2 Å and the longest log-strain row to 0.05.
L-BFGS shortens the whole step when either limit would be exceeded. Optimisers that limit
a total norm, such as FIRE, include both kinds of rows in that norm. Trust regions and
constraints can further change the step.

All four variable-cell filters accept these options. For `"sqrt"`, the cell part of the
stopping test still compares the cell gradient divided by $N$ with `fmax`. The strain limit
defaults to 0.05 in this mode. Leaving both options unset preserves the original path.
A different path can reach a different local minimum, so compare final energies and stresses.

## Relax a small mobile region

For a vacancy or a slab, use `NoCell()` and `FixAtoms` to keep the surroundings fixed.
On CUDA, eligible fp64 MP-0 and MPA-0 relaxations automatically restrict later evaluations
to the mobile atoms and the neighbours needed to calculate their forces.

```python
import numpy as np
import turbomace as tm
from ase.build import bulk
from turbomace.relax import FixAtoms, NoCell, Relaxation

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 16
center = np.diag(atoms.cell) / 2
del atoms[np.linalg.norm(atoms.positions - center, axis=1).argmin()]
mobile = np.linalg.norm(atoms.positions - center, axis=1) < 4.0
model = tm.load("mp0.tmace", device="cuda", precision="fp64")
run = Relaxation(model, cell=NoCell(), constraints=[FixAtoms(mask=~mobile)])
result, stats = run.run(atoms, fmax=0.01, return_stats=True)
print(result.energy, stats.local_steps, stats.local_rebuilds)
```

At each neighbour-list rebuild the driver evaluates the full structure. It keeps the
energy of the fixed surroundings as a constant for that list. Between rebuilds it
updates site energies within two neighbour hops of a mobile atom, with up to two
more hops of context. The reported energy covers the whole system. As in ordinary
constrained relaxation, the saved forces on fixed atoms are zero. Call
`model.compute(result.atoms)` for unprojected forces.

`stats.local_steps` counts evaluations on the smaller graph. `stats.local_rebuilds`
counts local graphs built on the first reuse of a neighbour list. The driver checks
each batch afresh. Multiple systems in a batch, other constraints, variable cells
and nonlocal models keep the full graph.

The automatic path considers 4,096 to 131,072 atoms (at least 8,192 for a line
search), at most one mobile atom in 16, a step limit of at least six and a skin of
at least 0.15 Å. It keeps the full graph if the patch would need more than 70% of
the atoms or half the edges. These cutoffs reflect measured setup costs and can
miss faster choices on other hardware. Use `TM_RELAX_LOCAL=0` to compare with
the full graph.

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

`GPMin` amplifies rounding. On a GPU the last bits of a sum can vary between runs, so two runs of a structure that is still far from its minimum can differ by 1 eV after 80 steps, even in fp64. Set `TM_DETERMINISTIC=1` to repeat a run exactly.

On CPU and distributed runs, `LBFGSLineSearch` skips the two loops when no system needs a new direction.
On a single accelerator it keeps the batched calculation to avoid a host wait.
`PreconLBFGS` with `Exp` skips the graph solve if every live system is probing or retrying its current line.
In a mixed batch only the systems needing new directions determine the number of conjugate gradient iterations.
The graph operations still cover the whole batch.
Tiny steps can still trigger a fresh direction. Every trial evaluates energy and forces and counts towards the step limit.

With a model on an accelerator, `Exp()` solves small batches exactly on the CPU: up to 2,048 atoms, with no structure above 1,024.
Larger batches use conjugate gradients on the device. Set `Exp(solver="cg")` or `Exp(solver="direct")` to choose one yourself.
The metric reuses reduction plans for the lifetime of the graph. CG also reuses the inverse diagonal while the stabilisation stays fixed.
On CPU the Laplacian acts on contiguous float64 vectors without allocating a vector per edge.
See the [CPU measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/precon-cpu-2026-12-30.md)
for complete relaxations and the separate cost of the solve.

RFO and trust-region relaxation automatically store the Hessian in the update basis for large CUDA batches with float64 optimiser state. The rule uses the initial batch shape. With S systems and R padded rows per system (largest atom count plus three rows when relaxing the cell), it requires R of at least 512 and S × (3R)² × 8 of at least 144 MiB. For example, eight fixed-cell structures with 512 atoms each qualify. Refills and saved states preserve the existing representation unless dense fallback is needed. This rule concerns the optimiser tensors, independently of the model feature precision.

Use `TM_RELAX_SUBSPACE=1` for the previous projected solver with dense storage, `0` for dense steps or `compact` to request compact storage even on smaller batches. The basis and projected matrix start with room for 16 directions and grow together. A system that exceeds half the padded coordinate count triggers dense reconstruction for the batch. Matrices below 48 coordinates use dense storage from the start. Refills keep the dense fallback budget, including the three cell rows of retained variable-cell systems. It covers padded Hessian matrices only. Factor in the model and temporary storage separately. Earlier dense optimiser states remain usable. Keep the same setting through a run, including restarts.

### Distributed FIRE

Set `TM_FIRE_PACKED=1` on rank zero to try one sum per ordinary FIRE step with
`domains=`. The default keeps four sums. Ranks agree on the setting once at
setup, then sum the power and squared force and velocity norms together with
their strain-scaled counterparts. This lets the optimiser cap the displacement
while storing the full velocity. Force evaluation and cell broadcasts are separate.

The packed path changes rounding in the step length. It repeats scalar reductions
for an uncertain power sign or nonfinite products. A negative strain-scaled cross
term can only shorten the step. Omitting that term gives an upper bound. If it
lies safely below the cap, the full displacement is used. Otherwise cancellation,
very small or nonfinite lengths and steps near the cap trigger a direct measurement.
These decisions involve host waits. Compare total time to the same convergence
threshold on the intended hardware before enabling it in production. Single-device
FIRE, FIRE2, ABC-FIRE and preconditioned FIRE are unaffected.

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
