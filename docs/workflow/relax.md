# Structure relaxation

`turbomace.relax.relax` relaxes many structures at once on the model's device, with or without the cell. It drives the engine directly, without torch-sim or ASE, and needs torch. The optimiser and the cell treatment are objects configured with their own arguments.

```python
import turbomace as tm
from turbomace.relax import relax, LBFGS, FIRE, ExpCell, NoCell

model = tm.load("model.tmace", device="cuda", precision="fp32")
results = relax(structures, model, optimizer=LBFGS(), cell=ExpCell(), fmax=0.01)       # variable cell
results = relax(molecules, model, optimizer=FIRE(maxstep=0.1), cell=NoCell())          # positions only
results = relax(structures, model, cell=ExpCell(pressure=0.01, hydrostatic_strain=True))
for r in results:
    print(r.converged, r.steps, r.energy, r.atoms.get_forces().shape)
```

Each result holds the final `ase.Atoms`, with a `SinglePointCalculator` that stores the final energy, forces and stress (variable cell). It also has `energy`, `converged`, `failed` and `steps`. Results come back in input order; a single `ase.Atoms` (instead of a list) gives a single result.

## Options

| Argument | Default | Meaning |
| --- | --- | --- |
| `optimizer` | `LBFGS()` | `FIRE(...)`, `FIRE2(...)`, `FIRE2(abc=True)` (ABC-FIRE), `LBFGS(...)`, `BFGS(...)` or `CellAwareBFGS(...)` (see below). The object is not changed by a run |
| `cell` | `ExpCell()` | `NoCell()` relaxes positions at a fixed cell (molecules and slabs; no stress computation). `ExpCell(pressure, mask, hydrostatic_strain, constant_volume)` relaxes the cell too and needs all three directions periodic (see below) |
| `fmax` | `0.01` | Convergence threshold (eV/Å): the largest atomic force and, for a variable cell, the largest row of the cell force |
| `steps` | `1500` | Maximum optimiser steps per structure |
| `skin` | `0.5` | Verlet skin (Å) of the neighbour list |
| `max_atoms` | auto | Atom budget of a batch. On CUDA it is estimated from free device memory and halved after an out-of-memory error; on the CPU it is 4096 |
| `max_systems` | unlimited | Cap on the structures in a batch |
| `batching` | `"auto"` | `"auto"` batches whatever fits `max_atoms` together; a structure runs alone when nothing else fits next to it (see the cost model below). `"batched"` ignores `serial_atoms`; `"serial"` relaxes one structure at a time |
| `serial_atoms` | none | With `"auto"`, relax structures of at least this many atoms on their own (opt-in) |
| `refill` | `"auto"` | When finished structures are replaced by queued ones (see below): `"auto"`, `"eager"` or a live-atom fraction |
| `return_stats` | `False` | Also return counters: steps, rebuilds, refills, host syncs, wall time |
| `domains` | `None` | Relax one structure over many GPUs (see below): `"auto"`, `(px, py, pz)` or a `turbomace.dd.Grid` |
| `gather` | `"auto"` | With `domains`: gather the final structure on every rank (`"auto"`: up to 20 million atoms) |

Batch limits (`max_atoms`, `max_systems`, `serial_atoms`) must be positive integers
or `None`. `fmax` must be positive and finite and `steps` a positive integer. Invalid
controls raise `ValueError` before relaxation starts; the optimiser and cell classes check
their arguments when constructed (and `ExpCell` a finite `pressure`). An optimiser given as
a string, `relax_cell`, `pressure` and `optimizer_kwargs` (the API before #48) are rejected.

## Optimisers

All six optimisers run batched on the device, with float64 state. Each structure has its own step size, history and convergence flag. The defaults are the published ones and match ASE's documented defaults. The constructors check their arguments (positive, finite; fractions in (0, 1]; integer counts), every object has a `repr` that is its constructor call, and `to_dict()` / `Optimizer.from_dict` round-trip it. A run uses a copy, so one object can drive several runs (for example `MultiGPU.relax`'s threads).

- **FIRE** (`FIRE(dt=0.1, maxstep=0.2, dtmax=1.0, n_min=5, finc=1.1, fdec=0.5, astart=0.1, fa=0.99)`): Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006), as Algorithm 1 of Guénolé et al. (2020): the velocity is mixed at the start of a downhill step, then a semi-implicit Euler step, with the step capped at `maxstep` Å per structure. The time step grows once the count of downhill steps, the current one included, exceeds `n_min` (Algorithm 1, lines 9-13; before #45 the current step was not counted, so growth started one step later).
- **FIRE 2.0** (`FIRE2(dt=0.1, maxstep=0.2, dtmax=1.0, dtmin=2e-3, n_min=20, finc=1.1, fdec=0.5, astart=0.25, fa=0.99, abc=False, initial_delay=True)`): Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020), Algorithm 2 with the semi-implicit Euler integrator (Algorithm 4: mixing after the velocity update). The defaults are the paper's Table 1 with `dt` 0.1 (`dtmax` 10 `dt`, `dtmin` 0.02 `dt`, `n_min` = `N_delay` 20, `astart` 0.25). An uphill step moves back half a step (bounded by the step actually taken) and cuts `dt` only if `dt * fdec >= dtmin` (lines 23-25); with `initial_delay` (the paper's `initialdelay`) neither `dt` nor the mixing is reset during the first `n_min` iterations (line 22). The first iteration starts from rest (`P = 0`), so without `initial_delay` it already cuts `dt`, as in the paper. Both rules were added in #45 (before, `dt` was clamped at `dtmin` and reset from the first step). The paper's stop after 2000 consecutive uphill steps (`vdfmax`) is not implemented: `steps` bounds a run.
- **ABC-FIRE** (`FIRE2(abc=True)`): Echeverri Restrepo and Andric, Comput. Mater. Sci. 218, 111978 (2023). FIRE 2.0 (with the same Table 1 rules) plus bias-corrected mixing and a velocity cap per component.
- **L-BFGS** (`LBFGS(maxstep=0.2, memory=20, alpha=70)`): Nocedal and Wright, *Numerical Optimization*, Algorithm 7.4. `memory` stored pairs, scaled initial Hessian. The longest row of a step is capped at `maxstep` Å.
- **BFGS** (`BFGS(maxstep=0.2, alpha=70)`): the inverse-Hessian update (Nocedal and Wright, eq. 6.17). Initial Hessian 70 eV/Å² as in ASE. A pair with non-positive curvature is skipped. It stores a dense matrix per structure, so batches of large cells are limited by a 2 GiB budget.
- **CellAwareBFGS** (`CellAwareBFGS(maxstep=0.2, alpha=70, bulk_modulus=145, poisson_ratio=0.3)`): BFGS whose initial Hessian has a linear-elastic block for the cell rows, for variable-cell relaxation (see below). The idea and the defaults follow the public documentation of ASE's `CellAwareBFGS`; there is no paper. At a fixed cell it is `BFGS`.

| Parameter | Default | Unit | Meaning |
| --- | --- | --- | --- |
| `maxstep` | 0.2 | Å | Longest row step (for the cell rows, of the cell variable) |
| `alpha` | 70 | eV/Å² | Initial Hessian of the atom rows, as `BFGS` |
| `bulk_modulus` | 145 | GPa | Bulk modulus `K` of the prior; the right order is enough (Lennard-Jones argon about 3, oxides 100-250) |
| `poisson_ratio` | 0.3 | — | Poisson ratio `ν` of the prior, in (-1, 0.5) |

The cell block is the small-strain Hessian of an isotropic solid: with the Lamé constants `λ = 3Kν/(1+ν)` and `μ = 3K(1−2ν)/(2(1+ν))` (Landau and Lifshitz, *Theory of Elasticity*, Secs. 4-5) the enthalpy of a strain `ε` is `(V0/2)(λ (tr ε)² + 2μ ε:ε)`. In the cell variable `X` of the filter that Hessian is `s (2μ I₉ + λ v vᵀ)` with `v = vec(I)` and `s` the filter's `stiffness_scale` (`V0/n²` for `ExpCell`, whose `X = n L`); the antisymmetric (rotation) part gets `2μ s`. Its inverse, by Sherman-Morrison, seeds the inverse Hessian on each structure's first step; the atom block is `I/alpha` and the blocks are uncoupled. On strained Lennard-Jones crystals with `ExpCell` and the right `K` it needs fewer steps than `BFGS` and reaches the same minimum as ASE (`tests/test_relax_cellaware.py`). With `domains=` it runs like `BFGS` (gathered rows).

## Many GPUs

`relax(structure, model, domains="auto")` (with the same `optimizer` and `cell` objects; `NoCell` and `ExpCell`) relaxes one large structure over the ranks of a `torch.distributed`
job with `turbomace.dd` (one GPU per rank, the model on it; every rank calls it with the same arguments), at a
fixed or variable cell. Each rank's atoms are the optimiser's rows (positions in the starting frame) and the three
cell rows of a variable cell live on rank 0; the optimisers run unchanged with their per-structure sums and
maxima reduced over the ranks, so every rank takes the same decisions, and atoms that move to another domain take
their optimiser state (FIRE velocities, L-BFGS history) along. The grid's cell follows the relaxed cell. BFGS
gathers its rows on every rank (atom-id order) and uses rank 0's step, within the same 2 GiB dense-matrix budget as
on one GPU (about 5,000 atoms). `balance=True` balances the domains by neighbour counts first. The result is the
single-GPU one to rounding (`tests/test_md_domains.py`: eight ranks against one GPU). L-BFGS is sensitive to
rounding on rough energy surfaces: on the synthetic test model a 1e-12 Å change of the start already grows to
3e-7 Å after 40 steps on one GPU.

## Variable cell

The cell filter owns the cell degrees of freedom, their gradient and the external pressure. `NoCell()` keeps the
cell. `ExpCell(pressure=0.0, mask=None, hydrostatic_strain=False, constant_volume=False)` relaxes it through its
log-strain `L`, minimising the enthalpy `E + pV` (`pressure` in eV/Å³; the reported energy is `E`). Because the
volume is `V0 exp(tr L)`, the constraints are exact projections of the cell gradient and step: `hydrostatic_strain`
keeps `L` a multiple of the identity (the shape is kept), `constant_volume` keeps `tr L = 0`, and `mask` (six
Voigt flags `xx, yy, zz, yz, xz, xy` or a symmetric 3x3) relaxes only the chosen strain components. Further filters
(unit-cell, strain, Fréchet) subclass `turbomace.relax.CellFilter`; a filter with a cell variable also gives
`stiffness_scale(ref_cell, n_atoms)`, the factor between a stiffness tensor (eV/Å³) and the Hessian in its cell
variable, which `CellAwareBFGS` reads from the optimiser `Layout` (`cell_sys`, `cell_dense`, `cell_scale`, built from host data with the layout so the prior needs no host sync; `None` at a fixed cell).

The cell is relaxed through its log-strain `L`. The deformation is `F = expm(L)`, the cell is `C0 Fᵀ` and the positions are `s Fᵀ`, where `C0` is the starting cell and `s` the positions in the starting frame. The cell gradient follows from the engine's virial and the Fréchet derivative of the matrix exponential. This is the same parametrisation as ASE's `FrechetCellFilter`, and the cell forces are divided by the number of atoms as there.

The matrix exponential uses a fixed-order series, so no step synchronises with the host to choose an order. A structure stops and is reported as `failed`, with its input geometry and a NaN energy, in three cases:

- its volume leaves 1/3 to 3 times its starting volume;
- its energy or forces become non-finite;
- (on CUDA) it does not fit in device memory on its own.

## Batching and refill

Structures wait in a queue. A batch is filled up to `max_atoms`, looking past a structure that does not fit at up to 64 smaller ones.

Each step evaluates the whole batch in one engine call. It then reads one small status tensor from the device: whether the neighbour list must be rebuilt, and how much of the batch is still live. That is the only host synchronisation of the step.

A structure that converges, fails or runs out of steps is frozen: it takes zero steps but stays in the engine graph until the next refill. A refill returns finished structures, compacts the batch and admits queued ones. It changes the graph, so it costs a neighbour-list rebuild and the engine's graph preparation, which is a host sort on CUDA. The `refill` policy decides when to pay that:

- `"auto"`:
  - refills whenever the skin forces a rebuild anyway, when the refill is free;
  - otherwise, refills once the time lost to frozen atoms since the last refill exceeds the measured cost of a refill (the median of the recent refills). This is the ski-rental rule: at most twice the cost of the best fixed choice.
- `"eager"`: refills as soon as any structure finishes.
- a number `t`: refills once fewer than `t` of the batch's atoms are live (`0.5` is PhaseFinder's rule).

The results do not depend on the policy: each structure's trajectory is the same in any batch.

### Cost model

The driver fits the wall time of a plain step (no refill, no rebuild) to `t(n) = a + b n` for a batch of `n` atoms, with exponential forgetting. `a` is the fixed part of a step: kernel launches, the optimiser and the host sync. `b` is the cost per atom. Until the batch size has varied by more than 10%, `a` is a prior (3 ms on CUDA, 1 ms on the CPU, never more than half the observed step) and `b` follows from the mean. `RelaxStats.step_overhead` and `step_time_per_atom` report the fit.

- **Refill.** Frozen atoms that queued structures could replace waste their share `t(n)/n` of every step. Frozen atoms with nothing waiting to replace them waste only `b`: removing them saves their per-atom work, but not the fixed part.
- **Serial or batched.** `k` structures in one batch cost `a + b Σnᵢ` per step, against `Σ(a + b nᵢ)` alone. Batching therefore saves `(k − 1) a` per step, and the refill rule bounds what frozen atoms cost. So `"auto"` batches whatever fits the atom budget, and a structure runs alone only when nothing else fits next to it. On an A100 with MACE-OMAT-0, batching was never slower than serial: 1.1× faster at 4096 atoms per structure, and equal from 8000 atoms, where one structure fills the budget.

## Neighbour lists

The relaxer uses TurboMACE's own lists:

- **CUDA:** the GPU cell list, {func}`turbomace.neighbors.cuda_neighbor_list`.
- **CPU:** the native list, called once per structure.

Lists are built at `r_max + skin` and reused under the same strain-aware rule as the torch-sim model (see {doc}`torchsim`). Cell steps therefore do not force rebuilds.

## Accuracy and speed

The tests in `tests/test_relax.py` check, for FIRE, FIRE 2.0, ABC-FIRE, L-BFGS and BFGS, that the relaxer reaches the same minima as ASE's optimisers with `FrechetCellFilter`. They use a smooth Lennard-Jones potential, so the minima are unique:

- **Variable cell:** at `fmax` 1e-5, energy within 1e-8 eV/atom and cell lengths within 5e-4 Å. Soft argon lets a converged cell sit anywhere within the force threshold: at `fmax` 1e-4 two correct runs still differ by up to about 2e-3 Å.
- **Fixed cell:** energy within 1e-6 eV/atom at `fmax` 1e-4, also for a cluster.

They also check that:

- the step counts follow ASE's for the same algorithm;
- returned energies, forces and stresses equal a fresh calculator's;
- the refill policies give identical results.

`python -m bench.compare_relax` compares speed and final energies against torch-sim's `optimize` with `TorchSimModel` (see {doc}`performance`).
