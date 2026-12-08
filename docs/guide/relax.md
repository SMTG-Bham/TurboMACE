# Structure relaxation

`turbomace.relax.Relaxation` relaxes many structures at once on the model's device: positions only, or
positions and cell. It drives the engine directly, without ASE or torch-sim in the loop, and needs
PyTorch. On a GPU, hundreds of small structures relax in about the time one takes.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.relax import Relaxation, LBFGS, ExpCell

model = tm.load("model.tmace", device="cpu")          # "cuda" for a GPU

structures = []
for i, a0 in enumerate((3.5, 3.6, 3.7, 3.8)):
    atoms = bulk("Cu", cubic=True, a=a0) * (2, 2, 2)
    atoms.rattle(0.05, seed=i)
    structures.append(atoms)

results = Relaxation(model, optimizer=LBFGS(), cell=ExpCell()).run(structures, fmax=0.01)
for r in results:
    print(r.converged, r.steps, r.energy, r.atoms.cell.lengths())
```

`Relaxation` stores the model, optimiser, cell filter, constraints, batching and backend settings.
`run(structures, fmax=0.01, steps=1500, return_stats=False)` starts a fresh relaxation with its own
optimiser history and statistics. Reuse the configuration for independent inputs:

```python
relaxation = Relaxation(model, optimizer=LBFGS(), cell=ExpCell())
first = relaxation.run(structures, fmax=0.01)
second = relaxation.run(other_structures, fmax=0.005)
```

Configuration attributes are read-only, model paths load lazily once, and calls sharing a native
model must run sequentially. The module-level `relax()` function has been removed in this alpha
API change. Returned result types and default algorithms are unchanged.

A model given as a `.tmace` path takes the options of `turbomace.load` as keywords of the configuration: `device`,
`precision`, `radial`, `spline_tol`, `dispersion`, `elements`, `spline_mem_budget`, `num_threads` and `head` (#474, #549; CPU
fp64 by default, fp32 on Metal). With a loaded model they must match its configuration or `ValueError` is raised,
and with a `SumModel`, `Electrostatics` or `MultiGPU` any of them raises (configure the models inside instead). For example `Relaxation("model.tmace", device="cuda", precision="fp32")`.

The input structures are not modified. You get one {class}`~turbomace.relax.RelaxResult` per input,
in input order (a single `ase.Atoms` gives a single result):

| Attribute | Meaning |
| --- | --- |
| `atoms` | The relaxed structure, with a calculator holding the final energy, forces and (variable cell) stress |
| `energy` | Final energy (eV); NaN if `failed` |
| `converged` | Whether the force criterion was met |
| `steps` | Evaluations used |
| `failed` | Stopped early: non-finite energy or forces, the cell volume left 1/3 to 3 times its start, or the structure alone did not fit on the GPU. The input geometry is returned |

Save the relaxed structures with ASE, for example `ase.io.write("relaxed.extxyz", [r.atoms for r in
results])`.

## Main options

| Argument | Default | Meaning |
| --- | --- | --- |
| `optimizer` | `LBFGS()` | The optimiser object (below) |
| `cell` | `ExpCell()` | `NoCell()` keeps the cell fixed; the variable-cell filters are below |
| `fmax` | `0.01` | Convergence threshold (eV/Å): the largest atomic force and, with a variable cell, the largest cell force |
| `steps` | `1500` | Maximum evaluations per structure |
| `constraints` | `"auto"` | Constraints from each structure's `atoms.constraints`, or your own ({doc}`constraints`) |
| `skin` | `"auto"` | Verlet skin (Å) of the neighbour list: `"auto"` is 1.0 on a CUDA model when an engine call of the run has under 1024 atoms (few rebuilds; small GPU calls are not limited by their pairs) and 0.5 otherwise |

Batch controls (`max_atoms`, `max_systems`, `batching`, `refill`) are described under
{ref}`relax-batching` below. Invalid values raise `ValueError` before anything runs.

## Fixed or variable cell

Continuing the example above (`structures` are four periodic copper cells):

```python
from ase import units
from turbomace.relax import NoCell, ExpCell

fixed = Relaxation(model, cell=NoCell()).run(structures)                              # positions only
free = Relaxation(model, cell=ExpCell()).run(structures)                              # positions and cell, zero pressure
gpa10 = Relaxation(model, cell=ExpCell(pressure=10 * units.GPa)).run(structures)      # at 10 GPa (in eV/Å³)
shape = Relaxation(model, cell=ExpCell(hydrostatic_strain=True)).run(structures)      # keep the cell shape
inplane = Relaxation(model, cell=ExpCell(mask=[1, 1, 0, 0, 0, 1])).run(structures)   # only xx, yy and xy change
```

Use `NoCell()` for molecules and clusters. A variable cell minimises the enthalpy `E + pV` of a structure periodic in
all three directions; the reported energy is `E`. A slab or a wire (periodic along some axes only) can relax its
periodic cell vectors (#552): each open axis must be the Cartesian axis of the same index (the cell row along it and
the periodic rows normal to it, as ASE builds slabs), the `mask` must fix every strain component involving an open
axis, the pressure must be zero and neither `hydrostatic_strain` nor `constant_volume` may be set; anything else
raises `ValueError`. For a slab normal to z:

```python
slabs = Relaxation(model, cell=ExpCell(mask=[1, 1, 0, 0, 0, 1])).run([slab])   # xx, yy and xy relax, z stays
```

| Filter | Cell variable | Notes |
| --- | --- | --- |
| `NoCell()` | none | Positions only |
| `ExpCell(pressure, mask, hydrostatic_strain, constant_volume)` | log-strain | The default; the same as ASE's `FrechetCellFilter` |
| `FrechetCell(..., cell_factor=None)` | log-strain | `ExpCell` with a scale for the cell rows |
| `UnitCell(..., cell_factor=None)` | deformation gradient | Like ASE's `UnitCellFilter` |
| `StrainCell(..., cell_factor=None)` | symmetric strain | Atoms keep their fractional coordinates; like ASE's `StrainFilter` |

The options shared by all variable-cell filters:

| Option | Meaning |
| --- | --- |
| `pressure` | External hydrostatic pressure in **eV/Å³** (1 GPa = 0.0062415 eV/Å³) |
| `mask` | Six Voigt flags (`xx, yy, zz, yz, xz, xy`) or a symmetric 3×3: which strain components may change |
| `hydrostatic_strain` | Scale the cell uniformly (shape kept) |
| `constant_volume` | Keep the volume fixed |

Note that `pressure` here is in eV/Å³, as in ASE, while the barostats of {doc}`md` take GPa.

## Optimisers

Every optimiser is an object configured with its own arguments; the defaults are the published ones
and mostly match ASE's. The same object can be reused for several runs.

| Optimiser | Good for |
| --- | --- |
| `LBFGS(maxstep=0.2, memory=20, alpha=70)` | The default: fast and robust for most structures |
| `FIRE(...)`, `FIRE2(...)`, `FIRE2(abc=True)` (ABC-FIRE) | Rough starts and constrained systems; never takes uphill steps of a quasi-Newton method |
| `BFGS(maxstep=0.2, alpha=70)` | Small structures (it stores a dense Hessian per structure) |
| `CellAwareBFGS(..., bulk_modulus=145, poisson_ratio=0.3)` | Variable-cell BFGS with an elastic guess for the cell (bulk modulus in GPa) |
| `LBFGSLineSearch(...)`, `BFGSLineSearch(...)` | When `LBFGS` oscillates; each step satisfies the strong Wolfe conditions |
| `ConjugateGradient(...)` | Nonlinear conjugate gradients (Polak-Ribière+) with a line search |
| `MDMin(dt=0.2, maxstep=0.2)` | Quick-min damped dynamics |
| `GradientDescent(lr=0.01, cell_lr=0.1)` | A simple baseline |
| `RFO(...)`, `TrustRegionQuasiNewton(...)` | Small structures near saddle regions; dense Hessian, up to a few hundred atoms |
| `GPMin(...)`, `GPMin(update_hyperparams=True)` | Gaussian-process minimiser for small structures (tens of atoms) with expensive models; with `update_hyperparams` the kernel length scale is refitted by maximum likelihood every `update_every` (5) steps (off by default: on our test structures it did not reduce, and sometimes increased, the step count) |
| `PreconLBFGS(...)`, `PreconFIRE(...)` | Large, elongated or soft cells, slabs and defects (below) |

With fixed hyperparameters, TurboMACE and ASE 3.29 both use GPMin kernel weight 1.0 and length scale
0.4 Å. TurboMACE uses gradient noise 0.005 eV/Å. Set `GPMin(noise=0.001)` to match ASE's fixed-parameter
default. In a CPU comparison at `fmax=1e-4` eV/Å, both noise settings took 11 and 16 steps on two
strained Lennard-Jones argon cells. The 13-atom cluster took 10 steps at 0.005 and 13 at 0.001.
Both settings reached ASE GPMin's final energy within 2e-7 eV on all three structures.
With the same hyperparameters, the two surrogate models also agree on energy and gradient. They use
the largest observed energy as the prior and scale the energy noise by the kernel length scale.

`TrustRegionQuasiNewton` minimises with BFGS updates, an initial Hessian of 70 eV/Å² and a 0.2 Å trust
radius for the whole structure. ASE 3.29's `GoodOldQuasiNewton` defaults to a diagonal of 20 eV/Å²
and exposes a transition-state mode. TurboMACE's trust-region solver targets minima.

`ConjugateGradient` uses the batched strong-Wolfe line search, curvature constant
0.1 and a first step scaled by `1/alpha` (default `alpha=70`). ASE's SciPy CG
and BFGS wrappers are minimum-energy comparators for `ConjugateGradient` and
`BFGSLineSearch`. Their line searches can take different paths and step counts.

`maxstep` (Å) caps the largest atomic displacement of a step everywhere it appears. The arguments of
each class, with units and references, are in the {doc}`API reference <../reference/api>`. A line
search uses several evaluations per iteration, and `steps` counts evaluations.

`FIRE2` takes a half step back when an iteration goes uphill and evaluates the forces there before its
MD step, as the MD step of Guénolé et al.'s Algorithm 2 uses the force at the corrected positions; such an
iteration counts two steps. `FIRE2(reevaluate=False)` takes the MD step with the forces of the point
before the step back (one evaluation per iteration, the behaviour before #517). On MACE-OMAT-0 medium
relaxations (fmax 0.01 and 0.001 eV/Å) the default took 2-12% more evaluations on bulk, vacancy and slab
structures (about two uphill iterations each) and 4-20% fewer on molecules, where it halves the number of
uphill iterations; both reached the same minima. ABC-FIRE (`FIRE2(abc=True)`) defaults to
`reevaluate=False`, as LAMMPS's ABC-FIRE: with `reevaluate=True` it took 2-33% more evaluations on most of
those sets and at most 4% fewer on the others.

### Preconditioned optimisers

`PreconLBFGS` and `PreconFIRE` use the `Exp` preconditioner of Packwood et al. (*J. Chem. Phys.*
144, 164109 (2016)), built from the neighbour graph. Plain optimisers need more steps as a cell
gets longer, because long-wavelength modes are soft; the preconditioned ones need roughly the same
number for any size.

```python
from ase.build import fcc111
from turbomace.relax import Relaxation, PreconLBFGS, PreconFIRE, Exp, ExpCell, NoCell

long_cell = bulk("Cu", cubic=True) * (12, 1, 1)
long_cell.rattle(0.05, seed=0)
slab = fcc111("Cu", size=(4, 4, 6), vacuum=10.0)
slab.rattle(0.05, seed=1)

r1 = Relaxation(model, optimizer=PreconLBFGS(), cell=ExpCell()).run(long_cell)
r2 = Relaxation(model, optimizer=PreconFIRE(precon=Exp(A=3.0)), cell=NoCell()).run(slab)
print(r1.steps, r2.steps)
```

The energy scale of the preconditioner is estimated from one extra evaluation per structure. On
compact cells of a few dozen atoms the plain optimisers are as fast.

(relax-batching)=
## Batching

Structures wait in a queue and are relaxed in batches that fit an atom budget, one engine call per
step for the whole batch. When a structure converges, it is frozen and later replaced by a queued
one. The results do not depend on how structures are batched: each structure follows the same
trajectory alone or in any batch.

Runs are reproducible: the same inputs on the same device and settings give the same results bit for bit,
on CUDA too (the per-structure sums of the optimisers have a fixed order; see `TM_DET_SUM` in
{doc}`../reference/configuration`). On CUDA a structure alone and in a batch agree to rounding rather than bit for
bit (the engine and the cell algebra sum in an order that depends on the batch). `refill="auto"` decides when to
refill from a cost model (`TM_REFILL_RULE`), not from measured times, so the batches repeat as well and so does
every result on CUDA (before, a structure that never settles, such as one collapsing under the model, could end
elsewhere from run to run); `TM_REFILL_RULE=timed` restores the measured rule.

| Argument | Default | Meaning |
| --- | --- | --- |
| `max_atoms` | auto | Atoms per batch: from free GPU memory on CUDA (halved after an out-of-memory error), 4096 on the CPU |
| `max_systems` | unlimited | Structures per batch |
| `batching` | `"auto"` | `"auto"` and `"batched"` batch what fits; `"serial"` relaxes one structure at a time |
| `serial_atoms` | `None` | With `"auto"`, relax structures of at least this many atoms on their own |
| `refill` | `"auto"` | When to replace finished structures: `"auto"` (when the time lost to finished structures that stay in the batch exceeds the modelled cost of a refill; deterministic), `"eager"` (at once), or a fraction `t` (when fewer than `t` of the batch's atoms are still live) |
| `return_stats` | `False` | Also return a `RelaxStats` with steps, neighbour-list rebuilds, refills and wall time |

The defaults are the right choice nearly always. `results, stats = relaxation.run(structures, return_stats=True)`
shows what happened.

On a Metal model, a run whose engine calls hold at least 6144 atoms (192 with `BFGS` or `CellAwareBFGS`) keeps its
state (positions, cells, forces and the optimiser's state) on the GPU as float32 `mps` tensors, which the engine reads
and writes in place; smaller runs keep float64 state on the CPU. An optimiser step is many small operations (FIRE with
`ExpCell`: about 300 GPU kernels, 6 ms, against 1 ms on the CPU), so the GPU state pays off for large structures, and
early for the dense inverse Hessian of BFGS. MACE-MP-0 medium on an M1 Max, ms per step with the CPU and the GPU
state: FIRE with `ExpCell` 1728 atoms 22.4 and 26.5, 8000 atoms 99.1 and 96.9; `LBFGS` 8000 atoms 98.6 and 93.5;
`BFGS` 512 atoms 15.2 and 10.5, 1728 atoms 101.8 and 32.3. `FIRE`, `FIRE2`, `LBFGS`, `BFGS`, `MDMin`, `GradientDescent`, `CellAwareBFGS` and every cell
filter are covered; line searches, preconditioned optimisers, `GPMin`, `RFO`, `TrustRegionQuasiNewton`, constraints
and polar models keep the CPU state. Energies are summed in float64 from per-atom values. `TM_METAL_STATE=cpu` always
keeps the CPU state; `TM_METAL_STATE=mps` uses the GPU state at any size and raises `NotImplementedError` for a run it
does not cover.

## Constraints

Constraints set on the structures with ASE (`FixAtoms`, `FixCartesian`, `FixedLine`, `FixedPlane`,
`FixBondLengths`, `FixInternals`, `Hookean`, `ExternalForce`, `FixSymmetry`) are converted
automatically, or you can pass TurboMACE's own constraint objects:

```python
from turbomace.relax import FixAtoms, FixSymmetry

bottom = [a.index for a in slab if a.tag >= 5]                  # fcc111 tags layers from the top: 5 and 6 are the bottom two
r3 = Relaxation(model, cell=NoCell(), constraints=[FixAtoms(indices=bottom)]).run(slab)
r4 = Relaxation(model, cell=ExpCell(), constraints=[FixSymmetry()]).run(bulk("Cu", cubic=True, a=3.7))  # keep the space group
```

Fixed atoms do not count towards the force criterion. With a variable cell every constraint works as in ASE's cell
filters: the atoms move with the cell, and the constraints act on the rest of each step (#514; `FixBondLengths`
and `FixInternals` not with `StrainCell`). Unlike ASE, the cell force includes the virial of springs between atoms
and of `ExternalForce`. See {doc}`constraints`, "With a variable cell".

## One very large structure

`Relaxation(model, domains="auto").run(atoms)` relaxes one large periodic structure over several GPUs, one
process per GPU; see {doc}`large-systems`. For many structures over several GPUs, use
`turbomace.MultiGPU` ({doc}`multi-gpu`).

## Using ASE optimisers instead

ASE's optimisers work with {doc}`the ASE calculator <interfaces>`, for example when you need an
optimiser or filter that `relax` does not have. They evaluate one structure at a time with Python
overhead per step, so `relax` is much faster for many structures and on GPUs.

## Adding potentials

`tm.SumModel(first, second)` accepts loaded models on the same CPU or CUDA device.
Pass the sum to `MD`, `Relaxation` or call its `compute` method directly. Each model
uses its own cutoff, element indices, embeddings and dispersion settings. The driver
adds energies, forces and strain derivatives before taking a step. Atomic energies
are additive as well. Domain decomposition requires a single native engine.
The ASE calculator, the torch-sim model, the i-PI client and `pimd` take a loaded
`TurboMACE` or a `.tmace` path only; given a `SumModel` or an `Electrostatics`
term they raise `TypeError` and name the front ends that run it.

A fixed-charge potential can be used alone or added to an MLIP. For example,

```python
atoms.set_initial_charges(charges)  # one value per atom, in elementary charges
coulomb = tm.Electrostatics("pme", cutoff=10.0, alpha=0.35, grid=(32, 32, 32))
potential = tm.SumModel(tm.load("short_range.tmace"), coulomb)
result = potential.compute(atoms, node_energy=True)
```

Choose a short-range model trained for this energy decomposition. Direct Ewald
(`"ewald"`) and smooth particle mesh Ewald (`"pme"`) use fully periodic
three-dimensional cells, conducting boundaries and a uniform background for a
charged cell. The grid sets the largest Fourier index on each axis for direct
Ewald and the mesh dimensions for PME. Converge both the real-space cutoff (Å)
and reciprocal grid for the cell sizes of the simulation. Both methods take
the splitting parameter `alpha` in Å⁻¹. PME uses cubic B-spline assignment
and differentiates the mesh energy for forces and stress. [Essmann et al.](https://doi.org/10.1063/1.470117)

Damped shifted-force Coulomb (`"dsf"`) also accepts molecules and slabs. It
uses zero pair energy and zero force at the cutoff, with no constant self-energy
offset. [Fennell and Gezelter](https://doi.org/10.1063/1.2206581)
