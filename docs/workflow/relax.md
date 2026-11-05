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
| `optimizer` | `LBFGS()` | `FIRE(...)`, `FIRE2(...)`, `FIRE2(abc=True)` (ABC-FIRE), `LBFGS(...)` or `BFGS(...)` (see below). The object is not changed by a run |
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

All five optimisers run batched on the device, with float64 state. Each structure has its own step size, history and convergence flag. The defaults are the published ones and match ASE's documented defaults. The constructors check their arguments (positive, finite; fractions in (0, 1]; integer counts), every object has a `repr` that is its constructor call, and `to_dict()` / `Optimizer.from_dict` round-trip it. A run uses a copy, so one object can drive several runs (for example `MultiGPU.relax`'s threads).

- **FIRE** (`FIRE(dt=0.1, maxstep=0.2, dtmax=1.0, n_min=5, finc=1.1, fdec=0.5, astart=0.1, fa=0.99)`): Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006). Explicit Euler, with the step capped at `maxstep` Å per structure.
- **FIRE 2.0** (`FIRE2(dt=0.1, maxstep=0.2, dtmax=1.0, dtmin=2e-3, n_min=20, ...)`): Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020). Semi-implicit Euler with an initial delay of 20 steps, and a half step back after an uphill step. The step back is bounded by the step actually taken.
- **ABC-FIRE** (`FIRE2(abc=True)`): Echeverri Restrepo and Andric, Comput. Mater. Sci. 218, 111978 (2023). FIRE 2.0 with bias-corrected mixing and a velocity cap per component.
- **L-BFGS** (`LBFGS(maxstep=0.2, memory=20, alpha=70)`): Nocedal and Wright, *Numerical Optimization*, Algorithm 7.4. `memory` stored pairs, scaled initial Hessian. The longest row of a step is capped at `maxstep` Å.
- **BFGS** (`BFGS(maxstep=0.2, alpha=70)`): the inverse-Hessian update (Nocedal and Wright, eq. 6.17). Initial Hessian 70 eV/Å² as in ASE. A pair with non-positive curvature is skipped. It stores a dense matrix per structure, so batches of large cells are limited by a 2 GiB budget.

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
(unit-cell, strain, Fréchet) subclass `turbomace.relax.CellFilter`.

The cell is relaxed through its log-strain `L`. The deformation is `F = expm(L)`, the cell is `C0 Fᵀ` and the positions are `s Fᵀ`, where `C0` is the starting cell and `s` the positions in the starting frame. The cell gradient follows from the engine's virial and the Fréchet derivative of the matrix exponential. This is the same parametrisation as ASE's `FrechetCellFilter`, and the cell forces are divided by the number of atoms as there.

The matrix exponential uses a fixed-order series, so no step synchronises with the host to choose an order. A structure stops and is reported as `failed`, with its input geometry and a NaN energy, in three cases:

- its volume leaves 1/3 to 3 times its starting volume;
- its energy or forces become non-finite;
- (on CUDA) it does not fit in device memory on its own.

## Global search: basin hopping and minima hopping

`turbomace.search` (also importable from `turbomace.relax`) searches for global minima with many independent
walkers at once, one walker per input structure. Every trial relaxes the trial structures of all live walkers in one
batched `relax` call (and, for minima hopping, runs their escape MD in batched `turbomace.md.md` calls), so the
engine work is batched as in a plain relaxation; the acceptance decisions are a few numbers per walker on the host.

```python
from turbomace.search import BasinHopping, MinimaHopping, search
from turbomace.relax import FIRE, NoCell

walkers = [cluster.copy() for _ in range(32)]            # or 32 different starts
res = search(walkers, model, BasinHopping(temperature=300, step=0.5), steps=200, seed=0)
res = search(walkers, model, MinimaHopping(temperature=1000, ediff=0.5, timestep=1.0), steps=100, seed=0)
best = min(res, key=lambda r: r.energy)
print(best.energy, len(best.minima), best.acceptance)
```

`search(structures, model, method, steps=100, seed=0, walker_ids=None, stop_energy=None, skin=0.5, max_atoms=None,
max_systems=None, callback=None)` returns one `SearchResult` per walker: `atoms` (the current minimum at the end),
`best` and `energy` (the lowest minimum visited, eV), `minima` and `minima_energies` (the distinct minima visited,
accepted or not, in the order found), `log` (one row per trial: `step`, the trial minimum's `energy`, `current`,
`best`, `accepted`, `outcome` 0 new / 1 revisited / 2 the current minimum / -1 failed relaxation, and `step_size`
(Å), `temperature` (K), `ediff` (eV)), `trials`, `accepted`, `acceptance`. Walker `w` draws from
`numpy.random.default_rng([seed, walker_ids[w]])`, so a run is reproducible and a walker's run does not depend on
the other walkers or the batching. `stop_energy` (eV, one value or one per walker) stops a walker once it reaches
it. `domains=` raises `NotImplementedError`: a search batches many small walkers on one device; one walker over
many GPUs is not implemented.

Both methods take the local relaxation's `optimizer` (default `LBFGS()`), `cell` (default `NoCell()`; `ExpCell(...)`
for periodic structures), `fmax` (eV/Å, default 0.01) and `relax_steps` (default 1000), and decide when two minima
are the same: energies within `energy_tol` (eV, default 1e-3) and, unless `distance_tol=None`, sorted interatomic
distances (minimum image when periodic) within `distance_tol` (Å, default 0.05) each. The fingerprint costs
O(n²) host memory per minimum: pass `distance_tol=None` beyond a few thousand atoms.

| `BasinHopping` argument | Default | Meaning |
| --- | --- | --- |
| `temperature` | `100` | Metropolis temperature (K): a minimum `dE` above the current one is accepted with probability `exp(-dE/kT)` |
| `step` | `0.5` | Initial step (Å): every coordinate moves by `U(-1, 1) * step` |
| `from_minimum` | `False` | Displace the unrelaxed configuration the current minimum came from (eq. 2 as written) or, with `True`, the minimum itself (Monte Carlo minimisation, Li and Scheraga 1987) |
| `container` | `None` | Radius (Å) of a sphere about the centroid: displaced atoms outside it are moved onto it and minima with an atom outside it are rejected (clusters) |
| `target_acceptance` | `0.5` | Adjust each walker's step towards this acceptance ratio (`None`: fixed step) |
| `adjust_interval`, `adjust_factor` | `10`, `0.9` | Every `adjust_interval` trials the step is divided by `adjust_factor` if the acceptance was above the target, else multiplied by it |

| `MinimaHopping` argument | Default | Meaning |
| --- | --- | --- |
| `temperature` | `1000` | Initial escape kinetic energy as a temperature (K): Maxwell-Boltzmann velocities scaled to exactly `(3n - 3) kT/2` |
| `ediff` | `0.5` | Initial acceptance threshold (eV): a minimum is accepted if it is less than `ediff` above the current one |
| `mdmin` | `2` | The escape MD (NVE) stops at the `mdmin`-th minimum of the potential energy along the trajectory |
| `timestep` | `1.0` | MD time step (fs) |
| `md_chunk`, `md_max_steps` | `100`, `2000` | MD steps per batched `md` call; longest escape (a walker that has not reached `mdmin` minima is relaxed from its last frame) |
| `alpha1`, `alpha2` | `1/1.05`, `1.05` | `ediff` factors after an acceptance and a rejection |
| `beta1`, `beta2`, `beta3` | `1.02`, `1.02`, `1/1.02` | kinetic-energy factors after falling back into the current minimum (no acceptance step then), reaching a minimum accepted before, or a new one |

Every class checks its arguments (`ValueError`), has a `repr` that is its constructor call and round-trips through
`to_dict()` / `GlobalSearch.from_dict`; the run does not change the object. Both are written from the papers:

- **Basin hopping**: Wales and Doye, J. Phys. Chem. A 101, 5111 (1997) (arXiv:cond-mat/9803344). A canonical
  Monte Carlo walk on the transformed energy `E~(X) = min{E(X)}` (eq. 2): all coordinates displaced by a uniform
  random number in [-1, 1] times the step, the step adjusted to an acceptance ratio of 0.5, a container against
  dissociation (Sec. II). The paper's container acts inside the optimisation; here it acts on the displaced
  configuration and rejects dissociated minima.
- **Minima hopping**: Goedecker, J. Chem. Phys. 120, 9911 (2004) (arXiv:cond-mat/0402136, Sec. 4 and its
  flowchart). An MD escape with kinetic energy `E_kinetic` stopped at the `mdmin`-th potential-energy minimum,
  relaxation, then: back in the current minimum, `E_kinetic *= beta1` and a new escape; a minimum of the history
  (the accepted minima), `E_kinetic *= beta2`; a new one, `E_kinetic *= beta3`; accept if `E(M) - E(current) < E_diff`
  (`E_diff *= alpha1`), else reject (`E_diff *= alpha2`). The paper used `beta1 = beta2 = 1/beta3 = 1.02` and
  `alpha1 = 1/alpha2` printed as 1.05; the flowchart requires `alpha1 < 1 < alpha2`, hence the defaults.

`tests/test_search.py` checks, on Lennard-Jones clusters in reduced units, that both methods find the global minima
of LJ7 (-16.505384 ε) and LJ13 (-44.326801 ε) from starts that relax into other minima, the minima-hopping feedback
rules trial by trial, the Metropolis rule and step adjustment, reproducibility and walker independence, and
compares the trial-minimum statistics of basin hopping with ASE's `BasinHopping` (black box): with
`from_minimum=False` the fraction of trials that return to the global minimum agrees with ASE's (about 0.3 near
T = 0 for a step of 0.4 σ); with `from_minimum=True` it is about 0.8.

A new method subclasses `turbomace.search.GlobalSearch` (`params`, per-walker `state_tags` and `init_state`,
`propose` for the batched trial minima of the live walkers, `decide` for the acceptance); `search` does not change.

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

The tests in `tests/test_relax.py` check, for all five optimisers, that the relaxer reaches the same minima as ASE's optimisers with `FrechetCellFilter`. They use a smooth Lennard-Jones potential, so the minima are unique:

- **Variable cell:** at `fmax` 1e-5, energy within 1e-8 eV/atom and cell lengths within 5e-4 Å. Soft argon lets a converged cell sit anywhere within the force threshold: at `fmax` 1e-4 two correct runs still differ by up to about 2e-3 Å.
- **Fixed cell:** energy within 1e-6 eV/atom at `fmax` 1e-4, also for a cluster.

They also check that:

- the step counts follow ASE's for the same algorithm;
- returned energies, forces and stresses equal a fresh calculator's;
- the refill policies give identical results.

`python -m bench.compare_relax` compares speed and final energies against torch-sim's `optimize` with `TorchSimModel` (see {doc}`performance`).
