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
| `optimizer` | `LBFGS()` | `FIRE(...)`, `FIRE2(...)`, `FIRE2(abc=True)` (ABC-FIRE), `LBFGS(...)`, `BFGS(...)`, `CellAwareBFGS(...)`, `LBFGSLineSearch(...)`, `BFGSLineSearch(...)`, `ConjugateGradient(...)`, `MDMin(...)`, `GradientDescent(...)`, `RFO(...)`, `TrustRegionQuasiNewton(...)`, `GPMin(...)`, `PreconLBFGS(...)` or `PreconFIRE(...)` (see below). The object is not changed by a run |
| `cell` | `ExpCell()` | `NoCell()` relaxes positions at a fixed cell (molecules and slabs; no stress computation). `ExpCell(pressure, mask, hydrostatic_strain, constant_volume)` relaxes the cell too and needs all three directions periodic; `FrechetCell`, `UnitCell` and `StrainCell` are the other variable-cell filters (see below) |
| `fmax` | `0.01` | Convergence threshold (eV/Å): the largest atomic force and, for a variable cell, the largest row of the cell force |
| `steps` | `1500` | Maximum optimiser steps per structure. A step is one evaluation, so the trial points of a line search count. A structure that reaches the limit in the middle of a line search is moved back to the lowest point of that line it has evaluated and evaluated there once more (not counted), so it never ends at a rejected trial |
| `skin` | `0.5` | Verlet skin (Å) of the neighbour list |
| `max_atoms` | auto | Atom budget of a batch. On CUDA it is estimated from free device memory and halved after an out-of-memory error; on the CPU it is 4096 |
| `max_systems` | unlimited | Cap on the structures in a batch |
| `batching` | `"auto"` | `"auto"` batches whatever fits `max_atoms` together; a structure runs alone when nothing else fits next to it (see the cost model below). `"batched"` ignores `serial_atoms`; `"serial"` relaxes one structure at a time |
| `serial_atoms` | none | With `"auto"`, relax structures of at least this many atoms on their own (opt-in) |
| `refill` | `"auto"` | When finished structures are replaced by queued ones (see below): `"auto"`, `"eager"` or a live-atom fraction |
| `return_stats` | `False` | Also return counters: steps, rebuilds, refills, host syncs, wall time |
| `domains` | `None` | Relax one structure over many GPUs (see below): `"auto"`, `(px, py, pz)` or a `turbomace.dd.Grid` |
| `gather` | `"auto"` | With `domains`: gather the final structure on every rank (`"auto"`: up to 20 million atoms) |
| `constraints` | `"auto"` | Constraints and restraints (see below): `"auto"` converts each structure's `atoms.constraints`, `None`/`[]` uses none, a list applies to every structure, a list of lists gives one per structure |

Batch limits (`max_atoms`, `max_systems`, `serial_atoms`) must be positive integers
or `None`. `fmax` must be positive and finite and `steps` a positive integer. Invalid
controls raise `ValueError` before relaxation starts; the optimiser and cell classes check
their arguments when constructed (and `ExpCell` a finite `pressure`). An optimiser given as
a string, `relax_cell`, `pressure` and `optimizer_kwargs` (the API before #48) are rejected.

## Optimisers

All the optimisers run batched on the device, with float64 state. Each structure has its own step size, history and convergence flag. The defaults are the published ones. Most match ASE's defaults; the exceptions are `LBFGS` and `LBFGSLineSearch`, which keep 20 pairs (ASE's `LBFGS`: 100), and the line searches, which use the book's constants for quasi-Newton methods, `c1=1e-4`, `c2=0.9`, with `alpha=70` (ASE's `BFGSLineSearch`: `c1=0.23`, `c2=0.46`, `alpha=10`). The constructors check their arguments (positive, finite; fractions in (0, 1]; integer counts), every object has a `repr` that is its constructor call, and `to_dict()` / `Optimizer.from_dict` round-trip it. A run uses a copy, so one object can drive several runs (for example `MultiGPU.relax`'s threads).

- **FIRE** (`FIRE(dt=0.1, maxstep=0.2, dtmax=1.0, n_min=5, finc=1.1, fdec=0.5, astart=0.1, fa=0.99)`): Bitzek et al., Phys. Rev. Lett. 97, 170201 (2006), as Algorithm 1 of Guénolé et al. (2020): the velocity is mixed at the start of a downhill step, then a semi-implicit Euler step, with the step capped at `maxstep` Å per structure. The time step grows once the count of downhill steps, the current one included, exceeds `n_min` (Algorithm 1, lines 9-13; before #45 the current step was not counted, so growth started one step later).
- **FIRE 2.0** (`FIRE2(dt=0.1, maxstep=0.2, dtmax=1.0, dtmin=2e-3, n_min=20, finc=1.1, fdec=0.5, astart=0.25, fa=0.99, abc=False, initial_delay=True)`): Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020), Algorithm 2 with the semi-implicit Euler integrator (Algorithm 4: mixing after the velocity update). The defaults are the paper's Table 1 with `dt` 0.1 (`dtmax` 10 `dt`, `dtmin` 0.02 `dt`, `n_min` = `N_delay` 20, `astart` 0.25). An uphill step moves back half a step (bounded by the step actually taken) and cuts `dt` only if `dt * fdec >= dtmin` (lines 23-25); with `initial_delay` (the paper's `initialdelay`) neither `dt` nor the mixing is reset during the first `n_min` iterations (line 22). The first iteration starts from rest (`P = 0`), so without `initial_delay` it already cuts `dt`, as in the paper. Both rules were added in #45 (before, `dt` was clamped at `dtmin` and reset from the first step). The paper's stop after 2000 consecutive uphill steps (`vdfmax`) is not implemented: `steps` bounds a run.
- **ABC-FIRE** (`FIRE2(abc=True)`): Echeverri Restrepo and Andric, Comput. Mater. Sci. 218, 111978 (2023). FIRE 2.0 (with the same Table 1 rules) plus bias-corrected mixing and a velocity cap per component.
- **L-BFGS** (`LBFGS(maxstep=0.2, memory=20, alpha=70)`): Nocedal and Wright, *Numerical Optimization*, Algorithm 7.4. `memory` stored pairs, scaled initial Hessian. The longest row of a step is capped at `maxstep` Å.
- **BFGS** (`BFGS(maxstep=0.2, alpha=70)`): the inverse-Hessian update (Nocedal and Wright, eq. 6.17). Initial Hessian 70 eV/Å² as in ASE. A pair with non-positive curvature is skipped. It stores a dense matrix per structure, so batches of large cells are limited by a 2 GiB budget.
- **MDMin** (`MDMin(dt=0.2, maxstep=0.2)`): quick-min, Jónsson, Mills and Jacobsen, in *Classical and Quantum Dynamics in Condensed Phase Simulations* (World Scientific, 1998), p. 385. Unit-mass dynamics whose velocity is projected on the force before every step and zeroed when it points uphill; semi-implicit Euler, the longest row of a step capped at `maxstep` Å.
- **L-BFGS and BFGS with a line search** (`LBFGSLineSearch(maxstep=0.2, memory=20, alpha=70, c1=1e-4, c2=0.9, max_trials=20)`, `BFGSLineSearch(maxstep=0.2, alpha=70, c1=1e-4, c2=0.9, max_trials=20)`): the directions of L-BFGS (Algorithm 7.4, scaling eq. 7.20) and BFGS (eq. 6.17, initial scaling eq. 6.20), and a step length that satisfies the strong Wolfe conditions (Nocedal and Wright, eqs. 3.7a-b, constants `c1` and `c2`), found by Algorithms 3.5 (bracketing) and 3.6 (zoom) with cubic interpolation (eq. 3.59) safeguarded by bisection. The first trial is the full quasi-Newton step, shortened so that no row moves more than `maxstep` Å from the start of the line. A line search that needs more than `max_trials` trials restarts from the best point with the initial Hessian. Use them when L-BFGS oscillates: on a 13-atom argon cluster stretched into the concave tail of the potential, `LBFGS()` needs about 230 force calls and `LBFGSLineSearch()` 18.

| Optimiser | Parameters (units) | Reference |
| --- | --- | --- |
| `LBFGSLineSearch` | `maxstep` (Å), `memory`, `alpha` (eV/Å²), `c1`, `c2` (`0 < c1 < c2 < 1`), `max_trials` | Nocedal and Wright, *Numerical Optimization*, 2nd ed. (2006), Alg. 7.4, 3.5, 3.6 |
| `BFGSLineSearch` | `maxstep` (Å), `alpha` (eV/Å²), `c1`, `c2`, `max_trials` | same book, eqs. 6.17, 6.20, Alg. 3.5, 3.6 |
| `MDMin` | `dt` (as FIRE's, unit masses), `maxstep` (Å) | Jónsson, Mills and Jacobsen (1998), section 2.3 |
| `ConjugateGradient` | `maxstep` (Å), `alpha` (eV/Å²), `c1`, `c2` (`0 < c1 < c2 < 1/2`), `max_trials` | Nocedal and Wright, Alg. 5.4, eqs. 5.44-5.45, 3.60 |
| `GradientDescent` | `lr` (Å²/eV), `cell_lr`, `maxstep` (Å) | the update of torch-sim's `gradient_descent` |
| `RFO` | `maxstep` (Å), `alpha` (eV/Å²) | Banerjee, Adams, Simons and Shepard, J. Phys. Chem. 89, 52 (1985) |
| `TrustRegionQuasiNewton` | `maxstep` (Å), `alpha` (eV/Å²), `radius`, `max_radius` (Å), `eta` | Nocedal and Wright, Alg. 4.1 and 4.3 (Moré and Sorensen 1983), eq. 6.19 |
| `GPMin` | `scale` (Å), `weight` (eV), `noise` (eV/Å), `memory`, `maxstep` (Å), `inner_steps` | Garijo del Río, Mortensen and Jacobsen, Phys. Rev. B 100, 104103 (2019) |

The remaining optimisers of #45, for parity with ASE and torch-sim (the ASE name each stands in for is in brackets; they are compared with ASE only by the minima they reach, not step for step):

- **Conjugate gradients** (`ConjugateGradient(maxstep=0.2, alpha=70, c1=1e-4, c2=0.1, max_trials=20)`; ASE's `SciPyFminCG`, which calls SciPy's Polak-Ribière `fmin_cg`): nonlinear conjugate gradients with the Polak-Ribière+ `β = max(0, g·(g − g_prev)/|g_prev|²)` (Nocedal and Wright, Alg. 5.4, eqs. 5.44-5.45) on the strong-Wolfe line search above (`c2 = 0.1`, the book's value for conjugate gradients). Steepest descent on the first line, after a failed line search and whenever the direction is not a descent direction; the first trial of each later line has the first-order change of the previous accepted step (eq. 3.60). ASE's `SciPyFminBFGS` (SciPy's BFGS with a Wolfe line search) corresponds to `BFGSLineSearch`.
- **Gradient descent** (`GradientDescent(lr=0.01, cell_lr=0.1, maxstep=0.2)`; torch-sim's `gradient_descent`, whose documented learning rates are `pos_lr` 0.01 and `cell_lr` 0.1): `x ← x + lr f`, with `cell_lr` for the rows of the cell variable (`None`: `lr`), the longest row of a step capped at `maxstep`. Slow; a baseline.
- **RFO** (`RFO(maxstep=0.2, alpha=70)`; in #45's inventory of ASE's optimisers): rational function optimisation, Banerjee et al. 1985. The step is `v/v₀` for the lowest eigenvector `(v, v₀)` of the augmented Hessian `[[B, g], [gᵀ, 0]]`, i.e. `(B − λI)s = −g` with `λ` below the lowest eigenvalue of `B`: a descent step whatever the curvature, shortened far from a minimum, the Newton step near one.
- **Trust-region quasi-Newton** (`TrustRegionQuasiNewton(maxstep=0.2, alpha=70, radius=0.2, max_radius=2, eta=0)`; ASE's `GoodOldQuasiNewton` is the classic quasi-Newton method with a trust radius, this one is written from the book): Nocedal and Wright, Alg. 4.1, with the nearly exact subproblem solution of Alg. 4.3 (Moré and Sorensen 1983) from the eigenvalues of `B`: the Newton step when `B` is positive definite and the step is inside the radius `r` (the 2-norm of the structure's step), else `−(B + λI)⁻¹g` on the boundary. `ρ = (E − E_b)/m(s)` accepts (`ρ > eta`), shrinks (`ρ < 1/4`: `r = |s|/4`) or grows the radius (`ρ > 3/4` on the boundary: `2r`, at most `max_radius`). A rejected trial is not wasted: the next trial starts from the last accepted point with the smaller radius, and its gradient still updates `B`. A structure that reaches `steps` on a rejected trial is reported at its last accepted point (`Optimizer.retreat`).
- `RFO` and `TrustRegionQuasiNewton` keep the Hessian `B` itself, dense per structure, from `alpha I` with the BFGS update for `B` (eq. 6.19; pairs with `y·s ≤ 1e-12` skipped), and diagonalise it every step (`torch.linalg.eigh`, batched): use them up to a few hundred atoms. In the concave tail of the Lennard-Jones potential, where `LBFGS` oscillates, both reach its minimum in about as many force calls (their BFGS Hessians skip the negative-curvature pairs there; the line searches are the remedy for that case).
- **GPMin** (`GPMin(scale=0.4, weight=1, noise=0.005, memory=50, maxstep=0.5, inner_steps=50)`; ASE's `GPMin`): the Gaussian-process minimiser of Garijo del Río, Mortensen and Jacobsen 2019. Every evaluation adds the energy and the gradient of the structure to a Gaussian process with the squared-exponential kernel (length `scale`, prior standard deviation `weight`; noise `noise` on gradients and `noise · scale` on energies) and a constant prior energy set to the largest energy seen so far (the paper's update); the next point is the minimum of the posterior mean, found by a batched L-BFGS on its analytic gradient from the current point (`inner_steps` iterations, Armijo steps from `1, 1/2, ..., 1/512`), at most `maxstep` per row away. With one point the minimum is `x₁ + l f₁/|f₁|` (the paper's eq. 14). The hyperparameters stay fixed (the paper's fixed-parameter GPMin; its marginal-likelihood update is not implemented). The kernel matrix is `(M(3n + 1))²` per structure for `M ≤ memory` observations, so GPMin is for small structures (tens of atoms); a batch whose kernel matrices exceed 1 GiB raises `ValueError` (lower `max_systems` or `memory`).
- None of them runs with `domains=` (they raise `ValueError`).

A line search needs several evaluations per iteration. The driver does not change for it: every step evaluates each live structure once and passes the forces and, for an optimiser whose class sets `needs_energy`, the objective (the energy, or the enthalpy `E + pV` with `ExpCell`, `CellFilter.objective`) to `step`. Each structure keeps its own phase (new direction, bracketing, zoom) on the device and returns the displacement to its next trial point, so structures in different phases share a batch, nothing synchronises with the host, and a structure's trajectory does not depend on the batch. `RelaxResult.steps` counts these evaluations. Because a trial point may be rejected, a structure that reaches `steps` in the middle of a line search is not reported there: the driver asks the optimiser through `Optimizer.retreat` (default: stay) for the displacement back to a better point it has already evaluated (the start of the line, or the last trial with sufficient decrease while bracketing or zooming), evaluates that point once more, and reports it; that move is not counted in `steps`. The domain path does the same. A new line-search optimiser subclasses `turbomace.relax.LineSearchOptimizer` and supplies only its inverse Hessian (`hess_tags`, `hess_state`, `hess_apply`, `hess_update`, `hess_reset`).

- **CellAwareBFGS** (`CellAwareBFGS(maxstep=0.2, alpha=70, bulk_modulus=145, poisson_ratio=0.3)`): BFGS whose initial Hessian has a linear-elastic block for the cell rows, for variable-cell relaxation (see below). The idea and the defaults follow the public documentation of ASE's `CellAwareBFGS`; there is no paper. At a fixed cell it is `BFGS`.

| Parameter | Default | Unit | Meaning |
| --- | --- | --- | --- |
| `maxstep` | 0.2 | Å | Longest row step (for the cell rows, of the cell variable) |
| `alpha` | 70 | eV/Å² | Initial Hessian of the atom rows, as `BFGS` |
| `bulk_modulus` | 145 | GPa | Bulk modulus `K` of the prior; the right order is enough (Lennard-Jones argon about 3, oxides 100-250) |
| `poisson_ratio` | 0.3 | — | Poisson ratio `ν` of the prior, in (-1, 0.5) |

The cell block is the small-strain Hessian of an isotropic solid: with the Lamé constants `λ = 3Kν/(1+ν)` and `μ = 3K(1−2ν)/(2(1+ν))` (Landau and Lifshitz, *Theory of Elasticity*, Secs. 4-5) the enthalpy of a strain `ε` is `(V0/2)(λ (tr ε)² + 2μ ε:ε)`. In the cell variable `X` of the filter that Hessian is `s (2μ I₉ + λ v vᵀ)` with `v = vec(I)` and `s` the filter's `stiffness_scale` (`V0/n²` for `ExpCell`, whose `X = n L`); the antisymmetric (rotation) part gets `2μ s`. Its inverse, by Sherman-Morrison, seeds the inverse Hessian on each structure's first step; the atom block is `I/alpha` and the blocks are uncoupled. On strained Lennard-Jones crystals with `ExpCell` and the right `K` it needs fewer steps than `BFGS` and reaches the same minimum as ASE (`tests/test_relax_cellaware.py`). With `domains=` it runs like `BFGS` (gathered rows).

## Preconditioned optimisers

`PreconLBFGS` and `PreconFIRE` measure steps in the metric of a sparse preconditioner built from the neighbour
graph, so long-wavelength modes relax as fast as short ones. They pay off on large or elongated cells, slabs and
defects, where the plain optimisers need a number of steps that grows with the size of the cell. The method is
that of Packwood et al., *J. Chem. Phys.* 144, 164109 (2016) (arXiv:1604.02570; equation numbers below are the
arXiv ones).

```python
from turbomace.relax import relax, PreconLBFGS, PreconFIRE, Exp, ExpCell

results = relax(structures, model, optimizer=PreconLBFGS(), cell=ExpCell(), fmax=0.01)
results = relax(slabs, model, optimizer=PreconFIRE(precon=Exp(A=3.0, solver="cg")), cell=NoCell())
```

**The metric** (`Exp`, eqs. 13 and 16): `P_ij = -mu exp(-A (r_ij / r_nn - 1))` for atoms closer than `r_cut`, and
`P_ii = -sum_j P_ij + mu c_stab`. It acts on each Cartesian component separately; a variable cell's rows get
`mu_c` times the identity (Section II.F, eq. 17). Each structure has its own `r_nn`, `r_cut`, `mu` and `mu_c`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `A` | `3.0` | Decay of the coefficients (dimensionless); `0` is the adjacency matrix with a hard cutoff |
| `r_cut` | `2 r_nn` (`1.1 r_nn` for `A = 0`) | Cutoff of the metric graph (Å) |
| `r_nn` | `max_i min_j r_ij` | Nearest-neighbour distance (Å), from the starting geometry |
| `mu` | estimated | Energy scale of the atom block (eV/Å²). By default from eq. 14: one extra evaluation at the test displacement of eq. 15, `v = 0.01 r_nn sin(x / L)` per Cartesian component, with `L` the lattice-vector lengths (the extent plus `r_nn` along a non-periodic direction) |
| `mu_c` | estimated | Energy scale of the cell rows (eV per unit of the filter's cell variable; for `ExpCell`, the number of atoms times the log-strain), from a 1% strain probe in the same evaluation (the identity, plus half of it off the diagonal so that constrained filters keep part of it) |
| `c_stab` | `0.1` | Diagonal stabilisation (dimensionless) |
| `probe` | `0.01` | Amplitude of the test displacement (units of `r_nn`) and of the cell probe strain |
| `rebuild` | `0.5` | Rebuild a structure's graph when one of its atoms moved more than `rebuild * r_nn` since its last build |
| `mu_min` | `1e-4` | Floor of `mu` (eV/Å²) and of `mu_c / r_nn²` (eV), used when the probe finds non-positive curvature |
| `solver` | `"auto"` | `"direct"`: sparse LU of each structure's block on the host, factorised once per rebuild; `"cg"`: Jacobi-preconditioned conjugate gradients on the device, batched over structures; `"auto"`: direct on the CPU, CG elsewhere |
| `tol`, `max_iter` | `1e-8`, `1000` | Relative residual and iteration cap of the CG solve, per structure. A solve that reaches `max_iter` first uses its last iterate and warns (`TurboMACEWarning`) |

**`PreconLBFGS(precon=Exp(), maxstep=0.2, memory=20, c1=0.1)`** is L-BFGS with `P^-1` as the initial inverse
Hessian of the two-loop recursion (eq. 11) and the backtracking Armijo line search of Appendix A (eqs. A1 and A3:
initial step 1, the minimiser of the interpolating quadratic, at least a tenth of the previous step). The initial
step is shortened so that no row moves more than `maxstep` Å. If the step length falls below 1e-10 the history is
reset and the search restarted (Appendix A resets on a failed search; the 1e-10 threshold is ours); a direction that is not downhill also resets the history. The line search uses the
filter's objective: the energy at a fixed cell, `E + pV` with `ExpCell`.

**`PreconFIRE(precon=Exp(), dt=0.1, maxstep=0.2, dtmax=1.0, n_min=5, finc=1.1, fdec=0.5, astart=0.1, fa=0.99)`** is
FIRE in the coordinates `P^1/2 x` of Section II.B, written back in `x`: the velocity is driven by `P^-1 F`, the
power is `F . v`, and the mixing uses the `P` norms, `v <- (1 - a) v + a (|v|_P / |P^-1 F|_P) P^-1 F`. The paper
defines the metric and this change of coordinates but no FIRE variant; this one is our derivation. `dt` and
`dtmax` are dimensionless (`P^-1 F` is a length); the step norm per structure is capped at `maxstep` Å.

The step counts include the `mu` probe. On `n` x 1 x 1 cubic cells of Lennard-Jones argon with a long-wavelength
displacement of 0.4 Å and a 0.02 Å rattle (`long_cell` in `tests/test_relax_precon.py`, fixed cell, `fmax` 1e-4
eV/Å), the preconditioned step counts stay nearly constant while the plain ones grow with the cell, as in the
paper's Fig. 4:

| `n` (atoms) | `LBFGS` | `PreconLBFGS` | `FIRE` | `PreconFIRE` |
| --- | --- | --- | --- | --- |
| 12 (48) | 17 | 7 | 69 | 56 |
| 24 (96) | 29 | 8 | 85 | 56 |
| 48 (192) | 36 | 10 | 115 | 59 |

At 192 atoms `FIRE` stops 1.7e-4 eV above the minimum, on the soft long-wavelength mode. On compact cells of a few
dozen atoms the plain optimisers are about as fast.

Each structure's metric is rebuilt only when one of its own atoms moved far enough; the others keep the geometry of
their last build through refills. So the results do not depend on the batch or the refill policy. Each step
reads on the host the rebuild test (one value) and, for `PreconLBFGS`, whether the new direction is downhill (one
value); a rebuild reads a few more. The direct solver copies each right-hand side to the host and back, and the CG
solver reads one value every 25 iterations. So on a GPU a step costs the driver's sync plus at least one
(`PreconFIRE`) or two (`PreconLBFGS`) more. The optimisers receive the geometry
and the objective through `turbomace.relax.StepContext`: an optimiser that sets `uses_context = True` gets
`step(..., ctx=StepContext(positions, cell, pbc, system, n_atoms, energy))`. They do not run with `domains=`
(`NotImplementedError`) because the metric graph and its solve are not distributed.

The tests check the metric against eq. 16 written out densely, the direct and CG solves against each other, `mu`
against eq. 14 evaluated with ASE forces, and the minima (fixed cell, cluster, variable cell with
`FrechetCellFilter`) against ASE's `PreconLBFGS` and `PreconFIRE`, used as black boxes. They also check that
batches and refills give each structure the trajectory it gets alone.

## Many GPUs

`relax(structure, model, domains="auto")` (with the same `optimizer` and `cell` objects; `NoCell`, `ExpCell` and
`FrechetCell`; `UnitCell` and `StrainCell` raise `NotImplementedError`) relaxes one large structure over the ranks of a `torch.distributed`
job with `turbomace.dd` (one GPU per rank, the model on it; every rank calls it with the same arguments), at a
fixed or variable cell. Each rank's atoms are the optimiser's rows (positions in the starting frame) and the three
cell rows of a variable cell live on rank 0; the optimisers run unchanged with their per-structure sums and
maxima reduced over the ranks, so every rank takes the same decisions, and atoms that move to another domain take
their optimiser state (FIRE velocities, L-BFGS history) along. The grid's cell follows the relaxed cell. MDMin and
`LBFGSLineSearch` run the same way (the energy is the total over the ranks, so every rank takes the same line-search
decisions; not yet run on GPUs, #45). BFGS and `BFGSLineSearch`
gather their rows on every rank (atom-id order) and use rank 0's step, within the same 2 GiB dense-matrix budget as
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

### Cell filters

All variable-cell filters keep each structure's starting cell `C0` and its positions `s` in that frame; the cell is
`C0 Fᵀ` and the positions `s Fᵀ` for a deformation gradient `F`, and they minimise the enthalpy `E + pV`. With the
engine's virial `W = dE/dstrain`, `dH/dF = (W + pV I) F⁻ᵀ` (the first Piola–Kirchhoff stress times the reference
volume, Tadmor et al. 1999: a change `dF` is the strain `dε = dF F⁻¹`, so `dE = <W F⁻ᵀ, dF>`, and Jacobi's formula
gives `dV = V <F⁻ᵀ, dF>`). The optimiser's cell rows are the filter's variable times `c` (the number of atoms, or `cell_factor`), with
forces `-dH/d(variable) / c`. `pressure` is the scalar (hydrostatic) external pressure in eV/Å³: ASE's
`scalar_pressure` (1 GPa = 0.0062415 eV/Å³; note that `turbomace.md`'s `CRescale(pressure=)` is in GPa).

| Filter | Cell variable | Atoms | Options | Reference |
| --- | --- | --- | --- | --- |
| `NoCell()` | none | relaxed | none | |
| `ExpCell(pressure=0.0, mask=None, hydrostatic_strain=False, constant_volume=False)` | log-strain `L`, `F = expm(L)` | relaxed | as listed | Fréchet derivative of `expm`: Higham, *Functions of Matrices* (SIAM 2008), Thm. 3.6, Sec. 10.6 |
| `FrechetCell(..., cell_factor=None)` | `L = logm(F)` (kept as `L`) | relaxed | `ExpCell`'s and `cell_factor` | as `ExpCell` |
| `UnitCell(pressure=0.0, mask=None, hydrostatic_strain=False, constant_volume=False, cell_factor=None)` | `F` itself (linear), 9 components | relaxed | as listed | Tadmor, Smith, Bernstein and Kaxiras, Phys. Rev. B 59, 235 (1999) |
| `StrainCell(pressure=0.0, mask=None, hydrostatic_strain=False, constant_volume=False, cell_factor=None)` | symmetric strain `ε`, `F = I + ε` | fixed fractional coordinates | as listed | no paper; the stress conjugate to `F` as in Tadmor et al. |

| Option | Units | `ExpCell` / `FrechetCell` | `UnitCell` / `StrainCell` |
| --- | --- | --- | --- |
| `pressure` | eV/Å³ | `H = E + pV`; reported energy `E` | same |
| `mask` (6 Voigt flags or symmetric 3x3) | | masked components of `L` stay 0 | masked components of `F - I` stay 0 |
| `hydrostatic_strain` | | `L = λ I` | `F - I = λ I` |
| `constant_volume` | | `tr L = 0` (linear, exact) | `det F = 1`: the gradient and step projected on the tangent plane, then four Newton iterations along the projected normal restore `det F = 1` to rounding; the `mask` must relax a diagonal component (a shear-only mask raises `ValueError`: there `det(I + ε) = 1 - γ²`, so the constraint is singular at `F = I`; `ExpCell` handles it) |
| `cell_factor` | dimensionless | `FrechetCell` only (ASE's `exp_cell_factor`) | scale `c` of the cell rows (as ASE's `UnitCellFilter(cell_factor=)`; ASE's `StrainFilter` has no such option and does not scale its rows by the atom count) |

- **`FrechetCell` is `ExpCell`.** ASE's `FrechetCellFilter` takes the matrix logarithm of the current deformation
  gradient as its variable and differentiates through the exact Fréchet derivative of `expm`; `ExpCell` keeps the
  logarithm `L` itself as the variable (`F = expm(L)`, so `logm` is never evaluated) with the same exact
  derivative. The variable, gradient and steps are the same: `FrechetCell()` and `ExpCell()` give identical
  relaxations bit for bit. `FrechetCell` only adds `cell_factor`.
- **`UnitCell`** uses the exact gradient `(W + pV I) F⁻ᵀ`, not the small-strain approximation. The rotational part
  of `F` gets zero force (the energy is rotation invariant).
- **`StrainCell`** moves the atoms with the cell (`F` symmetric, no rotation); their forces neither move them nor
  enter the convergence test, which is on the cell forces alone. Its force is the symmetric part of `-dH/dF`.
- `UnitCell` and `StrainCell` stop a structure whose `|F_ij - δ_ij|` would exceed 1 (clamped) or whose volume
  leaves 1/3 to 3 times the start, as `ExpCell`.

Tests (`tests/test_relax_filters.py`, Lennard-Jones argon, 8 atoms, strained and rattled): every filter's cell and
atom forces equal central finite differences of `E + pV` (also projected under each constraint); BFGS reaches ASE's
minimum with the matching ASE filter and ASE's BFGS (black box) to 1e-8 eV/atom and 5e-4 Å in the cell at `fmax`
1e-5; the constraints hold to 1e-12; batched runs equal single ones. BFGS steps to `fmax` 1e-5:

| Filter | TurboMACE | ASE |
| --- | --- | --- |
| `UnitCell()` / `UnitCellFilter` | 100 | 99 |
| `UnitCell(pressure=0.002)` / `scalar_pressure=0.002` | 93 | 92 |
| `UnitCell(hydrostatic_strain=True)` | 65 | 65 |
| `UnitCell(mask=[1, 1, 1, 0, 0, 0])` | 99 | 99 |
| `StrainCell()` / `StrainFilter` | 45 | 25 |
| `FrechetCell()` / `FrechetCellFilter` | 100 | 100 |
| `FrechetCell(pressure=0.002)` | 99 | 97 |

`StrainCell` scales its cell rows by the number of atoms, so its steps differ from ASE's `StrainFilter` (same
minimum); `cell_factor` tunes it.

### Adding a filter

A new filter subclasses `turbomace.relax.CellFilter`, lists its constructor arguments in `params` (for `repr`,
`to_dict` and `CellFilter.from_dict`), checks them in the constructor (`ValueError`), and implements on batched
`(S, 3, 3)` tensors `geometry(s, x_cell, ref_cell, cf, system)` (positions and cells), `gradients(x_cell, cf, cell,
forces, dE_dstrain, system)` (cell forces, atom forces in the reference frame, volume) and `advance(x_cell, dx, cf,
live)` (new variable and the runaway flags). `relax_positions = False` keeps the atoms at fixed fractional
coordinates (the driver zeroes their steps and leaves their forces out of the convergence test);
`supports_domains = True` declares that the multi-GPU path runs it (it implements the log-strain variable only).

The cell is relaxed through its log-strain `L`. The deformation is `F = expm(L)`, the cell is `C0 Fᵀ` and the positions are `s Fᵀ`, where `C0` is the starting cell and `s` the positions in the starting frame. The cell gradient follows from the engine's virial and the Fréchet derivative of the matrix exponential. This is the same parametrisation as ASE's `FrechetCellFilter` (`FrechetCell` above), and the cell forces are divided by the number of atoms as there.

The matrix exponential uses a fixed-order series, so no step synchronises with the host to choose an order. A structure stops and is reported as `failed`, with its input geometry and a NaN energy, in three cases:

- its volume leaves 1/3 to 3 times its starting volume;
- its energy or forces become non-finite;
- (on CUDA) it does not fit in device memory on its own.

## Constraints

`relax(..., constraints=[...])` takes the classes of {doc}`md` (`FixAtoms`, `FixCartesian`, `FixedLine`,
`FixedPlane`, `FixCom`, `FixBondLengths`, `Hookean`, `ExternalForce`; the table there) and `FixSymmetry`, with the
same `"auto"` default (each structure's ASE constraints) and per-structure lists. After every evaluation the restraint
forces are added and the forces projected onto the constraints with unit weights (the optimiser's metric), so the
convergence test reads the constrained forces (a fixed atom's force is zero) and the optimiser's step lies in the
allowed space; the step is then moved back onto the constraints (SHAKE for bond lengths, projections for the linear
ones). The results' forces are the projected ones.

`FixSymmetry(symprec=0.01, adjust_positions=True, adjust_cell=True)` keeps the space group of the starting structure.
The operations are found without spglib (`turbomace.constraints.find_symmetry`): the lattice rotations are the
triples of lattice vectors with the cell vectors' lengths and mutual angles, and a rotation with a translation is kept
when every atom lands on an atom of its species within `symprec` Å (minimum image). Forces, displacements and, with
`ExpCell`, the log-strain gradient and step are averaged over the group, `f'ᵢ = (1/|G|) Σ_g Q_gᵀ f_g(i)` and
`X' = (1/|G|) Σ_g Q_gᵀ X Q_g` (the group-average projector onto the invariant subspace), so a symmetric start stays
symmetric, also where breaking the symmetry would lower the energy; an only nearly symmetric start keeps its
asymmetric part. It needs fully periodic structures and is not available in MD.

With a variable cell (`ExpCell`) only `FixAtoms`, `FixCom` and `FixSymmetry` are implemented; they act in the
reference frame of the cell (a fixed atom keeps its position in the starting frame, so it moves affinely with the
cell). The others, and any constraint with `domains`, raise `NotImplementedError`.

Tests (`tests/test_constraints.py`, ASE's `LBFGS` with the same Lennard-Jones potential as the oracle): `FixAtoms`
on a rattled crystal reaches ASE's minimum (energy within 1e-8 eV/atom, positions within 1e-3 Å) with the fixed atoms
exactly in place; rigid dimers with `FixBondLengths` and a `FixedPlane` reach ASE's minimum within 1e-7 eV/atom with
the bond lengths kept to 1e-8 Å; `find_symmetry` gives 48 (fcc, diamond), 192 (cubic fcc and rock salt), 24 (hcp),
96 (cubic bcc) and 64 operations (its tetragonal 2x1x1 supercell), each mapping the crystal onto itself; a
simple-cubic 2x2x2 supercell rattled by 1e-4 Å keeps all 384 operations with `FixSymmetry` (variable cell) and
reaches the energy and cell of the hydrostatic relaxation of the ideal crystal. The comparison with ASE's `FixSymmetry` needs spglib and is skipped without
it (spglib is not installed on the cluster environment used here).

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

The tests in `tests/test_relax.py` check, for FIRE, FIRE 2.0, ABC-FIRE, L-BFGS and BFGS, that the relaxer reaches the same minima as ASE's optimisers with `FrechetCellFilter`. They use a smooth Lennard-Jones potential, so the minima are unique:

- **Variable cell:** at `fmax` 1e-5, energy within 1e-8 eV/atom and cell lengths within 5e-4 Å. Soft argon lets a converged cell sit anywhere within the force threshold: at `fmax` 1e-4 two correct runs still differ by up to about 2e-3 Å.
- **Fixed cell:** energy within 1e-6 eV/atom at `fmax` 1e-4, also for a cluster.

They also check that:

- the step counts follow ASE's for the same algorithm;
- returned energies, forces and stresses equal a fresh calculator's;
- the refill policies give identical results.

`tests/test_relax_linesearch.py` checks `LBFGSLineSearch`, `BFGSLineSearch` and `MDMin` against ASE's optimisers of the same names (black box): the same minima at fixed cell (crystals and a cluster, 1e-6 eV/atom) and at variable cell with and without pressure (enthalpy within 1e-8 eV/atom, cell lengths within 5e-4 Å); that every accepted step satisfies the strong Wolfe conditions; fewer force calls than `LBFGS` where it oscillates; and that trajectories do not depend on batching or refills.

`python -m bench.compare_relax` compares speed and final energies against torch-sim's `optimize` with `TorchSimModel` (see {doc}`performance`).
