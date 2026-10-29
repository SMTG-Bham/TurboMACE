# Batched relaxation in TurboMACE: plan and progress

Working document for the `gs_dev` branch. Keep it updated as steps land so the work can be picked up on another machine. Delete it (fold the content into the docs) when the feature is finished.

## Goal
Add `turbomace.relax(...)`: batched structure relaxation on CPU, CUDA and Metal, with and without cell relaxation, using FIRE, FIRE 2.0, ABC-FIRE, L-BFGS and BFGS. It should be faster than driving `TorchSimModel` through torch-sim's `optimize`, reach the same minima, and be benchmarked against torch-sim for accuracy and speed.

Motivation: PhaseFinder's `fastrelax.py` showed 5-8.5x faster steps than torch-sim's loop. Most of torch-sim's step went on CPU matrix logarithms in the cell filter and about 5,100 host syncs per step at 128 systems.

## Rules for this work
- **Clean room.** Do not open torch-sim source or PhaseFinder's `phasefinder/core/fastrelax.py` while implementing. fastrelax was written against torch-sim internals.
  - Implement from the papers and the maths cited in the module docstrings.
  - torch-sim and ASE are used only as black boxes in tests and benchmarks, through their public API (`ts.optimize`, `ase.optimize`, `FrechetCellFilter`).
- **Neighbour lists:** use TurboMACE's own lists, never torch-sim's.
  - CUDA: `cuda_neighbor_list`.
  - CPU: `_core.neighbor_list`, called per system.
- **Skin rule:** use TurboMACE's rule `2u + eps (r_max + skin) < skin`. It is shared with `TorchSimModel` and `SkinGraphBuilder`; change them together.
- **Git:** no AI co-author lines in commits (CLAUDE.md).

## Design summary
1. **Shared skin rule** (`neighbors.py`): one device-side helper, used by `TorchSimModel._needs_rebuild` and the relaxer.
2. **Neighbour list for relaxation** (`neighbors.py`): `batched_neighbor_list`.
   - CUDA: `cuda_neighbor_list`.
   - CPU: native list per system, concatenated.
   - Returns integer shifts; Cartesian shifts are recomputed from the current cell every step.
3. **Cell degrees of freedom** (`relax/cell.py`), written from the maths:
   - Variables: log-strain L, with F = expm(L), cell = C0 Fᵀ, positions r = s Fᵀ, with s the reference-frame coordinates.
   - Gradients:
     - atom force: dE/ds = −f F;
     - dE/dF = (W + pV I) F⁻ᵀ, with W = `dE_dstrain` and p the optional external pressure;
     - dE/dL is the Fréchet derivative of expm, from the 6x6 block identity (Higham 2008, §10.6).
   - Cell variable X = c L, where c is the number of atoms in the structure.
   - Fixed-order scaling-and-squaring expm, so there are no data-dependent host branches.
   - Guards: log-strain clamp; volume leaving (1/3, 3) of the start; non-finite energy or forces.
   - **Fixed-cell mode** (`relax_cell=False`): positions only, no cell rows, engine call with `virial=False`. Works for molecules and slabs.
4. **Optimisers** (`relax/optimizers.py`): batched over systems, with float64 state and a per-system live mask. They work on "rows": atom rows plus 3 cell rows per system.
   - FIRE: Bitzek et al. 2006, explicit-Euler form as in ASE.
   - FIRE 2.0: Guénolé et al. 2020; the back-off is bounded by the last applied step.
   - ABC-FIRE: Echeverri Restrepo & Andric 2023.
   - L-BFGS: Nocedal & Wright, Algorithm 7.4. Ring buffer with a per-system validity mask and γ scaling.
   - BFGS: inverse update (Nocedal & Wright, eq. 6.17). Dense per system, padded to the largest system, with a memory budget.
5. **Driver** (`relax/driver.py`):
   - Sync budget: one host sync per step. A status tensor carries the rebuild flag and the counts of finished systems and atoms.
   - **In-flight refill.** A finished system stays masked until the next refill; a refill compacts the batch and admits queued structures.
     - `refill="auto"`: refill for free on a skin-triggered rebuild. Otherwise refill once the accumulated wasted work (finished-atom fraction × step time) exceeds the measured rebuild cost (ski-rental rule).
     - `"eager"`: refill on every finish.
     - A float t: refill when live atoms < t × batch atoms.
   - **Budgets:** `max_atoms` (auto from free GPU memory, halved on OOM), the BFGS Hessian budget, optional `max_systems`.
     - Admission is first-in, first-out with a bounded look-ahead.
     - Results come back in input order.
   - **`batching="auto"`:** structures with at least `serial_atoms` atoms run one at a time; the rest are batched. `"serial"` and `"batched"` force a mode.
6. **Tests** (`tests/test_relax.py`):
   - maths units;
   - skin reuse never misses a pair;
   - minima vs ASE and torch-sim (black box), variable and fixed cell;
   - refill invariance;
   - guards and step limit;
   - sync count (CUDA).
7. **Benchmarks:** `bench/suite.py` scope `relax` and `bench/configs/relax.json`.
   - Compare against torch-sim `optimize` + `TorchSimModel` and ASE.
   - Report wall time, step time, syncs, converged count, steps, |ΔE|/atom, cell difference and how many structures end in a different minimum.
   - Sweep refill policy, `max_atoms`, fp32/fp64, optimisers and fixed/variable cell.
8. **Docs:** everything CLAUDE.md lists (README, docs/, PERF_NOTES.md, bench/README.md, CLAUDE.md, TODO.md).

## Findings that shaped the design (read on main = gs_dev, 29 Oct 2026)
- **No serial fallback today.** `compute`, `TorchSimModel` and `torch_op` always make one batched engine call.
- **Engine graph cache** is keyed on (N, E, S, version). Any change of topology means a new version from `next_graph_version()`.
- **Cost of a rebuild:** the CUDA engine copies the graph to the host, sorts it there and uploads it again: 17-39 ms at 8-12k atoms. CUDA graph replay only applies below 256 atoms.
- **PhaseFinder's repack** (refill only when fewer than 50% of atoms are live, checked every 10 steps) was never benchmarked. Finished systems are still evaluated until the repack.

## Environment notes (BlueBEAR)
- **Python env:** the shared PhaseFinder conda env, `/rds/projects/s/scanlodo-jm-green-h2/conda/conda_envs/phasefinder`. It has torch, torch-sim 0.6.1, ASE 3.24 and mace-torch, with TurboMACE installed editable from this checkout (CUDA build `build/cuda-phasefinder`).
  ```bash
  module load bear-apps/2024a/live CUDA/12.6.0 OpenBLAS/0.3.27-GCC-13.3.0
  ENV=/rds/projects/s/scanlodo-jm-green-h2/conda/conda_envs/phasefinder
  export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib:$LD_LIBRARY_PATH" TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  ```
- **Login nodes (no GPU):** the CUDA build needs `libcuda.so.1` at import time. For CPU-only work, put the driver stub on the path:
  ```bash
  export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/rds/projects/s/scanlodo-jm-green-h2/turbomace/.cudastub"
  ```
  That directory holds a symlink `libcuda.so.1 -> $EBROOTCUDA/lib64/stubs/libcuda.so`. Imports take about 2 minutes on RDS.
- **Python-only changes** apply immediately (editable install). C++ changes need a rebuild (`PhaseFinder/install_turbomace.sh`).

## Progress
- [x] 0. Branch `gs_dev` checked out (identical to `main` at start).
- [x] 1. Shared skin rule: `neighbors.skin_reference` / `skin_bound`, used by `TorchSimModel`. `test_torchsim.py` and `test_skin_neighbors.py` pass (33).
- [x] 2. Batched neighbour list: `neighbors.batched_neighbor_list`.
- [x] 3. Cell maths + fixed-cell mode: `relax/cell.py`; fixed cell is `relax_cell=False` in the driver.
- [x] 4. Optimisers: `relax/optimizers.py`.
- [x] 5. Driver: `relax/driver.py`, public API `from turbomace.relax import relax`.
  - The driver accepts any object with TurboMACE's `compute_torch` interface. The tests use a smooth Lennard-Jones model (`tests/relax_helpers.py`).
  - Smoke test (LJ argon fcc, 4 cells, fmax 1e-4): all 5 optimisers match ASE BFGS + FrechetCellFilter within 2.5e-8 eV/atom. Fixed cell converges too.
- [ ] 6. Tests
- [ ] 7. Benchmarks (CPU here; GPU runs need an A100 job)
- [ ] 8. Docs

## Log
- 2026-10-29: plan agreed. Started implementation.
