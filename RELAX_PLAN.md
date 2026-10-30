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
- [x] 6. Tests: `tests/test_relax.py`, **46 passed** on CPU (29 Oct). The full CPU suite was re-run after this; see the log below.
  - Variable cell is compared with ASE at fmax 1e-5 (lengths within 5e-4 Å). At 1e-4, soft argon cells of two correct runs differ by up to 2e-3 Å; the gap shrinks about 10x per decade of fmax, and energies agree to 1e-10 eV/atom.
  - Covers: maths; skin reuse never misses a pair; all 5 optimisers vs ASE (variable and fixed cell, incl. a cluster); step counts vs ASE; refill invariance (eager/auto/0.5); serial == batched; sync count; step limit; NaN guard; volume guard; argument checks; engine results == fresh calculator.
  - Integration smoke (synthetic MACE, CPU): forces/stress returned == fresh calculator to 1e-8; ~1.01 host syncs per step.
  - Energies vs torch-sim differ by up to 0.7 eV/atom on the *random* synthetic model. It has no physical minimum, so the two codes drift to different places. A meaningful torch-sim comparison needs a real model (`~/.cache/mace/macemh1model` or `MACEmatpespbeomatftmodel` on BlueBEAR); that is the benchmark's job.
- [~] 7. Benchmarks: `bench/compare_relax.py` written (not yet run).
  - Deviation from plan: a standalone comparison script like `compare_batched.py`, not a `bench.suite` scope. The suite times repeated calls of one workload; a relaxation is a whole run with accuracy metrics against another tool.
  - Still to do on an A100: strained + AIRSS (`/rds/projects/s/scanlodo-jm-green-h2/phasefinder_results/Mg-Sb-O_test/airss_structures`) sets; all optimisers, fixed and variable cell; refill sweep; max_atoms sweep. Then set the provisional defaults `_DEFAULT_SERIAL_ATOMS` and `_BYTES_PER_ATOM` in `relax/driver.py` from it.
- [~] 8. Docs: `docs/workflow/relax.md` (new, in the toctree), README (Options, Status), configuration.md, faq.md, bench/README.md, CLAUDE.md layout, TODO.md. PERF_NOTES.md waits for the GPU numbers.

## Jobs (run nothing heavy on the login node)
- `sbatch scripts/cluster/relax_cpu.slurm`: full CPU suite on a CPU node (uses the libcuda stub). Log in `build/jobs/relax-cpu-<id>.out`.
- `sbatch scripts/cluster/relax_gpu.slurm` (A100 80 GB). Models as elsewhere in TurboMACE: MACE-MP-0 medium for tests (`TM_QUAL_CHECKPOINT`), MACE-OMAT-0 medium for the benchmark; fetched into `build/models/` by the job:
  - relaxation, adapter and neighbour-list tests, including the real-model test against ASE + mace-torch (`TM_QUAL_CHECKPOINT`); the synthetic model is the qualification one, `make_model(seed=3, zs=(1, 6, 8))` with `sample_structures()`, also cross-checked with mace-torch;
  - the gap diagnostic (`bench/diagnose_relax_gap.py`);
  - the strained-set benchmark against torch-sim, fp64 and fp32.
  - Log in `build/jobs/relax-gpu-<id>.out`, JSON in `bench/results/`.
- 29 Oct: jobs 59710372/59710376 cancelled before starting (tests changed to the standard models), resubmitted as CPU job 59710572 and GPU job 59710573.

- `sbatch scripts/cluster/relax_sweep.slurm` (A100, 6 h): mixed-size in-flight tests, then `bench/sweep_relax.py`. MgO supercells of 8 to 1728 atoms, about 8192 atoms per size.
  - (1) refill policy (eager / auto / 0.5) × batching (auto / batched / serial) for turbomace;
  - (2) turbomace.relax vs torch-sim + TurboMACE vs torch-sim + mace-torch vs ASE + mace-torch, in seconds per structure, fp64 and fp32.
  - Submitted 29 Oct as job 59711572, after 59710573.
  - Question it answers: lazy refill (0.5) may suit small structures, but a frozen large structure wastes far more engine time per step, so eager or auto may win there. The `auto` defaults (`serial_atoms`) should be set from this.

## Resolved: the 0.7 eV/atom gap on the synthetic model (GPU job 59710573)
The gap comes from the test model, not from a bug. The randomly initialised MACE model (`make_model(zs=(6, 14))`) has many stationary points.
- **E(V) shape:** its energy-volume curve has a minimum near 0.9 and keeps falling under compression: -0.72 eV/atom at 0.6x the cell, against -0.39 at 1.0x.
- **Every final structure is stationary.** Every final structure from turbomace, torch-sim and ASE has fmax < 1e-3 and stress < 6e-5 when re-evaluated by a fresh calculator.
- **The reported energies are right.** torch-sim's reported energies equal the re-evaluated ones, which rules out a stale energy and non-convergence.
- **Same start, same minimum.** When trajectories stay close, the tools land on the same minimum to 1e-6 eV/atom with the same cell. Examples: FIRE structures 0 and 2 at -0.632107 for turbomace and torch-sim; BFGS structure 2 for turbomace, torch-sim and ASE.
- **Otherwise they diverge.** Different optimiser details take them to different stationary points. torch-sim's L-BFGS ended at -0.10 to -0.13 eV/atom, far above every other tool's result; ours ended at -0.63 to -0.85.
- **Real model agrees.** On MACE-MP-0 medium, `test_foundation_model_matches_ase_with_mace_torch` passes for all 6 cases (BFGS, FIRE, L-BFGS × fixed/variable cell): within 1e-4 eV/atom of ASE + mace-torch, and mace-torch sees forces and stress below 2 fmax at our minima.

GPU job 59710573: 120 tests passed (relax, torch-sim adapter, skin rule, CUDA neighbour lists, foundation model). The benchmark then crashed: torch-sim's autobatcher probes batch sizes until it runs out of memory, and the engine's `RuntimeError` from `cudaMalloc` was not recognised as an OOM. Fixed: `compute_torch` now raises `torch.cuda.OutOfMemoryError`. The CUDA tests `test_engine_oom_is_torch_oom_and_the_engine_recovers` and `test_relax_backs_off_after_oom` cover it. The benchmarks now record a failing tool instead of aborting, and run with `python -u`.

Job 59710572 (CPU suite): 635 passed, 48 skipped, 0 failed. Sweep job 59711572 was cancelled after the mixed-size tests passed (19), before it reached torch-sim. Resubmitted as GPU job 59713173, then sweep job 59713174.

## Jobs 59713173 (GPU) and 59713174 (sweep), 29 Oct: what failed and the fixes
- **GPU tests: 131 passed, 1 failed** (`test_engine_oom_is_torch_oom_and_the_engine_recovers`).
  - The OOM was raised correctly as `torch.cuda.OutOfMemoryError`.
  - The retry after freeing memory then failed with `CUDA error: out of memory at cuda_engine.cu:2718`, i.e. the `CK(cudaGetLastError())` at the end of `compute`.
  - Cause: a failed `cudaMalloc` also records itself as the runtime's last error. The next, successful call found that stale error and reported it.
  - Fix: `CK` and `check_buffer_cuda` clear the last error (`cudaGetLastError()`) before throwing.
  - Probably the same stale error caused "neighbour list (assign): out of memory" in torch-sim's run right after its memory probe.
- **Benchmark: `turbomace.relax` stopped with "CUDA backend needs radial spline tables".**
  - The strained set mixes 7 elements (Na, Cl, Si, Cu, Mg, O, Ti). MACE-OMAT-0's radial tables depend on the element pair, so the tables for all 7 exceed the 512 MB budget. The CUDA engine raises there; the CPU engine would fall back to the exact MLP.
  - Fix: `relax/driver.py::_element_groups`. When the run's union of elements does not fit (probed with a one-atom call), structures are grouped by element set, greedily merging sets while the union fits. The groups run one after another, with a `TurboMACEWarning`.
  - Test: `test_element_groups_when_spline_tables_do_not_fit`.
- **Sweep, tools stage:** crashed in `torch._inductor` reading a template with the ASCII codec (`UnicodeDecodeError`). Needs `PYTHONUTF8=1` in the job.
- **Sweep, refill policy × batching** (MgO, FIRE, fmax 0.02, variable cell, about 8192 atoms per size, A100). JSON: `bench/results/relax-sweep-policy-fp{32,64}-59713174.json`. Seconds per structure relative to the best row of each size (1.00 = best):

  | atoms × count | eager | auto | 0.5 | serial (best) | best atom-steps/s |
  |---|---|---|---|---|---|
  | fp64 8 × 1024 | 1.12 | 1.12 | **1.00** | 69 | 92k |
  | fp64 64 × 128 | 1.07 | 1.11 | **1.00** | 10.5 | 112k |
  | fp64 216 × 37 | **1.00** | 1.07 | 1.01 | 3.5 | 124k |
  | fp64 512 × 16 | **1.00** | 1.11 | 1.12 | 1.81 | 141k |
  | fp64 1000 × 8 | **1.00** | 1.10 | 1.14 | 1.35 | 148k |
  | fp64 1728 × 4 | **1.00** | 1.05 | 1.03 | 1.16 | 148k |
  | fp32 8 × 1024 | 1.16 | 1.08 | **1.00** | 85 | 116k |
  | fp32 64 × 128 | 1.11 | 1.08 | **1.00** | 14 | 152k |
  | fp32 216 × 37 | 1.03 | 1.09 | **1.00** | 4.8 | 176k |
  | fp32 512 × 16 | **1.00** | 1.10 | 1.09 | 2.54 | 203k |
  | fp32 1000 × 8 | **1.00** | 1.11 | 1.15 | 1.53 | 221k |
  | fp32 1728 × 4 | **1.00** | 1.08 | 1.01 | 1.26 | 224k |

  - Batched (`auto` routes all of these to the batch) beats serial at every size, still by 1.16-1.26x at 1728 atoms. So the 4096-atom serial threshold was never reached, and the GPU is not saturated by one 1728-atom structure.
  - Lazy refill (0.5) wins for small structures; eager wins from about 216-512 atoms. This is the expected size dependence.
  - `refill="auto"` was never best (5-12% behind). One cause found: the step right after a refill has no status read (its neighbour list is new), so the next timing covers the refill plus two steps, and only one was subtracted. The refill cost was therefore overestimated by a full step. Fixed: the cost now subtracts two steps, and step time is tracked per batch atom so a shrunk batch is predicted correctly. `RelaxStats` now records `step_time_per_atom` and `refill_costs`.
  - Limitation: every size fit into one batch (8192 atoms against an automatic budget of about 100k), so refills only compacted and nothing was admitted from a queue. In-flight admission needs a sweep with `max_atoms` below the total.

## Jobs 59721211 (GPU) and 59721212 (sweep), 29 Oct: results
- **GPU job 59721211:** the incremental rebuild worked; 135 tests passed (relax, CUDA OOM, torch-sim adapter, skin, CUDA neighbour lists).
- **Strained set against torch-sim** (MACE-OMAT-0 medium, 256 structures of 2-24 atoms, 7 elements, fmax 0.01, A100). Speedup in wall time over torch-sim `optimize` driving `TorchSimModel`, same optimiser and Frechet filter:

  | | L-BFGS var | FIRE var | L-BFGS fixed | FIRE fixed |
  |---|---|---|---|---|
  | fp64 | 11.7x | 10.2x | 10.8x | 10.1x |
  | fp32 | 16.7x | 15.3x | 16.5x | 15.7x |

  - All 256 converged with both tools; 1.1-1.3 host syncs per step (the extra ones are the refill harvests).
  - torch-sim BFGS ran out of memory (it allocated 2-5 GB more on a full GPU); ours ran.
  - Accuracy: FIRE fixed cell matches torch-sim to 2e-6 eV/atom (max 4e-5). Elsewhere the mean |dE| is about 1 meV/atom, but up to 6 of 256 structures end in a different local minimum (max 0.2 eV/atom); rattled starts with different optimiser paths.
  - **Found:** every run took about 28 s whatever the step count (63 to 242 batch steps). `set_present_elements` marked the engine unprepared even for an unchanged set, so every `relax()` call rebuilt the pair-radial spline tables (twice with several element sets). Fixed in all three engines (commit 64bacf2, test `test_same_element_set_keeps_spline_tables`). Job 59732285 re-measures.
- **Sweep 59721212** (MgO, FIRE, fmax 0.02, variable cell, fp32 unless noted). JSON: `bench/results/relax-sweep-{policy,queue,large,tools}-*-59721212.json`.
  - **Large structures (batched vs serial, 13.5k-atom budget):** 4096 atoms: batched 1.11x faster (three per batch); 8000 and 13824: equal (one fills the budget). Step time fits `t(n) = 3.1 ms + 3.75 us x n` (4096: 18.5 ms, 8000: 33.6 ms, 13824: 55 ms).
  - **One batch (compaction only), seconds per structure relative to the best:** 0.5 best for 8-216 atoms (eager 1.05-1.15, auto 1.04-1.09); eager best for 512-1728 (auto 1.07-1.10, 0.5 1.02-1.14).
  - **Queue (4096-atom budget, 32768 atoms per size):** auto best for 8-216 atoms (eager 1.02-1.52x slower, 0.5 1.12-1.30x); eager best for 512-1728 (auto 1.02-1.07, 0.5 1.02-1.33). Same pattern in fp64.
  - **Why auto lost at large sizes and in one batch:** the first fill of each batch was counted as a refill, and its time included building the spline tables (1.3 s). With few refills that one sample dominated the estimate, so auto almost never compacted (refills = 1 in most one-batch runs). Also, the per-atom rate ignored the fixed part of a step, so as the batch shrank the waste of frozen atoms was overestimated.
  - **Against other tools** (seconds per structure, turbomace auto vs each):

    | atoms | torch-sim + TurboMACE fp64 / fp32 | torch-sim + mace-torch fp64 / fp32 | ASE + mace-torch fp64 / fp32 |
    |---|---|---|---|
    | 8 | 24x / 48x | 38x / 41x | 430x / 535x |
    | 64 | 8.8x / 14.7x | 29x / 30x | 68x / 91x |
    | 216 | 4.9x / 8.3x | 28x / 28x | 60x / 76x |
    | 512 | 3.1x / 6.9x | 27x / 28x | 51x / 66x |
    | 1000 | 2.7x / 4.3x | 28x / 28x | 41x / 51x |
    | 1728 | 2.9x / 4.5x | 30x / 30x | 40x / 48x |

## Cost-based refill and batching (commit bf06931)
- `t(n) = a + b n` fitted online to plain steps (`relax/driver.py::_StepModel`, forgetting 0.98; prior `a` 3 ms CUDA / 1 ms CPU until batch sizes spread by 10%).
- Refill waste per step: replaceable frozen atoms (as many as queued atoms) cost `t(n)/n` each, the rest `b` each. Refill cost: median of the last 8 refills; the first fill is not a refill.
- `batching="auto"` batches whatever fits the budget. Batching `k` structures saves `(k-1) a` per step; the data never showed serial faster. `serial_atoms` is now an opt-in threshold (default none).
- Tests: `test_step_model_fits_overhead_and_per_atom_cost`, `test_auto_batching_shares_large_structures_that_fit`.
- Validation submitted: GPU re-sweep 59765898 (`STAGES=tests,policy,queue,mixed`; the new `mixed` stage puts sizes 8-4096 in one shuffled queue and compares auto, auto@4096, auto@1000 and serial), CPU sweep 59765899 (`scripts/cluster/relax_sweep_cpu.slurm`: batched vs serial on the CPU, and the mixed queue). Acceptance: auto within a few percent of the best fixed choice at every size.

## Jobs 59732285, 59765898, 59765899, 30 Oct: the fixes measured
- **Strained set after the spline-table fix (59732285):** `turbomace.relax` wall time per run fell from about 28 s to 0.7-2.3 s; torch-sim's stayed at 280-470 s. Speedup over torch-sim:

  | | L-BFGS var | FIRE var | L-BFGS fixed | FIRE fixed |
  |---|---|---|---|---|
  | fp64 | 229x | 125x | 408x | 226x |
  | fp32 | 348x | 203x | 661x | 213x |

  These are tiny structures (2-24 atoms, 256 of them), where torch-sim's per-step overhead dominates. torch-sim's time includes one spline-table build for its fresh engine (seconds for 7 elements); ours had the tables already. Accuracy is unchanged (same minima as before).
- **GPU re-sweep with the cost model (59765898, fp32 unless noted).** Seconds per structure of `refill="auto"` relative to the best fixed policy of each size:
  - queue (4096-atom budget): fp32 1.000-1.004 at every size; fp64 1.000-1.001, except 8 atoms 1.09 (0.5 best). Before: 1.00-1.07.
  - one batch: 1.000 at 8 atoms, 1.067 at 64, 1.037 at 216, at most 1.007 from 512. Before: 1.04-1.10.
  - mixed queue (sizes 8-4096 shuffled, 1219 structures): auto 1.002, auto@4096 1.000, auto@1000 1.166, serial 6.59.
  - Remaining gap (small structures): the measured refill cost was often 0, because the timing window (time since the last sync minus two modelled steps) hides it, so auto refilled nearly as often as eager. Commit 453ec85 bounds it below by the refill's host time (harvest, admission, merge, while the GPU is idle). Re-measured by 59773073.
- **CPU sweep (59765899, Xeon Platinum 8480CL, 16 threads, MACE-OMAT-0, MgO):** batched beats serial at every size: 16x at 8 atoms, 4.1-4.5x at 64, 1.45-1.71x at 216, 1.05-1.11x at 512. Mixed queue (8-1000 atoms): auto 1.005-1.024 of the best, `serial_atoms=216` 1.12-1.21, serial 2.2-2.3x. So the batching decision holds on the CPU too.
- Jobs 59765677 (CPU suite) and 59765898 were marked FAILED: 8 test failures from the refill-count change and the native buffer test's CUDA stub (no `cudaGetLastError`), and the sweep script's exit status (a skipped last stage). Fixed in 453ec85; CPU suite rerun as 59773071.

## Jobs 59773071 (CPU suite) and 59773073 (sweep), 30 Oct
- **Refill policy after the host-time floor (453ec85):** auto 1.000-1.011 of the best fixed policy at every size, one batch and queued, fp32 and fp64 (small structures were up to 1.09 before). Accepted: `auto` stays the default.
- **CPU suite:** 649 passed, 1 failed: `tests/qualification/test_q1_parity.py::test_cpu_against_mace[residual-exact-tols0]`, forces 2.4e-9 eV/A against a 1.5e-9 criterion. The test path does not touch present elements or the relaxer, and it passed in 59765677 with the same extension build, so it looks like a marginal, run-dependent result (mace-torch oracle reductions?). Job 59777310: passes in isolation 5 of 5 times, and at 1 and 4 threads. So it fails only inside the full suite (order or state left by an earlier test, or the oracle's reductions); worth a look separately, not caused by the relax work.

## Next steps (for whoever picks this up)
1. Run `python -m pytest -q -W ignore tests/test_relax.py` and fix anything that fails. Then run the full CPU suite (`-m "not cuda and not slow"`); 399 passed before this work.
2. On a GPU node:
   - `python -m bench.compare_relax --model ~/.cache/mace/macemh1model --head matpes_r2scan --set strained --count 1024 --device gpu --precision fp32`
   - the same with `--set airss --airss-dir ...`, then `--precision fp64 --optimizers lbfgs`;
   - then `--tools turbomace --refill eager,auto,0.5`.
   - Record the tables in PERF_NOTES.md and the README Performance section.
3. Run the CUDA test variant (sync count with the GPU cell list), and `tests/test_torchsim.py` on GPU (the skin-rule refactor touched the adapter).
4. Known simplifications to revisit if the benchmark says so:
   - Neighbour lists are rebuilt for the whole batch on a refill (not spliced per system).
   - FIRE 2.0 does not re-evaluate forces after its half step back.

## Log
- 2026-10-29: plan agreed. Started implementation.
