# `TM_REGEN_ONCE` and `TM_TILE_DEV_KEEP` as defaults: capacity and speed (#105)

Both switches were opt-in in #105 round 2 (`../cuda-tiled-r2-2026-11-17/`). These runs compare the new defaults with
both switches off (`TM_REGEN_ONCE=0 TM_TILE_DEV_KEEP=0`, the earlier default) in one build, to show that no system
that ran before stops running or gets slower.

- **Hardware:** one A100-SXM4-80GB, 16 cores and 240 GB of host memory of an Ice Lake node (BlueBEAR, 17 November 2026).
- **Code:** branch `cuda-tiled-default-105` on main `f88cec06`: `6536f8bc` (jobs 62004341 and 62004343), `21e1b5f5`
  (jobs 62011809 and 62019956; it adds the rule that graphs from 2^31 edges are never materialised, and test changes),
  `6e7c0d25` (job 62021574; it adds the repeat with stored edges described under "At the capacity limit") and
  `b0a3f1f0` (job 62023581; the branch merged with main `b70d95b9`, the tree of the PR).
- **Model and system:** MACE-OMAT-0 medium, spline radial functions (`spline_tol=1e-7`), rattled periodic SrTiO3.
- **Runs:** every case once with the defaults (`-on`) and once with both switches off (`-off`), alternated.
  - `runs-<job>.jsonl`: `compute()` with forces and stress and a new neighbour list every call, `prof.py N PREC CALLS`
    of `../cuda-tiled-r2-2026-11-17/` (one first call, `WARM` warm-up calls, then the timed calls `calls_s`).
  - `cap-<job>.jsonl`: `cap.py` here. `seq`: `compute()` at 10.0M, 10.0M, 25.4M, 25.4M and 10.0M atoms in one process.
    `md`: `turbomace.md`, NVT Langevin at 600 K, 2 fs, skin 0.1 A, so the list is rebuilt during the run. `relax`:
    `turbomace.relax` with a fixed cell, skin 0.02 A, a convergence limit that is not reached. The records hold the
    wall time, the drivers' out-of-memory retries (`oom_retries`) and workspace releases, the final energy and the sum
    of absolute positions, and the engine's memory report after the run.
  - `a.sh` to `f.sh`, `common.sh`: the job scripts (`<project>` and `<home>` stand for local paths; the build
    and environment helpers they call are not archived). The relaxations of `b.sh` failed on an error in the first
    `cap.py` (the optimizer passed by name), their records are left out, and `c.sh` repeats them with the `cap.py` here.

Energies, force sums and final positions are identical between the two runs of every pair below.

## `compute()`, seconds per call

| Atoms | Switches off | Defaults | Device used, off -> defaults | What the defaults do |
|---|---|---|---|---|
| 10.0M fp32 | 24.55, 24.55 / 24.53, 24.55 | 22.98, 22.99 / 22.99, 22.98 | 54.4 -> 73.0 GiB | edges materialised (3.4 GiB), 59 tiles in 15.0 GiB of device keep |
| 12.0M fp32 | 30.31, 30.25, 30.23 | 29.83, 31.03, 29.88 | 63.6 -> 72.1 GiB | 34 tiles in 8.6 GiB of device keep; no room for the edges |
| 13.0M fp32 | 37.49, 37.53, 37.59 | 37.46, 37.50, 37.55 | 62.8 -> 66.2 GiB | 14 tiles in 3.4 GiB of device keep |
| 14.0M fp32 | 40.66, 40.58, 40.46 | 40.56, 40.45, 40.46 | 67.4 GiB | nothing (no room) |
| 16.1M fp32 | 45.80, 45.85 | 45.89, 45.97 | 57.1 GiB | nothing (host offload) |
| 20.1M fp32 | 64.08, 64.05 | 64.05, 64.05 | 63.8 GiB | nothing (host offload) |
| 22.1M fp32 | 70.37, 70.35 | 70.46, 70.32 | 69.8 GiB | nothing (host offload) |
| 6.5M fp64 | 32.38, 32.37 | 32.27, 32.26 | 66.2 GiB | nothing (no room) |
| 7.5M fp64 | 41.64, 41.69, 41.76 | 41.72, 41.79, 41.81 | 60.0 GiB | nothing (host offload) |
| 9.0M fp64 | 50.21, 50.10 | 50.01, 49.97 | 63.4 GiB | nothing (host offload) |
| 11.1M fp64 | 70.83, 70.71 | 70.76, 70.67 | 70.1 GiB | nothing (host offload) |

The merged tree `b0a3f1f0` repeats the 10.0M pair (job 62023581): 24.29, 24.30 s with both switches
off and 22.80, 22.80 s with the defaults (4.39e5 atom-steps/s), 54.4 -> 73.0 GiB, the same energy and force sum.

One call of the 12.0M run with the defaults took 31.03 s (the other two 29.83 and 29.88 s); it is not explained.

## At the capacity limit: the counts-only graph after a host-offload call (jobs 62004341, 62019956, 62021574)

Requests of 25.3M, 25.6M and 25.74M atoms give 25,442,240, 25,738,080 and 25,888,585 atoms. At 25.89M the second call
ran out of device memory, with the defaults and with both switches off (no record). The cause is not
the switches but the rule of #105 round 2 that takes the counts-only graph after a call with the host offload: with
`TM_COUNTS_OFFLOAD=0` (the stored list and graph build, the rule before) three calls run. From `6e7c0d25` on,
`compute()` repeats such a call once with the stored rule and keeps to it for that model.

| Atoms | Build and settings | First call | Later calls |
|---|---|---|---|
| 25.89M | `6536f8bc`, defaults and both switches off; `21e1b5f5`, both off with `TM_DEBUG=1` | ran | out of memory |
| 25.89M | `21e1b5f5`, `TM_COUNTS_OFFLOAD=0`, both switches off | 129.9 s | 124.5, 124.6 s |
| 25.89M | `21e1b5f5`, `TM_COUNTS_OFFLOAD=0`, defaults | 128.1 s | 124.0, 123.9 s |
| 25.89M | `6e7c0d25`, defaults (the second call is repeated with the stored rule) | 128.0 s | 126.2, 125.1, 124.3 s |
| 25.74M | `21e1b5f5`, both switches off (counts-only graph) | 126.9 s | 121.3, 121.2 s |
| 25.74M | `6e7c0d25`, defaults (counts-only graph) | 126.9 s | 122.5, 121.1 s |
| 25.44M | `6e7c0d25`, defaults (counts-only graph) | 94.6 s | 89.5, 89.5 s |

The run of `6e7c0d25` at 25.89M with `TM_DEBUG=1` prints the repeat once, in the second call, and ends with the
energy and force sum of the `TM_COUNTS_OFFLOAD=0` runs.

## Sizes mixed in one process (`seq`, job 62004343)

| Call | Switches off | Defaults |
|---|---|---|
| 10.0M, first | 25.29 s | 24.85 s |
| 10.0M | 23.93 s | 22.91 s |
| 25.4M, first | 96.36 s | 96.64 s |
| 25.4M | 88.40 s | 88.58 s |
| 10.0M again | 26.70 s | 26.17 s |

The 25.4M calls use the host offload and 4k-row tiles in both runs; the device keep and the kept edges of the 10.0M
calls are released for them.

## MD and relaxation

| Run | Switches off | Defaults | Out-of-memory retries (both) |
|---|---|---|---|
| MD 10.0M fp32, 8 steps, 8 rebuilds | 27.53 s per step | 26.13 s | 0 |
| MD 13.0M fp32, 6 steps, 7 rebuilds | 43.26 s | 43.35 s | 0 |
| MD 20.1M fp32, 6 steps, 17 rebuilds | 131.10 s | 131.14 s | 5 |
| MD 6.5M fp64, 6 steps, 7 rebuilds | 43.21 s | 43.26 s | 0 |
| L-BFGS 2.17M fp32, 9 evaluations, 9 rebuilds | 4.98 s per evaluation | 4.91 s | 0 |
| FIRE 8.0M fp32, 9 evaluations, 1 rebuild | 18.85 s | 18.06 s | 0 |
| L-BFGS 8.0M fp32, 9 evaluations, 9 rebuilds | 36.91 s | 37.05 s | 0 |
| FIRE 16.1M fp32, 7 evaluations, 1 rebuild | 45.17 s | 45.22 s | 0 |
| L-BFGS 5.0M fp64, 7 evaluations, 7 rebuilds | 40.86 s | 40.98 s | 0 |

No relaxation released the workspace for the optimizer (`workspace_releases` 0). The MD run at 20.1M atoms has 5
out-of-memory retries with the defaults and with the switches off (the host offload is in use there and the switches
are inactive). L-BFGS at 8.0M fp32 and 5.0M fp64, FIRE at 16.1M and MD at 20.1M use the host offload, so the switches
are inactive in them. Device memory after the run, off -> defaults: MD 10.0M 62.5 -> 75.2 GiB, FIRE 8.0M 47.6 -> 73.6 GiB.

## Tests

- `6536f8bc` (job 62004341): the tiling, memory and rebuild-path tests 48 passed on the default path and with
  `TM_JIT=0 TM_GRAPH=0`. `tests/md tests/relax`: 4 failed, all on the assertion that the engine reports a counts-only
  graph after the run (with the default the edges are materialised). CUDA suite (`-m "cuda and not slow"`): 440 passed,
  41 skipped, 3 failed (two of those four, and `test_kernel_conv_fuse.py::test_cuda_fused_sender_matches[fp64]`,
  which fails on main).
- `21e1b5f5` (job 62011809), after those tests were changed to run with `TM_REGEN_ONCE=0` and with its default: the
  tiling, memory and rebuild-path tests 48 passed; `test_cuda_int64_edges.py` with the slow tests 6 passed, with the
  defaults and with both switches off; `tests/md tests/relax` 494 passed, 6 skipped. The CUDA suite and the
  `TM_JIT=0 TM_GRAPH=0` path were not repeated on this commit.
- `6e7c0d25` (job 62021574), with the repeat with stored edges and its test: the tiling, memory and rebuild-path tests
  49 passed. Nothing else was repeated on this commit.
- `b0a3f1f0` (job 62023581), the branch merged with main `b70d95b9`: the tiling, memory and rebuild-path tests 49
  passed on the default path and with `TM_JIT=0 TM_GRAPH=0`; `tests/md tests/relax` 494 passed, 6 skipped; CUDA suite
  (`-m "cuda and not slow"`) 443 passed, 41 skipped, 1 failed
  (`test_kernel_conv_fuse.py::test_cuda_fused_sender_matches[fp64]`, which fails on main).
