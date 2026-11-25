# MD and relaxation drivers above 2M atoms on CUDA (#499)

- **Hardware:** one A100-SXM4-80GB on an Ice Lake node of BlueBEAR (8 cores, 200-240 GB of host memory), 24 November 2026.
- **Code:** branch `cuda-large-drivers-499` on main `e96bb84b`: `4ee04039` (jobs 62856706, 62857287, 62876043: the
  lean L-BFGS step and the whole-step retry), `e5845b88` (jobs 62878600, 62881605: plus the learned rebuild release);
  rebased on main `3a3e05c3` (job 62886349, the same changes).
- **Model and systems:** MACE-OMAT-0 medium (`spline_tol=1e-7`), fp32, rattled periodic SrTiO3 from
  `bench.plan.probe.perovskite`.
- **Scripts:** `run.py` (one record per run, `RUN_JSON` lines; `lbfgsmem` times the L-BFGS step alone on random rows,
  `relax` runs `turbomace.relax`, `md` runs `turbomace.md` NVT Langevin at 600 K with 2 fs steps), `j1.sh`-`j5.sh`
  (the jobs), `env.sh` (modules and environment). `runs-<job>.jsonl` are the records. Paths are replaced by
  `<project>`, `<worktree>`, `<home>`, `<account>`.
- **PyTorch:** jobs 62856706-62881605 overwrote `PYTHONPATH` after the modules were loaded and so ran the PyTorch
  2.15 that pip had put in the venv (62881605 records it); job 62886349 ran the module's PyTorch 2.7.1 (recorded)
  and repeats the L-BFGS comparisons and the 19.7M run. The tables give 62886349 where it has the case.

## L-BFGS: the history as rings, written in place from 2^20 rows

The step alone on 2,162,688 random rows (`lbfgsmem`, memory 20; one row vector = 24 bytes per row, 52 MB):

| Step | Torch pool growth (row vectors) | Peak allocated (row vectors, state included) | ms per step (steady) |
|---|---|---|---|
| graphed (`TM_LBFGS_LEAN=0`, the step of main) | 584 | 370 | 78.6-82.6 |
| in place (default from 2^20 rows) | 15 | 58.5 | 58.1-59.6 |

Job 62886349 (PyTorch 2.7.1); 62856706 and 62881605 (2.15) give the same counts. Both steps give the same positions
bit for bit (`xsum`). The peak of the in-place step is the 2 x 20 history, `prev_x`,
`prev_g`, the inputs and about 14 vectors of temporaries; `LBFGS.work_vectors` reports 2 m + 2 + 16.

Relaxations (`relax`, L-BFGS, fmax unreachable, skin 0.02 A), seconds per evaluation:

| Atoms | Graphed step | In-place step | Notes |
|---|---|---|---|
| 2.17M, fixed cell, 8 steps (62886349) | 4.90 | 5.30 | energies agree to 3e-11 (different engine plans) |
| 2.17M, `ExpCell`, 8 steps (62856706) | 5.55 | 6.10 | |
| 8.0M, fixed cell, 6 steps (62886349) | failed (PyTorch caching-allocator assertion `use_count > 0` in the step's graph capture, 2.7.1 and 2.15) | 17.9 | in place: host keep of 238 tiles, no host offload |
| 16.1M, fixed cell, 4 steps (62878600) | out of memory in the step (7.5 GiB for the graph) | 77.2 | host offload |

At 2.17M atoms the in-place step leaves the engine 19 GiB more (torch's pool 3.2 instead of 19.9 GiB): the engine
then keeps every layer's conv chain (a 62 GiB plan, mask 3, no replay) instead of replaying layer 0 with a 16.5 GiB
host keep, and with that plan neither the materialised edges nor the whole-tile gh rows fit, so it regenerates the
edges in every pass, 8% slower per call (`TM_DEBUG=1` choices in job 62876043, `dbg-*`). The cost is the tile
planner's choice of keep over regen-once (`cuda_plan.cu`, #500's planner), not the optimiser.

## Whole-step retry after an allocation failure

`_advance` restores the batch fields and the optimiser state and repeats the whole step when anything in it runs out
of memory (before, only the optimiser step was repeated). Tested by `test_out_of_memory_after_the_optimizer_step_repeats_the_whole_step`
(an injected failure in the cell update, both L-BFGS paths: the same relaxation bit for bit).

## MD near the device limit

| Run | s per step | Rebuilds | OOM retries | Syncs / steps | Notes |
|---|---|---|---|---|---|
| 15.99M, skin 0.1, `TM_MD_RESERVE_STEPS=4`, 10 steps | 50.50 | 9 | 0 | 11 / 10 | the reservation no longer starves the rebuild |
| 15.99M, skin 0.1, no reservation, 10 steps | 50.36 | 9 | 0 | 11 / 10 | |
| 15.99M, skin 0.5, no reservation, 16 steps | 53.25 | 4 | 0 | 14 / 16 | two speculative 2-step chunks |
| 15.99M, skin 0.5, `TM_MD_RESERVE_STEPS=4`, 16 steps | 54.33 | 4 | 0 | 14 / 16 | the same chunks: the reservation buys nothing |
| 22.60M, skin 0.5, 8 steps (counts-only graph) | 83.71 | 2 | 0 | 9 / 8 | real-model MD beyond 22M atoms; 1.3 GiB free, so no chunk |
| 19.72M, 8 steps, twice in one process (main's rebuild rule) | 91.23, 89.78 | 5, 5 | 2, 2 | 11 / 8 | the two runs agree bit for bit |
| 19.72M, 8 steps, twice in one process (learned rebuild release) | 82.22, 71.58 | 4, 2 | 1, 0 | 10, 8 / 8 | rounding-level difference between the two runs (different rebuild histories) |
| 19.72M, the same on main `3a3e05c3`, PyTorch 2.7.1 (62886349) | 80.07, 71.05 | 4, 2 | 1, 0 | 10, 8 / 8 | |

Each out-of-memory retry at 19.7M is a skin rebuild that kept the engine's workspace (10.2 GiB free against the
7.0 GiB the counts-only search rule asks for) followed by an engine call that failed in `cudaMalloc` with 0.96 GiB
free; the driver then requeued the structure. With the learned release, the first such failure marks the batch
size and later rebuilds release the workspace before the search (`TM_REBUILD_LEARN=0`: the old rule).

The first call at 24-25M atoms (17-20 s above the steady call) is engine-side and is handled on the #500 branch.
