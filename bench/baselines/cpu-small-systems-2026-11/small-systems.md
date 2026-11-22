# CPU: per-call cost at 3-200 atoms (#286)

Investigation, no engine change. Main 007aaee (wave 1 merged). MACE-OMAT-0 medium (`omat.tmace`), energy + forces +
virial, ISA build `v4` (as selected on the node). Machine: BlueBEAR Ice Lake node, 2 x Xeon Platinum 8360Y (36 cores per
socket, no SMT), exclusive node, socket 0 pinned (`numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores`,
`OMP_PROC_BIND=close`), governor `performance`, transparent huge pages `always`. Everything is a median of per-process
medians; every process is fresh. Raw records: `sweep-61650152.jsonl.gz`, `sweep2-61665029.jsonl.gz`; every table
(including the ones not repeated here): `tables.md` (sweep), `tables2.md` (small-cell profiles), `tables3.md` (modes).

## Jobs and commands

| What | Job | Command (scripts in this folder) |
| --- | --- | --- |
| Setup of the worktree | 61649213 | `setup_wt_thin.sbatch` (orchestrator) |
| Sweep: stages D (machine, OpenMP micro-costs, regions per call), A (sizes x precision x 1/2/4/8/16 threads x graph/compute/ASE, 5 fresh processes per case, 3 at 1-2 threads), B (40-atom modes, 8 processes per variant and precision), C (wait policy) | 61650152 (52 min) | `sbatch --export=ALL,STAGES=D:A:B:C sweep.sbatch` |
| Mode follow-up: 40 atoms, 16 threads, old paths of the wave-1 switches, 12 processes per variant and precision | 61665029 | `sbatch sweep2.sbatch` |
| Tables | 61664613, 61664882, 61666475 | `analyze.py`, `an2.py`, `an3.py` through `short.sbatch` |
| Tests of the scripts (Sapphire Rapids node, not used for any number) | 61649953, 61650011, 61650048, 61650148, 61651842, 61652194 | |

`small_bench.py` is the instrument: one process = one precision and thread count, all cases and modes inside. Per case and
mode: 5 warm-up calls, at least 20 (up to 150, 0.5 s) timed calls, 20 calls with the engine time record on
(`set_profiling`, per-call `profile()`), 40 calls with `perf_counter` wrappers around the Python pieces of
`compute()` / the ASE calculator (the wrappers stay off during the timed and profiled calls), and 5 calls counted by an
`LD_PRELOAD` shim (`gompcount.c`) that counts `GOMP_parallel*`. The cases are SrTiO3 supercells (5, 10, 20, 40, 80, 135,
200 atoms, rattled 0.02 A, as `cpu_case_bench.py`), wurtzite ZnO (4 and 32 atoms, non-cubic cell), H2O and C6H6
(isolated, no stress). ASE mode: `atoms.set_positions(P[i % 8])` (random 0.002 A displacements, so the skin list is reused
and the calculator recomputes) followed by `get_forces()`, both inside the timed call; stress is computed with the
forces for periodic cells as the calculator does. Graph mode: `compute_graph` on a cached graph. `compute` mode:
`model.compute([atoms])`. The 1- and 2-thread rows have 3 processes, the others 5.

## 1. Call time and best thread count

16 threads, ms per call (graph / `compute()` / ASE), and the thread count that gave the lowest graph-mode time among 1, 2,
4, 8, 16 (threads above 16 were not measured here, see #285).

| atoms | edges | fp64 graph | fp64 compute | fp64 ASE | fp64 best (ms) | fp32 graph | fp32 compute | fp32 ASE | fp32 best (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 5 | 370 | 1.903 | 2.171 | 2.289 | 8 thr (1.757) | 1.311 | 1.460 | 1.694 | 8 thr (1.040) |
| 10 | 740 | 2.232 | 2.505 | 2.548 | 16 | 1.306 | 1.428 | 1.806 | 16 |
| 20 | 1480 | 2.746 | 2.966 | 3.118 | 16 | 1.739 | 1.966 | 2.155 | 16 |
| 40 | 2960 | 4.222 | 4.664 | 4.725 | 16 | 2.513 | 2.837 | 3.095 | 16 |
| 80 | 5920 | 7.206 | 7.459 | 7.563 | 16 | 4.396 | 4.848 | 4.914 | 16 |
| 135 | 9990 | 11.270 | 11.783 | 11.894 | 16 | 7.019 | 7.389 | 7.371 | 16 |
| 200 | 14800 | 15.940 | 16.626 | 16.695 | 16 | 9.285 | 9.840 | 9.940 | 16 |

Small cells (graph mode, ms; threads 1 / 2 / 4 / 8 / 16):

| case | atoms | fp64 | fp32 |
|---|---|---|---|
| H2O | 3 | 1.161 / 0.721 / 0.550 / **0.508** / 0.564 | 0.620 / 0.430 / 0.340 / **0.325** / 0.360 |
| ZnO wurtzite | 4 | 4.792 / 2.628 / 1.525 / **1.453** / 1.760 | 2.837 / 1.589 / 0.938 / **0.911** / 1.237 |
| C6H6 | 12 | 4.698 / 2.684 / 1.601 / 1.117 / **0.872** | 2.538 / 1.538 / 0.942 / 0.689 / **0.570** |
| ZnO wurtzite | 32 | 33.18 / 17.91 / 9.785 / 5.509 / **3.260** | 19.66 / 10.55 / 5.847 / 3.282 / **2.162** |

- Up to 16 threads every cell of 10 or more atoms is fastest at 16 threads. At 3-5 atoms 8 threads is fastest:
  5 atoms 8 against 16 threads is -7.7% (fp64) and -20.7% (fp32) in graph mode, 4-atom ZnO -17% and -26%; in ASE mode the
  best is 8 threads at 5 atoms (-3% fp64, -16% fp32) and 4 threads for ZnO-4 (fp64).
- Speed-up of 16 threads over 1 thread (graph, SrTiO3): fp64 5 atoms 3.1x, 10 4.9x, 20 7.6x, 40 9.7x, 80 11.2x, 135 12.4x, 200
  12.8x; fp32 40 9.5x, 200 12.7x. The 40-atom call is the first size above about 60% parallel efficiency at 16 threads.
- 8 against 16 threads at 10 atoms: 16 wins by 17% (fp64) and 18% (fp32).

## 2. Where the engine call goes (graph mode, share of the profiled call)

Engine time record (#284), 16 threads, SrTiO3. Ops are forward + backward, "stages" are everything outside the ops
(geometry, harmonics, zero_grad, dE/dvec, forces, virial, ...). The full per-op table is in `tables.md` (A2).

| atoms | fp64 call ms | conv | linear + elem_linear | symcon | zbl | other ops | stages | outside the engine (Python, binding, output) |
|---|---|---|---|---|---|---|---|---|
| 5 | 1.940 | 61% | 27% | 4% | 1.0% | 3% | 2.0% | 0.025 ms (1.3%) |
| 10 | 2.273 | 55% | 31% | 6% | 1.3% | 3% | 2.4% | 0.021 ms (0.9%) |
| 20 | 2.756 | 59% | 26% | 7% | 1.3% | 3% | 2.1% | 0.021 ms (0.8%) |
| 40 | 4.191 | 59% | 27% | 7% | 1.3% | 2% | 2.4% | 0.023 ms (0.5%) |
| 135 | 11.283 | 70% | 17% | 9% | 0.7% | 1% | 1.1% | 0.034 ms (0.3%) |
| 200 | 15.960 | 70% | 17% | 9% | 0.5% | 1% | 1.0% | 0.043 ms (0.3%) |
| 5 (fp32) | 1.311 | 55% | 22% | 4% | 1.4% | 4% | 3% | 0.027 ms (2.0%) |
| 40 (fp32) | 2.526 | 62% | 23% | 6% | 1.9% | 3% | 3.1% | 0.024 ms (0.9%) |
| 200 (fp32) | 9.293 | 73% | 15% | 7% | 0.9% | 1% | 1% | 0.029 ms (0.3%) |

The Python front end of the graph call is 0.02-0.04 ms at every size and thread count (profile: wall of
`compute_graph` minus engine time).

## 3. Fixed cost per call (does not scale with atoms)

Two views, which differ for a reason:

**a. Floor measured directly.** H2O (3 atoms, 6 edges): 0.564 ms (fp64) / 0.360 ms (fp32) at 16 threads, 0.508 / 0.325
at the best thread count (8), 1.161 / 0.620 at one thread. Composition (profiled, ms; fp64 at 16 threads | at 1 thread):
linear 0.244 | 0.512 (42% | 44%), symcon 0.069 | 0.311, elem_linear 0.068 | 0.177, conv 0.063 | 0.097, other ops
0.054 | 0.023, stages 0.027 | 0.010, outside the engine 0.020. So even with three atoms the linear layers, the element-wise linear layers and the symmetric contraction take 0.38 ms
of the 0.58 ms call at 16 threads (1.0 of 1.17 ms at one thread; the linear layers read their weights once per layer
with no work to amortise it, inferred), and the node-op time does not shrink much with threads (0.244 against 0.512 ms: 16 threads gain 2.1x only).

**b. Intercept of a straight-line fit of the call against atoms (5-200 atoms, graph mode).**

| precision | threads | intercept a (ms) | slope (us/atom) | fixed share at 5 atoms | at 40 atoms |
|---|---|---|---|---|---|
| fp64 | 1 | 0.44 | 1018 | 7% | 1% |
| fp64 | 4 | 1.09 | 267 | 45% | 9% |
| fp64 | 8 | 1.20 | 139 | 69% | 18% |
| fp64 | 16 | 1.42 | 72.6 | 75% | 34% |
| fp32 | 1 | 0.49 | 589 | 13% | 2% |
| fp32 | 8 | 0.74 | 82 | 71% | 18% |
| fp32 | 16 | 0.96 | 42.6 | 73% | 38% |

The fit intercept at 16 threads (1.42 ms fp64, 0.96 ms fp32) is larger than the measured floor (0.56 / 0.36 ms) because
the per-atom cost is not linear: at 5-20 atoms the cost per atom is much higher than at 200 (the fit residual reaches
0.13-0.31 ms). The intercept's split (fit of each op against atoms, `tables.md` A3b, fp64 16 threads): conv 0.68 ms (48%),
linear 0.43 (31%), elem_linear 0.11, symcon 0.04, zbl 0.03, everything else under 0.1 ms in total. Conv at 5 atoms
(370 edges) takes 1.18 ms at 16 threads, 1.09 ms at 8, 4.20 ms at 1: 3.6x speed-up only (at 40 atoms 12.8x). Conv
parallelism at 5 atoms is therefore nearly exhausted at about 4-8 threads (inferred: the receiver loop has five
nodes; the code was not read for this).

**Where the fixed time goes, ranked** (16 threads, fp64, per call):
1. Conv at few edges: 0.6-1.2 ms at 5-10 atoms (55-61% of the call), does not scale past 4-8 threads.
2. Linear layers: 0.25 ms already at 3 atoms, 0.4-0.55 ms at 5-10 atoms, 0.85 ms at 40 atoms (20-27% below 40 atoms).
3. OpenMP region start-up: 45 regions per call at 5-20 atoms, 54 at 40 atoms and above (44 for C6H6, 33 / 32 at one thread;
   no barrier or loop-end calls outside regions; `compute()` has one more at 80+ atoms). An empty region costs 2.83 us at
   16 threads, 1.80 at 8, 1.08 at 4 (micro-benchmark `ompmicro.c`, warm threads). 54 x 2.83 us = 0.153 ms is 3.6% of the
   40-atom fp64 call and 6.1% of fp32; 45 x 2.83 us = 0.127 ms is 6.7% (fp64) and 9.7% (fp32) at 5 atoms. This is a lower
   bound of the fork-join cost (empty regions, no imbalance wait), and an estimate, not a measurement of the engine.
4. Symcon 0.08-0.3 ms (4-7%), stages 0.03-0.1 ms (2%), ZBL 0.02-0.05 ms.
5. Python front end of the engine call 0.02-0.04 ms (0.3-2%).

## 4. compute() and ASE: engine / Python / neighbour list

16 threads, ms (A4 of `tables.md`). "Extra" = call minus graph-mode call.

| atoms | prec | graph | compute | extra | of which build_graph + finish | ASE | extra | of which check_state, skin check, finish |
|---|---|---|---|---|---|---|---|---|
| 5 | fp64 | 1.903 | 2.171 | 0.268 (12%) | 0.105 + 0.037 | 2.289 | 0.386 (17%) | 0.161, 0.049, 0.040 |
| 40 | fp64 | 4.222 | 4.664 | 0.442 (9.5%) | 0.231 + 0.041 | 4.725 | 0.503 (11%) | 0.174, 0.077, 0.045 |
| 135 | fp64 | 11.270 | 11.783 | 0.513 (4.4%) | 0.264 + 0.052 | 11.894 | 0.624 (5.2%) | 0.166, 0.120, 0.058 |
| 200 | fp64 | 15.940 | 16.626 | 0.686 (4.1%) | 0.362 + 0.064 | 16.695 | 0.755 (4.5%) | 0.184, 0.171, 0.072 |
| 5 | fp32 | 1.311 | 1.460 | 0.149 (10%) | 0.107 + 0.038 | 1.694 | 0.383 (23%) | 0.171, 0.052, 0.041 |
| 40 | fp32 | 2.513 | 2.837 | 0.324 (11%) | 0.200 + 0.036 | 3.095 | 0.582 (19%) | 0.148, 0.059, 0.038 |
| 135 | fp32 | 7.019 | 7.389 | 0.370 (5%) | 0.375 + 0.043 | 7.371 | 0.352 (4.8%) | 0.197, 0.115, 0.046 |
| 200 | fp32 | 9.285 | 9.840 | 0.555 (6%) | 0.330 + 0.043 | 9.940 | 0.655 (7%) | 0.159, 0.126, 0.046 |

- `compute()`: neighbour list 0.1-0.36 ms (native, parallel, with the int32 hand-off of wave 1), `_finish` 0.04-0.06 ms,
  feature and binding cost below 0.01 ms. The rest of the extra (0.03-0.2 ms) is inside `compute_graph` and is not
  separated (inferred: forming the image shifts in the engine; no measurement).
- ASE: ASE's own `check_state` costs 0.15-0.20 ms at every size, the skin check 0.05-0.17 ms (grows with atoms), `_finish`
  0.04-0.07 ms, and about 0.1 ms is in the rest of the calculator and ASE (atoms copy, bookkeeping, `set_positions`).
  The neighbour list is not rebuilt in these runs (skin reuse).
- Not understood: the 40-atom fp32 ASE call is 0.26 ms (9%) slower than `compute()` (3.095 against 2.837 ms, five
  processes each, 3.07-3.14 against 2.82-2.85), while fp64 ASE and compute differ by 0.06 ms; at 135 atoms fp32 they are equal.
  Skin-list edges beyond the cutoff would explain it but were not counted in ASE mode.
- The cost relative to the engine call is largest at 5-40 atoms (10-23%) and below 7% from 135 atoms.

## 5. Wait policy and spin count (no code change)

Change of the call against the default (graph mode; ASE mode shows the same order, with smaller losses for passive, for example fp64 16 threads +30% at 5 atoms and +13% at 40), medians of 3
processes per variant, rounds interleaved. Full tables: `tables.md` (C).

| variant | 5 atoms | 20 | 40 | 135 | 200 |
|---|---|---|---|---|---|
| fp64, 16 thr, `OMP_WAIT_POLICY=active` | +0.4% | 0.0% | -0.6% | +0.2% | 0.0% |
| fp64, 16 thr, `OMP_WAIT_POLICY=passive` | +42% | +22% | +14% | +6.0% | +4.5% |
| fp64, 16 thr, `GOMP_SPINCOUNT=0` | +44% | +23% | +15% | +6.9% | +4.5% |
| fp64, 16 thr, `GOMP_SPINCOUNT=10000` | +0.7% | 0.0% | 0.0% | +0.3% | +0.2% |
| fp64, 16 thr, `GOMP_SPINCOUNT=1e8` | +0.4% | +0.1% | -0.5% | 0.0% | 0.0% |
| fp32, 16 thr, `active` | +3.0% | -0.3% | -0.5% | +0.1% | +0.1% |
| fp32, 16 thr, `passive` | +60% | +38% | +30% | +8.9% | +7.5% |
| fp32, 16 thr, `GOMP_SPINCOUNT=10000` | +5.9% | +1.1% | +0.8% | +0.4% | +0.2% |
| fp64, 4 thr, `passive` | +14% | +8.5% | +3.3% | +0.5% | +0.5% |

Micro-benchmark (warm threads; `ompmicro`, default policy; 16 threads): empty region 2.8 us, barrier 1.0 us; passive or
`GOMP_SPINCOUNT=0`: 18.2 us and 9.2 us. With a 300 us main-thread gap between regions (the Python side of an ASE step)
`GOMP_SPINCOUNT=1000` already loses the spin (10.6 us per region), `100000` and the default do not (2.9-3.0 us). The ASE
tables confirm that the default spin survives the Python gap (0.3-0.5 ms) without loss.

Conclusion: keep the default (spinning). `active` and a very large spin count give nothing measurable (within +-1% at all
sizes except fp32 5 atoms, +3% for active); `passive` or `GOMP_SPINCOUNT=0` cost 4.5-60%. Do not set them for TurboMACE.

## 6. The two 40-atom modes

The bimodality recorded in `TODO.md` (now `../todo-records-2026-11-22/RECORDS.md`) (fp64 4.58 or 4.9 ms, fp32 2.72 or 2.90 ms at 16 threads, job 61598293) is **not
present on main 007aaee**: in each of the 11 variants of placement, wait policy and ASLR of stage B (8 fresh processes per
variant and precision, 176 processes) the processes agree within 0.2-1.5% (default variant fp64 4.20-4.23 ms, fp32
2.49-2.52 ms; graph mode, 40 atoms, 16 threads), and so do the 5 processes per precision of stage A and the 12 of the follow-up. Ruled out as selectors (no mode to select on main, so "ruled
out" means: no effect on the spread or the median beyond 1.5%): `OMP_WAIT_POLICY` (active/passive change the level, not
the spread), `GOMP_SPINCOUNT`, ASLR off (`setarch -R`), `OMP_PROC_BIND=false` and `spread`, and three different 16-core sets of
socket 0 (the first, second and last 16 cores; the threads were on the cores the pinning gave).

The follow-up (job 61665029, `sweep2.sbatch`; 12 fresh processes per variant) switched the wave-1 paths back one at a time:

| 40 atoms, 16 thr, graph, per-process median (ms) | fp64 | fp32 |
|---|---|---|
| main | 4.22-4.29, median 4.238 (single mode) | 2.52-2.54, 2.533 (single mode) |
| `TM_ALIGN=0` (unaligned arena, before #297) | **two modes**: 4.22-4.29 (8 processes) and 4.36-4.37 (4) | **two modes**: 2.52-2.55 (7) and 2.61-2.62 (5) |
| `TM_CONV_RECV=0` (old conv receiver, before #287) | 4.55-4.60 (single mode) | 2.67-2.70 (single mode) |
| `TM_ALIGN=0 TM_CONV_RECV=0` (both) | **two modes**: 4.57-4.60 (6) and 4.87-4.99 (6) | **two modes**: 2.67-2.69 (4) and 2.85-2.87 (8) |
| `TM_ACT_SIMD=0` | 4.22-4.26 (single mode) | 2.51-2.54 (single mode) |
| `TM_SYMCON_TABLE=0` | 4.24-4.31 (single mode) | 2.53-2.56 (single mode) |

With both switches off the two modes are 4.57 / 4.97 (fp64) and 2.68 / 2.86 (fp32): the values recorded in `TODO.md` (now `../todo-records-2026-11-22/RECORDS.md`)
for the old main (4.58 / 4.9 and 2.72 / 2.90). **The bimodality came from the unaligned arena and tables: the mode is
set per process, and 64-byte alignment (#297, `TM_ALIGN`, on main) removes it.** What exactly selects the mode inside
a process with the unaligned arena (the low bits of the address malloc returned: cache-line or 4 KiB aliasing between
buffers, or a split of lines that two threads write) was not measured; that is inferred from the effect of alignment
and from the independence from placement, wait policy and ASLR. The slow mode costs 3% (fp64) and 4% (fp32) of the
call with only `TM_ALIGN=0`, and 9% / 7% with the old receiver kernel as well (the old receiver kernel is more
sensitive). Not tested: other sizes with `TM_ALIGN=0`, whether the mode follows the arena base address (it was not
recorded), and the old main itself (no built copy of 43d2fdf is left; the switches reproduce the numbers instead).

## 7. Ranked recommendations (by measured share of the 5-40 atom call at 16 threads)

1. **Conv at small edge counts (55-61% of the call at 5-40 atoms, fp64; 55-62% fp32).** It does not scale from 8 to 16 threads
   at 5 atoms (1.09 against 1.18 ms) and has the largest fixed part (0.68 ms of the 1.42 ms intercept). Children
   #288, #289, #290 reduce its work; none addresses its parallel grain at few nodes. Candidate: size the number of
   threads (or the grain) of the conv loops by the node and edge count, so 5-10 atoms run on 4-8 threads. Worth up to
   8% (fp64) and 21% (fp32) at 5 atoms, which is what 8 threads already gives.
2. **Linear layers (20-31% at 5-40 atoms; 0.25 ms of a 0.56 ms floor at 3 atoms).** #302 (own small-GEMM kernel).
   The share is the same at 1 thread (44% of the 3-atom call), so it is weight traffic and not region start-up.
3. **OpenMP region start-up (a lower bound of 3.6-6.7% fp64 and 6.1-9.7% fp32 at 5-40 atoms: 45-54 regions x 2.8 us).**
   #300 then measured it (no-go): size thresholds that run the small regions without a team were bit-identical but
   changed the call by -2.0% at best (fp32, 40 atoms, 16 threads) and by -0.6% to +0.5% elsewhere, so the estimate
   above is an upper bound that is not reached (inferred). 54 regions per call at 16 threads and 33 at one thread (#300) agree
   with the counts here (45 at 5-20 atoms, 54 from 40 atoms). Rank 1 and 2 are larger.
4. **Symmetric contraction (4-7% at 5-40 atoms, 9% at 135-200 atoms).** #306.
5. **ASE calculator front end (0.35-0.58 ms, 10-23% at 5-40 atoms, 5-7% at 135-200):** `check_state` 0.15-0.20 ms is
   ASE's own comparison and is the largest single piece; the rest is the skin check, `_finish` and the calculator
   body. A cheaper `check_state` (positions and cell compared once, the atoms copy shared with the skin check) could
   save an estimated 0.1-0.2 ms. `compute()`'s list build (0.1-0.36 ms) is already the parallel one of #311.
6. **Do not change `OMP_WAIT_POLICY` or `GOMP_SPINCOUNT`;** keep the default. Thread count for small structures: 16
   from 10 atoms (up to the 16 measured here), 8 at 3-5 atoms.
7. No action for the bimodality: #297 removed it; if `TM_ALIGN=0` is ever the default again, time small cases over many processes.

## Not verified

- Thread counts above 16 (see #285); other CPU models; the numbers are one Ice Lake node.
- The fork-join share is an estimate from an empty-region micro-benchmark times the counted regions, not a measurement
  inside the engine call. #300 later tried fewer regions and gained 0-2% (see rank 3).
- Why conv stops scaling at 5 atoms (parallel grain), why linear costs 0.24 ms at 3 atoms, and the 40-atom fp32 ASE
  excess: not investigated beyond the numbers above.
- What in the unaligned arena selects the mode; ASE mode and sizes other than 40 atoms with `TM_ALIGN=0`.
- ASE mode times include `set_positions` and the 8 position sets; accuracy of results was not checked (no engine change).
- First call of a process: 445-458 ms at 40 atoms (graph mode, after model load; spline tables, cold caches); it is not
  part of any per-call figure.
