# CUDA tiled runs, #500 (24-25 November 2026)

- **Hardware:** one A100-SXM4-80GB of an Ice Lake node (BlueBEAR), 200-240 GB host memory.
- **Code:** branch `cuda-tiled-500` on main `e96bb84b`. Job A1 ran main plus the new test (`d498db7d`); A2/A3/A4 the
  branch with its switches off and on (the commit each log names; `git status` lines show the uncommitted switches).
- **Model and system:** MACE-OMAT-0 medium (`spline_tol=1e-7`), rattled periodic SrTiO3, `compute()` with forces and
  stress and a new neighbour list every call (`prof.py`, from `cuda-tiled-r2-2026-11-17/` with its probe path fixed:
  first call, `WARM` warm-up calls, timed calls; `KPROF=1` a kernel/idle profile; `TM_PROFILE=1` the host stages).
  `roomprobe.py`: calls with `TM_DEBUG` room lines and memory-report diffs.
- **Jobs:** A1 62851065 (`job-A1.sh`), A2 62905698 (`job-A2.sh`), A3 62906347 (`job-A3.sh`), A4 62907109
  (`job-A4.sh`). Raw output in `raw/` (paths anonymised).

## 10.0M atoms fp32 on main (job 62851065)

| | Calls (s) | Atom-steps/s |
|---|---|---|
| first call, then five | 26.81; 23.97, 23.49, 23.47, 23.45, 23.47 | 4.26e5 (steady) |
| kernel profile of one call | device busy 22.68 s of 22.74 s span, idle 60 ms | 4.41e5 if the host took no time |

Host stages of a steady call: setup 154 ms, neighbour list 187, prepare graph 17, engine 22.44 s (of which the memory
choosers 275 ms), results 55. The second call is 0.51 s slower than the later ones (it was 1.4 s): its plan stage takes
460 ms (the arena and the device keep are re-planned once the first call's choices are known: device keep 12.7 ->
15.4 GiB, the per-atom virial buffer and the kept tile lists dropped), later calls 0.05 ms.

## First call at 10.0M fp32: counts-only graph from the start (job 62851065, three interleaved rounds)

| | First call (s) | Second call (s) | Third call (s) |
|---|---|---|---|
| default (stored list on call 1) | 26.85, 26.71, 26.73 | 24.00, 23.98, 23.94 | 23.52, 23.54, 23.45 |
| `TM_COUNTS_GRAPH=1` | 25.96, 26.12, 26.85 | 23.44, 23.56, 23.47 | 23.45, 23.57, 23.51 |

A tiling prediction from the edge count could at best give the forced counts-only first call: -1.7% on call 1 and
-2.0% on call 2 (it also removes the second call's re-plan). The first call's arena and plan stage is 0.65 s (2.4%).
Both under the 3% gate: not built.

## 25.44M atoms fp32 on main (job 62851065): kernel profile of one call

89.2 s per call (4k-row tiles, host offload, counts-only graph), device busy 87.2 s, idle 2.0 s: gaps under 10 us
1.21 s (959k), 10-50 us 0.17 s, over 10 ms 0.58 s. Batching the per-tile list sync or capturing graphs can remove at
most the idle time (2.2% under the profiler): not built.

Offload row-copy blocks (`TM_H_COPY_BLOCKS`, one call each): 4 blocks 88.54 s, 16 (default) 89.44 s, 48 blocks 92.78
s. A copy-engine gather (which would free the copy's SMs, but needs the miss list on the host per tile) is bounded near
the 4-block figure, about 1%: not built.

## Near the limit: first call and tile growth

Job 62851065 (main): 24.1M first call 82.2 s (32k-row tiles from the first call), then 76.8 s; 25.0M first call 86.8 s
(16k rows), then 81.0 s; the measured regrowth found 0.42 GiB of slack where 32k rows need 1.13 GiB more. First-call
host stages at 24.1M: plan 3.46 s (later calls 0.55 s), choosers 1.49 s (1.23 s), neighbour list 1.32 s (0.47 s),
spline tables 0.71 s.

Pinned buffer of the host offload registered in chunks beside the call (`TM_H_CHUNKED`, job 62906347, two rounds,
24.1M fp32): first call 82.70 / 82.27 -> 80.04 / 80.09 s (-3.1%), plan stage 4.15 -> 0.51 s, second call 76.04 /
76.12 vs 76.17 / 76.13 s, the same energies and forces. Kept, default on. The offload tests pass with 64 KB chunks.
The rest of the first-call excess at 24-25M (about 4 s of the 5.4-6.2 s) is the first neighbour list and graph
build, the spline tables and the choosers.

Growth shares (`TM_TILE_GROW_SHARE`, `TM_TILE_REGROW_SHARE`), 0.5 (before) vs 0.9:

| Atoms | Share | Tiles | First call (s) | Later calls (s) | Job |
|---|---|---|---|---|---|
| 25.44M fp32 | 0.5 | 4096 | 96.78 | 89.64, 89.57, 89.67 | 62905698 |
| 25.44M fp32 | 0.9 | 8192 | 91.10 | 84.38, 84.55, 84.77 | 62905698 |
| 25.0M fp32 | 0.5 / 0.9 | 16384 / 16384 | 86.01 / 86.24 | 79.28, 79.47 / 79.23, 79.39 | 62907109 |
| 13.0M fp64 | 0.5 / 0.9 | 2048 / 2048 | 102.36 / 100.32 | 94.45, 94.64 / 94.52, 94.48 | 62907109 |
| 25.89M fp32 | 0.5 / 0.9 | 1024 / 1024 | 128.50 / 128.43 | 126.16, 123.68 / 125.76, 123.81 | 62907109 |
| 26.0M fp32 | 0.5 / 0.9 | out of memory on the first call either way | | | 62907109 |

Kept: 0.9 by default (capacity unchanged, -5.7% where the tiles grow). The 0.9 run of job 62905698 also had
`TM_TILE_REGROW_REPEAT=1` (regrow after every call); it found no more room (slack 0.00-0.01 GiB) and was dropped.

## `room_held` (jobs 62851065)

`TM_DEBUG` room lines of three calls: 1M fp64, room 75.977 GiB on call 1, 75.944 on calls 2-3 (0.033 GiB less: 9.6 MiB
of per-atom outputs allocated after the choices, the rest the caller's torch I/O buffers); 10M fp32, 76.781 -> 76.696
GiB from call 2 to 3 (80 MiB of regenerated-edge scratch). Both groups are now counted.

## Layout options (arena lifetimes, job 62905698, `raw/rg--62905698.txt`, `arena-buf` lines of a temporary dump)

The node arena peaks at 3.01 KB/atom in layer 1's forward (t = 4-13): layer 2's input H 2.0 KB (value 15), the skip
0.5 (value 14), layer 1's input 0.5 (value 6). Without H during the forward (offloading it as layer 1 writes it), or
without the skip (recomputed in layer 1's tiles), or both, the peak is 2.61 KB/atom, set by layer 2's backward (dE/dH
2.0 + the skip's gradient 0.5): at most 13% less arena, and beyond that only with a rolling lifetime of dE/dH across
species (spatial node order). Not built.

## Stored list at `prepare_graph` (36 B/edge)

Every call near the limit takes the counts-only graph (the first call because the stored path's 36 B/edge would not
fit, the later ones because the last call was tiled): `graph_counts_only` is 1 in every memory report of the 24.1M,
25.0M and 25.44M runs, so the stored list and graph build are not on the capacity path.
