# Tiled CUDA calls near the capacity limit, round 2 (#105)

- **Hardware:** one A100-SXM4-80GB, 16 cores and 240 GB of host memory of an Ice Lake node (BlueBEAR, 17 November 2026).
- **Code:** main `e140c456` ("base", a separate pristine build) and the #105 round-2 branch (`ae3689c0`, `de193c04`;
  job 61990937 on `d3c131c7`), alternated in one job.
- **Model and system:** MACE-OMAT-0 medium, spline radial functions (`spline_tol=1e-7`), rattled periodic SrTiO3.
- **Runs** (`prof.py N PREC CALLS`): `compute()` with forces and stress and a new neighbour list every call (the
  positions move by 0.002 A between calls, the same sequence in every run). One first call, `WARM` warm-up calls
  (default 2; 0 in the capacity runs, which therefore make three consecutive calls) and the timed calls (`calls_s`,
  wall clock of the whole call). `energy_last` and `fabs_sum_last` (energy and summed force magnitudes of the last
  call) compare across builds; with `MORTON=1` the jitter is applied in another atom order, so those differ.
  `mem` is the engine's memory report. `runs-<job>.jsonl`: one record per run in job order, with its `label`.
- **Profile** (`profile/`, job 61977414, main): `kp-*.json` kernel, memcpy and CUDA runtime totals of one call under
  torch.profiler with the device's busy time and idle gaps (`prof.py` with `KPROF=1`); `tm_profile-*.txt` the
  `TM_PROFILE=1` per-op and host-stage lines; `p1-61977414-summary.txt` the readable summary and `tstats.py` output
  (distinct sender rows per receiver tile in cell and Morton order).

## 10.0M atoms fp32 (job 61986433, alternated)

| Run | Calls (s) | Atom-steps/s | Device used | Host keep | Device keep |
|---|---|---|---|---|---|
| main | 24.52, 24.51 / 24.52, 24.54 | 4.08e5 | 54.4 GiB | 238 tiles, 59 GiB | |
| branch, defaults | 24.51, 24.53 / 24.52, 24.51 | 4.08e5 | 54.4 GiB | 238 tiles | none |
| branch, `TM_REGEN_ONCE=1 TM_TILE_DEV_KEEP=1` | 23.02, 23.01 / 23.05, 23.07 | 4.34e5 | 73.0 GiB | 238 tiles | 59 tiles, 15.0 GiB |
| main, `TM_TILE_HOST_SHARE=0.5` | 23.17, 23.24 | 4.31e5 | 54.5 GiB | 475 tiles, 119 GiB | |
| branch, both switches and `TM_TILE_HOST_SHARE=0.5` | 22.43, 22.53 | 4.45e5 | 72.8 GiB | 476 tiles | 57 tiles |

Each switch alone (job 61982350): `TM_REGEN_ONCE=1` 23.76, 23.78 / 23.78, 23.80 s; `TM_TILE_DEV_KEEP=1` 23.65, 23.63 /
23.66, 23.64 s (74 tiles, 18.6 GiB); main 24.47, 24.46 / 24.55, 24.56 s. One call of the first run with both switches
and `TM_DEBUG=1` took 38.35 s (the other three calls with both: 23.00-23.05 s); it is left out as an outlier. Energy
and force checksums are identical to main's in every run.

## Capacity limit (job 61986433, alternated; three consecutive calls each)

| Run | Atoms | Calls 2 and 3 (s) | Atom-steps/s | Tiles | Graph |
|---|---|---|---|---|---|
| main | 25.4M fp32 | 91.63, 91.62 / 91.59, 91.81 | 2.77e5 | 4096 rows, host offload | stored list |
| branch | 25.4M fp32 | 89.67, 89.84 / 89.82, 89.88 | 2.83e5 | 4096 rows, host offload | counts-only |
| branch, both opt-in switches | 25.4M fp32 | 89.90, 89.72 | 2.83e5 | same (no room: switches inactive) | counts-only |
| main | 13.0M fp64 | 96.38, 96.27 | 1.35e5 | 2048 rows, host offload | stored list |
| branch | 13.0M fp64 | 95.21, 95.10 | 1.37e5 | same | counts-only |
| branch, both opt-in switches | 13.0M fp64 | 95.15, 95.19 | 1.37e5 | same | counts-only |

Checksums identical to main's at both sizes. First calls 94.8-95.2 s (fp32) and 100.4-100.5 s (fp64) on both trees.

## 6.5M atoms fp64

| Run | Calls (s), job 61986433 | Calls (s), job 61990937 (head `d3c131c7`) |
|---|---|---|
| main | 32.26, 32.26 / 32.35, 32.38 | 32.38, 32.37 / 32.31, 32.31 |
| branch, `TM_REGEN_ONCE=1 TM_TILE_DEV_KEEP=1` | 36.99, 36.95 / 36.88, 36.92 | 32.35, 32.38 / 32.38, 32.37 |

At `de193c04` the materialised edges (2.3 GiB) took the room of the conv's per-edge dE/dH buffer, which at 6.5M fp64
fits only in receiver blocks (1.3 GiB): the call ran without it, 14% slower, and the summed force magnitudes moved in
the 16th digit (another summation order of dE/dH). `d3c131c7` materialises only when a whole tile's dE/dH rows still
fit beside the edges; at 6.5M fp64 it now regenerates per pass and runs as main, with main's checksums. No tile is
kept on the device there (no room). 10.0M fp32 on `d3c131c7` (job 61990937): main 24.50, 24.53 / 24.49, 24.52 s, both
switches 23.06, 23.05 / 23.06, 23.04 s.

## Not kept and other measurements

- **Node arena with CUDA virtual memory, trimmed instead of released before the neighbour search** (job 61983920,
  25.4M fp32): main 91.63, 91.71 s; branch with the arena mapped in 512 MiB chunks (stored list, whole arena released
  and mapped again) 92.71, 92.52 s; counts-only graph forced (`TM_COUNTS_GRAPH=1`) with the trim 89.81, 89.62 s,
  without it (released) 91.48, 89.60 s on the branch and 91.54, 89.47 s on main. 10M: no difference.
- **Morton-sorted atoms** (job 61978201, main; atoms sorted in Python by a Morton key of 3.9 A cell bins, so the
  engine's species sort keeps a spatial order within each species): 10.0M fp32 cell order 24.34, 24.34 / 24.38, 24.35
  s, Morton 24.02, 24.05 / 24.07, 24.07 s; 25.4M 91.51 vs 91.16 s. Distinct sender rows per tile (`tstats.py`, job
  61977414): 10M with 32k-row tiles 6.95 (cell) vs 4.02 (Morton) per receiver row; 25.4M with 4k rows 9.72 vs 5.15,
  2k rows 10.82 vs 5.84; rows a cache of the previous tile's senders must fetch, 25.4M/4k: 8.63 vs 4.20 per row.
- **Planner alternatives** (job 61978201, main, seconds per call): 2.0M auto 4.34 (32k rows, keep both layers),
  `TM_TILE_KEEP=0` 4.60, `=1` 4.35, 16k rows 4.43, `TM_TILE_HOST=1` 4.35, untiled out of memory; 4.0M auto 9.07,
  `TM_TILE_KEEP=0` 9.15, `=1` out of memory, 16k rows 9.20, `TM_TILE_HOST=1` 9.06; 10.0M auto 24.33-24.36, 16k rows 24.70,
  64k rows 24.22, `TM_H_OFFLOAD=1` 28.35, `TM_TILE_HOST=1` 22.94-23.05 (153 GiB pinned); 12.0M auto 29.9, 16k rows
  30.4, 64k rows 29.94-29.99, `TM_H_OFFLOAD=1` 34.3, `TM_TILE_HOST=1` 27.9-28.3, `TM_TILE_HOST=0` 32.7,
  `TM_TILE_GROW=0` 29.9.
