# Tiled CUDA calls with a partial host keep (#105)

The measurements behind the layer order of the host-keep budget and `TM_TILE_HOST_SHARE`.

- **Hardware:** one A100-SXM4-80GB, 16 cores and 240 GB of host memory of an Ice Lake node (BlueBEAR, 16 November
  2026, jobs 61927215 and 61937029).
- **Code:** main at `9dc6bba5` ("base") and the #105 branch at `489269b2` ("cand"), built and run in turn in the one
  job: base, cand, base, cand. Job 61937029 ran the branch alone, on the build of the first job: without the host
  keep, with every tile kept, and once more with the defaults.
- **Model and system:** MACE-OMAT-0 medium, spline radial functions, rattled periodic SrTiO3.
- **Runs** (`large.py N PREC compute CALLS`; `kprof.py` is its profiler helper, unused here): `compute()` with
  forces and stress and a new neighbour list every call (the positions move by 0.002 A between calls). One first
  call, three warm-up calls (none in the capacity runs) and the timed calls; `call_ms_med` is their median.
  `energy_last` and `fabs_sum_last` are the energy and the summed force magnitudes of the last call: the positions
  follow the same sequence in every run, so they compare across builds.
- **Files:** `runs-<job>.jsonl`, one record per run in the order of the job; `mem` is the engine's memory report
  (`tile_host_keep_pinned` in bytes, `tile_host_keep_tiles`).

| Run | Atoms | Tree | Median call | Atom-steps/s | First call | Pinned host keep | Tiles kept |
|---|---|---|---|---|---|---|---|
| `base-1` | 10.0M fp32 | main | 25.49 s | 3.92e5 | 28.2 s | 59.1 GiB | 236 |
| `cand-1` | 10.0M fp32 | branch | 24.52 s | 4.08e5 | 24.9 s | 59.3 GiB | 237 |
| `base-2` | 10.0M fp32 | main | 25.57 s | 3.91e5 | 27.0 s | 59.1 GiB | 236 |
| `cand-2` | 10.0M fp32 | branch | 24.56 s | 4.07e5 | 24.7 s | 59.3 GiB | 237 |
| `cand-half` | 10.0M fp32 | branch, `TM_TILE_HOST_SHARE=0.5` | 23.17 s | 4.32e5 | 24.0 s | 118.6 GiB | 475 |
| `cand-nokeep` (61937029) | 10.0M fp32 | branch, `TM_TILE_HOST=0` | 27.17 s | 3.68e5 | 27.8 s | none | 0 |
| `cand-all` (61937029) | 10.0M fp32 | branch, `TM_TILE_HOST=1` | 22.86 s | 4.38e5 | 28.0 s | 152.6 GiB | 612 |
| `cand-3` (61937029) | 10.0M fp32 | branch | 24.39 s | 4.10e5 | 26.7 s | 59.3 GiB | 238 |
| `base-fp64` | 6.5M fp64 | main | 33.59 s | 1.95e5 | 40.1 s | 59.0 GiB | 118 |
| `cand-fp64` | 6.5M fp64 | branch | 32.35 s | 2.02e5 | 37.8 s | 59.2 GiB | 119 |
| `cap-fp32` | 25.4M fp32 | branch | 91.74 s | 2.77e5 | 95.0 s | none (host offload 60.7 GiB) | |
| `cap-fp64` | 13.0M fp64 | branch | 96.31 s | 1.35e5 | 100.2 s | none (host offload 62.2 GiB) | |

The energy and the summed force magnitudes agree to the last digit between main and the branch in every setting
(default, half the host memory, no host keep, every tile kept) at 10.0M atoms fp32, and between main and the branch at
6.5M atoms fp64. The first call varies from run to run (24.7-26.7 s on the branch with the defaults). The capacity runs make three consecutive calls
(the first and two timed).
