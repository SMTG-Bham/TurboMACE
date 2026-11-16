# Verlet skin and the device graph build in small-cell MD on CUDA (#118)

The measurements behind two defaults: `skin="auto"` in `turbomace.md`, `turbomace.relax` and the ASE calculator, and
`TM_DEVICE_GRAPH_EDGES` 256.

- **Hardware:** one A100-SXM4-80GB, 8 cores of an Ice Lake node (BlueBEAR, 16 November 2026).
- **Code:** main at `71bf9685`, with the skin and the threshold given explicitly (the settings existed already).
- **Model:** MACE-OMAT-0 medium, fp32, spline radial functions.
- **Runs** (`mdev.py`): `turbomace.md.MD`, NVT Langevin (friction 0.01). Each process makes a short warm-up run and
  two timed runs; the tables give the second, as the mean of the two processes of each setting. In five settings
  one process was 25-50% slower than the other; there the faster one is given.
- **Files:** `md-<job>.jsonl` has one record per timed run (settings, wall time, rebuilds, host time of the engine
  calls by calls since the last rebuild, energy and position checksums). `host-calls-threshold-*.json` are
  `compute()` and ASE timings with the script of `../cuda-host-calls-2026-11-16/`.

## Skin

Milliseconds per MD step; in brackets the neighbour-list rebuilds of the run.

| System | Atoms | Run | 0.5 A | 0.75 A | 1.0 A | 1.25 A |
|---|---|---|---|---|---|---|
| Si | 64 | 600 K, 2 fs, 1000 steps | 0.599 (93) | 0.565 (49) | 0.469 (1) | |
| SrTiO3 | 135 | 600 K, 2 fs, 1000 steps | 0.931 (135) | 0.897 (83) | 0.858 (44) | |
| SrTiO3 | 135 | 300 K, 1 fs, 2000 steps | 0.823 (88) | 0.817 (43) | 0.777 (1) | |
| Si | 216 | 600 K, 2 fs, 1000 steps | 0.886 (108) | 0.869 (66) | 0.795 (4) | 0.798 (1) |
| SrTiO3 | 320 | 600 K, 2 fs, 1000 steps | 1.366 (142) | 1.323 (90) | 1.309 (59) | 1.235 (1) |
| SrTiO3 | 320 | 300 K, 1 fs, 1500 steps | 1.242 (72) | 1.237 (38) | 1.198 (1) | |
| Si | 512 | 600 K, 2 fs, 600 steps | 1.402 (71) | 1.368 (43) | 1.321 (16) | 1.292 (1) |
| SrTiO3 | 1080 | 600 K, 2 fs, 600 steps | 3.231 (92) | 3.198 (60) | 3.188 (39) | 3.233 (21) |
| SrTiO3 | 1080 | 300 K, 1 fs, 800 steps | 3.075 (44) | 3.093 (23) | 3.079 (7) | |
| 64 small cells in one batch | 1067 | 600 K, 1 fs, 600 steps | 3.259 (84) | 3.236 (56) | 3.242 (41) | |
| SrTiO3 | 5000 | 600 K, 2 fs, 200 steps | 10.94 (34) | 11.15 (23) | 11.11 (15) | 11.26 (10) |
| Si, disordered and diffusing | 64 | 3000 K, 1 fs, 1500 steps | 0.685 (186) | 0.609 (125) | 0.596 (93) | 0.583 (73) |
| Si, disordered and diffusing | 216 | 3000 K, 1 fs, 1500 steps | 0.943 (202) | 0.916 (138) | 0.900 (104) | 0.893 (82) |
| Si, disordered and diffusing | 512 | 3000 K, 1 fs, 800 steps | 1.491 (129) | 1.437 (88) | 1.444 (67) | 1.427 (54) |

The disordered runs start from silicon with every atom displaced by about 0.5 A; the root-mean-square displacement
over a run is 3.8-5.1 A. For these three rows the faster of the two processes is given.

1.0 A against 0.5 A: 3-22% faster up to 512 atoms, even near 1000 atoms, 1.6% slower at 5000 atoms. Hence 1.0 A for
engine calls of under 1024 atoms and 0.5 A above.

## Device graph build

`TM_DEVICE_GRAPH_EDGES` is the edge count from which the engine builds its graph on the device. MD at 600 K, 2 fs,
1000 steps, skin 0.5 A, ms per step, and the host time of `prepare_graph` per rebuild:

| Cell | Atoms | 4096 (before) | 1024 | 256 | 1 | `prepare_graph` 4096 -> 256 |
|---|---|---|---|---|---|---|
| SrTiO3 | 5 | 0.518 | 0.491 | 0.483 | 0.484 | 0.28 -> 0.13 ms |
| Si | 8 | 0.420 | 0.430 | 0.418 | 0.418 | 0.22 -> 0.14 ms |
| SrTiO3 | 40 | 0.663 | 0.647 | 0.651 | 0.650 | 0.27 -> 0.13 ms |
| Si | 64 | 0.597 | 0.586 | 0.583 | 0.581 | 0.30 -> 0.14 ms |

Energies and positions at the end of each run are identical at every threshold.

`compute(atoms)` and the ASE calculator with `skin=0`, ms per call, mean of two runs:

| Atoms | `compute` 4096 -> 1024 | ASE `skin=0` 4096 -> 1024 |
|---|---|---|
| 40 | 1.280 -> 1.246 | 2.004 -> 1.932 |
| 64 | 1.217 -> 1.169 | 1.955 -> 1.885 |
| 135 | 1.603 -> 1.596 | 2.347 -> 2.336 |

## Measured and not kept

Capturing the engine's CUDA graph on the first call after a rebuild instead of one direct pass first (job 61923045):
the host time of the first two calls fell by 0.19 ms per rebuild and the run time did not move (SrTiO3 135 atoms
930.7 -> 939.0 ms per 1000 steps, 64 small cells 1959 -> 1956 ms), with identical trajectories. The direct pass
launches kernels while the GPU already runs them, so its host time is not on the critical path, and one capture per
rebuild is needed either way.
