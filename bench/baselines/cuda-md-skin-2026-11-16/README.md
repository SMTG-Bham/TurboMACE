# Verlet skin and the device graph build in small-cell MD on CUDA (#118)

The measurements behind two defaults: `skin="auto"` in `turbomace.md`, `turbomace.relax` and the ASE calculator, and
`TM_DEVICE_GRAPH_EDGES` 256.

- **Hardware:** one A100-SXM4-80GB, 8 cores of an Ice Lake node (BlueBEAR, 16 November 2026).
- **Code:** main at `71bf9685`, with the skin and the threshold given explicitly (the settings existed already);
  the last skin section compares the new defaults with main in one job.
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

## The new defaults against main

Job 61937030: main (`d647c6e9`) and the branch (`6da651d1`: `skin="auto"` and the 256-edge device build) built and
run in turn, main, branch, main, branch, each with its own defaults (no `skin` argument). `defaults-61937030.jsonl`
has every run (`run` is `base-N` for main and `cand-N` for the branch); `host-calls-defaults-*.json` are the single
calls. Scripts: `mdev.py` (`turbomace.md`), `asemd.py` (ASE Langevin MD through the calculator), `rlx.py` (one
relaxation with the default optimiser and cell filter, `fmax` 0.02 eV/A).

`turbomace.md`, NVT at 600 K, 2 fs (the batch of 64 cells 1 fs), ms per step, mean of the two processes of each tree
(they agree within 1.5%), rebuilds in brackets:

| System | Atoms | Main | Branch | Change |
|---|---|---|---|---|
| SrTiO3 | 5 | 0.494 (69) | 0.394 (1) | -20% |
| SrTiO3 | 40 | 0.678 (116) | 0.598 (37) | -12% |
| Si | 64 | 0.600 (93) | 0.468 (1) | -22% |
| SrTiO3 | 135 | 0.932 (135) | 0.864 (44) | -7% |
| Si | 216 | 0.903 (108) | 0.799 (4) | -11% |
| SrTiO3 | 320 | 1.371 (142) | 1.315 (59) | -4% |
| Si | 512 | 1.404 (71) | 1.326 (16) | -6% |
| SrTiO3 | 1080 | 3.242 (92) | 3.244 (92) | skin 0.5 A in both |
| 64 small cells in one batch | 1067 | 3.259 (84) | 3.258 (84) | skin 0.5 A in both |
| SrTiO3 | 5000 | 11.01 (34) | 11.01 (34) | skin 0.5 A in both |
| Si, disordered and diffusing, 3000 K, 1 fs | 216 | 0.934 (202) | 0.889 (104) | -5% |

ASE Langevin MD through `TurboMACECalculator`, 600 K, 2 fs, ms per step (the second run of each process):

| System | Atoms | Main | Branch | Change |
|---|---|---|---|---|
| Si | 64 | 1.55 (98) | 1.39 (25) | -10% |
| SrTiO3 | 135 | 1.94 (135) | 1.76 (55) | -9% |
| SrTiO3 | 320 | 2.48 (86) | 2.33 (35) | -6% |
| SrTiO3 | 1080 | 4.88 (47) | 4.86 (47) | skin 0.5 A in both |

Single calls, ms per call, mean of the two runs of each tree. The ASE call here needs no rebuild, so it shows what
the wider list costs when it saves nothing:

| Atoms | `compute` | ASE calculator | ASE, `skin=0` |
|---|---|---|---|
| 40 | 1.245 -> 1.213 | 0.657 -> 0.658 | 1.850 -> 1.780 |
| 64 | 1.150 -> 1.085 | 0.624 -> 0.637 | 1.807 -> 1.744 |
| 135 | 1.510 -> 1.504 | 0.938 -> 0.950 | 2.194 -> 2.188 |
| 320 | 1.940 -> 1.938 | 1.346 -> 1.361 | 2.846 -> 2.851 |
| 1080 | 3.664 -> 3.657 | 3.069 -> 3.073 | 5.359 -> 5.345 |

One relaxation of a structure rattled by 0.25 A (wall time of the whole run, the third run of each process): Si 64
atoms 73.0 and 63.6 ms on main, 66.6 and 67.4 ms on the branch (20 steps, rebuilds 5 -> 2); SrTiO3 135 atoms 139.3 and
120.6 against 118.7 and 130.6 ms (41 steps, 6 -> 3); SrTiO3 320 atoms 246.7 and 254.2 against 254.7 and 254.9 ms (74
and 77 steps, 7 -> 4; the two skins end 4.9 meV apart, both converged; the third run of one main process took 837 ms,
so its second is given). These runs are too short to show a
difference: the processes of one tree differ by more than the trees do.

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
