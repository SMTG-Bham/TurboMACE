# B200 MPA-0 density and convolution locations (#807)

Baskerville, 15 December 2026. Each test used one B200 on a shared
node with CUDA 13.3 (controlled=false). The paired reference was
[b50f679c](b200-pair-table-2026-12-15.md). The candidate supplies
convolution's ordered spline records from the packed density and ZBL
forward pass. It uses the same intervals and coefficients, so no
tolerance change or new export is required.

## Kernel profile

Job 1012455 used CUPTI after 35 moving frames, measuring 20 calls per
input in each of four processes in reference, candidate, candidate,
reference order. The values are means in µs per call for the density
forward pass and the standalone location pass. A zero indicates the
separate launch disappeared. Savings sum both operations.

| Precision | System | Density before | Locations before | Density after | Locations after | Saved µs |
|---|---|---:|---:|---:|---:|---:|
| fp32 | Si 4,096 | 4.70 | 6.82 | 6.66 | 0.00 | 4.86 |
| fp32 | Si 32,768 | 20.70 | 30.56 | 34.02 | 0.00 | 17.24 |
| fp32 | BaTiO₃ 8,640 | 16.37 | 18.27 | 24.24 | 0.00 | 10.39 |
| fp32 | BaTiO₃ 20,480 | 33.44 | 33.10 | 49.13 | 0.00 | 17.41 |
| mixed | Si 4,096 | 4.32 | 6.95 | 6.19 | 0.00 | 5.07 |
| mixed | Si 32,768 | 20.59 | 30.63 | 33.85 | 0.00 | 17.37 |
| mixed | BaTiO₃ 8,640 | 16.28 | 18.07 | 23.80 | 0.00 | 10.54 |
| mixed | BaTiO₃ 20,480 | 33.47 | 33.14 | 48.96 | 0.00 | 17.65 |
| fp64 | Si 4,096 | 8.10 | 7.64 | 11.05 | 0.00 | 4.70 |
| fp64 | Si 32,768 | 37.81 | 30.84 | 53.91 | 0.00 | 14.74 |
| fp64 | BaTiO₃ 8,640 | 23.65 | 18.07 | 30.76 | 0.00 | 10.95 |
| fp64 | BaTiO₃ 20,480 | 51.29 | 33.19 | 65.76 | 0.00 | 18.72 |

## Native wall time against the previous build

Each process held one build. Both processes shared one GPU and took
turns running a block of warm calls followed by timed calls. The first
process alternated by block. Each block used 32 moving frames for
warm-up and 48 timed calls below 10,000 atoms or 32 otherwise. Energy,
forces and virial were returned to the host. The resident list used
0.012 Å skin and repeated-environment grouping was disabled. Positions
varied uniformly by up to 0.003 Å per component (seed 29). Si and the
perovskites used the [previous fixtures](b200-pair-table-2026-12-15.md#native-wall-time-against-the-previous-build).

Jobs 1012452 and 1012453 used opposite loading, precision and case
orders and eight pairs each. Job 1012464 loaded the candidate first,
with 16 pairs and 78 or 52 timed calls per block. Job 1012458 used
12 pairs for additional materials, including 88% and 96% lattice
constants for Si, Si with 0.12 Å rattle, and cubic C, Cu and Al with
0.025 Å rattle (seed 120) and lattice constants of 3.57, 3.61 and
4.05 Å. Job 1012469 repeated six fp64 cases with the candidate loaded
first, using the longer timing protocol. Each entry gives the median percentage change in wall time.
Negative values indicate time saved. Wins count the individual pairs.

| Precision | System | First | Reverse | Longer | Additional | Reverse fp64 | Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | Al 6,912 | — | — | — | -0.184% | — | 12/12 |
| fp32 | BaTiO₃ 5,000 | -0.208% | -0.493% | — | — | — | 16/16 |
| fp32 | BaTiO₃ 20,480 | -0.168% | -0.277% | -0.179% | — | — | 32/32 |
| fp32 | Si 88% 5,832 | — | — | — | -0.233% | — | 12/12 |
| fp32 | Displaced BaTiO₃ 8,640 | -0.235% | -0.343% | — | — | — | 16/16 |
| fp32 | GaAs 5,832 | — | — | — | -0.150% | — | 12/12 |
| fp32 | C 5,832 | — | — | — | -0.222% | — | 12/12 |
| fp32 | Si 96% 5,832 | — | — | — | -0.152% | — | 12/12 |
| fp32 | MgO 5,832 | — | — | — | -0.286% | — | 12/12 |
| fp32 | NaCl 10,648 | — | — | — | -0.107% | — | 12/12 |
| fp32 | Displaced Si 5,832 | — | — | — | -0.574% | — | 12/12 |
| fp32 | Si 32,768 | -0.137% | -0.161% | -0.190% | — | — | 32/32 |
| fp32 | Si 4,096 | -0.154% | -0.184% | — | — | — | 15/16 |
| fp32 | SrTiO₃ 6,655 | -0.166% | -0.425% | -0.313% | — | — | 32/32 |
| fp32 | Cu 5,324 | — | — | — | -0.218% | — | 12/12 |
| fp64 | Al 6,912 | — | — | — | -0.063% | — | 7/12 |
| fp64 | BaTiO₃ 20,480 | -0.070% | +0.041% | -0.134% | — | — | 21/32 |
| fp64 | Si 88% 5,832 | — | — | — | -0.062% | -0.163% | 25/28 |
| fp64 | GaAs 5,832 | — | — | — | -0.383% | — | 12/12 |
| fp64 | C 5,832 | — | — | — | -0.026% | -0.061% | 22/28 |
| fp64 | Si 96% 5,832 | — | — | — | -0.072% | — | 8/12 |
| fp64 | MgO 5,832 | — | — | — | -0.109% | -0.104% | 26/28 |
| fp64 | NaCl 8,000 | — | — | — | — | -0.145% | 16/16 |
| fp64 | NaCl 10,648 | — | — | — | +0.152% | -0.100% | 18/28 |
| fp64 | NaCl 13,824 | — | — | — | — | -0.225% | 16/16 |
| fp64 | Displaced Si 5,832 | — | — | — | -0.099% | — | 8/12 |
| fp64 | Si 32,768 | -0.069% | -0.107% | -0.038% | — | — | 21/32 |
| fp64 | Si 4,096 | -0.126% | -0.096% | — | — | — | 16/16 |
| fp64 | SrTiO₃ 6,655 | -0.205% | -0.079% | -0.203% | — | — | 28/32 |
| fp64 | Cu 5,324 | — | — | — | -0.058% | — | 7/12 |
| mixed | Al 6,912 | — | — | — | -0.503% | — | 12/12 |
| mixed | BaTiO₃ 5,000 | -0.224% | -0.577% | — | — | — | 15/16 |
| mixed | BaTiO₃ 20,480 | -0.155% | +0.018% | -0.209% | — | — | 27/32 |
| mixed | Si 88% 5,832 | — | — | — | -0.421% | — | 12/12 |
| mixed | Displaced BaTiO₃ 8,640 | -0.197% | -0.296% | — | — | — | 16/16 |
| mixed | GaAs 5,832 | — | — | — | -0.168% | — | 12/12 |
| mixed | C 5,832 | — | — | — | -0.266% | — | 12/12 |
| mixed | Si 96% 5,832 | — | — | — | -0.674% | — | 12/12 |
| mixed | MgO 5,832 | — | — | — | -0.120% | — | 12/12 |
| mixed | NaCl 10,648 | — | — | — | -0.298% | — | 12/12 |
| mixed | Displaced Si 5,832 | — | — | — | -0.530% | — | 12/12 |
| mixed | Si 32,768 | -0.154% | -0.290% | -0.125% | — | — | 25/32 |
| mixed | Si 4,096 | -0.312% | -0.202% | — | — | — | 16/16 |
| mixed | SrTiO₃ 6,655 | -0.465% | -0.261% | -0.540% | — | — | 32/32 |
| mixed | Cu 5,324 | — | — | — | -0.211% | — | 12/12 |

Both orders favoured the candidate for every fp32 case tested twice.
The initial mixed and fp64 BaTiO₃ 20,480 medians disagreed by order.
Longer blocks favoured the candidate in both precisions. On fp64
NaCl 10,648 the first median rose 0.152%, then fell 0.100% in the
longer reverse run. The direction was inconclusive on that input.

## Resident suite

Job 1012456 used `bench.suite compare` with the same [Si and SrTiO₃ fixtures](b200-density-pair-2026-12-15.md#resident-suite)
as the previous tests. Each case used seven samples with graph scope,
energy, forces and strain derivatives. Throughput is for the candidate.
Memory is peak process RSS and device-wide use after timing in MiB.
Device usage is a snapshot. These runs do not establish an idle-node gate.

| System | Precision | Before → after µs | Change | Atom-steps/s | RSS | Device |
|---|---|---:|---:|---:|---:|---:|
| Si 512 | fp32 | 246.11 → 246.14 | +0.012% | 2,080,090 | 1,187.4 → 1,187.8 | 865.7 → 865.7 |
| Si 512 | fp64 | 398.41 → 398.45 | +0.011% | 1,284,969 | 1,154.9 → 1,155.9 | 1,015.7 → 1,015.7 |
| Si 512 | mixed | 235.99 → 236.05 | +0.024% | 2,169,015 | 1,184.7 → 1,182.7 | 971.7 → 971.7 |
| Si 4,096 | fp32 | 1,208.17 → 1,203.51 | -0.385% | 3,403,372 | 1,903.2 → 1,904.8 | 1,123.7 → 1,123.7 |
| Si 4,096 | fp64 | 2,146.45 → 2,142.85 | -0.168% | 1,911,471 | 1,871.1 → 1,873.0 | 1,483.7 → 1,483.7 |
| Si 4,096 | mixed | 1,101.65 → 1,097.47 | -0.380% | 3,732,219 | 2,050.4 → 2,049.2 | 1,231.7 → 1,231.7 |
| SrTiO₃ 8,640 | fp32 | 3,637.99 → 3,626.89 | -0.305% | 2,382,205 | 3,428.7 → 3,430.5 | 1,721.7 → 1,721.7 |
| SrTiO₃ 8,640 | fp64 | 6,438.68 → 6,422.23 | -0.256% | 1,345,327 | 3,400.3 → 3,402.9 | 2,561.7 → 2,561.7 |
| SrTiO₃ 8,640 | mixed | 3,184.94 → 3,177.86 | -0.222% | 2,718,814 | 3,556.7 → 3,556.8 | 1,927.7 → 1,927.7 |

## First calls

Job 1012462 timed the first evaluation after graph upload with two
CPU threads and warm CUDA caches. Each process measured four fresh
models per case after a priming run per precision, in reference,
candidate, candidate, reference process order. Grid 2 uses
`TM_GRID_STEPS=2`. The table gives medians, peak process RSS and
maximum device snapshot in MiB. Four frames per case matched byte
for byte, including atomic energies.

| Precision | System | Before → after ms | Change | RSS | Device |
|---|---|---:|---:|---:|---:|
| fp32 | Si 4,096 | 196.49 → 194.59 | -0.97% | 1,144.8 → 1,150.3 | 1,513.0 → 1,513.0 |
| fp32 | BaTiO₃ 5,000 | 218.96 → 219.80 | +0.38% | 1,144.8 → 1,150.3 | 2,183.0 → 2,183.0 |
| mixed | Si 4,096 | 377.51 → 371.98 | -1.46% | 1,341.4 → 1,282.2 | 1,623.0 → 1,623.0 |
| mixed | BaTiO₃ 5,000 | 401.30 → 400.78 | -0.13% | 1,341.4 → 1,282.2 | 2,387.0 → 2,387.0 |
| fp64 | Si 4,096 | 195.71 → 194.44 | -0.65% | 1,465.2 → 1,455.8 | 1,547.0 → 1,547.0 |
| fp64 | BaTiO₃ 5,000 | 252.07 → 248.87 | -1.27% | 1,465.2 → 1,455.8 | 2,105.0 → 2,105.0 |
| fp64 | Si 4,096 grid 2 | 174.15 → 172.08 | -1.19% | 1,465.2 → 1,455.8 | 1,507.0 → 1,507.0 |

Job 1012470 repeated the first-call measurement with the candidate
loaded first. These two runs give opposite signs on fp32 BaTiO₃
and on both mixed cases. The first-call changes vary from −1.46%
to +2.15% and do not establish a consistent warm-up benefit.

| Precision | System | Before → after ms | Change | RSS | Device |
|---|---|---:|---:|---:|---:|
| fp32 | Si 4,096 | 199.75 → 197.82 | -0.97% | 1,143.1 → 1,143.9 | 1,513.0 → 1,513.0 |
| fp32 | BaTiO₃ 5,000 | 220.77 → 219.65 | -0.51% | 1,143.8 → 1,144.0 | 2,183.0 → 2,183.0 |
| mixed | Si 4,096 | 368.71 → 376.62 | +2.15% | 1,340.6 → 1,341.1 | 1,623.0 → 1,623.0 |
| mixed | BaTiO₃ 5,000 | 397.05 → 403.42 | +1.60% | 1,340.6 → 1,341.1 | 2,387.0 → 2,387.0 |
| fp64 | Si 4,096 | 200.78 → 200.11 | -0.34% | 1,449.9 → 1,464.8 | 1,547.0 → 1,547.0 |
| fp64 | BaTiO₃ 5,000 | 247.73 → 247.57 | -0.07% | 1,449.9 → 1,464.8 | 2,105.0 → 2,105.0 |
| fp64 | Si 4,096 grid 2 | 178.52 → 177.53 | -0.55% | 1,449.9 → 1,464.8 | 1,507.0 → 1,507.0 |

## Native comparison with Symmetrix

Job 1012454 used the [moving-input protocol](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-native-current-2026-12-15.md)
with the standard exports and Symmetrix 0.3.1. The models ran in both
orders on the same GPU. Each process used a 0.45 s warm-up per engine and
three alternating rounds with 30 warm calls and 100 measured calls below
2,000 atoms or 40 otherwise. Positive values give the percentage of
Symmetrix time saved, using the mean of the two process medians for each
engine. The [process measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-density-locations-2026-12-15.csv)
include wall time, throughput, peak process RSS, device snapshots and
numerical differences.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 18.47% | 15.90% | 14.97% | 9.76% | 12.57% |
| MP-0 | mixed | 16.33% | 18.82% | 10.89% | 12.96% | 12.11% |
| MP-0 | fp64 | 24.22% | 15.74% | 9.37% | 10.12% | 10.37% |
| MPA-0 | fp32 | 14.87% | 13.05% | 12.78% | 8.02% | 11.33% |
| MPA-0 | mixed | 12.44% | 16.86% | 9.50% | 10.88% | 10.91% |
| MPA-0 | fp64 | 18.71% | 13.34% | 7.70% | 7.52% | 8.44% |

TurboMACE used less time in 30/30 cases. Median saving across cases was 12.50%.

### Added time when switching from MP-0 to MPA-0

| System | Precision | TurboMACE µs | Symmetrix µs | Difference µs |
|---|---|---:|---:|---:|
| Si 32,768 | fp32 | +156.6 | -18.9 | +175.5 |
| Si 32,768 | mixed | +176.3 | -8.1 | +184.3 |
| Si 32,768 | fp64 | +580.3 | +135.5 | +444.8 |
| BaTiO₃ 20,480 | fp32 | +125.6 | +11.6 | +114.0 |
| BaTiO₃ 20,480 | mixed | +102.1 | +3.6 | +98.4 |
| BaTiO₃ 20,480 | fp64 | +476.8 | +174.9 | +301.9 |

## Validation

Job 1012451 compared 192 deterministic arrays byte for byte against
the previous build in fp32, mixed and fp64. Both models ran on Si and
Si/O with receiver degrees ranging from 0 to 281, atoms crossing the
repulsion cutoff, repeated distances, skin edges and graph replay.

With the default deterministic settings the 4,096-atom control uses
the block kernel. Job 1012467 repeated those checks with
`TM_ZBL_BLOCK=0` and `TM_DEBUG=1`. Logs confirmed the location writer
ran with one and two species in all three precisions. All 192 arrays
again matched, including the MP-0 controls.

Job 1012457 passed 54 CUDA tests with three SM80 skips and matched 216
additional deterministic arrays on moving frames. Sampled float32 spline
warnings remain. To repeat with the standard MPA-0 export, set
`TM_REPEATED_MPA0` and run the following tests.

```sh
python -m pytest -q tests/backends/cuda/test_cuda_{density_loc,density_fusions,single_pair_grid,table_device}.py
```

Job 1012461 passed 22 HIP translation tests. Strict Sphinx retained
the missing API reference for `SUBSPACE_MIN_ROWS` seen on main.
Job 1012463 compiled both radial translation units for SM80. This
checks compilation only. Of the 28 existing density kernel variants,
26 had the same instruction encodings. The two-warp forward location
writers had the same instruction counts with different encodings. No
A100 timing is available for this revision. The incremental cost of
MPA-0 over MP-0 remains higher than in Symmetrix on the large cells.
