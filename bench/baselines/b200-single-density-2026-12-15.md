# Single-element density kernels on B200 (#807)

When the [packed density columns](b200-density-columns-2026-12-15.md)
are in use on SM100 and the prepared element set has exactly one entry,
the one-warp kernel can take both species from a launch parameter.
This removes an indirect load through the sender array in each pass.
The potential, distance cutoff, spline grid and reduction order stay the
same. A new element triggers preparation again and restores the general
lookup. The dispatch requires at least 4,096 atoms, fp32 or mixed, and
the existing packed copy. The path needs no additional device allocation.

## Native calls

Baskerville on 15 December 2026 with CUDA 13.3. The reference build was
`cfe87332`. Each job ran on one B200 on a shared node, controlled=false.
Use the original MPA-0 medium, changing Cartesian inputs and the
[matched native protocol](b200-grid-2026-12-15.md#native-moving-inputs)
against Symmetrix 0.3.1. Jobs 1012122 and 1012123 ran four processes in
reference, candidate, candidate, reference order. Times below are means
of the two [process medians](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-single-density-2026-12-15.csv) per build.
Negative changes mean shorter wall time. Si 512 and BaTiO₃ are controls.
The change had no effect on A100 dispatch.

| Precision | System | Previous µs | Candidate µs | Change | Symmetrix µs | vs Symmetrix | Candidate atom-steps/s |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 | Si 512 | 259.05 | 259.26 | +0.080% | 296.26 | -12.49% | 1,974,834 |
| fp32 | Si 4,096 | 1,254.30 | 1,253.79 | -0.041% | 1,435.30 | -12.65% | 3,266,885 |
| fp32 | Si 32,768 | 9,150.45 | 9,136.39 | -0.154% | 9,914.73 | -7.85% | 3,586,539 |
| fp32 | BaTiO₃ 20,480 | 8,326.09 | 8,322.78 | -0.040% | 9,367.71 | -11.15% | 2,460,716 |
| mixed | Si 512 | 247.81 | 247.62 | -0.079% | 300.36 | -17.56% | 2,067,718 |
| mixed | Si 4,096 | 1,132.96 | 1,134.45 | +0.131% | 1,236.89 | -8.28% | 3,610,563 |
| mixed | Si 32,768 | 7,852.49 | 7,864.69 | +0.155% | 8,793.52 | -10.56% | 4,166,469 |
| mixed | BaTiO₃ 20,480 | 7,403.04 | 7,406.31 | +0.044% | 8,270.63 | -10.45% | 2,765,209 |

## Kernel profile

Job 1012120 recorded 20 CUPTI calls after 35 warm-ups per case in each
process. The same four-process order was used. Values in µs are means
of the two profiles per build. Each pass includes both density columns
and the pair repulsion. The kernel savings are small relative to the
full call. In particular the first mixed Si 32,768 wall comparison went
in the opposite direction.

| Precision | Si atoms | Forward before → after | Backward before → after | Total saved µs |
|---|---:|---:|---:|---:|
| fp32 | 4,096 | 8.52 → 7.34 | 6.37 → 6.45 | 1.11 |
| fp32 | 32,768 | 49.16 → 40.96 | 27.16 → 22.78 | 12.58 |
| mixed | 4,096 | 8.09 → 6.86 | 5.93 → 6.17 | 0.99 |
| mixed | 32,768 | 48.86 → 40.82 | 27.64 → 22.91 | 12.77 |

## Alternating both builds

Jobs 1012135 and 1012136 kept the two builds in separate processes on
one GPU and alternated timing order for ten pairs. Jobs 1012140 and
1012141 reversed startup order and the first timed pair. Only one process
executed CUDA calls at a time. Each block used 40 warm calls and 200 timed
calls for Si 512, 80 for Si 4,096 and 8,000, or 40 for Si 32,768. The
table shows the median paired change in wall time in each run and the
number of pairs favouring the change across both runs.

| Precision | System | First run | Reversed run | Wins / 20 |
|---|---|---:|---:|---:|
| fp32 | Si 512 | +0.006% | +0.380% | 5/20 |
| fp32 | Si 4,096 | -0.048% | -0.058% | 20/20 |
| fp32 | Si 8,000 | +0.010% | -0.376% | 14/20 |
| fp32 | Si 32,768 | -0.121% | -0.256% | 14/20 |
| mixed | Si 512 | +0.617% | +0.443% | 0/20 |
| mixed | Si 4,096 | -0.071% | -0.021% | 16/20 |
| mixed | Si 8,000 | -0.203% | -0.061% | 20/20 |
| mixed | Si 32,768 | -0.035% | -0.032% | 11/20 |

Job 1012146 repeated this with two copies of the previous build. Even
that control shifted by +0.344% for mixed Si 512 and −0.122% for fp32
Si 32,768. All 12 existing SM100 density kernel variants had identical
machine instructions in the two builds (job 1012143). Si 512 never uses
the new path. Timings this small can reflect process placement or clocks.

Jobs 1012149 and 1012150 also checked fresh processes without a second
CUDA context. Each case ran in ABBA BAAB order with A the previous build,
32 warm-ups and a 0.5 s burn followed by five blocks of 499 calls at
512 atoms or 40 at 32,768. Values are medians of four process medians.

| Precision | System | Previous µs | Candidate µs | Change |
|---|---|---:|---:|---:|
| fp32 | Si 512 | 258.386 | 258.336 | -0.020% |
| mixed | Si 512 | 248.966 | 248.854 | -0.045% |
| mixed | Si 32,768 | 7,911.995 | 7,905.010 | -0.088% |

## Same-model checks

To isolate dispatch, a test-only build added an environment read to the
single-element selection. Both settings paid for the read. Switch before
each block on the same model with graph replay off and all device addresses
unchanged. Jobs 1012131 and 1012132 alternated ten times with displacement
seed 29. Jobs 1012138 and 1012139 reversed the order and used 12 pairs with
seed 137. Each block used 32 warm calls then 54 measured through 8,000 atoms
or 32 above. The second sweep adds larger Si, Al and Cu. The 4,000-atom
controls are below the selection threshold.

| Seed | System | fp32 change | Wins | Mixed change | Wins |
|---|---|---:|---:|---:|---:|
| 29 | Si 4,096 | -0.028% | 10/10 | -0.100% | 10/10 |
| 29 | Displaced Si 4,096 | -0.051% | 9/10 | -0.050% | 8/10 |
| 29 | Al 4,000 | +0.015% | 4/10 | -0.017% | 9/10 |
| 29 | Cu 4,000 | +0.010% | 4/10 | -0.015% | 7/10 |
| 29 | Si 8,000 | -0.022% | 8/10 | -0.118% | 10/10 |
| 29 | Si 32,768 | -0.141% | 10/10 | +0.198% | 4/10 |
| 29 | Compressed Si 4,096 | -0.333% | 10/10 | -0.062% | 10/10 |
| 29 | C 5,832 | -0.216% | 10/10 | -0.080% | 10/10 |
| 137 | Si 13,824 | -0.275% | 12/12 | -0.151% | 10/12 |
| 137 | Si 21,952 | -0.084% | 11/12 | -0.135% | 8/12 |
| 137 | Si 32,768 | -0.128% | 10/12 | +0.050% | 6/12 |
| 137 | Al 6,912 | -0.379% | 12/12 | -0.370% | 12/12 |
| 137 | Cu 6,912 | -0.365% | 12/12 | -0.421% | 12/12 |
| 137 | C 5,832 | -0.069% | 12/12 | -0.101% | 6/12 |

Compressed Si uses a 4% lattice contraction. Displaced Si has a 0.12 Å
rattle. Diamond C, fcc Al and fcc Cu use lattice constants 3.57, 4.05
and 3.61 Å and a 0.025 Å rattle with seed 120. In both sweeps the
large fp32 silicon case gained time. Mixed Si 32,768 remains inconclusive.
The clearest mixed gains were on Si 8,000, Al and Cu. These results do
not resolve the [A100 model-to-model difference](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-single-call-2026-12-15.md).

## Resident regression check

Job 1012126 used `bench.suite compare` with a local runner accepting mixed
precision. The bulk generator used only atomic number 14, a 0.02 Å rattle
and seed 1. Both builds used the same runner and GPU. Times include
output allocation and exclude host transfers. Peak process RSS includes
validation. Device memory is a device-wide snapshot after timing.
All six comparisons passed the 3% threshold.

| Precision | Si atoms | Previous µs | Candidate µs | Change | Candidate atom-steps/s | Peak RSS MiB before → after | Device MiB before → after |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 512 | 248.69 | 248.86 | +0.065% | 2,057,403 | 1,186.8 → 1,183.8 | 865.7 → 865.7 |
| mixed | 512 | 238.86 | 238.91 | +0.020% | 2,143,087 | 1,179.8 → 1,180.7 | 971.7 → 971.7 |
| fp32 | 4,096 | 1,214.07 | 1,213.94 | -0.011% | 3,374,137 | 1,903.9 → 1,902.7 | 1,123.7 → 1,123.7 |
| mixed | 4,096 | 1,108.16 | 1,107.69 | -0.042% | 3,697,782 | 2,047.3 → 2,047.5 | 1,233.7 → 1,233.7 |
| fp32 | 8,000 | 2,433.77 | 2,432.09 | -0.069% | 3,289,347 | 2,684.6 → 2,684.5 | 1,387.7 → 1,387.7 |
| mixed | 8,000 | 2,019.46 | 2,016.86 | -0.129% | 3,966,559 | 2,818.1 → 2,818.4 | 1,493.7 → 1,493.7 |

## Correctness

Job 1012148 compared deterministic replay in both builds on Si 32,768,
C 5,832, Al 6,912 and Cu 6,912. Each model saw one species. Moving one
pair by 0.2 Å per component on alternating frames exercised the repulsive
interaction. Energy, node energies, forces and strain derivatives matched
byte for byte on all 192 arrays across six frames and two precisions.
Job 1012121 also matched 216 arrays on the existing control matrix and
passed 11 targeted tests. Job 1012128 passed five tests including a
captured Si graph followed by the addition of oxygen. All 22 HIP translation
tests passed in job 1012142. Some fp32 stored-table sampling warnings remain.

To exercise the selected and fallback paths on SM100, set
`TM_REPEATED_MPA0` to the original medium export and run

```sh
python -m pytest -q tests/backends/cuda/test_cuda_density_fusions.py \
    -k 'mpa_density_columns or single_element_density'
```
