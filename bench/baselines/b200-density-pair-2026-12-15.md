# B200 density and repulsion on MPA-0 (#807)

Baskerville, 15 December 2026, CUDA 13.3. Each job used one B200 on a
shared node, controlled=false. The reference was `7782ec32`. The first
change specialises the packed single-element density pass in fp32 and
mixed precision. The host checks the ZBL settings and column positions
before selecting a kernel with those constants. A model with several
prepared species or different arithmetic keeps its previous kernel.

The second change affects the [experimental split export](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-spline-shells-2026-12-15.md).
Its first radial table already holds both density columns side by side.
On SM100, the 514-column layout now qualifies for the fused density and
repulsion pass from 512 through 4,096 atoms with 32–64 directed edges per
atom on average and automatic scheduling. From 4,096 atoms, single-element
fp32 calls can also use the prepared species index. The model converter
is optional. A faster split call relative to the same file on the previous
build does not imply that converting the model helps at that size.

## Paired native wall times

Jobs 1012243 and 1012244 reversed process and precision order. Each process
kept one build loaded. In six alternating pairs per job, each arm used
32 warm calls and 120 timed calls below 3,000 atoms, 48 below 10,000 or
32 above. Both saw the same changing positions, resident topology, 0.012 Å
skin and energy, force and virial outputs on the host. The input was
diamond Si with 0.02 Å displacements (seed 0) and ±0.003 Å per component
per frame (seed 29). Entries are medians of paired percentage changes in
wall time. Negative values indicate less time. Wins count pairs across
both jobs. The split mixed and fp64 cases at 32,768 are controls.

| Export | Precision | Si atoms | First order | Reverse order | Wins |
|---|---|---:|---:|---:|---:|
| Standard | fp32 | 4,096 | -0.065% | -0.085% | 11/12 |
| Standard | fp32 | 8,000 | -0.007% | -0.081% | 10/12 |
| Standard | fp32 | 32,768 | -0.168% | -0.162% | 12/12 |
| Standard | mixed | 4,096 | -0.081% | -0.174% | 12/12 |
| Standard | mixed | 8,000 | +0.023% | -0.128% | 7/12 |
| Standard | mixed | 32,768 | -0.098% | -0.170% | 6/12 |
| Split | fp32 | 512 | -2.019% | -1.986% | 12/12 |
| Split | fp32 | 1,728 | -1.570% | -1.900% | 12/12 |
| Split | fp32 | 2,744 | +0.251% | -0.740% | 6/12 |
| Split | fp32 | 4,096 | -0.771% | -1.183% | 12/12 |
| Split | fp32 | 32,768 | -0.178% | -0.092% | 12/12 |
| Split | fp64 | 512 | -1.684% | -1.938% | 12/12 |
| Split | fp64 | 1,728 | -1.262% | -1.126% | 12/12 |
| Split | fp64 | 2,744 | -0.779% | -0.490% | 12/12 |
| Split | fp64 | 4,096 | -0.684% | -0.349% | 12/12 |
| Split | fp64 | 32,768 | +0.015% | +0.060% | 3/12 |
| Split | mixed | 512 | -2.305% | -1.880% | 12/12 |
| Split | mixed | 1,728 | -1.552% | -1.745% | 12/12 |
| Split | mixed | 2,744 | -1.115% | -1.459% | 12/12 |
| Split | mixed | 4,096 | -1.008% | -1.098% | 12/12 |
| Split | mixed | 32,768 | +0.213% | +0.118% | 2/12 |

Job 1012254 repeated the smaller changes and the split fp32 case at
2,744 atoms with ten pairs.

| Export | Precision | Si atoms | Change | Wins |
|---|---|---:|---:|---:|
| Standard | fp32 | 4,096 | -0.024% | 8/10 |
| Standard | fp32 | 8,000 | -0.070% | 10/10 |
| Standard | fp32 | 32,768 | -0.246% | 10/10 |
| Standard | mixed | 4,096 | -0.086% | 10/10 |
| Standard | mixed | 8,000 | -0.112% | 9/10 |
| Standard | mixed | 32,768 | -0.137% | 6/10 |
| Split | fp32 | 1,728 | -0.789% | 10/10 |
| Split | fp32 | 2,744 | -1.181% | 10/10 |
| Split | fp32 | 4,096 | -1.043% | 10/10 |

The unchanged large split controls were slightly slower in both initial
orders. Jobs 1012260 and 1012263 repeated ten pairs in each order at
32,768 atoms. The changes were +0.027% and +0.159% for mixed,
+0.294% and -0.032% for fp64. Neither new kernel is eligible for
these two calls. The density profiles below show changes below 0.2 µs.
The variations in complete calls remain a qualification limit on shared nodes.

The wall times and throughput below come from separate resident tests.
Sub-percent effects can change sign between runs. During screening,
job 1012231 also recorded swings over 30% in individual pairs, including
on unchanged controls. The timings above retain all rounds of the final
build. No A100 was available to test the split export.

## Kernel profile

CUPTI jobs 1012239 (standard) and 1012234 (split change in isolation)
ran reference, candidate, candidate and reference. Each measurement used
35 warm calls and 20 recorded calls. Values are mean total µs per call
in the density pair and ZBL forward and backward kernels, including
separate passes before fusion. On Si 32,768 the packed fp32 forward
pass fell from 40.94 to 24.99 µs and mixed from 40.83 to 24.93 µs.

| Export | Precision | System | Before µs | After µs |
|---|---|---|---:|---:|
| Standard | fp32 | Si 4,096 | 13.86 | 11.71 |
| Standard | fp32 | Si 32,768 | 63.73 | 46.59 |
| Standard | fp32 | BaTiO₃ 20,480 | 90.99 | 90.88 |
| Standard | mixed | Si 4,096 | 12.98 | 10.83 |
| Standard | mixed | Si 32,768 | 63.70 | 46.72 |
| Standard | mixed | BaTiO₃ 20,480 | 91.06 | 91.05 |
| Split | fp32 | Si 512 | 11.78 | 6.28 |
| Split | fp32 | Si 4,096 | 25.68 | 13.58 |
| Split | fp32 | Si 32,768 | 76.32 | 63.36 |
| Split | mixed | Si 512 | 12.05 | 6.37 |
| Split | mixed | Si 4,096 | 24.40 | 14.13 |
| Split | mixed | Si 32,768 | 76.57 | 76.44 |
| Split | fp64 | Si 512 | 11.99 | 6.89 |
| Split | fp64 | Si 4,096 | 28.13 | 16.54 |
| Split | fp64 | Si 32,768 | 88.05 | 88.10 |

The alternative fixed row stride was rejected. Job 1012219 measured
2.61–2.99% more time with the hard-coded fp64 convolution pitch. Fixing
the density descriptor stride in the device kernel also introduced a
760-byte stack frame in the experimental binary. The retained kernel
keeps that stride in the descriptor. The fp64 packed density experiment
gave inconsistent gains and remains disabled.

## Resident suite

Jobs 1012240 and 1012233 ran `bench.suite compare` for the standard
export and for the split change in isolation. Each used the same local
[silicon fixture](b200-grid-2026-12-15.md) in both builds and the standard
SrTiO₃ fixture. The fixture hashes start with `8e2b55af28`, `ac377a801e`
and `c7bb4f4286` respectively. Each row reports seven samples of 120, 56
or 36 calls in graph scope with energy, forces and strain derivatives.
Memory columns give peak process RSS including validation and device-wide
usage after timing in MiB. The latter is a snapshot. Throughput is for
the new build. These shared runs do not establish the idle-node gate.

| Export | System | Precision | Before → after µs | Change | Atom-steps/s | RSS | Device |
|---|---|---|---:|---:|---:|---:|---:|
| Standard | Si 512 | fp32 | 247.58 → 247.69 | +0.046% | 2,067,104 | 1,186.0 → 1,186.6 | 865.7 → 865.7 |
| Standard | Si 512 | fp64 | 400.26 → 400.30 | +0.008% | 1,279,056 | 1,154.2 → 1,153.5 | 1,015.7 → 1,015.7 |
| Standard | Si 512 | mixed | 237.01 → 237.03 | +0.008% | 2,160,077 | 1,180.9 → 1,183.6 | 971.7 → 971.7 |
| Standard | Si 4,096 | fp32 | 1,213.47 → 1,211.35 | -0.175% | 3,381,344 | 1,902.7 → 1,903.7 | 1,123.7 → 1,123.7 |
| Standard | Si 4,096 | fp64 | 2,153.44 → 2,153.25 | -0.009% | 1,902,241 | 1,869.3 → 1,869.8 | 1,483.7 → 1,483.7 |
| Standard | Si 4,096 | mixed | 1,106.94 → 1,104.54 | -0.217% | 3,708,334 | 2,048.4 → 2,048.7 | 1,233.7 → 1,231.7 |
| Standard | SrTiO₃ 8,640 | fp32 | 3,651.95 → 3,652.69 | +0.020% | 2,365,382 | 3,430.7 → 3,430.8 | 1,721.7 → 1,721.7 |
| Standard | SrTiO₃ 8,640 | fp64 | 6,452.84 → 6,453.24 | +0.006% | 1,338,861 | 3,398.5 → 3,401.7 | 2,561.7 → 2,561.7 |
| Standard | SrTiO₃ 8,640 | mixed | 3,202.59 → 3,203.71 | +0.035% | 2,696,876 | 3,561.4 → 3,564.8 | 1,927.7 → 1,927.7 |
| Split | Si 512 | fp32 | 254.36 → 248.55 | -2.282% | 2,059,916 | 1,185.8 → 1,187.6 | 851.7 → 851.7 |
| Split | Si 512 | fp64 | 402.13 → 396.83 | -1.320% | 1,290,239 | 1,152.6 → 1,152.3 | 989.7 → 989.7 |
| Split | Si 512 | mixed | 246.07 → 240.41 | -2.301% | 2,129,737 | 1,183.5 → 1,182.1 | 949.7 → 949.7 |
| Split | Si 4,096 | fp32 | 1,217.70 → 1,205.93 | -0.966% | 3,396,544 | 1,902.5 → 1,904.0 | 1,109.7 → 1,109.7 |
| Split | Si 4,096 | fp64 | 2,151.73 → 2,139.38 | -0.574% | 1,914,576 | 1,870.8 → 1,869.7 | 1,457.7 → 1,457.7 |
| Split | Si 4,096 | mixed | 1,112.72 → 1,101.20 | -1.036% | 3,719,594 | 2,047.8 → 2,048.4 | 1,211.7 → 1,211.7 |
| Split | SrTiO₃ 8,640 | fp32 | 3,635.61 → 3,634.08 | -0.042% | 2,377,494 | 3,444.4 → 3,445.5 | 1,705.7 → 1,705.7 |
| Split | SrTiO₃ 8,640 | fp64 | 6,398.10 → 6,397.65 | -0.007% | 1,350,495 | 3,414.8 → 3,413.1 | 2,513.7 → 2,513.7 |
| Split | SrTiO₃ 8,640 | mixed | 3,186.17 → 3,186.34 | +0.005% | 2,711,576 | 3,577.7 → 3,575.6 | 1,889.7 → 1,889.7 |

## Native comparison with Symmetrix

Baskerville job 1012241 used the standard exports and the
[moving-input protocol](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-native-current-2026-12-15.md) on one B200.
Each cell gives the percentage of Symmetrix 0.3.1 time saved by TurboMACE.
Both processes for each model favoured TurboMACE in all cases. The
[measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-density-pair-2026-12-15.csv) include wall time,
atom-steps/s, peak host RSS, device memory snapshots and maximum observed
energy, force and stress differences. Each percentage uses the mean of
the two process medians for each engine. The models ran in opposite orders.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 20.79% | 16.02% | 15.46% | 9.73% | 12.86% |
| MP-0 | mixed | 18.72% | 19.10% | 10.71% | 12.97% | 12.24% |
| MP-0 | fp64 | 25.92% | 16.17% | 9.41% | 9.97% | 10.51% |
| MPA-0 | fp32 | 15.36% | 13.44% | 13.16% | 7.99% | 11.09% |
| MPA-0 | mixed | 13.99% | 16.86% | 8.87% | 11.26% | 10.48% |
| MPA-0 | fp64 | 18.97% | 13.51% | 7.44% | 7.68% | 8.34% |

TurboMACE used less time in 30/30 cases. Median saving across cases was 12.92%.

### Added time when switching from MP-0 to MPA-0

| System | Precision | TurboMACE µs | Symmetrix µs | Difference µs |
|---|---|---:|---:|---:|
| Si 32,768 | fp32 | +171.5 | -1.8 | +173.2 |
| Si 32,768 | mixed | +153.3 | +3.7 | +149.7 |
| Si 32,768 | fp64 | +449.8 | +55.5 | +394.2 |
| BaTiO₃ 20,480 | fp32 | +171.0 | +6.6 | +164.4 |
| BaTiO₃ 20,480 | mixed | +155.8 | +11.9 | +143.9 |
| BaTiO₃ 20,480 | fp64 | +376.7 | +22.3 | +354.5 |

A lower absolute time still leaves a larger incremental cost for MPA-0.
Measurements in separate processes include variation in clock speeds
and node load. For example, before this change job 1012222 interleaved
both models and the experimental split export in one process, reversing
the order every second round. On fp64 Si 32,768 across six pairs of blocks
of 32 calls, the median extra time was 479.5 µs for MPA-0, 306.9 µs
for the split export and 21.7 µs for Symmetrix. On BaTiO₃ 20,480
the values were 385.0, 239.3 and 60.0 µs. The split export took
longer than the original on Si 4,096 in fp32 and mixed in that job.

## Validation

Job 1012242 passed 50 CUDA tests and skipped three SM80-only cases.
It matched all 216 deterministic output arrays against the previous
build byte for byte on MP-0 and MPA-0 in three precisions. Tests also
exercise graph resize and replay, an active repulsive pair, changing
species, the tighter table budget, the double ZBL override and the
split layout against separate repulsion. Existing sampled float32 spline
warnings remain. Job 1012247 passed 22 HIP translation tests. Rerun with
the original MPA-0 medium export on SM100.

```sh
TM_REPEATED_MPA0=/path/to/mpa0.tmace python -m pytest -q \
    tests/backends/cuda/test_cuda_single_pair_grid.py \
    tests/backends/cuda/test_cuda_density_fusions.py \
    tests/backends/cuda/test_cuda_table_device.py
```
