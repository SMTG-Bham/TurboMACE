# B200 density columns for MPA-0 (#807)

The two density sums use columns 512 and 1793. Copy their original fp32
coefficients together at table preparation. The two cubics occupy one
32-byte sector per interval. The fused pass can then read this record in
both directions. The compact rows require eight floats per interval,
capped at 1 MiB within the spline budget. A view below 4,096 atoms or an
fp64 model uses the original columns.

## Screening

Baskerville jobs 1011958 and 1011962 each used one B200, CUDA 13.3 and
MPA-0. We loaded two models in the same process, reversing the load order
on the second GPU. In each of six rounds the two models evaluated the same
host coordinates on resident graphs with a 0.012 Å skin. Timing order
alternated. Each block had 32 warm calls and 36 to 100 timed calls depending
on size. The displacements were at most 0.003 Å per component with seed 29.
The displaced oxide used an additional rattle of 0.08 Å with seed 9.

[All pairs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-density-columns-2026-12-15.csv) include controls with
packing forced on small cells and in fp64. In the first screening run
Si 512 fp32 took 0.39% longer with packing, and fp64 comparisons on
larger cells went in both directions. Timings on these shared nodes
are uncontrolled. The table gives median wall times for the selected
range and median percentage changes computed within pairs.

| Precision | System | Full µs | Packed µs | Change | Packed wins |
|---|---|---:|---:|---:|---:|
| fp32 | Si 4,096 | 1,256.29 | 1,255.25 | -0.046% | 10/12 |
| fp32 | Si 32,768 | 9,197.96 | 9,186.47 | -0.139% | 12/12 |
| fp32 | BaTiO₃ 20,480 | 8,351.96 | 8,342.00 | -0.138% | 12/12 |
| fp32 | Displaced BaTiO₃ 8,640 | 3,788.31 | 3,778.27 | -0.200% | 12/12 |
| mixed | Si 4,096 | 1,133.12 | 1,131.36 | -0.283% | 12/12 |
| mixed | Si 32,768 | 7,882.88 | 7,874.29 | -0.134% | 8/12 |
| mixed | BaTiO₃ 20,480 | 7,418.99 | 7,407.24 | -0.161% | 12/12 |
| mixed | Displaced BaTiO₃ 8,640 | 3,321.16 | 3,318.70 | -0.087% | 12/12 |

## Where MPA-0 adds time

Job 1011953 profiled the engine at `a88755fc` with CUPTI on a B200. Each
process ran 35 warm calls and 20 recorded calls. The order was MP-0,
MPA-0, MPA-0, MP-0. The table shows the additional forward convolution
time and the full density and repulsion cost in MPA-0. MP-0 lacks the
latter kernel. Timing differences below are averages over the two passes.
The [earlier wall times](b200-density-2026-12-15.md) include other operations.

| Precision | System | Extra forward convolution µs | Density and repulsion µs |
|---|---|---:|---:|
| fp32 | Si 32,768 | +113.38 | 87.01 |
| fp32 | BaTiO₃ 20,480 | +63.06 | 101.14 |
| mixed | Si 32,768 | +76.38 | 86.95 |
| mixed | BaTiO₃ 20,480 | +37.89 | 101.03 |
| fp64 | Si 32,768 | +115.41 | 102.69 |
| fp64 | BaTiO₃ 20,480 | +181.38 | 113.24 |

## Production build

Job 1011969 used CUPTI on a B200 with two runs of each build in opposite
orders, 35 warm calls and 20 recorded calls per run. Times below are means
of the two per-call averages for the forward and backward density and repulsion
kernels together. This isolates the kernel effect from end-to-end variation.

| Precision | System | Previous µs | New µs | Change |
|---|---|---:|---:|---:|
| fp32 | Si 4,096 | 16.20 | 14.88 | -8.12% |
| fp32 | Si 32,768 | 87.46 | 76.29 | -12.77% |
| fp32 | BaTiO₃ 20,480 | 101.54 | 90.89 | -10.49% |
| mixed | Si 4,096 | 15.55 | 14.05 | -9.67% |
| mixed | Si 32,768 | 87.48 | 76.40 | -12.66% |
| mixed | BaTiO₃ 20,480 | 101.48 | 91.23 | -10.10% |

Job 1011968 compared native MPA-0 medium calls with Symmetrix 0.3.1 on a
single B200. Each of three alternating rounds used 30 warm calls and 100
timed calls for the two smallest cells or 40 for larger cells. Both engines
received the same changing coordinates with a 0.012 Å TurboMACE skin. The
median reduction across ten cases was 11.79%.
Peak RSS with both engines loaded was 1,897.3 MiB.
The largest device snapshot was 6,629 MiB.

| Precision | System | TurboMACE µs | Symmetrix µs | Change | TurboMACE atom-steps/s |
|---|---|---:|---:|---:|---:|
| fp32 | Si 64 | 135.51 | 162.45 | -16.58% | 472,274 |
| fp32 | Si 512 | 257.70 | 296.93 | -13.21% | 1,986,806 |
| fp32 | Si 4,096 | 1,255.20 | 1,435.60 | -12.57% | 3,263,220 |
| fp32 | Si 32,768 | 9,206.37 | 9,983.25 | -7.78% | 3,559,273 |
| fp32 | BaTiO₃ 20,480 | 8,343.71 | 9,358.54 | -10.84% | 2,454,544 |
| mixed | Si 64 | 142.21 | 167.77 | -15.23% | 450,024 |
| mixed | Si 512 | 249.89 | 301.01 | -16.98% | 2,048,893 |
| mixed | Si 4,096 | 1,132.86 | 1,240.81 | -8.70% | 3,615,636 |
| mixed | Si 32,768 | 7,856.32 | 8,828.55 | -11.01% | 4,170,908 |
| mixed | BaTiO₃ 20,480 | 7,406.52 | 8,260.06 | -10.33% | 2,765,133 |

## Regression checks

Job 1011968 compared the previous build and the density change using
`bench.suite compare`. A local parser extension admitted mixed precision.
These calls use resident CUDA tensors and include output allocation.
The oxide here is SrTiO₃. The native comparison above uses BaTiO₃.
All six comparisons passed the 3% regression check on a shared node.
The table includes peak worker RSS including accuracy validation.

| Precision | System | Previous µs | New µs | Change | Atom-steps/s | RSS MiB |
|---|---|---:|---:|---:|---:|---:|
| fp32 | H/C/O 512 | 281.25 | 281.44 | +0.065% | 1,819,225 | 1,202 |
| mixed | H/C/O 512 | 264.60 | 264.92 | +0.119% | 1,932,685 | 1,206 |
| fp32 | H/C/O 4,096 | 1,308.96 | 1,304.87 | -0.313% | 3,139,013 | 1,919 |
| mixed | H/C/O 4,096 | 1,184.87 | 1,183.96 | -0.077% | 3,459,583 | 2,045 |
| fp32 | SrTiO₃ 20,480 | 8,229.47 | 8,217.17 | -0.149% | 2,492,341 | 6,795 |
| mixed | SrTiO₃ 20,480 | 7,292.36 | 7,280.62 | -0.161% | 2,812,948 | 6,787 |

With deterministic reductions all 216 output arrays matched byte for byte.
The test covered MP-0 Si 512 and MPA-0 Si 512, Si 4,096 and BaTiO₃ 20,480,
with six frames per precision and energy, forces and strain derivatives on
each. The fp64 and MP-0 cases are controls.

## Small graph controls

H/C/O 512 used the original columns and took 0.065–0.119% longer in the
resident suite. Job 1011981 checked native calls below the threshold on
another B200. Each precision ran in candidate, previous, previous, candidate
order with 30 warm calls and 501 timed calls per case after a 0.5 s burn.
Times are means of two medians. Small differences are sensitive to noise.

| Precision | Atoms | Previous µs | Candidate µs | Change |
|---|---:|---:|---:|---:|
| fp32 | 64 | 135.74 | 136.60 | +0.637% |
| fp32 | 512 | 260.71 | 258.68 | -0.782% |
| fp32 | 1,000 | 460.80 | 461.08 | +0.062% |
| fp32 | 1,728 | 713.71 | 714.47 | +0.106% |
| mixed | 64 | 143.03 | 142.94 | -0.066% |
| mixed | 512 | 249.09 | 249.27 | +0.076% |
| mixed | 1,000 | 392.34 | 392.15 | -0.047% |
| mixed | 1,728 | 585.75 | 585.14 | -0.102% |

Job 1011968 passed 11 focused CUDA tests including graph replay on
512 → 5,832 → 512 atoms. The tight budget covered the padded spline
without the auxiliary copy. Energies, site energies, forces and strain
derivatives matched the unconstrained deterministic run exactly. Existing
sampled fp32 spline warnings remain. Job 1011971 passed 22 HIP translation
checks. A100 and physical HIP execution were outside this round.

## Reversed control

Job 1011989 repeated the small graph controls on a further B200, reversing
both the build order and the order of cell sizes. The original columns were
in use throughout. Changes in sign across the two jobs limit what can be
inferred from these differences.

| Precision | Atoms | Previous µs | Candidate µs | Change |
|---|---:|---:|---:|---:|
| fp32 | 64 | 138.04 | 137.75 | -0.210% |
| fp32 | 512 | 267.31 | 267.38 | +0.026% |
| fp32 | 1,000 | 444.89 | 445.01 | +0.028% |
| fp32 | 1,728 | 723.13 | 722.93 | -0.028% |
| mixed | 64 | 144.61 | 144.27 | -0.232% |
| mixed | 512 | 255.26 | 254.02 | -0.486% |
| mixed | 1,000 | 376.56 | 376.96 | +0.106% |
| mixed | 1,728 | 585.95 | 585.79 | -0.028% |

Si 1,000 fp32 took 0.028–0.062% longer in both runs. In job 1011991
a trial deferring allocation until the first large graph still took 0.050%
longer on Si 1,000. These changes amount to 0.12–0.28 µs. There is no
evidence here that delaying the allocation improves small-call latency.
The production build prepares the copy once with the device spline.

A separate mixed-precision experiment moved the compact spline planes
to align the 128-channel reads. In jobs 1011961 and 1011970, the layout
with offsets of 30 and 59 floats improved large silicon and BaTiO₃, but
Si 512 took longer in every pair. Changing the position of the scale in
jobs 1011975 and 1011984 moved the slowdown between Si 64 and Si 512.
The production build keeps the existing mixed spline layout.

## Full native comparison

Job 1011978 ran the production build against Symmetrix 0.3.1 on a single
shared B200. Four processes loaded MP-0, MPA-0, MPA-0 and MP-0 in that order.
Each used the moving inputs and native protocol described above. The
[per-process data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-density-native-2026-12-15.csv) include timings in µs, throughput, memory
and output differences. Each table entry below is the percentage change
in wall time for TurboMACE compared with Symmetrix, using the mean of
each engine's two process medians. Negative values favour TurboMACE.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | -20.95% | -15.79% | -14.98% | -9.55% | -12.74% |
| MP-0 | mixed | -18.97% | -18.69% | -10.63% | -12.92% | -12.14% |
| MP-0 | fp64 | -25.71% | -15.61% | -9.37% | -10.22% | -10.41% |
| MPA-0 | fp32 | -16.82% | -13.00% | -12.60% | -7.46% | -10.81% |
| MPA-0 | mixed | -14.85% | -16.74% | -8.68% | -10.48% | -10.28% |
| MPA-0 | fp64 | -18.42% | -12.86% | -7.50% | -7.42% | -8.23% |

TurboMACE used less time in 30 of 30 cases. The median change was
-12.67%. The incremental cost of switching to MPA-0 remains a separate
question. Each value below subtracts MP-0 from MPA-0 on the same engine
and GPU. Cross-process differences are sensitive to clock variation.

| Precision | System | Extra TurboMACE µs | Extra Symmetrix µs |
|---|---|---:|---:|
| fp32 | Si 4,096 | +32.9 | -1.6 |
| fp32 | Si 32,768 | +206.1 | -2.6 |
| fp32 | BaTiO₃ 20,480 | +180.4 | -0.9 |
| mixed | Si 4,096 | +24.9 | +0.7 |
| mixed | Si 32,768 | +212.4 | -3.1 |
| mixed | BaTiO₃ 20,480 | +153.9 | -0.3 |
| fp64 | Si 4,096 | +52.7 | +9.2 |
| fp64 | Si 32,768 | +597.4 | +114.9 |
| fp64 | BaTiO₃ 20,480 | +485.1 | +136.3 |
