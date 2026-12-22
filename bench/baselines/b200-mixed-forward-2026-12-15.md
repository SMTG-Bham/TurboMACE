# Large mixed forward convolutions on B200 (#807)

Baskerville, 15 December 2026, CUDA 13.3, one B200 per job on shared
nodes (`controlled=false`). The baseline is the CUDA backend from
[7f7616c5](https://github.com/SMTG-Bham/TurboMACE/commit/7f7616c549f44069f0f81aa11625aa908db5ae06).
Both builds used the same CPU sources for the timing runs. Jobs
1012556 and 1012557 repeated the principal timings with clean builds
including the merged CPU changes.

The large ordered mixed kernel reads the four original fp32 spline
coefficients and pairs the two independent inner channel calculations.
It keeps the existing three-block launch bound. The table is already
resident for the reverse pass. Compact rows are still built for the
other forward kernels. Deterministic runs and explicit receiver settings
retain the compact rows. No spline grid, tolerance or export changed.

The timing, profiler and Symmetrix runs below used the default dispatch
before the deterministic fallback was added. That fallback preserves
the original kernel when deterministic reductions or an explicit
`TM_CONV_ATOMIC` setting are requested. The default generated kernel
is unchanged. The last section repeats timings on the guarded build.

## Moving inputs

Energy, forces and virial returned to the host, fixed device graph with
0.012 Å skin, independent uniform displacements of up to 0.003 Å per
coordinate (seed 29), repeated-environment grouping disabled. Each
measurement used 32 warm frames and 48 timed calls below 10,000 atoms,
32 otherwise. Each job alternated two processes for 12 pairs after warmup.
Jobs 1012545 and 1012546 tested MPA-0. Jobs 1012547 and 1012553 tested
MP-0. The second job reversed the build and case order. Percent changes
are median paired wall times relative to the baseline. Negative is faster.

| Model | Input | Baseline µs | Candidate µs | First job | Second job | Faster pairs |
|---|---|---:|---:|---:|---:|---:|
| MPA-0 | Si 4,096 | 1,121.16 | 1,108.38 | -1.24% | -1.13% | 24/24 |
| MPA-0 | Si 32,768 | 7,885.73 | 7,795.29 | -1.37% | -0.90% | 24/24 |
| MPA-0 | BaTiO3 20,480 | 7,374.89 | 7,265.40 | -1.29% | -1.47% | 24/24 |
| MPA-0 | Distorted Si 4,096 | 1,084.38 | 1,075.10 | -0.83% | -1.04% | 24/24 |
| MPA-0 | Si 4,096 (88% lattice) | 1,528.15 | 1,504.76 | -1.60% | -1.43% | 24/24 |
| MPA-0 | Si 4,096 (96% lattice) | 1,122.90 | 1,108.62 | -1.29% | -1.17% | 24/24 |
| MPA-0 | Al 4,000 | 1,244.56 | 1,231.25 | -1.06% | -1.09% | 24/24 |
| MPA-0 | Cu 4,000 | 1,637.83 | 1,624.38 | -0.89% | -0.81% | 24/24 |
| MPA-0 | Fe 4,394 | 1,491.43 | 1,469.29 | -1.49% | -1.58% | 24/24 |
| MPA-0 | Diamond C 4,096 | 2,948.04 | 2,897.08 | -1.67% | -1.70% | 24/24 |
| MPA-0 | GaAs 4,096 | 976.06 | 963.53 | -1.32% | -1.15% | 24/24 |
| MPA-0 | MgO 4,096 | 1,858.10 | 1,822.47 | -1.94% | -1.87% | 24/24 |
| MPA-0 | NaCl 4,096 | 942.05 | 936.45 | -1.25% | -0.58% | 24/24 |
| MPA-0 | SrTiO3 5,000 | 1,951.72 | 1,924.69 | -1.39% | -1.36% | 24/24 |
| MPA-0 | Distorted BaTiO3 8,640 | 3,304.22 | 3,263.48 | -0.82% | -1.31% | 24/24 |
| MP-0 | Si 4,096 | 1,102.16 | 1,084.36 | -1.43% | -2.10% | 24/24 |
| MP-0 | Si 32,768 | 7,662.39 | 7,528.69 | -1.81% | -1.71% | 24/24 |
| MP-0 | BaTiO3 20,480 | 7,251.05 | 7,109.02 | -2.03% | -1.88% | 24/24 |
| MP-0 | Distorted BaTiO3 8,640 | 3,238.46 | 3,196.64 | -1.28% | -1.22% | 24/24 |
| MP-0 | Distorted Si 4,096 | 1,070.19 | 1,059.75 | -0.81% | -1.00% | 24/24 |
| MP-0 | MgO 4,096 | 1,808.69 | 1,772.94 | -1.93% | -2.00% | 24/24 |
| MP-0 | GaAs 4,096 | 961.27 | 949.44 | -1.25% | -1.22% | 24/24 |
| MP-0 | Al 4,000 | 1,218.62 | 1,195.70 | -1.90% | -1.85% | 24/24 |

The clean builds gave these paired changes for Si 4,096, Si 32,768 and BaTiO3 20,480 respectively.

- MPA-0 saved 1.74%, 0.89%, 1.60% of baseline time.
- MP-0 saved 1.59%, 1.79%, 1.86% of baseline time.

## MPA-0 kernel time

CUPTI job 1012541 profiled 20 calls after 35 moving frames. Means
of two processes per build in baseline, candidate, candidate, baseline
order for `conv_fwd_jit_mixed` follow.

| Input | Baseline µs | Candidate µs | Change |
|---|---:|---:|---:|
| Si 4,096 | 249.65 | 234.05 | -6.25% |
| Si 32,768 | 1,907.67 | 1,806.28 | -5.31% |
| BaTiO3 8,640 | 801.81 | 750.50 | -6.40% |
| BaTiO3 20,480 | 1,869.90 | 1,756.02 | -6.09% |

## Accuracy

Jobs 1012537 and 1012542 compared each mixed build with exact-radial
fp64 on three moving frames per case. The six cases per model were
Si 4,096 and 32,768, Si 4,096 with a close contact, BaTiO3 5,000 and
20,480 and distorted BaTiO3 8,640. The maxima below use absolute energy
per atom and maximum component error divided by the largest absolute
reference component for forces and virial. The limits are 1e-6 eV/atom
and 2e-5 relative. Mixed results can differ in the last digits.
The existing sampled fp32 spline warnings remain.

| Model | Build | Energy (eV/atom) | Force | Virial |
|---|---|---:|---:|---:|
| MPA-0 | Baseline | 2.09e-07 | 8.31e-07 | 1.24e-06 |
| MPA-0 | Candidate | 2.09e-07 | 8.47e-07 | 1.23e-06 |
| MP-0 | Baseline | 1.1e-07 | 1.41e-06 | 3.13e-06 |
| MP-0 | Candidate | 1.1e-07 | 1.42e-06 | 3.11e-06 |

## Same-device regression check

For mixed cases the local suite runner added `mixed` to the accepted precision
list and used Si with 0.02 Å displacements for the bulk fixture. Both arms
used the same fixtures and unmodified comparison logic. The standard suite
accepts fp32 and fp64.

Job 1012544 ran `python -m bench.suite compare` on nine MPA-0 cases.
The comparison passed at the 3% threshold. Memory columns show
process peak RSS and device usage after timing in MiB. The latter
includes the CUDA context and allocator caches.

| Input | Precision | Wall µs before / after | Change | Candidate atom-steps/s | RSS | Device |
|---|---|---:|---:|---:|---:|---:|
| Si 512 | fp32 | 248.16 → 248.18 | +0.009% | 2,063,014 | 1,188.2 → 1,183.8 | 865.7 → 865.7 |
| Si 512 | fp64 | 400.66 → 400.74 | +0.018% | 1,277,641 | 1,154.6 → 1,154.9 | 1,015.7 → 1,015.7 |
| Si 512 | mixed | 237.81 → 237.80 | -0.002% | 2,153,030 | 1,182.7 → 1,183.3 | 971.7 → 971.7 |
| Si 4,096 | fp32 | 1,206.93 → 1,206.58 | -0.029% | 3,394,709 | 1,904.6 → 1,904.4 | 1,123.7 → 1,123.7 |
| Si 4,096 | fp64 | 2,149.36 → 2,149.26 | -0.005% | 1,905,771 | 1,871.5 → 1,872.1 | 1,483.7 → 1,483.7 |
| Si 4,096 | mixed | 1,101.42 → 1,085.94 | -1.405% | 3,771,852 | 2,049.5 → 2,049.6 | 1,231.7 → 1,231.7 |
| SrTiO₃ 8,640 | fp32 | 3,638.81 → 3,638.36 | -0.013% | 2,374,697 | 3,432.5 → 3,430.0 | 1,721.7 → 1,721.7 |
| SrTiO₃ 8,640 | fp64 | 6,436.14 → 6,436.00 | -0.002% | 1,342,448 | 3,398.8 → 3,402.0 | 2,561.7 → 2,561.7 |
| SrTiO₃ 8,640 | mixed | 3,186.38 → 3,136.50 | -1.565% | 2,754,663 | 3,563.2 → 3,560.7 | 1,927.7 → 1,927.7 |

## Native comparison with Symmetrix 0.3.1

Baskerville job 1012540 used the default schedule tested above. Two
processes per model ran in MP-0, MPA-0, MPA-0, MP-0 order. Each engine
returned energy, forces and virial on identical moving frames, with a
0.012 Å skin. Each process alternated engine order over three rounds
with 30 warm calls followed by 100 timed calls on the two smallest
systems or 40 on the others.

Entries are TurboMACE time divided by Symmetrix time, using the mean
of the two process medians per engine. Lower than one favours TurboMACE.
The [process results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-mixed-forward-2026-12-15.csv) include wall
times, throughput, memory and observed differences between engines.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO3 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 0.7924 | 0.8377 | 0.8488 | 0.9012 | 0.8715 |
| MP-0 | mixed | 0.8152 | 0.8062 | 0.8735 | 0.8532 | 0.8600 |
| MP-0 | fp64 | 0.7418 | 0.8515 | 0.9037 | 0.9002 | 0.8962 |
| MPA-0 | fp32 | 0.8322 | 0.8626 | 0.8644 | 0.9167 | 0.8837 |
| MPA-0 | mixed | 0.8513 | 0.8269 | 0.8937 | 0.8767 | 0.8756 |
| MPA-0 | fp64 | 0.8125 | 0.8624 | 0.9234 | 0.9223 | 0.9143 |

TurboMACE won 30 of 30 comparisons. Median time saved was 13.65% and the smallest saving was 7.66%.

## Remaining model cost

MPA-0 minus MP-0 time in microseconds per call from the same job. A positive number means MPA-0 took longer.

| Input | Precision | TurboMACE | Symmetrix |
|---|---|---:|---:|
| Si 32,768 | fp32 | +163.0 | +10.1 |
| Si 32,768 | mixed | +194.3 | -13.5 |
| Si 32,768 | fp64 | +457.5 | +76.0 |
| BaTiO3 20,480 | fp32 | +127.0 | +14.6 |
| BaTiO3 20,480 | mixed | +132.5 | +5.5 |
| BaTiO3 20,480 | fp64 | +366.6 | +76.9 |

Both models benefit from this change. The difference between models remains relevant to #807, especially in fp64. This SM100 result does not qualify an A100 change.

## Deterministic fallback verification

An initial deterministic comparison changed one energy by 2.99e-6 eV.
The final build keeps the compact path for deterministic and explicitly
configured receivers. Job 1012560 passed all four original large-graph
dispatch checks and both new model checks. The new tests exercise 512
atoms, the 24-atoms-per-SM boundary and its two neighbours, then 512
again against exact fp64. They cover automatic, forced compact and
deterministic calls.

Jobs 1012561 and 1012562 compared the final build against the merged
baseline in 12 alternating pairs for each input with the same moving
frame protocol.

| Model | Input | Baseline µs | Candidate µs | Wall change | Faster pairs |
|---|---|---:|---:|---:|---:|
| MPA-0 | Si 4,096 | 1,120.92 | 1,101.26 | -1.76% | 12/12 |
| MPA-0 | Si 32,768 | 7,825.09 | 7,755.87 | -0.89% | 12/12 |
| MPA-0 | BaTiO3 20,480 | 7,344.10 | 7,259.83 | -1.14% | 12/12 |
| MPA-0 | Distorted BaTiO3 8,640 | 3,286.97 | 3,253.42 | -0.99% | 12/12 |
| MP-0 | Si 4,096 | 1,100.11 | 1,085.15 | -1.35% | 12/12 |
| MP-0 | Si 32,768 | 7,664.77 | 7,529.01 | -1.76% | 12/12 |
| MP-0 | BaTiO3 20,480 | 7,264.14 | 7,123.08 | -1.93% | 12/12 |
| MP-0 | Distorted BaTiO3 8,640 | 3,243.86 | 3,199.72 | -1.35% | 12/12 |

Two preliminary comparisons were marked incomparable because CMake
recorded the same CUPTI include directory with different paths. After
reconfiguring the baseline with the same build command, the recorded
paths matched. The following checks passed with the stock comparator.
Job 1012567 used the mixed-capable runner described above and job
1012568 used the unmodified suite with its default bulk fixture.

| Job | Atoms | Precision | Wall µs before / after | Change | Candidate atom-steps/s | Peak RSS MiB before / after | Device MiB before / after |
|---|---:|---|---:|---:|---:|---:|---:|
| 1012567 | 512 | fp32 | 245.92 / 246.04 | +0.050% | 2,080,959 | 1,181.9 / 1,183.6 | 865.7 / 865.7 |
| 1012567 | 512 | mixed | 235.59 / 235.64 | +0.020% | 2,172,832 | 1,181.1 / 1,184.2 | 971.7 / 971.7 |
| 1012567 | 4,096 | mixed | 1,093.42 / 1,078.18 | -1.394% | 3,799,002 | 2,039.1 / 2,047.1 | 1,231.7 / 1,231.7 |
| 1012567 | 8,640 | mixed | 3,169.77 / 3,116.75 | -1.673% | 2,772,122 | 3,558.6 / 3,558.3 | 1,927.7 / 1,927.7 |
| 1012568 | 512 | fp32 | 280.90 / 280.72 | -0.061% | 1,823,861 | 1,200.3 / 1,201.4 | 1,051.7 / 1,051.7 |
