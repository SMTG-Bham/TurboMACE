# A100 mixed linear products at 128 columns

The A100 trial compared a warp covering all 128 output columns with the
previous schedule in a build based on `f6b5a184`. It used mixed precision,
both MP-0 and MPA-0, silicon at 4,096 and 32,768 atoms and BaTiO₃ at 20,480
atoms. All three comparisons on each of the six cases favoured the full-width
warp. The per-case wall time reductions were 0.77–1.17%. These small differences
need confirmation on an idle GPU before extrapolating to other shapes.

The warp shares one activation split and scale across its columns and processes
one 32-term chunk per loop iteration. SM80 compilation with CUDA 13.3 used
128 registers per thread with zero spill loads or stores. A standalone check
of the compute_80 PTX on B200 produced bitwise equal outputs in 24 comparisons
covering full and partial tiles, single and multiple terms, bias and accumulation.
This checks arithmetic independently of hardware dispatch. The automatic B200
schedule is unchanged.

The automatic tile rule counts blocks for each group of 128 channels with
angular order `l` as `ceil(N * (2*l + 1) / 128)`. It selects 128 columns when
the sum reaches twice the number of streaming multiprocessors. For a 108-SM
A100 and one 128-channel group per order, orders 0–3 cross at 1,707 atoms
and orders 0–1 at 6,870. At 4,096 atoms the counts are 512 and 128 respectively.
Only the former selects the wide tile. The new warp schedule also requires at
least 1,536 atoms, automatic tuning and complete 128 × 128 channel products.

For an end-to-end numerical check use
`tests/backends/cuda/test_cuda_mixed_linear_sm80.py` on A100 with
`TM_REPEATED_MPA0` pointing to the exported MPA-0 model. The control sets
`TM_MX_K32=1` in a fresh process to keep the same chunk size and select
general kernels. That switch also disables the specialised first-layer
basis schedule. For isolated timings compare builds with all overrides unset.

## Mixed forward convolution on small A100 graphs

The ordinary compact mixed kernel decodes two channels per lane. Using one channel doubles the number of independent warps without changing the per-channel arithmetic. The two kernels share the same compiled module. Dispatch uses the whole graph's size and mean degree at each call. It requires automatic settings, 128 channels, ten paths, 40 output components per channel, compact rows, an untiled graph without halo, alchemy, checkpointing, split passes or repeated weights, and the default atomic reductions. Missing or spilling kernels leave the previous dispatch in place.

BlueBEAR job 64911636 on an A100-SXM4-80GB used two independent runs per build with reversed order. Each fixture used a cubic diamond Si cell at 5.43 Å, truncated when necessary, rattled by 0.025 Å with seed 123. Seed 2 adds displacements up to 0.003 Å independently to each coordinate. We used a 0.012 Å skin, 0.20 s burn, 30 warm-up and 200 timed native calls per run. Both models returned energy, forces and strain derivatives. Each cell compares the trial's median with the corresponding baseline median. Negative values mean a shorter time. The production window is 48–96 atoms, with 32–64 edges per atom on average.

| Si atoms | Edges | MP-0 first | MP-0 reverse | MPA-0 first | MPA-0 reverse | Enabled |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 1470 | -1.94% | -2.05% | +7.40% | +7.42% | no |
| 48 | 2206 | -1.93% | -2.33% | -2.04% | -2.07% | yes |
| 63 | 2848 | -1.64% | -1.95% | -1.79% | -1.92% | yes |
| 64 | 2940 | -1.59% | -2.21% | -1.72% | -2.07% | yes |
| 65 | 2372 | -1.34% | -1.51% | -1.65% | -1.68% | yes |
| 80 | 3678 | -1.57% | -2.13% | -1.47% | -1.68% | yes |
| 96 | 4408 | -0.32% | -0.86% | -0.37% | -0.61% | yes |
| 128 | 5874 | +0.45% | +0.51% | +0.61% | +0.81% | no |
| 160 | 7348 | +0.17% | -0.12% | +0.49% | +0.32% | no |
| 192 | 8824 | -1.30% | -1.64% | -1.69% | -1.46% | no |
| 256 | 11766 | -0.11% | -0.36% | +0.34% | +0.21% | no |

The 32-atom MPA-0 slowdown and both 128-atom slowdowns ruled out enabling this path unconditionally. The 192-atom result is isolated between slower size ranges. A trial using unpacked spline coefficients changed energy in the last bits and was discarded.

## Production checks

Job 64911636 used CUDA 12.6 on a shared node. The reference was `f6b5a184`. The candidate combines the two changes in this report. Native calls use the [integrated fixtures](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-integrated-2026-12-15.md). Positions change every call. Each case used six fresh processes in order A, B, B, A, A, B, with 0.26 s burn and 30 warm-ups each. There were 300 timed calls on the two smallest cells, 120 on Si 4,096 and 32 on the two largest cells per process. Times are medians of the three process medians. The last three columns show reference → candidate. Peak RSS includes previous cases in the same process. Device-wide memory is a snapshot after timing.

| Model | Cell | Before µs | After µs | Change | Faster pairs | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | BaTiO₃ 20,480 | 17,700.17 | 17,580.86 | -0.67% | 3/3 | 1,157,051 → 1,164,903 | 1,222 → 1,227 | 2,508 → 2,508 |
| MP-0 | Si 32,768 | 19,705.75 | 19,510.65 | -0.99% | 3/3 | 1,662,865 → 1,679,493 | 1,222 → 1,227 | 2,706 → 2,706 |
| MP-0 | Si 64 | 209.46 | 205.26 | -2.01% | 3/3 | 305,542 → 311,799 | 1,222 → 1,227 | 914 → 914 |
| MP-0 | Si 512 | 494.67 | 495.10 | +0.09% | 1/3 | 1,035,027 → 1,034,127 | 1,222 → 1,227 | 948 → 948 |
| MP-0 | Si 4,096 | 2,637.85 | 2,612.56 | -0.96% | 3/3 | 1,552,779 → 1,567,809 | 1,222 → 1,227 | 1,194 → 1,194 |
| MPA-0 | BaTiO₃ 20,480 | 18,769.63 | 18,653.82 | -0.62% | 2/3 | 1,091,124 → 1,097,898 | 1,222 → 1,227 | 2,626 → 2,626 |
| MPA-0 | Si 32,768 | 21,161.95 | 20,918.76 | -1.15% | 3/3 | 1,548,439 → 1,566,441 | 1,140 → 1,141 | 2,838 → 2,838 |
| MPA-0 | Si 64 | 222.49 | 223.80 | +0.59% | 2/3 | 287,659 → 285,969 | 820 → 820 | 676 → 676 |
| MPA-0 | Si 512 | 510.45 | 510.73 | +0.05% | 1/3 | 1,003,038 → 1,002,490 | 881 → 880 | 712 → 712 |
| MPA-0 | Si 4,096 | 2,803.17 | 2,776.46 | -0.95% | 2/3 | 1,461,202 → 1,475,262 | 972 → 973 | 984 → 984 |

## Comparison with Symmetrix 0.3.1

Separate mixed precision measurements used three rounds, a 0.6 s burn per engine, then 30 warm-ups and 100 timed frames on Si 64 and Si 512 or 32 frames on larger systems per round. The engines alternated which ran first. The ASE rows use both calculators with their normal neighbour handling. The memory columns include both implementations. Compare engines only within a row.

| Model | Cell | Call | TurboMACE µs | Symmetrix µs | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 | Si 64 | NATIVE | 219.55 | 222.30 | -1.24% | 291,509 | 880 | 752 |
| MP-0 | Si 64 | NATIVE | 206.14 | 222.25 | -7.25% | 310,471 | 1,094 | 894 |
| MPA-0 | Si 512 | NATIVE | 511.30 | 514.93 | -0.70% | 1,001,365 | 1,094 | 848 |
| MP-0 | Si 512 | NATIVE | 495.06 | 511.45 | -3.21% | 1,034,218 | 1,165 | 990 |
| MPA-0 | Si 4,096 | NATIVE | 2,781.82 | 2,802.29 | -0.73% | 1,472,417 | 1,165 | 1,502 |
| MP-0 | Si 4,096 | NATIVE | 2,604.21 | 2,736.03 | -4.82% | 1,572,840 | 1,170 | 1,642 |
| MPA-0 | Si 32,768 | NATIVE | 20,973.06 | 21,215.86 | -1.14% | 1,562,386 | 1,182 | 6,314 |
| MP-0 | Si 32,768 | NATIVE | 19,651.71 | 20,449.14 | -3.90% | 1,667,438 | 1,251 | 6,184 |
| MPA-0 | BaTiO₃ 20,480 | NATIVE | 18,697.29 | 18,954.56 | -1.36% | 1,095,346 | 1,530 | 5,332 |
| MP-0 | BaTiO₃ 20,480 | NATIVE | 17,598.31 | 18,309.00 | -3.88% | 1,163,748 | 1,530 | 5,216 |
| MPA-0 | BaTiO₃ 20,480 | ASE | 18,766.18 | 19,014.10 | -1.30% | 1,091,325 | 1,530 | 5,524 |
| MP-0 | BaTiO₃ 20,480 | ASE | 17,696.61 | 18,507.10 | -4.38% | 1,157,284 | 1,634 | 5,402 |

## Numerical checks

All four targeted A100 tests passed. They cover the small forward size and degree thresholds, mixed basis products, dense graph fallback and linear widths. All 30 deterministic arrays across ten native cases (11 frames each) matched `f6b5a184` byte for byte. Compared with exact fp64 on these inputs the largest energy error was 1.12e-07 eV/atom. The maximum relative norms for forces and stress were 1.02e-06 and 1.67e-06.

Fourteen additional model and cell combinations covered moving positions, energy-only calls, close contacts, a change in active repulsion, a row with 177 neighbours and the 4,096-atom boundary. Total and site energies matched exactly. In ordinary atomic mode the maximum relative force and strain derivative differences were 5.25e-07 and 3.26e-08. The existing sampled float32 spline warnings remain.

Separate experiments to avoid species lookups in the density and ZBL operations did not yield repeatable gains in both measurement orders on Si 4,096 or Si 32,768. Staging more edges in the receiver also produced inconsistent results. Neither change is enabled.

## Resident graph checks

These isolated MPA-0 tensor timings use the [previous matrix procedure](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-integrated-2026-12-15.md), limited to mixed precision. The runner used a temporary mixed precision parser extension. The comparison uses the unmodified `bench.suite compare`. A100 uses BaTiO₃ and B200 uses SrTiO₃. The last three columns show reference → production. Neither node was reserved exclusively. On A100 the first comparison was incomparable because the candidate build provenance was missing. After verifying the installed extension against the build output by SHA-256 and recording that build, we reran the candidate against the original same-job baseline. The initial candidate timings are excluded from this table.

| GPU | System | Before µs | After µs | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A100 | H/C/O 64 | 240.93 | 234.36 | -2.73% | 265,632 → 273,086 | 974 → 973 | 974 → 974 |
| A100 | H/C/O 512 | 574.04 | 573.99 | -0.01% | 891,930 → 891,996 | 1,056 → 1,057 | 1,018 → 1,018 |
| A100 | H/C/O 4,096 | 3,085.35 | 3,050.78 | -1.12% | 1,327,562 → 1,342,609 | 1,763 → 1,769 | 1,314 → 1,314 |
| A100 | BaTiO₃ 20,480 | 19,513.40 | 19,429.11 | -0.43% | 1,049,535 → 1,054,089 | 6,516 → 6,509 | 2,612 → 2,612 |
| B200 | H/C/O 512 | 267.22 | 267.31 | +0.03% | 1,915,994 → 1,915,343 | 1,210 → 1,208 | 1,278 → 1,278 |
| B200 | H/C/O 4,096 | 1,186.12 | 1,185.81 | -0.03% | 3,453,285 → 3,454,179 | 2,044 → 2,044 | 1,574 → 1,574 |
| B200 | SrTiO₃ 20,480 | 7,300.27 | 7,300.13 | -0.00% | 2,805,378 → 2,805,431 | 6,788 → 6,791 | 2,878 → 2,878 |

Baskerville job 1011870 on B200 repeated the native mixed comparisons against Symmetrix 0.3.1. The new code leaves SM100 dispatch unchanged. All ten native times were lower, by 7.99–18.92%, with a median reduction of 12.65%. The runner used a 0.45 s burn and three rounds on a shared node.

| B200 model | Cell | TurboMACE µs | Symmetrix µs | Change | Atom-steps/s |
|---|---:|---:|---:|---:|---:|
| MPA-0 | Si 64 | 145.15 | 166.69 | -12.93% | 440,929 |
| MPA-0 | Si 512 | 248.47 | 299.04 | -16.91% | 2,060,652 |
| MPA-0 | Si 4,096 | 1,133.68 | 1,232.13 | -7.99% | 3,613,027 |
| MPA-0 | Si 32,768 | 7,870.44 | 8,775.45 | -10.31% | 4,163,427 |
| MPA-0 | BaTiO₃ 20,480 | 7,426.20 | 8,272.38 | -10.23% | 2,757,805 |
| MP-0 | Si 64 | 137.73 | 164.55 | -16.30% | 464,679 |
| MP-0 | Si 512 | 242.20 | 298.70 | -18.92% | 2,113,969 |
| MP-0 | Si 4,096 | 1,099.89 | 1,227.84 | -10.42% | 3,724,019 |
| MP-0 | Si 32,768 | 7,653.93 | 8,778.81 | -12.81% | 4,281,198 |
| MP-0 | BaTiO₃ 20,480 | 7,246.47 | 8,279.64 | -12.48% | 2,826,204 |

The B200 check matched 216 deterministic arrays byte for byte and passed 12 mixed tests.


## Convolution profiles

Separate `TM_PROFILE=1` runs measured MPA-0 mixed CUDA event times. Entries in µs are medians of the final 30 frames, before → after. The forward and backward totals include both layers. Receiver time is included in the backward total. Profiling adds synchronisation, so the unprofiled wall times above determine the dispatch decision.

| Cell | Forward | Backward | Receiver |
|---|---:|---:|---:|
| Si 64 | 54.0 → 49.0 | 61.0 → 61.0 | 50.0 → 50.5 |
| Si 4,096 | 745.0 → 744.0 | 1,198.0 → 1,200.0 | 1,055.0 → 1,056.0 |
| Si 32,768 | 6,085.0 → 6,076.0 | 9,615.5 → 9,598.5 | 8,664.5 → 8,649.0 |
| BaTiO₃ 20,480 | 5,564.5 → 5,562.0 | 8,801.0 → 8,800.5 | 7,915.0 → 7,914.0 |

## Reversed MPA-0 comparison

A second process reversed the order of native systems. Symmetrix ran first in the first round. Six rounds alternated the order, with the same changing frames, calculator settings and burn. The paired win count uses per-round medians. The time change uses the ratio of the two engines’ six-round medians, so a near tie can have a different sign from the majority of rounds.

| Cell | Call | TurboMACE µs | Symmetrix µs | Change | Faster rounds | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BaTiO₃ 20,480 | NATIVE | 18,692.19 | 18,860.50 | -0.89% | 6/6 | 1,095,645 | 1,331 | 5,326 |
| Si 32,768 | NATIVE | 20,970.91 | 21,227.40 | -1.21% | 6/6 | 1,562,545 | 1,331 | 6,382 |
| Si 4,096 | NATIVE | 2,801.16 | 2,807.93 | -0.24% | 6/6 | 1,462,251 | 1,331 | 1,642 |
| Si 512 | NATIVE | 511.38 | 516.73 | -1.03% | 6/6 | 1,001,203 | 1,331 | 1,010 |
| Si 64 | NATIVE | 220.48 | 222.52 | -0.92% | 6/6 | 290,277 | 1,331 | 916 |
| BaTiO₃ 20,480 | ASE | 18,912.60 | 19,079.04 | -0.87% | 6/6 | 1,082,876 | 1,532 | 5,592 |

## Short-call repeat and startup cost

A second six-process test repeated the two smallest cells with 300 timed calls after 30 warm-ups. The 512-atom graph uses the earlier kernels. The small graph uses the new forward dispatch. Percentages are candidate / previous − 1.

| Model | Case | Before µs | After µs | Change | Pairs faster | After atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MP-0 | Si 64 | 209.92 | 205.98 | -1.87% | 3/3 | 310,704 | 1,063 | 818 |
| MP-0 | Si 512 | 494.73 | 494.82 | +0.02% | 2/3 | 1,034,714 | 1,063 | 852 |
| MPA-0 | Si 64 | 227.86 | 218.21 | -4.23% | 3/3 | 293,290 | 819 | 676 |
| MPA-0 | Si 512 | 511.17 | 510.57 | -0.12% | 3/3 | 1,002,800 | 880 | 712 |

First mixed MPA-0 compute call on a 64-atom silicon graph, with model loading and graph construction excluded. Each process used a fresh kernel cache and a fresh CUDA cache. Previous build 3.747 s and 3.419 s, candidate 3.641 s and 4.051 s in reversed process order. The candidate compiles both forward widths in the same module. Two cold calls per build are insufficient to establish a general startup cost.


## Interpretation

Against the preceding build, the Si 64 MPA-0 process medians varied. The first run improved two of three pairs, while the median across processes was 0.59% higher. A separate repeat improved all three pairs by 1.54–4.66%. On the additional small silicon fixtures, all 24 eligible comparisons favoured one channel per lane. Cold setup includes just-in-time compilation. It improved once and regressed once, with means of 3.58 s before and 3.85 s after. Treat the gains as warm-call results.

The full mixed run and the reversed MPA-0 run both favoured TurboMACE in every matched configuration on this A100. The closest repeat was Si 4,096 at −0.24%. The new linear schedule reduced the median time for each of the six large native cases against the previous build. The Si 512 control is outside both new dispatch windows. With sub-percent gaps, a different host or load can change the ranking.

The [comparison across precisions](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-single-call-2026-12-15.md) lists the job for each result. At Si 32,768 in mixed precision, TurboMACE took 1,321 µs more on MPA-0 than MP-0. Symmetrix took 767 µs more. A lower total time for both models does not eliminate that difference.
