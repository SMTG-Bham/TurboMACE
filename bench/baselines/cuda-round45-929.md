# CUDA moving structures, Round 45

17 December 2026 · Baskerville B200 · CUDA 13.3 · #807 and #929

The combined revision `f5e85b46` saved **22.24%** at the median against experimental Symmetrix 0.3.1 MACEFoundation. All 60 cases were faster on every run. Twenty reached 50% by median and 19 did so on every run. Against the previous build at `4bd0cb68`, the median of the three paired changes across all 60 was **0.04% saved** with 37 improvements. The useful changes concentrate on short calls, large mixed MPA-0 calls and repeated preparation with six pairs.

## Moving single calls

Time saved in percent, calculated as 100 × (1 − TurboMACE time / Symmetrix time). Each cell is the median of four complete measurements. Use the public experimental evaluator for native and the calculator for ASE. TurboMACE native updates positions on an existing device graph with 0.012 Å skin. The native reference owns its neighbour handling. Both calculators own their lists for ASE. Request energy, forces and stress or virial. The controls use the same model weights, matching precision and seed 0 perturbations within ±0.003 Å. Warm 30 calls, time 96 through 4,096 atoms and 32 above, use six timing orders and take the median of round medians. Exclude setup. Jobs 1020129, 1020130, 1020131 and 1020185 used shared nodes.

| Model | Precision | API | Si 64 | Si 512 | Si 4096 | Si 32768 | BaTiO₃ 20480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP-0 | fp32 | native | 52.15 | 52.97 | 59.80 | 66.89 | 64.41 |
| MP-0 | fp32 | ASE | 55.53 | 54.94 | 59.24 | 65.96 | 63.89 |
| MP-0 | mixed | native | 53.39 | 52.18 | 60.62 | 66.30 | 64.38 |
| MP-0 | mixed | ASE | 56.31 | 54.50 | 58.24 | 65.37 | 63.60 |
| MP-0 | fp64 | native | 25.78 | 19.88 | 16.84 | 15.77 | 17.50 |
| MP-0 | fp64 | ASE | 32.59 | 23.13 | 15.63 | 15.68 | 17.90 |
| MPA-0 | fp32 | native | 29.84 | 14.55 | 17.85 | 18.73 | 20.19 |
| MPA-0 | fp32 | ASE | 36.66 | 21.36 | 19.22 | 19.53 | 20.77 |
| MPA-0 | mixed | native | 30.15 | 19.45 | 15.95 | 16.50 | 16.21 |
| MPA-0 | mixed | ASE | 34.94 | 26.42 | 16.40 | 17.53 | 17.11 |
| MPA-0 | fp64 | native | 24.27 | 16.23 | 16.26 | 16.14 | 17.51 |
| MPA-0 | fp64 | ASE | 29.16 | 20.69 | 14.73 | 15.70 | 17.66 |

MP-0 fp32 Si 64 native saved 52.31%, 51.89%, 51.99% and 52.43%. The first MP-0 mixed native Si 512 comparison saved only 26.17%. Both engines slowed during the first four timing blocks. The three remaining runs saved 52.25%, 52.32% and 52.10%. All four count.

## Paired changes from Round 44

The new mixed Cartesian receiver keeps the original ten MPA-0 paths. Savings on large mixed calls in jobs 1020129, 1020236 and 1020237 follow. The latter pair uses the control rebuilt in the integration environment. [Separate projection trials](cuda-round45-projections-929.md) found no further reliable benefit.

| Structure | API | Initial | Reverse order | Forward repeat | Median |
| --- | ---: | ---: | ---: | ---: | ---: |
| si4096 | native | 3.13% | 2.53% | 3.09% | 3.09% |
| si4096 | ase | 3.16% | 3.06% | 2.62% | 3.06% |
| si32768 | native | 3.52% | 3.25% | 3.65% | 3.52% |
| si32768 | ase | 3.62% | 3.25% | 3.46% | 3.46% |
| bto20480 | native | 4.06% | 3.67% | 3.56% | 3.67% |
| bto20480 | ase | 3.77% | 2.88% | 3.75% | 3.75% |

MP-0 native Si 64 fp32 saved 4.99% at the median. The largest median slowdown was 1.10%, MP-0 fp64 Si 64 ASE. The initial MP-0 mixed Si 4,096 ASE trial showed an 82.5% slowdown. Both binaries had timing blocks above 1,500 µs and others below 575 µs. The repeats were 536.38 → 536.28 and 535.47 → 535.25 µs. The original result is retained.

With a primed cache on MPA-0 fp64 BaTiO₃, load plus first evaluation took 159.80 → 147.97 ms and 156.03 → 143.62 ms in two orders (1020193 and 1020194). The first evaluations alone took 80.38 → 64.25 and 80.35 → 63.17 ms. The first cache write can cost about 5 ms extra, recovered on the first matching hit. See [six-pair grids](cuda-six-pair-929.md). Across 30 cases load plus first varied from 0.34% faster to 1.30% slower by median. These tests import libraries and initialise CUDA before timing.

## Thermal frames and full-force NVE

Job 1020143 compared plain compute and ASE for two models, three precisions and eight systems. Use Si 512 and 4,096, hot and quenched Si, BaTiO₃, liquid Al, an Al–Cu alloy and Si 4,095 with a vacancy. Each seed (44103, 44129) supplies 192 consecutive 1 fs NVE frames after 4,000 Langevin steps. Exclude the first 32 frames. Include rebuilds, the change of seed and timing stalls in six alternating wall-clock means. At the median across cases, compute saved 34.75% against the reference and ASE saved 38.47%. Both won all 48, with 14 and 16 at half time respectively. Below are medians across cases of each latency statistic in µs.

| API | Engine | Median | p95 | p99 | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| compute | TurboMACE | 447.6 | 1088.4 | 1654.2 | 2022.5 |
| compute | Symmetrix | 476.0 | 1276.1 | 6368.8 | 21436.9 |
| ase | TurboMACE | 481.2 | 1264.3 | 1431.0 | 1862.2 |
| ase | Symmetrix | 521.6 | 1443.0 | 6439.5 | 21626.7 |

Job 1020144 measured 16 alternating 512-step blocks of full-force NVE per case. Against Round 44 the median time increased 0.02%, with 22/48 faster. The individual changes ranged from 1.11% slower to 2.62% faster.

## Matched regression suites

All 16 comparisons passed on an exclusive node (1020226) and again on a shared node (1020227). The reports have controlled=false. The exclusive result follows. RSS and Torch columns are process maxima. Job 1020192 sampled per-process device memory every 20 ms across both large ASE cases, models and precisions. The largest observed sample was 4,846 MiB on both builds. Sampling can miss short allocations.

| Model | Case | Time (µs) | M atom-steps/s | RSS (MiB) | Torch (MiB) | Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPA-0 | si2-fp32 | 146.26 → 144.99 | 0.438 → 0.441 | 1139 → 1141 | 0.16 → 0.16 | 0.86% |
| MPA-0 | si4-fp32 | 319.82 → 319.80 | 1.601 → 1.601 | 1157 → 1157 | 1.26 → 1.26 | 0.01% |
| MPA-0 | si2-fp64 | 190.88 → 189.80 | 0.335 → 0.337 | 1096 → 1099 | 0.16 → 0.16 | 0.57% |
| MPA-0 | si4-fp64 | 453.84 → 454.01 | 1.128 → 1.128 | 1120 → 1114 | 1.26 → 1.26 | -0.04% |
| MPA-0 | mpsi8-fp32 | 2139.59 → 2135.71 | 1.914 → 1.918 | 1864 → 1870 | 4.08 → 4.08 | 0.18% |
| MPA-0 | mpsto12-fp32 | 5966.40 → 5948.31 | 1.448 → 1.453 | 3381 → 3382 | 13.58 → 13.58 | 0.30% |
| MPA-0 | mpsi8-fp64 | 3035.38 → 3038.05 | 1.349 → 1.348 | 1825 → 1825 | 4.08 → 4.08 | -0.09% |
| MPA-0 | mpsto12-fp64 | 8369.62 → 8347.19 | 1.032 → 1.035 | 3339 → 3344 | 13.58 → 13.58 | 0.27% |
| MP-0 | si2-fp32 | 114.84 → 112.19 | 0.557 → 0.570 | 986 → 986 | 0.16 → 0.16 | 2.31% |
| MP-0 | si4-fp32 | 203.43 → 201.57 | 2.517 → 2.540 | 1074 → 1072 | 1.26 → 1.26 | 0.91% |
| MP-0 | si2-fp64 | 176.57 → 177.00 | 0.362 → 0.362 | 943 → 944 | 0.16 → 0.16 | -0.24% |
| MP-0 | si4-fp64 | 423.23 → 422.65 | 1.210 → 1.211 | 1032 → 1034 | 1.26 → 1.26 | 0.14% |
| MP-0 | mpsi8-fp32 | 1498.67 → 1501.84 | 2.733 → 2.727 | 1783 → 1785 | 4.08 → 4.08 | -0.21% |
| MP-0 | mpsto12-fp32 | 4210.34 → 4154.45 | 2.052 → 2.080 | 3218 → 3221 | 13.58 → 13.58 | 1.33% |
| MP-0 | mpsi8-fp64 | 2974.60 → 2978.46 | 1.377 → 1.375 | 1734 → 1736 | 4.08 → 4.08 | -0.13% |
| MP-0 | mpsto12-fp64 | 8521.71 → 8532.00 | 1.014 → 1.013 | 3175 → 3175 | 13.58 → 13.58 | -0.12% |

The suite rejected earlier job 1020186 for different Conda library and compiler paths. Both accepted runs use an independently rebuilt control in the combined environment. The hashes below identify the native libraries.

| Build | SHA-256 |
| --- | --- |
| Round 44 reference | `0b22cc910f8f24001b75bd92ca9f29f23e6a272a388414922d004ff2e48984a9` |
| Rebuilt control | `54a67203ac0c84edf786b5144c446203cf140b2e71f4225cf16af331071e3bda` |
| Combined | `09e78f4e8314903ab4133c7288045ae433fcdfd1bc149d2cacc9bdc1092cca89` |

## Accuracy and checks

* All 60 ordinary double mace-torch checks passed (1020170). Peak force component errors were 2.26e-7 fp64, 2.08e-6 mixed and 5.04e-6 fp32 in eV/Å. All 42 deterministic comparisons matched bitwise (1020169). The [difficult set](cuda-round45-accuracy-929.md) kept the same 16/48 pass mask as Round 44.
* Each 1,309-structure screen used two fp64 or six reduced-precision calls per input (1020053, 1020191). MP-0 counts were 1,296 → 1,296 fp64, 1,207 → 1,206 mixed and 1,227 → 1,227 fp32. MPA-0 counts were 1,307 → 1,307, 1,174 → 1,173 and 1,199 → 1,196. Eight new misses and three new passes were all intermittent on both builds over 4,096 repeats each in job 1020231. No threshold changed.
* Fourth-order central differences covered position changes, uniaxial strain and a Si pair crossing 6 Å. Worst fp64 force and stress deviations were 1.76e-7 and 6.48e-10 on both builds. Differencing reduced-precision energies showed cancellation up to 9.91e-4 eV/Å on both. The two short Si₂O contacts passed 4,096 evaluations each (1020235). Disabling JIT still gives the invalid-argument error on main, Round 44 and the combined build.
* Final CUDA suite (1020168) had 938 passed, 27 skipped and 7 failed. All seven failures reproduced on main, the control and this build (1020249). Focused CUDA passed 30 (1020190), HIP translation and table checks passed 26 (1020128). Strict documentation builds produced the same 38 warnings as Round 44. These remain unresolved.
* The nonzero fp64 omission failed stress on a compressed structure. The separate startup experiment omitting unused sender compilation needs broader checks. Neither is enabled.
