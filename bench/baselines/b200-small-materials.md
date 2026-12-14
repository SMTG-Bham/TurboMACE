# B200 latency on small disordered and crystalline cells

On 14 December 2026, Baskerville job 1011389 compared TurboMACE at c04959e3 with the combined changes for #807, #776, #810 and #808. A second pass on the same B200 alternated the combined build with Symmetrix 0.3.1 through its public API. The nodes were shared. These measurements guide tuning and cannot establish a controlled release gate.

## Native MPA-0 single calls

Each call returns energy, forces and the strain derivative to the host. TurboMACE reused the device topology with a 0.012 Å skin. Each frame perturbed the original coordinates by up to 0.003 Å independently per component (seed 29). This measures steady-state execution with changing coordinates and excludes loading, graph setup and warm-up. The Cu and alloy cells have the same coordinates. The two Si cells have a 0.02 Å rattle (seed 0).

The first two time columns use five rounds per build, each with 31 warm-ups and 100 measurements. The paired columns use four rounds with alternating order, 30 warm-ups and 100 measurements. All columns give the median of round medians in µs after an initial 0.4 s burn-in. Positive savings mean lower TurboMACE latency.

| System | Precision | Previous | Combined | Saved | Atom-steps/s | Paired TM | Symmetrix | Saved vs Symmetrix |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Quenched SiO₂ 648 | fp32 | 449.08 | 381.25 | +15.10% | 1,699,650 | 380.80 | 421.29 | +9.61% |
| Cu 500 | fp32 | 372.37 | 354.18 | +4.89% | 1,411,729 | 354.17 | 370.55 | +4.42% |
| FeNiCoCrMn 500 | fp32 | 413.52 | 401.03 | +3.02% | 1,246,790 | 401.41 | 409.46 | +1.97% |
| Liquid Al 500 | fp32 | 300.77 | 293.61 | +2.38% | 1,702,957 | 293.24 | 309.29 | +5.19% |
| Si 512 | fp32 | 278.85 | 276.14 | +0.97% | 1,854,152 | 275.79 | 296.74 | +7.06% |
| Si 1000 | fp32 | 493.78 | 491.11 | +0.54% | 2,036,197 | 498.65 | 461.37 | -8.08% |
| Quenched SiO₂ 648 | mixed | 414.98 | 367.62 | +11.41% | 1,762,683 | 368.35 | 400.57 | +8.04% |
| Cu 500 | mixed | 364.41 | 353.56 | +2.98% | 1,414,167 | 352.87 | 372.55 | +5.28% |
| FeNiCoCrMn 500 | mixed | 397.07 | 384.61 | +3.14% | 1,300,018 | 387.48 | 409.63 | +5.41% |
| Liquid Al 500 | mixed | 298.69 | 288.53 | +3.40% | 1,732,919 | 290.14 | 311.19 | +6.76% |
| Si 512 | mixed | 266.61 | 257.60 | +3.38% | 1,987,543 | 257.74 | 299.95 | +14.07% |
| Si 1000 | mixed | 401.64 | 399.86 | +0.45% | 2,500,894 | 399.83 | 425.83 | +6.11% |

Across these twelve cases, the median latency reduction was 3.08% against the previous build and 5.76% against Symmetrix. Si 1,000 in fp32 remained 8.08% slower than Symmetrix. Treat sub-percent changes as inconclusive.

On 648-atom silica, the second forward convolution fell from 102.04 to 63.30 µs in fp32 and 102.58 to 72.29 µs in mixed precision. The second-layer atomic receiver kernel fell from 97.47 to 91.80 µs and 100.87 to 95.59 µs respectively. Direct writes to pinned memory removed a separate output copy on both paths. These are CUDA kernel times averaged over 30 calls in a separate profile (job 1011384).

Previous native processes peaked at 1982 MiB RSS. The largest post-timing GPU memory snapshot was 2627 MiB.

Combined native processes peaked at 2059 MiB RSS. The largest post-timing GPU memory snapshot was 2627 MiB.

## Numerical checks

Job 1011381 matched 540 deterministic arrays bit for bit across 15 sizes, two models, two precisions and three frames. The default floating-point reductions can change summation order. Each row below gives the largest absolute difference across sampled frames. Stress is the strain derivative divided by volume. The exact radial comparison includes both MP-0 and MPA-0 on the six systems, three frames per precision.

| Reference | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| Previous MPA-0 | 1.14e-08 | 1.4e-06 | 9.61e-10 |
| Symmetrix MPA-0 | 2.97e-07 | 7.71e-06 | 6.03e-08 |
| CUDA fp64 exact radial | 1.25e-07 | 7.08e-06 | 3.94e-08 |

The existing stored-table warning for fp32 spline coefficients remained visible. The sampled coefficient error on silica was 1.37e-7 against a requested 1e-7. This diagnostic is separate from the output comparisons above.

## Regression suite

Job 1011382 used one B200 for both builds with 180 warm-ups, nine samples of 30 iterations and CPU exact radial validation in bench.suite. Si has 512, 1,000 and 4,096 atoms. BaTiO₃ has 5,000 and 20,480 atoms. RSS is the process high-water mark before validation. GPU memory is device use after timing.

| Case | Previous ms | Combined ms | Saved | Atom-steps/s | Peak RSS MiB | GPU MiB | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| mpa1000-fp32 | 0.5056 | 0.5042 | +0.28% | 1,983,302 | 1177 | 1114 | pass |
| mpa1000-fp64 | 0.7307 | 0.7307 | -0.00% | 1,368,542 | 1378 | 1472 | pass |
| mpa1000-mixed | 0.4238 | 0.4192 | +1.08% | 2,385,345 | 1175 | 1340 | pass |
| mpa20480-fp32 | 8.4079 | 8.4080 | -0.00% | 2,435,780 | 1239 | 2674 | pass |
| mpa20480-fp64 | 15.1281 | 15.0811 | +0.31% | 1,357,992 | 1385 | 4352 | pass |
| mpa20480-mixed | 7.4110 | 7.4093 | +0.02% | 2,764,091 | 1238 | 2876 | pass |
| mpa4096-fp32 | 1.3399 | 1.3396 | +0.03% | 3,057,727 | 1209 | 1344 | pass |
| mpa4096-fp64 | 2.3245 | 2.3249 | -0.02% | 1,761,781 | 1409 | 1892 | pass |
| mpa4096-mixed | 1.2043 | 1.2041 | +0.02% | 3,401,811 | 1207 | 1572 | pass |
| mpa5000-fp32 | 2.2449 | 2.2450 | -0.00% | 2,227,189 | 1156 | 1442 | pass |
| mpa5000-fp64 | 3.8470 | 3.8468 | +0.01% | 1,299,792 | 1331 | 2040 | pass |
| mpa5000-mixed | 1.9757 | 1.9760 | -0.01% | 2,530,419 | 1179 | 1646 | pass |
| mpa512-fp32 | 0.3006 | 0.3000 | +0.20% | 1,706,902 | 1173 | 1052 | pass |
| mpa512-fp64 | 0.4489 | 0.4491 | -0.05% | 1,139,933 | 1377 | 1378 | pass |
| mpa512-mixed | 0.2790 | 0.2745 | +1.64% | 1,865,513 | 1178 | 1278 | pass |

Previous build peak process RSS reached 1539 MiB before validation and 6812 MiB including validation. The largest post-timing GPU snapshot was 4352 MiB.

Combined build peak process RSS reached 1409 MiB before validation and 6825 MiB including validation. The largest post-timing GPU snapshot was 4352 MiB.
