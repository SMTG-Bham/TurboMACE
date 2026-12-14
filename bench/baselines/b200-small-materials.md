# B200 latency on small disordered and crystalline cells

On 14 December 2026, Baskerville job 1011406 compared TurboMACE at c04959e3 with the combined changes for #807, #776, #810 and #808. A second pass on the same B200 alternated the combined build with Symmetrix 0.3.1 through its public API. The nodes were shared. These measurements guide tuning and cannot establish a controlled release gate.

## Native MPA-0 single calls

Each call returns energy, forces and the strain derivative to the host. TurboMACE reused the device topology with a 0.012 Å skin. Each frame perturbed the original coordinates by up to 0.003 Å independently per component (seed 29). This measures steady-state execution with changing coordinates and excludes loading, graph setup and warm-up. The Cu and alloy cells have the same coordinates. The two Si cells have a 0.02 Å rattle (seed 0).

The first two time columns use five rounds per build, each with 31 warm-ups and 100 measurements. The paired columns use four rounds with alternating order, 30 warm-ups and 100 measurements. All columns give the median of round medians in µs after an initial 0.4 s burn-in. Positive savings mean lower TurboMACE latency.

| System | Precision | Previous | Combined | Saved | Atom-steps/s | Paired TM | Symmetrix | Saved vs Symmetrix |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Quenched SiO₂ 648 | fp32 | 449.06 | 380.05 | +15.37% | 1,705,030 | 379.97 | 420.71 | +9.68% |
| Cu 500 | fp32 | 372.70 | 352.71 | +5.36% | 1,417,577 | 351.56 | 370.84 | +5.20% |
| FeNiCoCrMn 500 | fp32 | 411.81 | 399.42 | +3.01% | 1,251,817 | 399.10 | 409.34 | +2.50% |
| Liquid Al 500 | fp32 | 301.16 | 293.06 | +2.69% | 1,706,156 | 293.36 | 309.02 | +5.07% |
| Si 512 | fp32 | 278.96 | 275.21 | +1.34% | 1,860,370 | 274.85 | 296.30 | +7.24% |
| Si 1000 | fp32 | 497.74 | 461.23 | +7.34% | 2,168,111 | 462.72 | 461.10 | -0.35% |
| Quenched SiO₂ 648 | mixed | 414.55 | 367.20 | +11.42% | 1,764,691 | 367.70 | 400.04 | +8.08% |
| Cu 500 | mixed | 364.18 | 353.29 | +2.99% | 1,415,254 | 352.58 | 372.98 | +5.47% |
| FeNiCoCrMn 500 | mixed | 397.41 | 383.79 | +3.43% | 1,302,794 | 386.50 | 409.31 | +5.57% |
| Liquid Al 500 | mixed | 298.69 | 288.65 | +3.36% | 1,732,217 | 290.49 | 311.08 | +6.62% |
| Si 512 | mixed | 273.91 | 257.66 | +5.93% | 1,987,092 | 259.15 | 300.34 | +13.71% |
| Si 1000 | mixed | 401.57 | 399.31 | +0.56% | 2,504,329 | 399.86 | 426.33 | +6.21% |

Across these twelve cases, the median latency reduction was 3.39% against the previous build and 5.89% against Symmetrix. The combined build had lower latency than Symmetrix in 11 of 12 cases. Treat sub-percent changes as inconclusive.

On 648-atom silica, the second forward convolution fell from 102.04 to 63.30 µs in fp32 and 102.58 to 72.29 µs in mixed precision. The second-layer atomic receiver kernel fell from 97.47 to 91.80 µs and 100.87 to 95.59 µs respectively. Direct writes to pinned memory removed a separate output copy on both paths. These are CUDA kernel times averaged over 30 calls in a separate profile (job 1011384 at 3d285e1a, before the 769–1,024 atom extension).

Previous native processes peaked at 1982 MiB RSS. The largest post-timing GPU memory snapshot was 2627 MiB.

Combined native processes peaked at 1982 MiB RSS. The largest post-timing GPU memory snapshot was 2627 MiB.

## Numerical checks

Job 1011407 matched 540 deterministic arrays bit for bit across 15 sizes, two models, two precisions and three frames. The default floating-point reductions can change summation order. Each row below gives the largest absolute difference across sampled frames. Stress is the strain derivative divided by volume. The exact radial comparison includes both MP-0 and MPA-0 on the six systems, three frames per precision.

| Reference | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| Previous MPA-0 | 1.22e-08 | 1.25e-06 | 1.57e-09 |
| Symmetrix MPA-0 | 2.97e-07 | 7.59e-06 | 6.12e-08 |
| CUDA fp64 exact radial | 1.25e-07 | 7.45e-06 | 3.9e-08 |

The existing stored-table warning for fp32 spline coefficients remained visible. The sampled coefficient error on silica was 1.37e-7 against a requested 1e-7. This diagnostic is separate from the output comparisons above.

## Extending small fp32 products to 1,024 atoms

Job 1011404 compared the adaptive fp32 cutoff against 4c96a179 with the original 768-atom cutoff. Each build ran twice in reverse order on the same GPU. Each process used four rounds of 100 timed calls after 31 warm-ups, and the table gives the mean of its two run medians. In a separate 30-call Si 1,000 profile, the six affected or adjacent linear launches took 151.41 µs before and 121.98 µs after the change. These size controls use truncated diamond supercells, either pure Si or with every third Si replaced by C. They test kernel scheduling and do not represent relaxed structures.

| Input | Atoms | Before µs | After µs | Saved |
|---|---:|---:|---:|---:|
| Si | 769 | 422.84 | 373.89 | +11.58% |
| Si | 800 | 437.83 | 398.73 | +8.93% |
| Si | 832 | 435.65 | 388.10 | +10.91% |
| Si | 888 | 449.10 | 411.58 | +8.36% |
| Si | 896 | 435.91 | 435.73 | +0.04% |
| Si | 928 | 485.15 | 448.39 | +7.58% |
| Si | 960 | 489.21 | 459.89 | +5.99% |
| Si | 992 | 497.64 | 464.54 | +6.65% |
| Si | 1000 | 498.81 | 472.90 | +5.19% |
| Si | 1024 | 461.95 | 460.85 | +0.24% |
| Si/C | 800 | 460.49 | 410.89 | +10.77% |
| Si/C | 888 | 463.69 | 425.11 | +8.32% |
| Si/C | 960 | 510.20 | 473.43 | +7.21% |
| Si/C | 1000 | 514.61 | 485.94 | +5.57% |
| Si/C | 1024 | 474.00 | 473.41 | +0.12% |

## Regression suite

Job 1011382 tested the four changes at 4c96a179 before the final fp32 cutoff change. Job 1011405 repeated all three precisions at the only affected size (1,000 atoms) on the final build. Each comparison used one B200 for both builds, 180 warm-ups, nine samples of 30 iterations and CPU exact radial validation in bench.suite. Si has 512, 1,000 and 4,096 atoms. BaTiO₃ has 5,000 and 20,480 atoms. RSS is the process high-water mark before validation. GPU memory is device use after timing.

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

### Final verification at 1,000 atoms

| Case | Previous ms | Combined ms | Saved | Atom-steps/s | Peak RSS MiB | GPU MiB | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| mpa1000-fp32 | 0.5023 | 0.4710 | +6.24% | 2,123,182 | 1176 | 1114 | pass |
| mpa1000-fp64 | 0.7268 | 0.7265 | +0.05% | 1,376,504 | 1375 | 1472 | pass |
| mpa1000-mixed | 0.4209 | 0.4165 | +1.06% | 2,401,081 | 1176 | 1340 | pass |

Job 1011382 previous build peak process RSS reached 1539 MiB before validation and 6812 MiB including validation. The largest post-timing GPU snapshot was 4352 MiB.

Job 1011382 combined build peak process RSS reached 1409 MiB before validation and 6825 MiB including validation. The largest post-timing GPU snapshot was 4352 MiB.

Job 1011405 previous build peak process RSS reached 1456 MiB before validation and 1456 MiB including validation. The largest post-timing GPU snapshot was 1472 MiB.

Job 1011405 combined build peak process RSS reached 1375 MiB before validation and 1433 MiB including validation. The largest post-timing GPU snapshot was 1472 MiB.
