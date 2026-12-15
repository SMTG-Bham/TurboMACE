# Adaptive width on physical trajectories

Jobs 1014490–1014495 on shared Baskerville B200 nodes. Each trajectory used 160 frames and no cell changes. Each arm was warmed on the first 40 frames. Both measurement orders then evaluated the other 120 frames. All timings below are arithmetic means over every timed call per pair including rebuilds and outliers, then medians across pairs. The direct host call returned energy, forces and stress. Symmetrix 0.3.1 used its public MACEFoundation evaluator. Temperatures and structure generation belong to the common fixtures.

Earlier is the synchronous hit path with the original build-width policy. New doubles a list after 1–11 successful hits on eligible 128–1024 atom systems, keeping 1.0 Å as the maximum. It requires the same atom types, cell and periodic flags and screening for related frames. The complete validity check still governs every reuse. The screening sample only affects selection of a new list's width. The candidate improved total time in 24/24 comparisons to the earlier hit path. Five of six silicon pairs still trailed Symmetrix by total time. Silicon had lower median per-call cost, but rebuilds count toward throughput.

| Input | Earlier µs | New µs | Symmetrix µs | Saved vs earlier | Saved vs Symmetrix | Wins vs Symmetrix | Earlier hits/240 | New hits/240 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| silicon | 449.84 | 339.15 | 329.05 | 23.54% | -1.41% | 1/6 | 200 | 228 |
| glass | 461.68 | 368.09 | 409.66 | 19.89% | 11.02% | 6/6 | 200 | 224 |
| melt | 679.96 | 440.92 | 580.86 | 35.16% | 24.09% | 6/6 | 150 | 216 |
| alloy | 662.74 | 542.71 | 693.62 | 19.37% | 26.84% | 6/6 | 190 | 222 |
| all | 616.51 | 462.12 | 579.64 | 22.77% | 15.84% | 19/24 | 195 | 223 |

We separately compared every frame with skin=0. Maximum absolute differences follow.

| Precision | Energy eV/atom | Force eV/Å | Stress eV/Å³ |
|---|---:|---:|---:|
| fp32 | 2.6559e-08 | 7.4419e-07 | 3.5508e-09 |
| mixed | 2.1939e-08 | 8.6341e-07 | 3.838e-09 |
| fp64 | 1.819e-15 | 1.7764e-15 | 1.0408e-17 |

The separate local archive includes raw timings, width sweeps and exploratory 18 and 24 hit thresholds. Those exploratory runs had timing spikes on shared hosts and did not establish an improvement on silicon. No timing from those alternatives contributes to the headline results. Job 1014500 passed 39 tests. The comparison arms in [the per-arm data](b200-trajectory-880-width.csv) are t for the proposed width, b for the earlier synchronous policy and s for Symmetrix. Per-arm tmean, bmean and smean include every spike. Inputs are identified by the hashes in the local archive.
