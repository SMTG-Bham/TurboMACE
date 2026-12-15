# Integrated CUDA results, 15 December 2026

The full matrices compare TurboMACE to Symmetrix 0.3.1. BlueBEAR job 64910723 used `b8b01ff8` on an A100-SXM4-80GB. Baskerville job 1011792 used the engine sources at `e99defe6` on a B200. The A100 mixed precision rerun below includes the same dense-graph guard as the B200. The earlier B200 run (job 1011744, `b8b01ff8`) also won 30/30 with a median time reduction of 12.24%. Each pair ran on one GPU. The nodes were shared (`controlled=false`). Differences near 1% can change sign between runs.

## Native single calls

Each cell shows the percentage change in median time, `100 × (TurboMACE / Symmetrix − 1)`. Negative values favour TurboMACE. [The CSV](cuda-integrated-2026-12-15.csv) includes both timings, throughput, memory and maximum absolute differences.

### B200

TurboMACE had the lower median in 30 of 30 cases. The median change across cases was -12.16%. No cases were within 1%.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | -19.94% | -16.20% | -14.83% | -9.67% | -12.65% |
| MP-0 | fp64 | -24.20% | -15.64% | -9.62% | -10.33% | -11.12% |
| MP-0 | mixed | -15.99% | -18.80% | -9.93% | -12.85% | -12.06% |
| MPA-0 | fp32 | -14.88% | -12.81% | -12.27% | -7.20% | -10.79% |
| MPA-0 | fp64 | -18.66% | -12.82% | -7.35% | -7.14% | -8.14% |
| MPA-0 | mixed | -11.74% | -16.87% | -8.51% | -8.79% | -9.00% |

### A100

TurboMACE had the lower median in 26 of 30 cases. The median change across cases was -3.78%. 5 cases were within 1%.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | -10.11% | -4.12% | -6.10% | -4.94% | -5.81% |
| MP-0 | fp64 | -17.49% | -6.66% | -5.88% | -6.56% | -6.77% |
| MP-0 | mixed | -1.25% | -3.25% | -4.12% | -2.34% | -3.43% |
| MPA-0 | fp32 | -8.34% | -0.48% | -4.30% | -1.98% | -3.20% |
| MPA-0 | fp64 | -9.72% | -2.77% | -1.38% | -2.24% | -4.41% |
| MPA-0 | mixed | +0.33% | -0.14% | +1.57% | +0.39% | +0.20% |

## A100 through ASE on BaTiO₃ 20,480

Both calculators handle their own neighbours and return energy, forces and stress. These timings include calculator overhead.

| Model | Precision | TurboMACE µs | Symmetrix µs | Time change |
|---|---:|---:|---:|---:|
| MP-0 | fp32 | 21,356.94 | 22,611.35 | -5.55% |
| MP-0 | fp64 | 40,221.47 | 42,984.57 | -6.43% |
| MP-0 | mixed | 17,981.50 | 18,504.98 | -2.83% |
| MPA-0 | fp32 | 22,408.05 | 23,169.22 | -3.29% |
| MPA-0 | fp64 | 42,046.61 | 43,876.42 | -4.17% |
| MPA-0 | mixed | 19,138.17 | 19,066.69 | +0.37% |

### Method

Use matching MP-0 medium and MPA-0 exports and the public MACEFoundation API in float32, float64 or float32-mixed. The [A100 procedure](a100-combined-2026-12-15.md) used seed 0 and a 0.6 s burn. The [B200 procedure](b200-native-2026-12-15.md) used seed 29 and a 0.45 s burn. Both use a 0.012 Å skin for the native TurboMACE graph, change every position by up to 0.003 Å per component each frame and return energy, forces and virial or strain derivative to the host. No repeated-cell speedup enters these timings. Alternate engine order over three rounds, each with 30 warm-up calls then 100 timed calls up to 512 atoms and 32 (A100) or 40 (B200) above. Report the median of the three medians.

The CSV gives process peak RSS including both engines and previous cases, and device-wide memory use after timing. Output differences between the two engines are in eV/atom, eV/Å and eV/Å³. Exact radial accuracy is a separate check.

## MPA-0 overhead

Times below subtract MP-0 from MPA-0 in µs for the same engine. They include every model difference. The remaining overhead can be larger than Symmetrix’s even when TurboMACE takes less total time.

| System | Precision | A100 TurboMACE | A100 Symmetrix | B200 TurboMACE | B200 Symmetrix |
|---|---:|---:|---:|---:|---:|
| Si 64 | fp32 | +11.2 | +7.8 | +9.2 | +1.2 |
| Si 64 | fp64 | +26.7 | -0.1 | +13.3 | +2.1 |
| Si 64 | mixed | +6.6 | +3.1 | +7.6 | +0.7 |
| Si 512 | fp32 | +21.4 | +0.1 | +9.5 | -0.6 |
| Si 512 | fp64 | +40.6 | +1.3 | +13.2 | -0.0 |
| Si 512 | mixed | +16.2 | +0.3 | +6.3 | +0.6 |
| Si 4,096 | fp32 | +173.3 | +117.5 | +37.4 | +0.7 |
| Si 4,096 | fp64 | +409.2 | +131.5 | +55.7 | +2.1 |
| Si 4,096 | mixed | +198.3 | +40.8 | +26.6 | +10.1 |
| Si 32,768 | fp32 | +1595.0 | +870.3 | +235.2 | -10.7 |
| Si 32,768 | fp64 | +2989.1 | +955.3 | +977.7 | +448.3 |
| Si 32,768 | mixed | +1341.2 | +781.3 | +395.7 | +42.2 |
| BaTiO₃ 20,480 | fp32 | +1091.4 | +523.6 | +195.3 | +23.2 |
| BaTiO₃ 20,480 | fp64 | +1902.7 | +933.5 | +797.0 | +329.0 |
| BaTiO₃ 20,480 | mixed | +1126.7 | +456.2 | +261.8 | +10.9 |

## A100 changes in isolation

Job 64910723 ran the previous PR build, the two host and ASE changes twice, then the previous build again. For each pair use the same native and ASE protocols as above with a 0.45 s burn. These are time differences relative to the previous PR. Both orders are shown to expose variation.

| Model | Mixed call | First order | Reverse order | First vs Symmetrix | Reverse vs Symmetrix |
|---|---:|---:|---:|---:|---:|
| MPA-0 | Si 64 NATIVE | -0.78% | -3.09% | +1.19% | +0.77% |
| MP-0 | Si 64 NATIVE | -0.46% | -0.56% | -5.03% | -3.11% |
| MPA-0 | Si 512 NATIVE | -0.18% | -0.45% | -1.07% | -0.78% |
| MP-0 | Si 512 NATIVE | -0.28% | -0.34% | -3.15% | -2.87% |
| MPA-0 | Si 4,096 NATIVE | +0.08% | +0.01% | +0.54% | +0.70% |
| MP-0 | Si 4,096 NATIVE | +0.15% | +0.18% | -3.48% | -2.67% |
| MPA-0 | Si 32,768 NATIVE | -0.03% | -0.02% | +0.24% | +0.15% |
| MP-0 | Si 32,768 NATIVE | +0.97% | +0.55% | -2.45% | -2.58% |
| MPA-0 | BaTiO₃ 20,480 NATIVE | +0.23% | -0.06% | +0.03% | -0.14% |
| MP-0 | BaTiO₃ 20,480 NATIVE | +0.14% | -0.65% | -2.45% | -3.22% |
| MPA-0 | BaTiO₃ 20,480 ASE | -2.35% | -2.38% | +0.59% | +0.13% |
| MP-0 | BaTiO₃ 20,480 ASE | -1.71% | -2.25% | -2.51% | -2.71% |

The mixed Si 512 calls and both oxide calculators improved in both orders. Large native results were less consistent. For MP-0 Si 32,768 the two host changes together coincided with 0.97% and 0.55% longer calls. The shorter ASE list is inactive in native calls. No large native gain is attributed to this change.

For the separate mapped fp64 output experiment, compare the same binary settings in both orders on the two models, with 64, 512 and 768 atoms. All 12 comparisons were faster by 0.49–4.60%. At 769 atoms the change is inactive, yet the MP-0 control moved by up to 1.8%. Results near that scale require caution. Extending the B200 wide mixed kernel to A100 slowed large calls by 4.28–7.50%, so the A100 dispatch excludes it.

A separate mixed input experiment on the same A100 mapped pinned host coordinates directly instead of copying them. In five rounds with seed 29, 30 warm-ups and 100 measured calls each, both orders saved 0.12–0.49% at 64 atoms. Results at 128 varied, and at 216–768 atoms both models lost 0.61–1.97%. No crossover that generalises beyond these small fixtures was demonstrated, so this input experiment is excluded. The mapped output optimisation is independent.

## Resident graph checks

These MPA-0 graph timings compare the earlier PR build (`9c9a3748`) with the corresponding full matrix builds. They use CUDA tensors with output allocation and a temporary parser extension for mixed precision, as in the [earlier comparison to main](a100-combined-2026-12-15.md). Both arms use the same workload per GPU. The B200 suite uses the standard SrTiO₃ fixture. The A100 suite substitutes Ba for Sr on both arms. This is separate from the native host-return timings above.

### B200

| Cell | Precision | Earlier µs | Candidate µs | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| H/C/O 512 | fp32 | 289.79 | 283.85 | -2.05% | 1,766,808 → 1,803,738 | 1,201 → 1,200 | 1,052 → 1,052 |
| H/C/O 512 | fp64 | 447.94 | 445.80 | -0.48% | 1,143,000 → 1,148,510 | 1,379 → 1,378 | 1,378 → 1,378 |
| H/C/O 512 | mixed | 274.21 | 268.09 | -2.23% | 1,867,167 → 1,909,832 | 1,206 → 1,208 | 1,278 → 1,278 |
| H/C/O 4,096 | fp32 | 1,312.00 | 1,311.91 | -0.01% | 3,121,942 → 3,122,161 | 1,917 → 1,919 | 1,344 → 1,344 |
| H/C/O 4,096 | fp64 | 2,321.47 | 2,328.42 | +0.30% | 1,764,396 → 1,759,134 | 1,885 → 1,884 | 1,892 → 1,892 |
| H/C/O 4,096 | mixed | 1,192.18 | 1,188.43 | -0.31% | 3,435,719 → 3,446,555 | 2,041 → 2,043 | 1,572 → 1,574 |
| SrTiO₃ 20,480 | fp32 | 8,244.68 | 8,245.56 | +0.01% | 2,484,026 → 2,483,762 | 6,792 → 6,794 | 2,674 → 2,674 |
| SrTiO₃ 20,480 | fp64 | 15,372.70 | 15,388.29 | +0.10% | 1,332,232 → 1,330,882 | 6,622 → 6,626 | 4,352 → 4,352 |
| SrTiO₃ 20,480 | mixed | 7,390.26 | 7,369.47 | -0.28% | 2,771,214 → 2,779,032 | 6,790 → 6,790 | 2,878 → 2,878 |

### A100

| Cell | Precision | Earlier µs | Candidate µs | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| H/C/O 512 | fp32 | 652.52 | 651.86 | -0.10% | 784,653 → 785,446 | 979 → 983 | 792 → 792 |
| H/C/O 512 | fp64 | 1,093.20 | 1,088.17 | -0.46% | 468,349 → 470,514 | 1,190 → 1,193 | 1,118 → 1,118 |
| H/C/O 512 | mixed | 575.38 | 578.05 | +0.46% | 889,849 → 885,732 | 1,050 → 1,052 | 1,018 → 1,018 |
| H/C/O 4,096 | fp32 | 3,775.62 | 3,777.77 | +0.06% | 1,084,856 → 1,084,237 | 1,698 → 1,693 | 1,086 → 1,086 |
| H/C/O 4,096 | fp64 | 7,071.80 | 7,065.10 | -0.09% | 579,202 → 579,751 | 1,677 → 1,678 | 1,634 → 1,634 |
| H/C/O 4,096 | mixed | 3,101.32 | 3,100.48 | -0.03% | 1,320,726 → 1,321,087 | 1,761 → 1,759 | 1,314 → 1,314 |
| BaTiO₃ 20,480 | fp32 | 22,915.46 | 22,993.32 | +0.34% | 893,720 → 890,693 | 6,509 → 6,509 | 2,410 → 2,410 |
| BaTiO₃ 20,480 | fp64 | 43,504.64 | 43,508.51 | +0.01% | 470,754 → 470,713 | 6,433 → 6,439 | 4,086 → 4,086 |
| BaTiO₃ 20,480 | mixed | 19,661.10 | 19,624.83 | -0.18% | 1,041,651 → 1,043,576 | 6,510 → 6,511 | 2,612 → 2,612 |

The last three columns show earlier → candidate. Peak process RSS includes validation. Device memory is a snapshot. All nine comparisons on each GPU passed `bench.suite compare` at 3%. These shared-node measurements cannot certify idle-machine timing.

## Dense mixed arithmetic and reruns

A100 job 64911000 added the CPU-only on-demand table changes and the [mixed linear guard](mixed-crossover-2026-12-15.md). On the compressed MPA-0 Si 512 fixture (lattice 4.20 Å, seed 917) the energy error against exact fp64 fell from 1.624e−6 to 9.001e−7 eV/atom without a contact and from 1.650e−6 to 8.633e−7 with a 1.30 Å contact. The latter had 50,158 directed edges. Relative Euclidean errors in forces and stress stayed below 1e−6. In two orders, the original contact call took 1,077 and 1,035 µs, the guarded call 1,098 and 1,099 µs. These calls request site energies as well. Each median follows 60 warm-ups and covers 150 calls. We accept the extra time on this workload to restore accuracy.

The six focused CUDA test files passed 70 tests with two skips on each architecture after isolating the automatic ASE reduction mode. In the initial A100 run it contaminated later deterministic comparisons and triggered 24 failures. The separate compressed-cell regression passed on both GPUs with the guard. The B200 deterministic check matched 216 output arrays to the earlier PR build across 12 configurations. It covers ordinary cells. It does not imply equality between different mixed arithmetic paths.

### A100 mixed rerun

The guarded A100 job repeated all mixed cases on a second card, following the same changing-input protocol. Use this as a repeatability check. It measures separate engine pairs on the two cards.

| Model | System | Scope | TurboMACE µs | Symmetrix µs | Time change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MPA-0 | Si 512 | NATIVE | 513.69 | 512.02 | +0.33% | 996,711 | 880 | 848 |
| MP-0 | Si 512 | NATIVE | 497.48 | 509.78 | -2.41% | 1,029,182 | 1,220 | 990 |
| MPA-0 | Si 4,096 | NATIVE | 2,778.59 | 2,748.64 | +1.09% | 1,474,129 | 1,220 | 1,502 |
| MP-0 | Si 4,096 | NATIVE | 2,614.40 | 2,686.23 | -2.67% | 1,566,709 | 1,250 | 1,642 |
| MPA-0 | Si 32,768 | NATIVE | 20,834.64 | 20,708.97 | +0.61% | 1,572,765 | 1,272 | 6,314 |
| MP-0 | Si 32,768 | NATIVE | 19,539.03 | 20,174.44 | -3.15% | 1,677,054 | 1,329 | 6,184 |
| MPA-0 | BaTiO₃ 20,480 | NATIVE | 18,573.32 | 18,459.81 | +0.61% | 1,102,657 | 1,608 | 5,332 |
| MP-0 | BaTiO₃ 20,480 | NATIVE | 17,505.53 | 18,138.98 | -3.49% | 1,169,916 | 1,608 | 5,216 |
| MPA-0 | Si 64 | NATIVE | 223.31 | 222.74 | +0.25% | 286,600 | 1,608 | 848 |
| MP-0 | Si 64 | NATIVE | 210.89 | 222.47 | -5.21% | 303,481 | 1,608 | 990 |
| MPA-0 | BaTiO₃ 20,480 | ASE | 18,752.82 | 18,693.61 | +0.32% | 1,092,102 | 1,609 | 5,524 |
| MP-0 | BaTiO₃ 20,480 | ASE | 17,698.44 | 18,125.85 | -2.36% | 1,157,164 | 1,748 | 5,402 |

Across these two A100 cards, mixed Si 512 MPA-0 ranges from 0.14% ahead to 0.33% behind Symmetrix. Mixed MPA-0 at Si 4,096 is consistently slower (1.57% and 1.09%). The mixed oxide calculator is 0.37% and 0.32% slower. The ordinary Si 512 graphs average about 46 edges per atom and keep the original benchmark dispatch under the guard. No inter-card difference is attributed to the arithmetic change.
