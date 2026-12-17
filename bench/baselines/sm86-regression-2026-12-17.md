# RTX 3060 regression check

17 December 2026. TurboMACE before and after enabling channel grouping and split receivers for dense three-species graphs. Both CUDA builds ran sequentially under WSL2 on the same GeForce RTX 3060 12 GiB with CUDA 12.3, GCC 11 and native CPU flags. Dispersion was disabled. Both used the same nvcc 12.3 brace workaround. These are shared desktop timings.

| Build | Source | Extension SHA-256 |
|---|---|---|
| Before | `5948b11c024b5bda1fd58be4e4980546e082a0d2` | `2ba76def8e76868fc8a81da0cf1bd139b1b7287a9b4de63098697604146809d8` |
| After | `47731567dba9fb15ee86097a2af3290d8d2404a9` | `089404e4dc6814abbd5608cf77b012fc086b22a5b490dd6d95052e3ff21f2bcc` |

The previous binary used `cuda_conv.cu` blob `9639d8bee430c52b0abbcb4ecae6263007533dca`, before a comment correction. Commit `c5a0a057` adds the benchmark notes. Worker hashes, fixture and program identity and accuracy results were checked across the comparisons. Positive changes indicate longer execution times.

This comparison isolates the final three-species scheduling change. No slowdown above 3% persisted on repeat runs, though the small cases were noisy. See the [resident graph checks](sm86-ternary-2026-12-17.md) for large cells.

## Standard CUDA suite

All 17 cases from bench/configs/cuda.json, alternating which build ran first. Fresh workers used 32 warm-ups, nine samples of 30 calls and the repository accuracy checks. The initial bench.suite comparison failed the 3% timing threshold. The table retains the original figures. RSS covers the worker lifetime. GPU readings are device-wide snapshots after timing.

| Case | Before ms | After ms | Time change | After atom-steps/s | Peak RSS MiB | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|
| cuda-64-fp64 | 0.85992 | 0.86842 | +0.99% | 73,697 | 4,609 | 1,830 |
| cuda-216-fp64 | 1.71934 | 1.72226 | +0.17% | 125,417 | 4,722 | 1,838 |
| cuda-512-fp64 | 3.72738 | 3.70676 | -0.55% | 138,126 | 5,006 | 1,848 |
| cuda-64-fp32 | 0.17426 | 0.15856 | -9.01% | 403,630 | 4,619 | 1,822 |
| cuda-216-fp32 | 0.26663 | 0.26139 | -1.96% | 826,336 | 4,713 | 1,826 |
| cuda-512-fp32 | 0.43844 | 0.44548 | +1.61% | 1,149,317 | 4,981 | 1,834 |
| cuda-64-batch8 | 3.77284 | 3.71657 | -1.49% | 137,761 | 4,981 | 1,848 |
| cuda-64-batch8-fp32 | 0.41855 | 0.42255 | +0.96% | 1,211,686 | 4,975 | 1,834 |
| cuda-64-energy | 0.41054 | 0.43384 | +5.68% | 147,518 | 4,606 | 1,828 |
| cuda-64-forces | 0.82933 | 0.79762 | -3.82% | 80,239 | 4,600 | 1,830 |
| cuda-64-rebuild | 1.08420 | 1.06937 | -1.37% | 59,848 | 4,614 | 1,828 |
| cuda-density-64 | 0.84330 | 0.87851 | +4.17% | 72,850 | 4,615 | 1,900 |
| cuda-att-64 | 7.74094 | 7.76720 | +0.34% | 8,240 | 4,666 | 1,858 |
| cuda-e2e-64 | 1.29526 | 1.35350 | +4.50% | 47,285 | 4,608 | 1,828 |
| cuda-ase-64 | 0.85292 | 0.86401 | +1.30% | 74,073 | 4,619 | 1,830 |
| cuda-1000-fp64 | 7.48049 | 7.33999 | -1.88% | 136,240 | 5,320 | 1,868 |
| cuda-1000-fp32 | 0.66832 | 0.67316 | +0.72% | 1,485,524 | 5,222 | 1,844 |

## Follow-up on cases over 3%

The same case definitions ran in two separately loaded processes. Eight rounds alternated the first process, with 12 untimed calls before nine synchronized timing samples per round. The other process waited. The comparison uses the median of the eight round medians. Spreads greater than 3% are noisy under bench.suite.

| Case | Calls/sample | Before ms | After ms | Time change | Before spread | After spread | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| cuda-64-energy | 180 | 0.39762 | 0.39898 | +0.34% | +2.52% | +4.93% | pass |
| cuda-density-64 | 106 | 0.84607 | 0.84321 | -0.34% | +2.99% | +4.10% | pass |
| cuda-e2e-64 | 69 | 1.37287 | 1.42875 | +4.07% | +14.67% | +16.34% | inconclusive |

## Longer end-to-end check

The eight-round result was inconclusive. This final check used fresh processes, reversed the launch order and ran 24 alternating rounds. Each round had nine synchronized samples per build and the same untimed lead-in as above.

The round medians gave 1.35798 ms before and 1.36538 ms after, a +0.54% change. The median of the 24 within-round changes was +1.68%. The suite verdict was **pass**. Timing spreads across rounds exceeded 3%, so the data are insufficient to exclude smaller differences.

## Moving ASE comparisons

Medium MP-0, MPA-0 and OMAT-0 in fp32, energy, forces and stress. Each run started from the same displaced cell and used seed-zero displacements up to 0.003 Å per coordinate. Separate workers used 30 warm-up frames followed by four rounds of the same frames. Each round added four untimed calls before 100 measurements up to 1,080 atoms or 32 measurements for larger cells. The first engine alternated except at 64,000 atoms, where each ran separately to keep VRAM headroom. Times are medians of round medians.

| Model and cell | Before ms | After ms | Time change | After atom-steps/s | Max force difference eV/Å |
|---|---:|---:|---:|---:|---:|
| mp0-si64 | 0.32880 | 0.33636 | +2.30% | 190,272 | 2.11e-07 |
| mp0-si512 | 0.90676 | 0.91877 | +1.32% | 557,268 | 1.92e-07 |
| mp0-si4096 | 5.11404 | 5.25766 | +2.81% | 779,054 | 2.08e-07 |
| omat-si4096 | 15.01468 | 15.20573 | +1.27% | 269,372 | 2.86e-07 |
| omat-sto320 | 2.06238 | 2.06863 | +0.30% | 154,692 | 6.76e-07 |
| omat-sto1080 | 6.32431 | 6.29831 | -0.41% | 171,474 | 8.39e-07 |
| omat-sto5000 | 28.79196 | 28.83750 | +0.16% | 173,385 | 7.96e-07 |
| omat-bto20480 | 109.09265 | 100.92296 | -7.49% | 202,927 | 9.69e-07 |
| mpa-sto5000 | 31.41957 | 31.34826 | -0.23% | 159,499 | 6.33e-07 |
| mpa-sto10985 | 69.66269 | 64.52351 | -7.38% | 170,248 | 6.35e-07 |
| mpa-si512 | 2.21547 | 2.22742 | +0.54% | 229,862 | 1.8e-07 |
| mpa-si4096 | 15.94979 | 15.56339 | -2.42% | 263,182 | 2.48e-07 |
| mpa-si8000 | 30.23954 | 30.04478 | -0.64% | 266,269 | 2.24e-07 |
| mpa-si13824 | 48.41848 | 48.69655 | +0.57% | 283,880 | 2.58e-07 |
| mpa-si32768 | 115.11112 | 115.20001 | +0.08% | 284,444 | 2.63e-07 |
| mpa-si64000 | 225.14094 | 223.90245 | -0.55% | 285,839 | 2.68e-07 |

## MP-0 reverse-order check

The first 4,096-atom MP-0 run was close to the threshold. Fresh processes loaded the current build first, reversed the timing order and measured eight rounds.

| Model and cell | Before ms | After ms | Time change | After atom-steps/s | Max force difference eV/Å |
|---|---:|---:|---:|---:|---:|
| mp0-si64 | 0.32289 | 0.32393 | +0.32% | 197,576 | 1.57e-07 |
| mp0-si512 | 0.93249 | 0.92329 | -0.99% | 554,538 | 1.8e-07 |
| mp0-si4096 | 5.32800 | 5.17604 | -2.85% | 791,339 | 2.14e-07 |

The error column compares the same last warm-up frame across builds. This checks consistency. The independent numerical checks are in the standard suite. The optional TorchSim adapter suite was unavailable. The moving comparisons used the same seed-zero coordinates and perturbations as the [three-engine sweep](sm86-threeway-2026-12-17.md).

Both builds warned about fp32 rounding for some tables. The sampled stored-table error exceeded the requested 1e-7 tolerance.
