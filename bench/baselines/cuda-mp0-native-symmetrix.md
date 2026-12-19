# MP-0 native calls against Symmetrix on three CUDA GPUs

19 December 2026. TurboMACE used the fp32 spline implementation at
`5204f79e396ecbc827c4d86504d2d52e0429c8eb` with the same engine as
`78472c5e`. These are whole-engine comparisons. The [shared projection](cuda-edge-pullback.md)
only applies from 216 to 1,000 atoms. Larger cases used the production
fallback.

The resident call used less time in all six rounds at every size
on all three GPUs. The full call was faster across the sweep on the
RTX 3060. On the A100 the full call was within 0.2% at 1,728 atoms
and faster from 4,096. On the B200 it was slower through 1,728 atoms
and faster from 4,096. At 13,824 atoms the B200 full call saved just
2.73% while its resident call saved 62.70%. These measurements are
specific to the three-element fixture and short displacements.

## What was timed

All calls took moving positions and returned host energy, forces and
stress or virial. Symmetrix 0.3.1 used the public experimental
`MACEFoundation.evaluator.compute` in float32 with its defaults.
TurboMACE used two separate model instances.

- **Resident** uses `compute_graph` with a prebuilt device graph and
  0.012 Å skin. The timing includes updating positions. The largest
  possible relative displacement from the starting geometry is
  2√3 × 0.003 Å, inside the skin.
- **Full** updates the structure and calls `compute([atoms])`, including
  default neighbour handling and transfers. No ASE calculator ran.
  It does more host-side work than the resident evaluator.

For each cell, use one periodic `bulk_structures` fixture with H/C/O,
seed 13 and 0.05 Å rattle on cubic diamond sites at 5.43 Å. Initial
geometry hashes matched across GPUs. Add independent displacements
uniformly sampled within ±0.003 Å per coordinate using NumPy seed 0.
Reuse the same 62 frames across engines. Warm each arm for at least
30 calls and 0.45 s. Run all six permutations of the three arms.
In each block run 30 warm-ups followed by 32 timed calls with CUDA
synchronization at the boundaries. Report the median of six block
means. The harness used the [native comparison helpers](../compare_native.py)
for evaluator setup and three-frame checks. Setup, initial graph
construction and validation are outside the timed blocks.

## Wall time and throughput

Savings are 100 × (1 − TurboMACE time / Symmetrix time). Negative
values mean TurboMACE took longer. Rates are atom-steps/s in the same
order as the times. Peak RSS covers all three arms together, including
setup and previous cases. GPU use is a device snapshot after timing,
in MiB. Native CUDA high-water marks were unavailable.

| GPU | Atoms | Symmetrix ms | Resident ms | Full ms | Resident saving | Full saving | Atom-steps/s (Sym / resident / full) | Peak RSS MiB | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 216 | 1.5478 | 0.4434 | 1.3582 | +71.35% | +12.25% | 139,548 / 487,164 / 159,035 | 1298.3 | 1512.5 |
| RTX 3060 | 512 | 3.3120 | 0.8865 | 1.9441 | +73.23% | +41.30% | 154,588 / 577,527 / 263,361 | 1298.3 | 1590.5 |
| RTX 3060 | 1,000 | 6.6398 | 1.5396 | 2.8788 | +76.81% | +56.64% | 150,606 / 649,540 / 347,372 | 1298.3 | 1740.5 |
| RTX 3060 | 1,728 | 11.4362 | 2.6912 | 4.6502 | +76.47% | +59.34% | 151,099 / 642,091 / 371,601 | 1298.3 | 1906.5 |
| RTX 3060 | 4,096 | 26.8436 | 6.3459 | 9.9637 | +76.36% | +62.88% | 152,588 / 645,454 / 411,090 | 1298.3 | 2474.5 |
| RTX 3060 | 8,000 | 52.4045 | 12.8453 | 18.3464 | +75.49% | +64.99% | 152,659 / 622,795 / 436,052 | 1298.3 | 3364.5 |
| RTX 3060 | 13,824 | 90.7033 | 22.2415 | 36.7418 | +75.48% | +59.49% | 152,409 / 621,541 / 376,248 | 1298.3 | 4674.5 |
| A100 | 216 | 0.3837 | 0.2273 | 1.0385 | +40.77% | -170.62% | 562,878 / 950,393 / 207,994 | 1572.5 | 1140.1 |
| A100 | 512 | 0.6372 | 0.3595 | 1.1004 | +43.58% | -72.69% | 803,484 / 1,424,012 / 465,275 | 1572.5 | 1216.1 |
| A100 | 1,000 | 1.0741 | 0.5748 | 1.3578 | +46.49% | -26.41% | 930,984 / 1,739,829 / 736,497 | 1572.5 | 1366.1 |
| A100 | 1,728 | 1.6719 | 0.8245 | 1.6695 | +50.69% | +0.14% | 1,033,541 / 2,095,867 / 1,035,034 | 1572.5 | 1536.1 |
| A100 | 4,096 | 3.8284 | 1.5963 | 2.7932 | +58.30% | +27.04% | 1,069,894 / 2,565,926 / 1,466,411 | 1572.5 | 2104.1 |
| A100 | 8,000 | 7.1673 | 2.9571 | 4.2293 | +58.74% | +40.99% | 1,116,178 / 2,705,367 / 1,891,568 | 1572.5 | 3052.1 |
| A100 | 13,824 | 11.9856 | 4.8971 | 7.8261 | +59.14% | +34.70% | 1,153,381 / 2,822,878 / 1,766,390 | 1572.5 | 4366.1 |
| B200 | 216 | 0.2117 | 0.1251 | 0.6340 | +40.90% | -199.45% | 1,020,217 / 1,726,146 / 340,699 | 1502.1 | 1511.7 |
| B200 | 512 | 0.3257 | 0.1805 | 0.7406 | +44.59% | -127.40% | 1,572,118 / 2,837,250 / 691,357 | 1502.1 | 1587.7 |
| B200 | 1,000 | 0.5067 | 0.2464 | 0.8198 | +51.38% | -61.78% | 1,973,444 / 4,058,701 / 1,219,832 | 1502.1 | 1737.7 |
| B200 | 1,728 | 0.7635 | 0.3967 | 1.0010 | +48.05% | -31.11% | 2,263,174 / 4,356,406 / 1,726,228 | 1502.1 | 1901.7 |
| B200 | 4,096 | 1.6102 | 0.6674 | 1.4999 | +58.55% | +6.85% | 2,543,738 / 6,137,229 / 2,730,924 | 1507.4 | 2473.7 |
| B200 | 8,000 | 2.8762 | 1.1303 | 1.9534 | +60.70% | +32.09% | 2,781,420 / 7,077,518 / 4,095,491 | 1507.4 | 3349.7 |
| B200 | 13,824 | 4.7617 | 1.7760 | 4.6317 | +62.70% | +2.73% | 2,903,181 / 7,783,689 / 2,984,663 | 1509.6 | 4657.7 |

## Numerical agreement

Maximum absolute differences from Symmetrix across the initial frame
and two displaced frames at all seven sizes, after conversion to a common
stress convention. Both engines returned finite values and forces changed
with the input. This checks agreement between two fp32 implementations.
No independent float64 oracle ran in this comparison.

| GPU | Call | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---|---:|---:|---:|
| RTX 3060 | resident | 6.51e-08 | 4.6e-06 | 1.44e-08 |
| RTX 3060 | full | 6.51e-08 | 4.56e-06 | 1.47e-08 |
| A100 | resident | 6.25e-08 | 4.74e-06 | 1.46e-08 |
| A100 | full | 6.25e-08 | 4.38e-06 | 1.48e-08 |
| B200 | resident | 7.86e-08 | 4.64e-06 | 1.6e-08 |
| B200 | full | 7.86e-08 | 4.56e-06 | 1.6e-08 |

## Reproduction

All GPUs used the same MP-0 medium checkpoint (SHA-256
`01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`)
and the existing TurboMACE export
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.
Each host generated its own Symmetrix JSON with
`symmetrix_extract_mace --model mp0.model --atomic-numbers 1 6 8 --num-spline-points 1024 --output hco.json`.
The public extractor used default basis settings. No Symmetrix XL
measurements are included. Each GPU ran a single process with one
host thread per BLAS and OpenMP pool. No other GPU compute process
was listed at launch. Cluster hosts were shared and the RTX 3060 also
served the desktop.

| GPU | Run | PyTorch | TurboMACE extension SHA-256 | Symmetrix JSON SHA-256 |
|---|---|---|---|---|
| RTX 3060 | WSL2 | 2.8.0+cu128 | `2fc5d1e5fe8a6afa82bd159d850261a67bbb6b283f49e17ab4d8b6500b6ad6d3` | `e659d14f82eb811af252ce326124c0212f1ef96c5d1fd273cc2a69d7fa7ba551` |
| A100 | 65122292 | 2.7.1 | `917604c7456122be24e7418255b3b20f0b49adcecf9997bd9f16cf7b70979196` | `ce4cfc34da73b559665cccd464bfdcc8a3c5ce58cbbd7a9b9698239430474a73` |
| B200 | 1023190 | 2.15.0+cu132 | `62141e4599300739f69fc14b6eb95ba7800c403a8cde34c0b332d8759e3330c3` | `d5cedeb17d3ea45ec2dc26afac61a31a2ead34edf5a00005a7cf684d521195b5` |

The [timing blocks](cuda-mp0-native-symmetrix.csv) give the mean ms per
call for all six orders, plus the geometry hashes and numerical checks.
The first order was resident, Symmetrix, full. Subsequent blocks follow
the permutations of that order from Python's `itertools.permutations`.
