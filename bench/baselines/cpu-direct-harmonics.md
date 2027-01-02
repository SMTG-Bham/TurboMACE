# Reading identity angular paths directly

18 December 2026. The CPU paired-edge backward pass checks the actual
coupling table once while planning each instruction. Each component pair
must have exactly one entry of unit weight and entry p must read harmonic
p within the block. The kernel can then borrow the harmonic row and add
its gradient back in component order. Four of the ten second-layer
instructions in the r2SCAN model match. Other paths retain the general
sparse sum. No checkpoint conversion or model change is required.

## Controlled CPU measurements

Baskerville job 1022157 on exclusive ncr-cpu05. Same compiler, build flags,
thread placement, r2SCAN file hashes and [reproduction commands](cpu-angular-sums.md)
as the preceding reduction experiment. The control corresponds to
`b50204600dd7df8e7f8fcaeecc09e345d272e848`. The candidate replaced only
`cpp/src/cpu/conv_host.hpp` with Git blob
`e777c0df463355efa98348645e483d51b6260fc0`. The builds were staged
outside Git. Extension SHA-256 values

- Control `e3acb3d0d341af505f103b41cad09aba5350837be2d7180916a7f1d5ecfc182d`
- Candidate `e7af65c836fa0a313223d6f168f02b90f67cdb445f8e7f00e8574a5db1272071`

The last number in each case is the thread count. One and eight threads
use 216 and 1,000 atoms for Si and 135 and 625 atoms for SrTiO₃. Time
includes neighbour search, energy, forces and stress. RSS includes
imports and setup before the validation oracle.

| Cell | Case | Median ms | Time change | Atom-steps/s | Peak MiB |
|---|---|---:|---:|---:|---:|
| Si | fp64-exact-1 | 149.652 → 148.746 | -0.61% | 1443 → 1452 | 556.1 → 557.2 |
| Si | fp64-spline-1 | 78.396 → 77.673 | -0.92% | 2755 → 2781 | 667.9 → 667.8 |
| Si | fp32-exact-1 | 80.622 → 79.347 | -1.58% | 2679 → 2722 | 532.2 → 533.1 |
| Si | fp32-spline-1 | 50.221 → 49.072 | -2.29% | 4301 → 4402 | 692.8 → 693.2 |
| Si | fp64-spline-8 | 46.836 → 46.109 | -1.55% | 21351 → 21688 | 812.0 → 812.0 |
| Si | fp32-spline-8 | 30.882 → 30.238 | -2.08% | 32381 → 33071 | 770.6 → 770.7 |
| SrTiO₃ | fp64-exact-1 | 167.445 → 166.061 | -0.83% | 806 → 813 | 680.9 → 680.5 |
| SrTiO₃ | fp64-spline-1 | 74.654 → 73.501 | -1.54% | 1808 → 1837 | 1075.0 → 1075.3 |
| SrTiO₃ | fp32-exact-1 | 94.443 → 92.800 | -1.74% | 1429 → 1455 | 653.1 → 653.6 |
| SrTiO₃ | fp32-spline-1 | 52.009 → 50.874 | -2.18% | 2596 → 2654 | 1184.6 → 1184.6 |
| SrTiO₃ | fp64-spline-8 | 45.039 → 44.507 | -1.18% | 13877 → 14043 | 1252.2 → 1252.2 |
| SrTiO₃ | fp32-spline-8 | 32.308 → 31.601 | -2.19% | 19345 → 19778 | 1304.9 → 1305.2 |

All 12 controlled comparisons passed the 3% gate. On 216 Si atoms, median
second-convolution backward time across 12 separate profile calls fell
from 27.953 to 26.707 ms in fp32 and from 38.851 to 37.625 ms in fp64.
The full-call gain was smaller. Warm energies, forces and stresses matched
exactly in both precisions. Job 1022164 passed 11 focused tests with two
skipped and 39 deselected. It checked coefficients different from one,
permutations and repeated entries against the general path, then checked
five model widths in both precisions against mace-torch. The
[Lean proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/DirectHarmonic.lean) establishes the algebra
of the read and the gradient accumulation under exact arithmetic.

Job 1022171 compared the final build to the original `c60dfe13` CPU
control before either optimisation. At 216 Si and 135 SrTiO₃ atoms,
the comparison used an ideal crystal and seven rattled and sheared
frames per cell (rattle 0.02 to 0.14 Å). All 192 arrays of energy,
forces and stress matched byte for byte across fp32, fp64, exact
radial and spline runs.

## Combined CPU result

Baskerville job 1022169 compared the original CPU source at
`c60dfe137c6faa6c1b26eb1be90665d4f2cde052` with both changes at
`efac2eb7d76e277007270a64c41fdde3ba9efa08`. The control was the
[original reduction baseline](cpu-angular-sums.md) and the candidate
was the same binary as job 1022157. Both ran on exclusive ncr-cpu05
with the same workloads, binding, timing protocol and RSS scope as above.

| Cell | Case | Median ms | Time change | Atom-steps/s | Peak MiB |
|---|---|---:|---:|---:|---:|
| Si | fp64-exact-1 | 149.096 → 149.473 | +0.25% | 1449 → 1445 | 557.6 → 557.2 |
| Si | fp64-spline-1 | 78.562 → 77.443 | -1.42% | 2749 → 2789 | 667.6 → 667.9 |
| Si | fp32-exact-1 | 81.438 → 79.395 | -2.51% | 2652 → 2721 | 533.0 → 532.9 |
| Si | fp32-spline-1 | 51.102 → 49.072 | -3.97% | 4227 → 4402 | 692.4 → 693.3 |
| Si | fp64-spline-8 | 46.708 → 46.187 | -1.12% | 21409 → 21651 | 812.9 → 811.7 |
| Si | fp32-spline-8 | 31.239 → 30.263 | -3.13% | 32011 → 33044 | 768.7 → 770.6 |
| SrTiO₃ | fp64-exact-1 | 167.033 → 165.397 | -0.98% | 808 → 816 | 681.2 → 681.1 |
| SrTiO₃ | fp64-spline-1 | 74.662 → 73.848 | -1.09% | 1808 → 1828 | 1075.1 → 1075.0 |
| SrTiO₃ | fp32-exact-1 | 95.117 → 92.730 | -2.51% | 1419 → 1456 | 653.7 → 653.4 |
| SrTiO₃ | fp32-spline-1 | 52.885 → 50.658 | -4.21% | 2553 → 2665 | 1184.3 → 1184.7 |
| SrTiO₃ | fp64-spline-8 | 45.037 → 44.362 | -1.50% | 13877 → 14089 | 1251.3 → 1247.9 |
| SrTiO₃ | fp32-spline-8 | 32.826 → 31.549 | -3.89% | 19040 → 19810 | 1305.1 → 1305.5 |

All 12 controlled comparisons passed the 3% gate. The one-thread fp64 exact silicon case came in 0.25% slower in the
suite. Job 1022172 repeated that case on exclusive ncr-cpu06 with the
same binaries pinned to core 0. Eight fresh processes ran in ABBA BAAB
order with A the original, six warm-ups and 23 calls per process.
The median of the four process medians was 149.019 → 147.219 ms.
All four candidate processes were faster than every control process.

A separate inspection of five existing exports (96-channel, field,
OMAT, polar and r2SCAN) found the same four eligible instructions
0, 2, 5 and 8 of the second convolution in fp32 and fp64. This checks
the coupling pattern only. Timings above are for r2SCAN.

## Rejected alternatives

The prefetch experiment in job 1022153 used the original CPU control of
[the reduction experiment](cpu-angular-sums.md) and the temporary header
blob `08cf156fd711598fe04799cc271df436a12b728a`. Bringing all reverse-edge
gradient rows into L2 one neighbour ahead increased 216-atom Si fp64
spline time from 78.264 to 82.931 ms. No prefetch code was retained.

The GPU screen used the [single-element study's CUDA builds and original
input files](single-element-cpu.md#accelerator-checks) with the Python
sources corresponding to `c60dfe13`. No GPU code changed. The B200 job
was 1022150. The RTX 3060 used the shared WSL2 desktop. Cubic Si at
5.43 Å, rattle 0.05 Å, seed 13. Resident fp32 spline graph calls for energy,
forces and strain derivative, warm-up of at least 0.33 s followed by the
median of five CUDA event blocks of 30 calls. Timing script SHA-256
`72069e73971e24d0e45ec4dbd2e0af682296921fa475aa7007216662a8181dc5`.

| Device, 4,096 atoms | Default ms | TM_CONV_BWD_FUSE=2 | TM_CONV_FUSE=1 | TM_RECV_K=2 | TM_RECV_STAGE=64 | Repeat default |
|---|---:|---:|---:|---:|---:|---:|
| B200 | 1.126 | 1.291 | 2.204 | 1.301 | 1.176 | 1.126 |
| RTX 3060 | 12.918 | 13.809 | 23.094 | 14.241 | 14.110 | 12.879 |

The overrides can disable other automatic schedule choices, so the
comparison measures complete configurations. None consistently beat
the default across 216, 512, 1,728 and 4,096 atoms. GPU peak memory was
not collected in this screen.
