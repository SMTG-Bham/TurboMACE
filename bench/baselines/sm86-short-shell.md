# One ordered edge group on RTX 3060

18 December 2026, GeForce RTX 3060 12 GB, WSL2, CUDA 12.3 build,
GCC 11.4 and PyTorch 2.8.0+cu128. This desktop is shared.
The [previous SM86 baseline](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/sm86-small-si.md) used the native tree
`37ec70192d5f97af315a13550fcff29132b540b9` with its fp32 convolution
updated for small silicon cells. That build is the control here. The
candidate rebuilt the fp32 translation unit using
`cpp/src/cuda/cuda_conv.cu` blob `e42fc3e612e94b321307958003c45e7128e64114`
against `6177f833e0dd3ad9e4b837d2c2e2a8a591141846`. This includes the
independent SM100 change, inactive on SM86. Both runs used the same Python
package with single-element export support from
`c60dfe137c6faa6c1b26eb1be90665d4f2cde052`.

Extension SHA-256 values in control and candidate order were
`79b7c9b240eb6d8defad3f7eb3e7e53f2a17d4a9d993f9d6a5be3931321f737a` and
`c8c7a282c84af1162787eeebedce26397cbc493b6ff78c9c38061235e129c77c`.
The unmodified r2SCAN program had SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.

## Cached graph benchmark

Use the ASE silicon fixture from the previous baseline, including the
5.43 Å lattice, 0.05 Å rattle, seed 13 and no skin. The repeats in
order are (3,3,3), (3,3,4), (4,4,3) and (4,4,4). The suite worker
used one host thread and the fp32 spline path. It measured energy,
forces and virial with output allocation on cached device inputs.
Neighbour construction and host transfers are excluded. The control ran
first on alternate sizes starting at 216 atoms. Wall times are medians
of 15 synchronised blocks of 50 calls after 800 warm-ups.

| Atoms | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---:|---:|---:|---:|---:|---:|
| 216 | 0.92393 → 0.92204 | -0.20% | 233,784 → 234,262 | 4239.2 → 4235.5 | 2012.5 → 2012.5 |
| 288 | 1.21606 → 1.17584 | -3.31% | 236,831 → 244,932 | 4240.4 → 4236.2 | 2014.5 → 2014.5 |
| 384 | 1.53223 → 1.51460 | -1.15% | 250,615 → 253,533 | 4241.1 → 4241.7 | 2022.5 → 2022.5 |
| 512 | 1.97354 → 1.96171 | -0.60% | 259,433 → 260,996 | 4238.1 → 4236.8 | 2034.5 → 2034.5 |

All cases passed `python -m bench.suite compare`. The 216-atom wall
difference is within run variation. At 512 atoms dispatch is unchanged.
RSS is the process peak before validation. Device values are snapshots
after timing. PyTorch allocation peaks matched and exclude native allocations.
Maximum errors against CPU fp64 exact radial inference were 1.03e-7 eV/atom,
1.32e-6 eV/Å and 4.61e-9 eV/Å³. Both builds reported the sampled fp32
spline warning of 1.25e-7 at a 1e-7 tolerance.

## Receiver profile

Separate `TM_PROFILE=1` processes in candidate/control/control/candidate
order timed 80 calls per size. Median combined backward convolution time
after the first call fell from 0.350–0.351 to 0.341 ms at 216 atoms,
0.441–0.442 to 0.430–0.431 ms at 288, and 0.567–0.569 to 0.549–0.550 ms at
384. The 512-atom control stayed within 0.730–0.735 ms. Separate debug
runs checked that the first three used one group and the last used two.
The fp32 silicon replay test covered a sparse 511-row graph, a denser
510-row graph, position changes, an isolated atom and tuning overrides.

CUDA events on the same cells in control/candidate/candidate/control
order used nine blocks of 30 calls per process after at least 1.2 s
of warm-up. Means of the two medians in ms were 0.968 → 0.959,
1.208 → 1.189, 1.548 → 1.510 and 1.972 → 1.969 respectively.
