# Paired fp32 convolution on medium B200 graphs

18 December 2026, Baskerville job 1022037. One allocated B200 with no
other compute process reported at startup, CUDA 13.3, GCC 14.4.1, SM100
Release build, one host thread. The host node was shared. The suite's
controlled-host certification applies only to CPU runs.

Both builds used `37ec70192d5f97af315a13550fcff29132b540b9` outside Git.
The candidate replaced only `cpp/src/cuda/cuda_conv.cu` with Git blob
`b9891da9b38233ffb2a0ef7ece03495b9afedf0b`. The independent AVX-512
change was absent in both. Extension SHA-256 values in run order were
`a60994a0dac88a3c7c5ba9f7bbde6f0b8039f58834b198d4817f0ebf09fd96b6` and
`630954e7919d7a920d72b639eb19d5cee8cbf7d10a317c5a38411a9881e26fe5`.
The original r2SCAN program had SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.

## Cached CUDA graph inputs

The [suite cases](../configs/cuda_medium_pair.json) use rattled diamond
cells populated with H, C and O. Calls include output allocation, energy,
forces and virial. Timings exclude neighbour construction and transfers.
Wall time is the median of 15 synchronised blocks of 60 calls after 1,800
warm-ups. The table shows control → candidate. RSS is peak process memory
before the oracle. The final column is the device-wide snapshot after
timing, unchanged between runs. PyTorch allocation peaks also matched
and exclude native CUDA allocations.

| Atoms | Wall ms | Saved | Atom-steps/s | Peak RSS MiB | Device MiB |
|---:|---:|---:|---:|---:|---:|
| 1000 | 0.47544 → 0.47544 | ≈0% | 2,103,321 → 2,103,309 | 982.0 → 982.6 | 1184 |
| 1728 | 0.69522 → 0.65476 | 5.82% | 2,485,552 → 2,639,128 | 977.2 → 980.8 | 1236 |
| 2744 | 0.98336 → 0.92727 | 5.70% | 2,790,427 → 2,959,239 | 982.2 → 982.3 | 1314 |
| 4096 | 1.24259 → 1.24248 | ≈0% | 3,296,339 → 3,296,639 | 984.1 → 987.8 | 1416 |

All four comparisons passed the 3% gate. Maximum absolute errors across
candidate cases against CPU fp64 exact radials were 1.34e-8 eV/atom,
9.94e-7 eV/Å and 2.92e-9 eV/Å³. Both builds can warn about the existing
fp32 stored spline error of 1.25e-7 at a requested tolerance of 1e-7.
The change leaves those tables and the tolerance intact.

## Single-element cross-check

Cubic Si diamond at 5.43 Å, ASE rattle 0.05 Å, seed 13, same program and
outputs. CUDA events around 11 blocks of 50 calls after at least 0.65 s
of warm-up gave 0.6473 → 0.6052 ms at 1,728 atoms and 0.9076 → 0.8470 ms
at 2,744. Separate `TM_PROFILE=1` runs showed the two forward convolutions
together falling from 0.160 → 0.115 and 0.253 → 0.191 ms respectively
(median of three calls after the first). Debug logs confirmed selection
only at these two sizes among 1,000, 1,728, 2,744, 4,096 and 5,832.
Job 1022038 passed the medium boundary and two small schedule tests on
the same r2SCAN export.

## Reproduction

Record each build with `build_tools/record_build.py` and run on the same
GPU with profiling and tuning overrides unset. Set `tag` to `before` or
`after` for each build, then compare the two reports.

```bash
python -m bench.suite run --config bench/configs/cuda_medium_pair.json --model r2scan.tmace --require-all --output "$tag.json"
python -m bench.suite compare before.json after.json
```
