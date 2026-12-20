# B200 fp32 forward convolution above six atoms per SM

Baskerville job 1022185 on 18 December 2026 used an allocated NVIDIA B200
(148 SMs, driver 610.57.04, CUDA 13.3, one host thread). No other GPU
compute process was visible at startup. The host was shared.

Both runs used the native snapshot `6ae6e4cc40804ad4b557b40ecb32f77a5d50b2b0`
with the Python package at `c60dfe137c6faa6c1b26eb1be90665d4f2cde052`.
The candidate rebuilt only the fp32 convolution translation unit using
`cpp/src/cuda/cuda_conv.cu` blob `79c733d8d0431ea3365ddab7d21528e0100d3fd2`
from the change against `36888684f38a16bfa6787d7c0d994df55c0bb8f9`.
Extension SHA-256 values in control and candidate order were
`e9cc49d821062f167ccb95d30dfedd372f9cfa59a7d10180101d12d117cc580f` and
`8296b36d630536646a21824b32d999f96a81a345cfa3d0635b98f300cde68f6b`.
Both loaded the same r2SCAN program with SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.

## Cached graph benchmark

The [suite cases](../configs/cuda_pair_crossover.json) use rattled H/C/O
diamond cells. The 864, 1080 and 1296 rows batch four, five and six
216-atom cells. Each worker timed energy, forces and virial including
output allocation after 1,800 warm-ups. Wall times are medians of 15
synchronised blocks of 60 calls and exclude neighbour construction and
host transfers. RSS is the process peak before validation. Device memory
is a device-wide snapshot after timing. PyTorch allocation peaks matched
and exclude the engine workspace.

| Case | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|
| bulk-864 | 0.41805 → 0.41817 | +0.03% | 2,066,744 → 2,066,146 | 979.9 → 979.8 | 1153.7 → 1153.7 |
| bulk-1000 | 0.47583 → 0.46786 | -1.68% | 2,101,576 → 2,137,408 | 983.9 → 977.9 | 1183.7 → 1183.7 |
| bulk-1080 | 0.50455 → 0.49289 | -2.31% | 2,140,523 → 2,191,149 | 980.0 → 982.1 | 1187.7 → 1187.7 |
| bulk-1296 | 0.62970 → 0.59520 | -5.48% | 2,058,122 → 2,177,411 | 978.0 → 978.7 | 1201.7 → 1201.7 |
| bulk-1728 | 0.65628 → 0.65627 | ≈0% | 2,633,030 → 2,633,046 | 978.8 → 981.0 | 1235.7 → 1235.7 |

All five comparisons passed the 3% gate. The 864 and 1,728 controls
retain their original dispatch. Maximum candidate errors against CPU
fp64 exact radial inference were 3.60e-8 eV/atom, 9.42e-7 eV/Å and
2.88e-9 eV/Å³. The sampled fp32 spline error warning (1.25e-7 for a
1e-7 request) was present in both silicon runs.

## Silicon and dispatch

For rattled cubic silicon (5.43 Å, 0.05 Å rattle, seed 13), two runs
per build in ABBA order timed 11 blocks of 30 calls with CUDA events
after at least 0.33 s of warm-up. At 1,200 and 1,440 atoms the means
of the two medians fell from 0.52753 to 0.49359 ms and from 0.57934
to 0.54112 ms. Separate `TM_PROFILE=1` runs gave 0.136 → 0.101 ms
and 0.146 → 0.108 ms for the two forward convolutions combined
(median of three calls after the first). The 800 and 1,728 controls
retained their original forward times of 0.083 and 0.116 ms.

The medium boundary test and both small split tests passed with
`TM_REPEATED_MPA0` set to this program. They cover moving positions,
automatic dispatch and tuning overrides.

Record both native builds with `build_tools/record_build.py`. For each
build, set `tag` to `before` or `after` on the same GPU.

```bash
python -m bench.suite run --config bench/configs/cuda_pair_crossover.json --model r2scan.tmace --require-all --output "$tag.json"
python -m bench.suite compare before.json after.json
```

## Including neighbour construction and host transfers

On the same two builds and model, job 1022200 ran just the 1,000 and
1,296 cases above with `scope=e2e`, 450 warm-ups and 17 blocks of 60.
Both passed accuracy and the 3% gate, but these sequential measurements
showed longer median times. Peak PyTorch allocations and device-wide
snapshots were unchanged.

| Atoms | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Device MiB |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 1.08956 → 1.11888 | +2.69% | 917,798 → 893,752 | 985.9 → 984.6 | 1161.7 |
| 1,296 | 1.35199 → 1.38556 | +2.48% | 958,585 → 935,361 | 984.1 → 991.0 | 1181.7 |

Two follow-ups alternated the order of the builds every pair of timing
blocks on one B200 per job. Each process kept its own loaded model and
called `compute(atoms, forces=True, stress=True)` on the same seeded
fixtures. Each block timed 60 calls after 10 untimed calls. Job 1022203
gave median paired changes of −2.16% and −2.50% across 36 pairs.
Job 1022204 pinned both workers to the same CPU, warmed each separately
for 501 calls, and reversed the starting order. Across 48 pairs the median
changes were −1.10% and −2.97%. The candidate won 38 pairs at each size.
Host timing varied between runs. Use the resident-graph measurements to
isolate the CUDA change and remeasure full calls on the target host.
