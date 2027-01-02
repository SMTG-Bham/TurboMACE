# CUDA MP-0 automatic neighbour reuse

19 December 2026. The control is `c1b029562f6ca4c048212cc5255846891fa133b4`.
The candidate used the same extension and changed only two Python files.
The Git blobs are `aaaf01433dc899902ea6b76bddc46609bd53121e` for
`model.py` and `4ee1dab9bdf624e36dc9469029cda969a3c5e580` for
`_auto_skin.py`. Both used the [same MP-0 medium export and binaries](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-mp0-native-symmetrix.md#reproduction)
with fp32 features and full spline fitting and validation.

The previous one-item sequence path performed a new search and uploaded
a new graph on every call. The candidate uses the same checked list and
packed transfers as eligible bare SM100 structures. It keeps the batch
axis for sequences. A fixed-cell bound checks all displacements before
reuse. See [Verlet.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) for the exact inequality.
The initial coordinate sample only influences padding and admission.

Run [`lean proofs/Verlet.lean`](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/Verlet.lean) and
`python -m pytest -q tests/backends/cuda/test_cuda_auto_compute.py`
with `TM_REPEATED_MP0` and `TM_REPEATED_MPA0` set to the exports.
The RTX 3060 passed 31 cases with MP-0 and 14 more in a separate
MPA-0 run. Three SM100 bin-sort checks were skipped on that GPU.
BlueBEAR and Baskerville each passed the two new integration tests
covering motion, returns, invalidation, bypass and allocation failure.
The subsequent size-boundary test ran locally.

## Warm end-to-end calls

Run the [suite matrix](../configs/cuda_mp0_auto.json) on both builds
and compare with `python -m bench.suite compare before.json after.json`.
One H/C/O structure, rattled diamond sites, seed 13, default
`compute([atoms])` with forces and stress, one host thread, 40 warm-ups
and seven timed blocks of 30 calls. Each pair ran on the same GPU.
No competing GPU compute process was listed at launch. The RTX 3060
serves a desktop and the cluster hosts were shared.

Time is the median block mean in ms. Savings are the percentage of
control time removed. RSS is peak process memory before CPU validation.
PyTorch peaks exclude native allocations. Device use is a snapshot
after timing. All memory columns are in MiB. Native CUDA peak memory
was unavailable.

| GPU | Atoms | Wall ms | Saved | Atom-steps/s | Peak RSS | PyTorch peak | Device |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 216 | 1.2985 → 0.4779 | 63.20% | 166,340 → 451,994 | 4379.05 → 4383.72 | 0.22 → 0.21 | 1930.50 → 1932.50 |
| RTX 3060 | 512 | 2.1089 → 0.8877 | 57.91% | 242,777 → 576,764 | 4385.41 → 4379.78 | 0.51 → 0.49 | 1948.50 → 1950.50 |
| RTX 3060 | 1,000 | 2.9862 → 1.5448 | 48.27% | 334,876 → 647,344 | 4379.66 → 4376.66 | 1.00 → 0.95 | 1976.50 → 1978.50 |
| RTX 3060 | 1,728 | 4.6835 → 2.7872 | 40.49% | 368,955 → 619,980 | 4384.70 → 4378.77 | 1.72 → 1.65 | 2014.50 → 2014.50 |
| RTX 3060 | 4,096 | 9.7125 → 6.3792 | 34.32% | 421,724 → 642,090 | 4391.26 → 4387.32 | 4.08 → 3.90 | 2162.50 → 2164.50 |
| RTX 3060 | 8,000 | 18.3460 → 12.8766 | 29.81% | 436,063 → 621,284 | 4401.33 → 4401.90 | 8.03 → 7.61 | 2360.50 → 2360.50 |
| RTX 3060 | 13,824 | 36.1135 → 21.8415 | 39.52% | 382,793 → 632,923 | 4419.88 → 4412.77 | 13.87 → 13.16 | 2640.50 → 2640.50 |
| A100 | 216 | 1.0684 → 0.2772 | 74.05% | 202,166 → 779,089 | 1069.46 → 1073.56 | 0.22 → 0.21 | 668.06 → 742.06 |
| A100 | 512 | 1.2742 → 0.4090 | 67.90% | 401,827 → 1,251,722 | 1067.89 → 1069.07 | 0.51 → 0.49 | 686.06 → 760.06 |
| A100 | 1,000 | 1.4690 → 0.6650 | 54.73% | 680,717 → 1,503,683 | 1078.38 → 1073.03 | 1.00 → 0.95 | 714.06 → 788.06 |
| A100 | 1,728 | 1.8445 → 0.8607 | 53.34% | 936,854 → 2,007,666 | 1073.16 → 1076.55 | 1.72 → 1.65 | 756.06 → 830.06 |
| A100 | 4,096 | 2.8863 → 1.7049 | 40.93% | 1,419,111 → 2,402,445 | 1080.53 → 1076.90 | 4.08 → 3.90 | 900.06 → 976.06 |
| A100 | 8,000 | 4.3420 → 3.0242 | 30.35% | 1,842,460 → 2,645,300 | 1213.46 → 1207.44 | 8.03 → 7.61 | 1172.06 → 1172.06 |
| A100 | 13,824 | 7.7330 → 4.9140 | 36.45% | 1,787,666 → 2,813,164 | 1220.07 → 1213.44 | 13.87 → 13.16 | 1452.06 → 1452.06 |
| B200 | 216 | 0.6237 → 0.1330 | 78.68% | 346,319 → 1,624,158 | 932.52 → 934.27 | 0.22 → 0.21 | 927.69 → 929.69 |
| B200 | 512 | 0.7244 → 0.1830 | 74.73% | 706,799 → 2,797,415 | 934.57 → 932.51 | 0.51 → 0.49 | 945.69 → 947.69 |
| B200 | 1,000 | 0.7999 → 0.2492 | 68.85% | 1,250,208 → 4,013,011 | 934.02 → 935.32 | 1.00 → 0.95 | 973.69 → 975.69 |
| B200 | 1,728 | 0.9872 → 0.4169 | 57.77% | 1,750,336 → 4,144,642 | 933.85 → 934.38 | 1.72 → 1.65 | 1011.69 → 1011.69 |
| B200 | 4,096 | 1.4787 → 0.6836 | 53.77% | 2,769,939 → 5,991,682 | 940.72 → 938.33 | 4.08 → 3.90 | 1159.69 → 1161.69 |
| B200 | 8,000 | 1.9334 → 1.1568 | 40.17% | 4,137,831 → 6,915,852 | 945.23 → 946.59 | 8.10 → 7.61 | 1357.69 → 1357.69 |
| B200 | 13,824 | 4.4754 → 1.8258 | 59.20% | 3,088,902 → 7,571,432 | 955.78 → 956.58 | 13.98 → 13.16 | 1637.69 → 1637.69 |

All 21 comparisons passed the 3% gate. Jobs were BlueBEAR 65123185
and Baskerville 1023290. The RTX 3060 run used WSL2.

## Moving structures against Symmetrix

Use the same [seven fixtures and Symmetrix 0.3.1 exports](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-mp0-native-symmetrix.md).
The native comparison pairs TurboMACE `compute([atoms])` with public
`MACEFoundation.evaluator.compute`. The ASE comparison uses both
calculators with their default lists. ASE has its own neighbour policy.
Each call used current positions with independent ±0.003 Å displacements
from the starting sites, NumPy seed 0. Both implementations returned
host energy, forces and stress or virial. After at least 0.45 s and 30
warm-up calls per arm, six rounds alternated the starting implementation,
each with 30 warm-ups and 32 timed calls per arm. Speedup is the
Symmetrix median block mean divided by TurboMACE's. The joint RSS
includes setup and prior cases. The GPU column is a device snapshot.

| GPU | Call | Atoms | Symmetrix ms | TurboMACE ms | Speedup | Atom-steps/s (Sym / TM) | Peak RSS MiB | GPU MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | full | 216 | 1.5242 | 0.4510 | 3.38× | 141,713 / 478,912 | 1225.9 | 1402.5 |
| RTX 3060 | full | 512 | 3.3014 | 0.8828 | 3.74× | 155,087 / 579,969 | 1225.9 | 1462.5 |
| RTX 3060 | full | 1,000 | 6.5277 | 1.5638 | 4.17× | 153,193 / 639,463 | 1225.9 | 1576.5 |
| RTX 3060 | full | 1,728 | 11.3600 | 2.6837 | 4.23× | 152,113 / 643,894 | 1225.9 | 1702.5 |
| RTX 3060 | full | 4,096 | 26.7918 | 6.2804 | 4.27× | 152,882 / 652,188 | 1225.9 | 2140.5 |
| RTX 3060 | full | 8,000 | 52.4224 | 12.8879 | 4.07× | 152,607 / 620,736 | 1225.9 | 2818.5 |
| RTX 3060 | full | 13,824 | 90.7580 | 22.2862 | 4.07× | 152,317 / 620,294 | 1225.9 | 3832.5 |
| RTX 3060 | ase | 512 | 3.4782 | 0.9250 | 3.76× | 147,202 / 553,519 | 1225.9 | 3800.5 |
| RTX 3060 | ase | 4,096 | 27.1815 | 6.5813 | 4.13× | 150,691 / 622,368 | 1225.9 | 3812.5 |
| A100 | full | 216 | 0.3775 | 0.2458 | 1.54× | 572,228 / 878,669 | 1370.4 | 972.1 |
| A100 | full | 512 | 0.6342 | 0.3869 | 1.64× | 807,268 / 1,323,463 | 1370.4 | 1032.1 |
| A100 | full | 1,000 | 1.0735 | 0.6171 | 1.74× | 931,546 / 1,620,422 | 1370.4 | 1146.1 |
| A100 | full | 1,728 | 1.6775 | 0.8506 | 1.97× | 1,030,107 / 2,031,490 | 1370.4 | 1276.1 |
| A100 | full | 4,096 | 3.8431 | 1.7030 | 2.26× | 1,065,818 / 2,405,186 | 1370.4 | 1710.1 |
| A100 | full | 8,000 | 7.2102 | 3.0126 | 2.39× | 1,109,533 / 2,655,485 | 1370.4 | 2390.1 |
| A100 | full | 13,824 | 12.0576 | 4.9551 | 2.43× | 1,146,495 / 2,789,874 | 1370.4 | 3402.1 |
| A100 | ase | 512 | 0.7107 | 0.3645 | 1.95× | 720,387 / 1,404,804 | 1370.4 | 3370.1 |
| A100 | ase | 4,096 | 3.9266 | 1.7159 | 2.29× | 1,043,143 / 2,387,056 | 1370.4 | 3382.1 |
| B200 | full | 216 | 0.2170 | 0.1336 | 1.62× | 995,610 / 1,616,359 | 1387.6 | 1215.7 |
| B200 | full | 512 | 0.3285 | 0.1895 | 1.73× | 1,558,622 / 2,702,307 | 1387.6 | 1275.7 |
| B200 | full | 1,000 | 0.5083 | 0.2557 | 1.99× | 1,967,180 / 3,911,450 | 1387.6 | 1389.7 |
| B200 | full | 1,728 | 0.7620 | 0.4176 | 1.82× | 2,267,716 / 4,137,445 | 1387.6 | 1513.7 |
| B200 | full | 4,096 | 1.6104 | 0.6874 | 2.34× | 2,543,412 / 5,958,518 | 1387.6 | 1955.7 |
| B200 | full | 8,000 | 2.8788 | 1.1644 | 2.47× | 2,778,907 / 6,870,271 | 1387.6 | 2631.7 |
| B200 | full | 13,824 | 4.7706 | 1.8503 | 2.58× | 2,897,756 / 7,471,211 | 1387.6 | 3645.7 |
| B200 | ase | 512 | 0.3626 | 0.1912 | 1.90× | 1,412,042 / 2,677,599 | 1387.6 | 3613.7 |
| B200 | ase | 4,096 | 1.6700 | 0.7074 | 2.36× | 2,452,631 / 5,790,088 | 1387.6 | 3625.7 |

## Numerical checks

Maximum absolute energy per atom, force component and stress component
errors in eV/atom, eV/Å and eV/Å³. The suite uses TurboMACE CPU exact
radial as the reference. The third column of errors compares the
candidate with Symmetrix at the initial positions and two moving frames
in both interfaces. This is a cross-engine check without an independent
mace-torch oracle.

| GPU | Control vs CPU | Candidate vs CPU | Candidate vs Symmetrix |
|---|---|---|---|
| RTX 3060 | 6.15e-08, 2.53e-06, 4.1e-09 | 6.15e-08, 2.57e-06, 3.14e-09 | 6.51e-08, 4.7e-06, 1.41e-08 |
| A100 | 6.36e-08, 2.62e-06, 4.53e-09 | 6.36e-08, 2.59e-06, 4e-09 | 6.25e-08, 4.6e-06, 1.44e-08 |
| B200 | 7.66e-08, 2.5e-06, 4.4e-09 | 7.66e-08, 2.71e-06, 4.8e-09 | 7.86e-08, 4.5e-06, 1.61e-08 |

## Profiling and motion limits

In separate RTX 3060 host profiles, 30 warm calls at 512 atoms spent
9 ms in neighbour search and 13 ms in graph preparation. At 4,096 atoms
these totals were 37 and 55 ms. A pilot using the same dispatch removed
both operations on hits. It still staged the coordinates and cell and
copied fresh outputs. These host profiles include synchronization.

Separate `TM_PROFILE=1` measurements on the same pilot gave median
forward convolution times of 166 → 166 µs at 512 atoms and
1,193 → 1,185 µs at 4,096 atoms over 30 warm calls. The final backward
stage took 21.5 → 22 µs and 402 → 411 µs respectively. The pilot
used the same list policy before a docstring and formatting edit.
Its SHA-256 values were
`8c65814863a85d66c0ef6d833f5a4bea8f8b8387381269f96f05a15a2a66cd46`
for `model.py` and
`1fa7f1e4b14a5e77d344bb11da71b171e0f3306915c3ba445a8f6564461f2d35`
for `_auto_skin.py`.

### How far can frames move?

On the RTX 3060, compare the candidate's default with its `skin=0`
control. Each pair started with empty automatic list state on a warmed
model. Four pairs alternated starting order. The first and second calls
measure admission and, for nearby frames, padded list construction.
The warm column is the median of four 32-call means after 30 warm-ups.
Each coordinate used a uniform displacement within ± the amplitude
from the initial sites. The last frame of each pair agreed within
1e−6 eV/atom, 1e−5 eV/Å and 1e−7 eV/Å³.

| Atoms | Amplitude Å | First ms (fresh → auto) | Second ms | Warm ms | Warm saving |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.003 | 2.2029 → 2.0687 | 2.1346 → 2.5475 | 1.9739 → 0.9141 | +53.69% |
| 512 | 0.03 | 2.1927 → 2.2600 | 2.0662 → 2.3838 | 2.0035 → 0.8915 | +55.50% |
| 512 | 0.25 | 2.1223 → 1.9243 | 2.1275 → 1.9482 | 1.9466 → 1.9914 | -2.30% |
| 4,096 | 0.003 | 9.8311 → 10.0153 | 9.7775 → 10.1767 | 9.7955 → 6.3382 | +35.30% |
| 4,096 | 0.03 | 10.1193 → 10.2043 | 10.1510 → 10.7654 | 10.0055 → 6.4398 | +35.64% |
| 4,096 | 0.25 | 10.3734 → 10.3746 | 10.3588 → 10.4130 | 10.2836 → 10.4411 | -1.53% |

At ±0.25 Å the automatic lists had no hits. For unrelated inputs the
fresh search avoids admission overhead. These short sweeps do not
establish the benefit for longer trajectories or other models.
