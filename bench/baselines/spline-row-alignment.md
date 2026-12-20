# Aligning fp32 spline rows for the angular convolution

18 December 2026. CUDA can apply the existing aligned layout to a
1,794-column device table in fp32 regardless of GPU architecture.
The B200 already used that layout and serves as a control. Mixed precision,
fp64, host-built tables, quintic interpolation and exact radial evaluation
retain their previous behaviour. The exported file stays the same.

In the standard MPA-0 medium layout the second convolution starts at
column 513. Four fp32 coefficients take 16 bytes. The first vector starts
at byte `112 + 513 × 16 = 8,320`, a multiple of 128. Advancing by
`1,800 × 16 = 28,800` bytes preserves that alignment. The added storage
is 112 bytes per table plus 96 bytes per row, about 0.33% of a large
table. The builder drops padding if necessary to fit the budget.

## Reproduction

Control revision `6f1fcb4bfb16806f1ccd81a498882fb627a1c79a`. The only
candidate runtime change was `cpp/src/cuda/cuda_radial.cu` at Git blob
`d018e7ebc5c31dbaa8a85c272d09cda3e86459c0`, rebuilt in the fp32
translation unit. Both versions used the full r2SCAN export, SHA-256
`d6c17a00b56b0eccc9f2b3a687390fe351e3e288514704ea1a0a89aca6975f55`.

| Build | Extension SHA-256 |
|---|---|
| RTX 3060 control, WSL2 CUDA 12.3 | `c8c7a282c84af1162787eeebedce26397cbc493b6ff78c9c38061235e129c77c` |
| RTX 3060 candidate | `991a9fea814d72c2bcc248caf5471e1227eb0fe228e4ec7c0043129e6f377e6d` |
| B200 control, CUDA 13.3 | `8296b36d630536646a21824b32d999f96a81a345cfa3d0635b98f300cde68f6b` |
| B200 candidate | `6f6681b15cceded7e13bdbcf30600ea6605e4f9bc844434e349f26cc848f71fa` |

Use the [same configuration](../configs/cuda_spline_alignment.json)
and record build provenance for each version. Replace `baseline.json`
with `candidate.json` on the second run.

```sh
python -m bench.suite run --config bench/configs/cuda_spline_alignment.json --model r2scan.tmace --require-all --output baseline.json
python -m bench.suite compare baseline.json candidate.json
```

The bulk fixture assigns H/C/O with seed 13 to cubic diamond sites,
5.43 Å lattice and 0.05 Å rattle. The cached graph includes energy,
forces, virial and output allocation. It excludes neighbour construction
and host transfers. The control ran first. Wall times are medians of
11 synchronised blocks of 40 calls after 160 warm-ups. The 3060 was on
a shared desktop. Baskerville job 1022272 reported no other compute
process on the B200 at launch. Memory pairs give control / candidate in
MiB. RSS includes validation, device usage is a snapshot after timing,
and PyTorch peaks exclude native workspace.

| GPU | Precision | Atoms | Control ms | Candidate ms | Change | Control atom-steps/s | Candidate atom-steps/s | Peak RSS | Device | PyTorch peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B200 | fp32 | 64 | 0.1135 | 0.1135 | +0.04% | 564,106 | 563,883 | 1127 / 1126 | 1082 / 1082 | 0.1 / 0.1 |
| B200 | fp32 | 216 | 0.1808 | 0.1809 | +0.09% | 1,194,945 | 1,193,877 | 1129 / 1126 | 1100 / 1100 | 0.32 / 0.32 |
| B200 | fp32 | 512 | 0.2828 | 0.2829 | +0.03% | 1,810,406 | 1,809,906 | 1149 / 1148 | 1122 / 1122 | 0.74 / 0.74 |
| B200 | fp32 | 1728 | 0.6555 | 0.6553 | -0.03% | 2,636,049 | 2,636,798 | 1390 / 1391 | 1236 / 1236 | 2.48 / 2.48 |
| RTX 3060 | fp32 | 64 | 0.5985 | 0.5996 | +0.18% | 106,927 | 106,739 | 4623 / 4634 | 2208 / 2208 | 0.1 / 0.1 |
| RTX 3060 | fp32 | 216 | 1.4271 | 1.3942 | -2.31% | 151,355 | 154,930 | 4631 / 4627 | 2226 / 2226 | 0.32 / 0.32 |
| RTX 3060 | fp32 | 512 | 3.2490 | 3.1689 | -2.47% | 157,587 | 161,570 | 4632 / 4636 | 2248 / 2248 | 0.74 / 0.74 |
| RTX 3060 | fp32 | 1728 | 10.8116 | 10.5623 | -2.31% | 159,829 | 163,601 | 4750 / 4745 | 2362 / 2362 | 2.48 / 2.48 |

## Additional checks

An independent 3060 run in control/candidate/candidate/control order
used five blocks of 30 calls with CUDA events per size per process.
Averaging the two medians gave 1.405 → 1.406 ms at 216 atoms,
3.229 → 3.172 ms at 512 and 10.759 → 10.511 ms at 1,728.

The suite comparison passed all eight cases. The 64-atom change on the
3060 is smaller than the median absolute deviation of either run. In a
second control/candidate/candidate/control check with synchronised wall
time, seven blocks of 30 calls and 35 warm-ups, those medians averaged
0.6030 → 0.5950 ms. At 216 atoms they averaged 1.4017 → 1.3989 ms.
Treat gains on small inputs as uncertain. On the same lattice at 512
and 1,728 atoms, pure silicon improved by 2.2% and 3.3%, respectively.
Sampling only H/O improved those two sizes by 1.6% and 1.2%.

With `TM_PROFILE=1` on the 512-atom three-element case, medians of 40
calls after the first gave 0.955 → 0.936 ms for both forward convolutions
combined on the 3060 and 1.420 → 1.408 ms for both backward convolutions.
The B200 measured 0.058 → 0.059 ms forward and 0.095 → 0.095 ms backward.
The profiled device sums were 4.578 → 4.533 ms and 0.485 → 0.483 ms,
respectively. Profiling disables graph replay.

## Including neighbour construction and transfers

In the separate 3060 processes above, timings of `compute` varied more
than cached graph timings. The first comparison of H/C/O host calls gave
−1.72%, +3.63%, +2.69% and −1.92% at 64, 216, 512 and 1,728 atoms.
To investigate the apparent regression, keep both builds loaded in
separate processes on the same GPU. Warm each for 100 calls per size,
alternate which build goes first over 16 pairs, and give each block
eight untimed calls followed by 35 timed calls. Use the same seeded
structures with energy, forces and stress. The small-cell slowdown did
not reproduce. The two larger cells consistently took less time.

| Atoms | Control ms | Candidate ms | Median paired change | Faster pairs |
|---:|---:|---:|---:|---:|
| 64 | 1.1606 | 1.1630 | −0.07% | 8/16 |
| 216 | 2.4035 | 2.3998 | −0.28% | 10/16 |
| 512 | 4.3676 | 4.3110 | −1.33% | 15/16 |
| 1,728 | 12.8882 | 12.6539 | −1.78% | 16/16 |

The time columns are separate medians. The change column takes the
median of the paired ratios, so the signs can differ near zero.

## Accuracy

Every candidate passed against CPU exact inference. Maximum absolute
errors across the matrix were below 1.88e-8 eV/atom, 9.58e-7 eV/Å
and 4.51e-9 eV/Å³. The original fp32 stored-coefficient diagnostic
remained at 2.45e-7 for a 1e-7 interpolation tolerance on the 3060.

The deterministic pitch test compares energies, per-atom energies,
forces and strain derivatives bit for bit with a budget that fits only
the logical columns. It passed in fp32, mixed and fp64 on the B200
(job 1022273) and in fp32 on the 3060. Both control and candidate on
the 3060 used an adaptive grid for r2SCAN, which cannot serve as the
fixed-grid fixture for `test_mpa_ampere_fp32_grid`. Both that test and
the pitch test passed on the 3060 with the intended MPA-0 medium
fixture, SHA-256
`786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f`.
The WSL subprocess tests used the CUDA runtime library supplied with
PyTorch ahead of the older system runtime.
