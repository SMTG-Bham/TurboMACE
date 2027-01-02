# Sharing the edge projection in CUDA spline inference

19 December 2026. On MP-0 medium, the second convolution after zero
projection pruning uses only the scalar and first harmonics. Its radial
gradient and three angular gradients can join the first interaction's
corresponding values before the Cartesian projection. This removes a
second projection and allows the existing force and virial kernel to
read the completed edge vectors directly.

For direction u, inverse radius q, radial derivative a and direction
gradient g, the projection is `q (g − u (u · g)) + a u`. It is linear in
g and a for a fixed edge. The [Lean proof](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/EdgePullback.lean)
checks this identity with the first harmonic normalization and arbitrary
higher harmonics. It also checks how a warp's species and split map back
to the edge offset. The kernel keeps the existing species scan. Both
convolutions use the same spline input, so skipped edges have zero
contributions in both. Other writers, tiled graphs, deterministic mode,
mixed precision and fp64 do not use this new path.

## Measurements

The default fp32 spline path activates the change on eligible single
systems with three species from 216 through 1,000 atoms. The 64-atom
case is an unchanged control. The [suite matrix](../configs/cuda_zero_projection_spline.json)
uses H, C and O labels on rattled cubic diamond sites, seed 13. Each
worker warms up for 100 calls, then times nine blocks of 35 calls with
synchronization at both boundaries. Times are medians for energy, forces
and strain derivatives on a cached graph. They exclude neighbour
construction and host transfers. All three final comparisons passed
the 3% gate. No competing GPU compute process was listed at launch.
The RTX 3060 also serves a Windows desktop.

| GPU | Atoms | Wall ms before → after | Change | Atom-steps/s before → after | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 64 | 0.2874 → 0.2893 | +0.65% | 222,684 → 221,244 | 4380 → 4378 | 1920 → 1920 |
| RTX 3060 | 216 | 0.4626 → 0.4443 | -3.96% | 466,907 → 486,161 | 4371 → 4375 | 1932 → 1932 |
| RTX 3060 | 512 | 0.9170 → 0.8587 | -6.36% | 558,369 → 596,276 | 4376 → 4379 | 1950 → 1950 |
| RTX 3060 | 1000 | 1.6235 → 1.5302 | -5.75% | 615,962 → 653,520 | 4381 → 4371 | 1998 → 1998 |
| A100 | 64 | 0.1583 → 0.1585 | +0.08% | 404,190 → 403,887 | 1050 → 1048 | 656 → 656 |
| A100 | 216 | 0.2445 → 0.2367 | -3.19% | 883,310 → 912,444 | 1045 → 1053 | 668 → 668 |
| A100 | 512 | 0.3751 → 0.3663 | -2.35% | 1,365,013 → 1,397,825 | 1047 → 1054 | 686 → 686 |
| A100 | 1000 | 0.6401 → 0.6236 | -2.58% | 1,562,313 → 1,603,627 | 1053 → 1047 | 734 → 734 |
| B200 | 64 | 0.0839 → 0.0838 | -0.01% | 763,267 → 763,379 | 927 → 929 | 918 → 918 |
| B200 | 216 | 0.1200 → 0.1159 | -3.43% | 1,800,494 → 1,864,468 | 926 → 929 | 930 → 930 |
| B200 | 512 | 0.1681 → 0.1641 | -2.40% | 3,045,730 → 3,120,680 | 927 → 928 | 948 → 948 |
| B200 | 1000 | 0.2350 → 0.2314 | -1.55% | 4,255,249 → 4,322,187 | 927 → 928 | 996 → 996 |

RSS is the worker high-water mark before CPU validation. Device usage
is a device-wide snapshot after timing. PyTorch peak allocations were
100,352, 331,264, 773,632 and 1,507,840 bytes by increasing size in both
builds. These exclude native CUDA workspace. A native GPU high-water
mark was unavailable. The change adds no device buffers.

Separate `TM_PROFILE=1` runs at 1,000 atoms and 44,536 edges gave the
following medians over the last 30 of 41 calls. Times are microseconds.
Profiling disables graph replay.

| GPU | Forward conv | Backward conv | Backward final |
|---|---:|---:|---:|
| RTX 3060 | 293.5 → 295 | 544 → 542 | 111 → 33 |
| A100 | 101 → 100 | 160 → 162 | 29 → 11 |
| B200 | 48 → 48.5 | 72 → 74 | 15 → 9 |

## Paired timing and the A100 outlier

An earlier screen with convolution blob
`e3c898978c079a844fc6103d1363e5ee7dc27929` covered a wider dispatch
range. Baskerville 1022931 passed. BlueBEAR 65104305 failed at 1,000
atoms, 0.5874 → 0.6260 ms (+6.57%). CUDA events on that allocation
gave 0.6033 → 0.5891 ms in the first pair. The final build below
restricts selection to the measured size range. Its A100 baseline
also moved to 0.6401 ms on a different node.

To test for a persistent regression, the final runs kept both builds
warm in separate processes on the same GPU. Only one process computed
at a time. After 100 warm-ups per size, 30 pairs alternated the starting
build, with ten warm-ups and 80 timed calls per block. Each entry is
the median paired wall-time change followed by the count of faster pairs.
The paired fixture uses ASE rattle 0.05 Å and NumPy H/C/O sampling,
both seeded with 13. It uses the same export and output set.

| GPU | 216 atoms | 512 atoms | 1,000 atoms |
|---|---:|---:|---:|
| RTX 3060 | −4.37%, 30/30 | −5.63%, 30/30 | −4.86%, 30/30 |
| A100 | −2.72%, 24/30 | −2.45%, 30/30 | −3.03%, 29/30 |
| B200 | −5.07%, 30/30 | −2.89%, 30/30 | −2.20%, 30/30 |

## Moving ASE structures

The RTX 3060 also timed `TurboMACECalculator.calculate` with a fixed
0.1 Å skin, energy, forces and stress. The same lattice and species
sampling used a 0.03 Å rattle and independent displacements within
±0.003 Å per coordinate (both seed 0). Each process ran 30 warm-up
and 32 timed frames per size. The order was control, candidate,
candidate, control. Averaging the two run medians gave the following
times including calculator overhead and host transfers.

| Atoms | Wall ms before → after | Change | Atom-steps/s before → after |
|---:|---:|---:|---:|
| 216 | 0.4949 → 0.4757 | −3.88% | 436,422 → 454,030 |
| 512 | 0.9335 → 0.8874 | −4.94% | 548,449 → 576,955 |
| 1000 | 1.5463 → 1.4637 | −5.34% | 646,721 → 683,178 |

This separate check rebuilt the same candidate source in another
temporary directory (extension SHA-256
`2fc5d1e5fe8a6afa82bd159d850261a67bbb6b283f49e17ab4d8b6500b6ad6d3`).
Frames 1, 31 and 62 agreed with the initial control within 1e−6 eV/atom,
1e−5 eV/Å and 1e−7 eV/Å³. Only the suite recorded memory.

## Accuracy

All cases passed the suite's TurboMACE CPU exact radial comparison.
The numbers below are maximum absolute errors across the four cases
on each GPU. This is a backend comparison without an independent
mace-torch oracle. The first interaction now adds the four derivatives
in fp32 before projection. The final virial reduction also changes order.
The exact proof does not imply bitwise equality.

| GPU | Energy eV/atom before → after | Force eV/Å | Stress eV/Å³ |
|---|---:|---:|---:|
| RTX 3060 | 9.90e−8 → 9.90e−8 | 2.18e−6 → 2.02e−6 | 3.78e−9 → 4.45e−9 |
| A100 | 6.36e−8 → 6.36e−8 | 2.01e−6 → 1.91e−6 | 4.15e−9 → 4.51e−9 |
| B200 | 7.96e−8 → 7.96e−8 | 1.27e−6 → 1.39e−6 | 5.09e−9 → 4.58e−9 |

Spline construction still fits and validates all 1,792 columns over
7,408 intervals. The fp32 stored-coefficient diagnostic remains
1.10e−7 for a tolerance of 1e−7. Only the 3060 packed the validated
rows. The [focused tests](../../tests/backends/cuda/test_zero_projection.py)
passed on the 3060 and A100 (30 each, eight SM100 skips each) and
B200 (38). They include moving coordinates, skin edges, changing
outputs, graph replay and dispatch at 215, 216, 511, 1,000 and 1,001
atoms. The separate-projection control sets `TM_CONV_BASIS_J=1`.

## Reproduction

Control `50fb2b8bb90ab9d2a283a39fe74e18991c64661d`. The candidate
uses that checkout with `cpp/src/cuda/cuda_conv.cu` at Git blob
`41c7ba703926fbf099354aad8511a9a61ed15e00`. Both used the MP-0
medium export SHA-256
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.
The control binaries match the [spline packing builds](cuda-spline-prefix.md).
Each candidate rebuilt the fp32 convolution translation unit with
the original compiler flags and relinked a private copy of the archive.
The suite recorded CMake provenance and extension hashes. Staged
source directories lack Git metadata, so use the revisions above.

| GPU | Environment | Candidate extension SHA-256 |
|---|---|---|
| RTX 3060 | WSL2, CUDA 12.3 | `4650c5fa79bda550a5597414b2aa152dd737da083396a425ee379584ac88f02d` |
| A100 SXM4 80GB | BlueBEAR 65104581, CUDA 12.6 | `917604c7456122be24e7418255b3b20f0b49adcecf9997bd9f16cf7b70979196` |
| B200 | Baskerville 1022951, CUDA 13.3 | `62141e4599300739f69fc14b6eb95ba7800c403a8cde34c0b332d8759e3330c3` |

Run the suite on each build with `tag=baseline` and `tag=candidate`.
Use the same GPU, software environment and model file.

```sh
python build_tools/record_build.py --build-dir "$build_dir"
python -m bench.suite run --config bench/configs/cuda_zero_projection_spline.json \
    --model mp0_medium.tmace --require-all --output "$tag.json"
python -m bench.suite compare baseline.json candidate.json
TM_REPEATED_MP0=mp0_medium.tmace python -m pytest -q tests/backends/cuda/test_zero_projection.py
git show 1d37e3a67:proofs/EdgePullback.lean | lean --stdin
```

## Native calls and larger systems

The 19 December follow-up measured `TurboMACE.compute([atoms])` with
default neighbour handling, host transfers, energy, forces and stress.
The structure was fixed across calls. The cached graph used
`compute_torch` with the same outputs, converting strain derivatives to
stress for validation. Neither measurement used the ASE calculator.

Through 1,000 atoms the comparison is the control above against
`5204f79e396ecbc827c4d86504d2d52e0429c8eb`. Larger cases compare that
commit against an isolated trial with convolution blob
`2cc7ae925ed9c5f4ae75da3ace2fd09244a0fb9e`. The trial extended the
three-species limit to 16,384, retained grouped reverse launches where
selected and used the existing large force kernel above 1,280. Spline
fitting and validation were unchanged. **The trial was rejected.**
The RTX 3060 improved at all larger sizes. The A100 failed
the 3% gate and the B200 showed mixed results on cached graphs.

The suite used the same MP-0 file, fp32 spline settings and seed 13
bulk fixture as above, one system and one host thread. Use cubic
repeats 3, 4 and 5 for `e2e` and 6, 8 and 10 for both `graph` and
`e2e`, with 40 warm-ups and seven samples of 30 calls. Each suite
comparison ran on one GPU. Paired runs alternated the starting build
over ten pairs in separate warm processes, with 45 initial warm-ups,
four untimed calls per block and 30 calls between synchronizations.
Paired changes are medians of the ten ratios. Negative is faster.

### Native wall time

Wall time, throughput, peak RSS before CPU validation and the first
percentage come from the suite. The last column is the paired check.

| GPU | Atoms | Wall ms | Atom-steps/s | Peak RSS MiB | Suite | Paired |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 216 | 1.2709 → 1.2823 | 169,964 → 168,446 | 4377.32 → 4385.56 | +0.90% | -0.33% |
| RTX 3060 | 512 | 2.0261 → 2.0040 | 252,706 → 255,483 | 4383.43 → 4381.48 | -1.09% | -2.12% |
| RTX 3060 | 1000 | 3.0453 → 3.0046 | 328,372 → 332,818 | 4384.95 → 4382.59 | -1.34% | -2.02% |
| RTX 3060 | 1728 | 4.8029 → 4.5498 | 359,786 → 379,793 | 4384.02 → 4389.50 | -5.27% | -3.34% |
| RTX 3060 | 4096 | 9.7239 → 9.4534 | 421,229 → 433,285 | 4392.68 → 4398.57 | -2.78% | -3.24% |
| RTX 3060 | 8000 | 18.4130 → 17.7976 | 434,475 → 449,498 | 4409.64 → 4400.22 | -3.34% | -2.69% |
| A100 | 216 | 1.1055 → 1.0665 | 195,381 → 202,528 | 1075.19 → 1077.03 | -3.53% | +0.73% |
| A100 | 512 | 1.2986 → 1.2448 | 394,277 → 411,301 | 1076.74 → 1072.75 | -4.14% | +3.02% |
| A100 | 1000 | 1.5509 → 1.4782 | 644,799 → 676,520 | 1075.18 → 1074.72 | -4.69% | -4.36% |
| A100 | 1728 | 1.7776 → 1.8941 | 972,097 → 912,325 | 1073.74 → 1074.49 | +6.55% | -2.58% |
| A100 | 4096 | 2.9012 → 2.8859 | 1,411,823 → 1,419,301 | 1079.72 → 1077.79 | -0.53% | +0.36% |
| A100 | 8000 | 4.4127 → 4.3901 | 1,812,954 → 1,822,283 | 1201.13 → 1212.09 | -0.51% | +0.61% |
| B200 | 216 | 0.6294 → 0.6265 | 343,208 → 344,762 | 933.04 → 934.07 | -0.45% | -0.51% |
| B200 | 512 | 0.7244 → 0.7207 | 706,807 → 710,424 | 934.57 → 932.72 | -0.51% | -0.71% |
| B200 | 1000 | 0.8087 → 0.8020 | 1,236,617 → 1,246,951 | 932.98 → 935.72 | -0.83% | -0.21% |
| B200 | 1728 | 0.9852 → 0.9951 | 1,754,012 → 1,736,512 | 934.61 → 934.80 | +1.01% | +0.08% |
| B200 | 4096 | 1.4870 → 1.4898 | 2,754,493 → 2,749,414 | 937.86 → 938.55 | +0.18% | -0.47% |
| B200 | 8000 | 1.9344 → 1.9332 | 4,135,667 → 4,138,143 | 944.77 → 944.69 | -0.06% | -0.59% |

At 1,728 atoms on A100 the trial won only five pairs despite the
negative paired median. The suite measured a 6.55% regression. On B200
three earlier native suite comparisons (1022961 and 1022963) also
varied in sign through 1,000 atoms.

### Larger cached graphs and the 13,824-atom check

Graph columns give suite and paired changes, respectively. At 13,824
atoms only the paired check ran. Each build has its own median wall
time. The ratio of those medians can differ from the paired change.
RSS is the process high-water mark through that case.

| GPU | Graph 1,728 | Graph 4,096 | Graph 8,000 | Graph 13,824 | Native 13,824 | Native ms | Atom-steps/s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | -4.23% / -5.05% | -4.02% / -4.87% | -3.77% / -4.24% | -4.00% | -2.39% | 36.2532 → 35.3886 | 381,319 → 390,634 | 1048 → 1059 |
| A100 | -7.71% / -0.26% | -0.95% / -0.77% | -0.86% / -0.65% | -0.49% | -0.78% | 8.3036 → 8.4094 | 1,664,822 → 1,643,874 | 1109 → 1093 |
| B200 | +1.73% / +1.16% | -0.28% / -0.40% | +0.02% / +0.13% | +0.34% | -0.81% | 4.5400 → 4.5067 | 3,044,916 → 3,067,446 | 1001 → 1004 |

### Profiles, accuracy and provenance

At 4,096 atoms the median final backward stage in `TM_PROFILE=1`
fell from 406 to 119 µs on RTX 3060, 69 to 43 µs on A100 and 34 to
30 µs on B200. At 1,728 atoms on B200 it rose from 21 to 28 µs.
The last 30 of 41 calls contributed to each median. Debug logs
confirmed trial selection at both profiled sizes on all three GPUs.

All suite cases through 8,000 atoms passed CPU exact radial validation.
Across the six larger suite cases per GPU the trial's maximum errors
were 6.15e−8 eV/atom, 2.77e−6 eV/Å and 1.36e−9 eV/Å³. Through 13,824
atoms the paired large cases had equal energies and maximum differences
of 7.08e−7 eV/Å and 4.13e−10 eV/Å³ between builds. These are sampled
fp32 results. The Lean identity describes exact arithmetic.

Peak PyTorch allocation at 8,000 atoms was 11.49 MiB for cached graphs
and at most 8.10 MiB for native calls, unchanged between builds. Native
CUDA peak memory was unavailable. The RTX 3060 used the rebuild from
the moving ASE check. The A100 and B200 reused the committed build
binaries listed above. Baskerville 1022969 built the trial and stopped
before timing with an unset `PYTHONPATH`. Job 1022970 reused that binary.

| Environment | Large trial extension SHA-256 |
|---|---|
| RTX 3060 WSL2 | `d6bdebc6bb200583c9c4a40301fe08ed20fe8311ed37a7c3c59c380754d5a5af` |
| A100 BlueBEAR 65106783 | `f635fe3cbb15df10635f4e71b2f143f878e71daaccede3efdf91d3453b54daf7` |
| B200 Baskerville 1022970 | `2ee6240be2e17f534dc0c1288eda9c22660cf6bcbb96900c024a6dc691e18d81` |
