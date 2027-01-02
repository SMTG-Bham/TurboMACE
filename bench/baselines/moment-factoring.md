# Factoring cubic moment products during export

18 December 2026. Compare two exports with the same learned tensors,
coupling coefficients and precision. This is a model comparison.
`bench.suite compare` requires identical program hashes for engine changes,
so its 3% gate does not apply here.

## Inputs

The exporter source was `312f1dbfad2c43d133e39fbc6739ed8328ea70ca`
with `python/turbomace/export/_moments.py` at Git blob
`8d2c3fd2d425fc616236da26728451d96678fc1e`.
The control was the ordinarily compacted r2SCAN program, SHA-256
`32ccc23e8156118b5198f9fc5182fefd321e34a80bb3470f3bef6f8522ef5c22`.
Applying `factor_symcon` gave SHA-256
`cfe8f5d8d626234199d776f3d75a52513830d89f6fdf1e2a350b7f991fc7d22f`.
No column merging. The union of monomial rows across output blocks fell
from 494 to 438 in the first operation and from 165 to 128 in the second.
File size fell by only 1,236 bytes.

Reproduce with a single cubic Si diamond cell at 5.43 Å repeated equally
along each axis, ASE rattle 0.05 Å with seed 13, no skin, spline radials,
energy, forces and stress (virial on the device). Keep both programs on
the same engine. Alternate the order of CPU calls on each iteration.

## CPU

Baskerville jobs 1022086 and 1022090, one pinned thread on shared nodes,
the [AVX-512 candidate](cpu-conv-backward-avx512.md) from `02e0e951`,
extension SHA-256
`8ed134d14502b811a78f54456a80c46de8a109737d41589510950d3e4ba8eec4`.
The 216-atom timings use six initial calls with a 0.0001 Å increment in
atom 0's x coordinate each time, then 60 pairs of warm `compute` calls at
the last geometry. Profile medians are a separate 40 pairs at the initial
geometry after three warm-ups, summing both contractions in both directions.

| Precision | Contractions ms | Full call ms | Atom-steps/s | Paired change, 25th/50th/75th percentile |
|---|---:|---:|---:|---:|
| fp64 | 11.529 → 10.820 | 90.734 → 90.266 | 2,381 → 2,393 | −2.40% / −0.35% / +1.29% |
| fp32 | 5.416 → 5.188 | 61.961 → 61.788 | 3,486 → 3,496 | −4.07% / −0.90% / +1.40% |

Peak process RSS with both models loaded was 815 MiB through the fp64
run and 1,098 MiB through fp32. The contraction profiles improved, but
the spread of paired full-call timings overlapped zero in both precisions.
At the last perturbed geometry, absolute differences in fp32 were
4.96e-8 eV/atom, 6.20e-7 eV/Å and 8.73e-10 eV/Å³ or less.
The maximum fp64 force difference there was 1.34e-15 eV/Å.

## CUDA

Baskerville job 1022091, B200, CUDA 13.3. Integrated native sources as of
`6ae6e4cc`, extension SHA-256
`e9cc49d821062f167ccb95d30dfedd372f9cfa59a7d10180101d12d117cc580f`.
Resident fp32 `compute_torch` calls with a cached graph. CUDA event
medians of 11 blocks of 50 after at least 0.65 seconds of warm-up.

| Atoms | Control ms | Factored ms |
|---:|---:|---:|
| 512 | 0.24504 | 0.24520 |
| 1,728 | 0.60509 | 0.60512 |
| 4,096 | 1.12894 | 1.12903 |

No measurable gain on the default CUDA path. The coupling-tree builder
sorts the factors before reconstructing its own products. Energies matched
and the largest force difference was 2.65e-7 eV/Å. With the coupling-tree
path disabled the factored file also passed a numerical smoke check.
The pre-existing fp32 stored-table warning (1.25e-7 against 1e-7) remained.

## Verification

Jobs 1022085 and 1022089 passed 35 CPU comparisons against mace-torch
with factoring applied to exports and 22 exporter tests, respectively.
The [Lean checker](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/README.md#checking-factored-moment-products)
accepted all 16 blocks from five existing programs (r2SCAN, OMAT, field,
polar and a 96-channel model). The last model retained its original tree.
