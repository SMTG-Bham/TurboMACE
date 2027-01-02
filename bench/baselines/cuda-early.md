# Dense binary first convolution on CUDA

19 December 2026. Base `df16730addcca22946c531e2ca357aba4566ec14`.
The only runtime change is `cpp/src/cuda/cuda_conv.cu`, SHA-256
`e2770e3835f640665d21e8c0bf243d040ededc33c61c656ab9a2f72cec164278`
to `e4fee8901c76770fc4cb3e27682249b1ddb21a01a90d3cfe1bc813c5f1ecaa51`.
Recompiled the fp32 unit and relinked on each target. See the
[paired runs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-early.csv) for wall milliseconds, atom-steps/s,
peak process RSS before validation, device memory snapshots, error
maxima, separate CUDA event cycles and per-op profiles. Device snapshots
include other allocations and do not measure peak GPU memory.

## Result

Native `compute([atoms])` with energy, forces and stress, fp32 spline.
Entries give median wall milliseconds before and after the change.
All 12 comparisons passed the 3% gate.

| GPU and run | MPA-0 64 | MPA-0 128 | OMAT-0 64 | OMAT-0 128 |
|---|---:|---:|---:|---:|
| RTX 3060 WSL rtx-early | 0.706 → 0.603 | 1.190 → 1.017 | 0.677 → 0.605 | 1.174 → 1.007 |
| BlueBEAR A100 65146830 | 0.308 → 0.296 | 0.408 → 0.376 | 0.305 → 0.296 | 0.406 → 0.388 |
| Baskerville B200 1023948 | 0.1563 → 0.1555 | 0.1912 → 0.1877 | 0.1564 → 0.1561 | 0.1913 → 0.1899 |

First use can cost more. For example, the first call at 64 atoms in
the A100 MPA-0 sweep took 1.35 → 1.79 ms. These first calls follow
32 and 63 atoms in the same process. The sweeps include graph changes
and occasional startup stalls. Do not extrapolate warm gains to a
single evaluation. The B200 changes are small.

With `TM_PROFILE=1`, the two convolution layers together at 128 atoms
on RTX MPA-0 fell from 0.455 to 0.333 ms forward and 0.471 to 0.363 ms
backward. Profiling disables normal replay. Do not add these event
times to the wall measurements.

## Scope and verification

The existing projection groups first-layer radial basis values by
sender species. [RadialBasis.lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/RadialBasis.lean)
proves the binary identity and its tangent in exact arithmetic.
Switching at 64 atoms for eligible dense graphs changes the grouping
of floating-point sums. Preserve the full fit, validation and memory
checks. Explicit floors, deterministic settings, mixed precision,
single-species systems and sparse graphs retain their previous policy.

Maximum trial errors against CPU exact radial in gate rows were
1.17e-7 eV/atom, 2.09e-6 eV/Å and 1.55e-8 eV/Å³. The cycle rows
compare the final frame with a fresh CUDA search. Reran Lean 4.24.
The first test expected repeated debug messages. The diagnostic fires
once. The corrected test checks sparse and 63-atom graphs before
selection and compares replay outputs to the explicit 200-atom floor
at all sizes. Both exports passed in jobs 65146983 and 1023951.

## Reproduction

Follow the [small-graph setup](cuda-small-joint.md#provenance) using
the same staged runner and smooth MgO sequence. Set warm-up to 1,536
calls, 31 samples of 64, seed 13, one CPU thread, with separate workers
and build records per binary. Staged configuration SHA-256
`0ac9b9cd52c2ae537603be4eb0a5a30f981788faee3b193c9458d0456c629d24`.
Run `python -m bench.suite compare base.json trial.json` per GPU and
export. Cluster reports can refer to an older checkout. The file
hashes above identify the staged code. The default and explicit
`TM_CONV_BASIS_MIN=200` can also be compared in separate processes.
