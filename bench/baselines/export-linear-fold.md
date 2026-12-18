# Saving CPU linear compositions in a trained r2SCAN export

18 December 2026. Use this option for smaller files and frequent CPU
loads. For repeated CUDA inference, keep the ordinary export. Neither
the engine nor the default export changed. The two input files have
different hashes, precluding a same-input `bench.suite compare` gate.

## Revisions and inputs

The export used `1822ea37fbf9efc1164bae6a057f1ada21f9a7bf` plus
`python/turbomace/export/_linears.py` at Git blob
`1c4bd6d04b2dbbab68eada68d60eeedd852e969b` and the CPU extension below.
Run `fold_linears(Program.load("r2compact.tmace")).save("r2fold.tmace")`
without column merging or cubic factoring.

| File | Operations | Tensors | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| Ordinary | 25 | 80 | 72,123,476 | `32ccc23e8156118b5198f9fc5182fefd321e34a80bb3470f3bef6f8522ef5c22` |
| Folded | 21 | 72 | 60,865,940 | `2adeec302f98cb72aec730edbe27dd8e2efb4db4d10b0021c6bfd18d89c80a52` |

Both measurements use cubic Si diamond, lattice parameter 5.43 Å, ASE
rattle 0.05 Å with seed 13 after repetition, no skin and spline radials.
The existing fp32 stored-table diagnostic reported a sampled error of
1.25e-7 against 1e-7. The comparison uses the same radial parameters.

## CPU

Baskerville job 1022101 on shared ncr-cpu03, one thread, native sources
`02e0e9516ac746d9553d48e7e49f03a89ecadf8f`, AVX-512 extension SHA-256
`8ed134d14502b811a78f54456a80c46de8a109737d41589510950d3e4ba8eec4`.
One export composition took 196 ms excluding file I/O. Median cached
`load` times below exclude first inference. Use 12 pairs alternating
order with standard CPU folding enabled. For warm calls, repeat the
cell 3×3×3 (216 atoms), move atom 0 by 0.0001 Å along x before each
of six warm-up calls per file, then time 40 alternating pairs of
`compute` at the last geometry.

| Precision | Load ms | Warm ms | Atom-steps/s | Median paired time change |
|---|---:|---:|---:|---:|
| fp64 | 228.863 → 67.702 | 89.781 → 89.852 | 2,406 → 2,404 | −0.33% |
| fp32 | 203.980 → 55.342 | 58.782 → 58.376 | 3,675 → 3,700 | +0.77% |

The median of paired ratios can differ from the ratio of medians.
Warm differences are within noise. Peak RSS in the combined process
was 853,896 KiB. Energies, forces and stresses were identical across
the two files at all six warm-up geometries in both precisions.

## CUDA

Baskerville job 1022103 on a B200, CUDA 13.3, native sources
`6ae6e4cc40804ad4b557b40ecb32f77a5d50b2b0`, extension SHA-256
`e9cc49d821062f167ccb95d30dfedd372f9cfa59a7d10180101d12d117cc580f`.
Use resident fp32 `compute_torch` for energy, forces and strain
derivatives on a cached graph. Across four fresh processes in
ordinary/folded/folded/ordinary order, average each file's two medians
of 11 CUDA event blocks of 50 calls after at least 0.65 s of warm-up.

| Atoms | Ordinary ms | Folded ms | Atom-steps/s | Time change |
|---:|---:|---:|---:|---:|
| 512 | 0.24674 | 0.26400 | 2,075,059 → 1,939,431 | +6.99% |
| 1,728 | 0.60447 | 0.64988 | 2,858,726 → 2,658,952 | +7.51% |
| 4,096 | 1.12762 | 1.17011 | 3,632,429 → 3,500,541 | +3.77% |

Separate `TM_DEBUG=1 TM_PROFILE=1` runs showed that CUDA used its
128-to-16 fused readout only for the ordinary file. Both files retained
the first-layer convolution basis. The slowdown exceeds 3% at every size,
so this export is opt-in and discouraged on CUDA. GPU peak memory was
not measured. Relative to the first ordinary run, absolute differences
were at most 2.31e-8 eV/atom, 7.74e-7 eV/Å per force component and
2.74e-4 eV per strain derivative component.

## Verification

Baskerville job 1022102 ran 35 CPU comparisons against mace-torch with
folding applied to each exported program. Job 1022108 passed 47 tests
in `tests/export/test_fold_linears.py` and
`tests/backends/cpu/test_cpu_lin_fold.py`. The [Lean identities](../../proofs/Linears.lean)
cover exact layer arithmetic. The tests cover native lowering and saved files.
