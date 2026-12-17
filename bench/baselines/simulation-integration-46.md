# Regression checks for six simulation and inference studies

Baskerville, 17 December 2026. These workloads cover ordinary CUDA inference.
The individual studies below measure separate workflows. A speedup from
batching windows or averaging heads cannot be applied to a single-model call.

## Evidence by workload

- [Conditional cut planes across four GPUs](domain-staggered-515.md) (#515)
- [PIMD centroid compaction](cuda-pimd-797.md) (#797)
- [Trained committee means and readout reconstruction](committee-crossover-959.md) (#959)
- [Device displacement bounds in MD and relaxation](skin-stretch-960.md) (#960)
- [Compact curvature in relaxation](relax-compact-961.md) (#961)
- [Independent umbrella windows](../../docs/guide/md.md#batch-independent-umbrella-windows) (#962)

## Comparison with main

The control was main at `a4c1f14c`. The candidate was `e373ca38`, which
includes every production change. The compiled sources are identical. Both
arms loaded native library `4234b2e805d7d25403c0b1051dc04cc6d8af41b9d4e37e5d88dea147cf40fa80`
from build job 1020412 in the same Conda environment. The source archives
lack Git metadata, so the recorded revisions identify the input to each
archive. Job 1020452 ran both arms in order on an exclusive B200 node with
zero GPU memory use at entry. The suite recorded `controlled=false`.
The timings include energy, forces and stress. Each case uses two CPU
threads. For each precision and model, warm the two small cases with 100
calls each and measure seven blocks of 80 calls. For the large Si and
oxide cases use 80 and 45 warmups followed by five blocks of 40 and
32 calls respectively. Use the default spline budget and the native
neighbour backend. Compare the paired JSON reports with
`python -m bench.suite compare base.json union.json`. The smaller cells use ASE
and the larger cells use end-to-end calls. Si has 64, 512 or 4,096 atoms
and SrTiO₃ has 8,640. Each row compares baseline with candidate. Peak RSS
includes imports and validation. Torch peaks exclude native CUDA allocations.

| Model | System | Precision | Time (µs) | Million atom-steps/s | Peak RSS (MiB) | Peak Torch (MiB) | Time change |
|---|---|---|---:|---:|---:|---:|---:|
| MPA-0 | Si 4096 | fp32 | 2157.63 → 2157.97 | 1.898 → 1.898 | 1863 → 1861 | 4.08 → 4.08 | +0.02% |
| MPA-0 | Si 4096 | fp64 | 3157.46 → 3169.76 | 1.297 → 1.292 | 1818 → 1817 | 4.08 → 4.08 | +0.39% |
| MPA-0 | SrTiO₃ 8640 | fp32 | 6301.53 → 6303.72 | 1.371 → 1.371 | 3378 → 3376 | 13.58 → 13.58 | +0.03% |
| MPA-0 | SrTiO₃ 8640 | fp64 | 9322.77 → 9331.57 | 0.927 → 0.926 | 3336 → 3335 | 13.58 → 13.58 | +0.09% |
| MPA-0 | Si 64 | fp32 | 164.63 → 165.03 | 0.389 → 0.388 | 1287 → 1287 | 0.16 → 0.16 | +0.24% |
| MPA-0 | Si 64 | fp64 | 194.99 → 194.75 | 0.328 → 0.329 | 1239 → 1241 | 0.16 → 0.16 | -0.12% |
| MPA-0 | Si 512 | fp32 | 325.55 → 325.39 | 1.573 → 1.574 | 1157 → 1159 | 1.26 → 1.26 | -0.05% |
| MPA-0 | Si 512 | fp64 | 481.61 → 482.26 | 1.063 → 1.062 | 1113 → 1111 | 1.26 → 1.26 | +0.13% |
| MP-0 | Si 4096 | fp32 | 1559.43 → 1550.12 | 2.627 → 2.642 | 1781 → 1779 | 4.08 → 4.08 | -0.60% |
| MP-0 | Si 4096 | fp64 | 3083.41 → 3091.86 | 1.328 → 1.325 | 1733 → 1732 | 4.08 → 4.08 | +0.27% |
| MP-0 | SrTiO₃ 8640 | fp32 | 4376.52 → 4440.56 | 1.974 → 1.946 | 3209 → 3215 | 13.58 → 13.58 | +1.46% |
| MP-0 | SrTiO₃ 8640 | fp64 | 8860.58 → 8917.31 | 0.975 → 0.969 | 3171 → 3172 | 13.58 → 13.58 | +0.64% |
| MP-0 | Si 64 | fp32 | 141.27 → 140.51 | 0.453 → 0.455 | 1087 → 1088 | 0.16 → 0.16 | -0.54% |
| MP-0 | Si 64 | fp64 | 184.64 → 185.01 | 0.347 → 0.346 | 1051 → 1050 | 0.16 → 0.16 | +0.20% |
| MP-0 | Si 512 | fp32 | 223.22 → 224.97 | 2.294 → 2.276 | 1068 → 1069 | 1.26 → 1.26 | +0.79% |
| MP-0 | Si 512 | fp64 | 450.50 → 449.18 | 1.137 → 1.140 | 1027 → 1026 | 1.26 → 1.26 | -0.29% |

All 16 comparisons passed the 3% gate with `python -m bench.suite compare`.
The median change was +0.11% and the largest slowdown was 1.46%.
The small shifts on ordinary calls do not establish an inference improvement.

## What changes at runtime

Independent windows share a batched force call when supplied as a sequence
of restraint parameters. For single-structure simulations spread across ranks,
`DomainSystem.rebalance(staggered=True)` can distribute uneven work along
two axes. For RFO and trust-region relaxation, `TM_RELAX_SUBSPACE=compact`
reduces memory while the rank stays low. Both options are explicit.

The trained committee tests measure existing inference options. The
experiments with buffered PIMD candidates and selective displacement bounds
are confined to the benchmark directory. Neither changes ordinary MD.

## Integration checks

B200 job 1020455 ran the combined checkout at `3e75060c` with 267 passed
and six skipped. This revision adds the trained committee study, the
umbrella benchmark and measurement records to `e373ca38`. It has the
same Python package and compiled sources. The checks covered domain
ownership, halo geometry, restarts and migration, native bias and MD,
Hessian storage and relaxation, committee fitting and PIMD screening.
The strict Sphinx build emitted the same 38 warnings as `a4c1f14c`.
The documentation check therefore remains unsuccessful.
