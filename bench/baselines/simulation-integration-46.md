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
- [Independent umbrella windows](umbrella-windows-962.md) (#962)

## Automatic selection on CUDA

The follow-up changes in `e37cdb8c817e68d3af52a7738fa2370593ac3b83`
supersede the initial opt-in policies below. See the dedicated measurements
for [compact Hessians](relax-auto-961.md), [domain partitions](domain-staggered-515.md)
and [collective motion](skin-stretch-960.md). The [skin pilot](md-skin-pilot-960.md)
remains a benchmark only. All timings in this section compare TurboMACE
configurations on Baskerville.

### Regression measurements after enabling automatic selection

Job 1021094 repeated the protocol below against `a4c1f14c` on a shared B200
node, using `python -m bench.suite compare base.json pre47.json`. The
candidate used the integration tree `fc5f6bf9` with the CUDA and Python
dispatch changes from `96ce999f`. The only Python package difference
from the merged revision above was explanatory text in the MD driver's
module docstring. All native sources matched. Build 1021038 produced
`ec6675a0d48d9c7c192beeb3ae21f6735f3dc2ff2111c1e1cb23cc29e76fd8fa`.
All 16 comparisons passed the 3% threshold. The median change was
−0.02%, with the largest increase at 0.80%. These measurements check
ordinary inference for regressions. They do not measure simulation speedups.

| Model | System | Precision | Time (µs) | Million atom-steps/s | Peak RSS (MiB) | Peak Torch (MiB) | Time change |
|---|---|---|---:|---:|---:|---:|---:|
| MPA-0 | Si 64 | fp32 | 164.24 → 165.14 | 0.390 → 0.388 | 1132 → 1291 | 0.16 → 0.16 | +0.55% |
| MPA-0 | Si 64 | fp64 | 194.74 → 192.73 | 0.329 → 0.332 | 1086 → 1241 | 0.16 → 0.16 | -1.04% |
| MPA-0 | Si 512 | fp32 | 325.34 → 324.06 | 1.574 → 1.580 | 1158 → 1158 | 1.26 → 1.26 | -0.39% |
| MPA-0 | Si 512 | fp64 | 480.25 → 479.21 | 1.066 → 1.068 | 1112 → 1112 | 1.26 → 1.26 | -0.22% |
| MPA-0 | Si 4096 | fp32 | 2142.89 → 2160.02 | 1.911 → 1.896 | 1863 → 1861 | 4.08 → 4.08 | +0.80% |
| MPA-0 | Si 4096 | fp64 | 3160.31 → 3154.50 | 1.296 → 1.298 | 1817 → 1817 | 4.08 → 4.08 | -0.18% |
| MPA-0 | SrTiO₃ 8640 | fp32 | 6292.87 → 6285.58 | 1.373 → 1.375 | 3379 → 3378 | 13.58 → 13.58 | -0.12% |
| MPA-0 | SrTiO₃ 8640 | fp64 | 9327.84 → 9332.17 | 0.926 → 0.926 | 3335 → 3334 | 13.58 → 13.58 | +0.05% |
| MP-0 | Si 64 | fp32 | 137.46 → 137.50 | 0.466 → 0.465 | 979 → 1088 | 0.16 → 0.16 | +0.03% |
| MP-0 | Si 64 | fp64 | 184.35 → 183.62 | 0.347 → 0.349 | 940 → 1053 | 0.16 → 0.16 | -0.40% |
| MP-0 | Si 512 | fp32 | 220.70 → 221.27 | 2.320 → 2.314 | 1069 → 1069 | 1.26 → 1.26 | +0.26% |
| MP-0 | Si 512 | fp64 | 448.84 → 450.28 | 1.141 → 1.137 | 1027 → 1027 | 1.26 → 1.26 | +0.32% |
| MP-0 | Si 4096 | fp32 | 1544.70 → 1543.49 | 2.652 → 2.654 | 1779 → 1778 | 4.08 → 4.08 | -0.08% |
| MP-0 | Si 4096 | fp64 | 3070.97 → 3073.43 | 1.334 → 1.333 | 1733 → 1730 | 4.08 → 4.08 | +0.08% |
| MP-0 | SrTiO₃ 8640 | fp32 | 4413.57 → 4417.41 | 1.958 → 1.956 | 3213 → 3216 | 13.58 → 13.58 | +0.09% |
| MP-0 | SrTiO₃ 8640 | fp64 | 8914.85 → 8896.61 | 0.969 → 0.971 | 3174 → 3173 | 13.58 → 13.58 | -0.20% |

### Exclusive-node confirmation

Baskerville job 1021093 on ncr-gpu17 repeated the same two eight-case
comparisons on an exclusive node. Slurm recorded COMPLETED with exit
code zero. The script requires all cases and propagates a nonzero exit
from either comparison, so both suites passed the 3% gate. The supplied
log tail shows only the final three MP-0 rows. Time rose by 0.36% for
Si 64 fp64, 1.25% for Si 512 fp32 and 0.20% for Si 512 fp64. The full
exclusive-run median and worst case are unavailable from this excerpt.
The detailed table above is from the shared run.

See the [four-GPU check](domain-staggered-515.md#exclusive-four-gpu-check)
for the separate 256-step trajectory timings in job 1021061.

### Automatic fallback under frequent rebuilds

Job 1021103 used the merged build on a shared B200. Run MPA-0 fp64
fixed-cell NVE with centre-of-mass projection disabled on the silicon
and aluminium fixtures in `bench.md_skin_pilot`. Alternate the order
of the original schedule (`TM_MD_STRETCH=0`) and the automatic one.
Use one 96-step warmup per arm and four paired 512-step trials with
seeds 74–77. Check the final forces against a fresh zero-skin evaluation
at the same geometry. The maximum difference was below 1e-15 eV/Å.
A probe counted successful alternate graph captures and reversions.
An earlier probe (1021098) watched the wrong callback for reversions.
Only the corrected run is tabulated.

| Structure | Skin | Control ms | Automatic ms | Paired time saved | Activations | Reversions |
|---|---|---:|---:|---:|---:|---:|
| Si 512, 300 K | auto | 227.81 | 230.63 | −0.59% | 0 | 0 |
| Si 512, 300 K | 0.25 Å | 250.47 | 251.22 | −0.30% | 4 | 4 |
| Al 500, 1200 K | auto | 281.91 | 281.88 | +0.01% | 0 | 0 |
| Al 500, 1200 K | 0.25 Å | 300.73 | 301.28 | −0.18% | 4 | 4 |

The medians of the individual times and paired savings are computed
separately. Each narrow-skin trial switched back when frequent rebuilds
persisted. No discarded pilot is run during production MD.

Job 1021092 passed 296 tests with six skips on the B200 candidate,
including both activation modes and periodic image checks. The CPU job
1021099 tested the merged revision, passing 890 with 30 skips. The CPU
run included six additional checks of the event detector and fallback.
The strict documentation build reproduced the same 38 warnings as main.

## Earlier comparison with main

The control was main at `a4c1f14c`. The candidate was `be9666fe`, which
includes every production change. The compiled sources are identical. Both
arms loaded native library `4234b2e805d7d25403c0b1051dc04cc6d8af41b9d4e37e5d88dea147cf40fa80`
from build job 1020412 in the same Conda environment. The source archives
lack Git metadata, so the recorded revisions identify the input to each
archive. Job 1020464 ran both arms in order on an exclusive B200 node with
zero GPU memory use at entry. The suite recorded `controlled=false`.
The timings include energy, forces and stress. Each case uses two CPU
threads. For each precision and model, warm the two small cases with 100
calls each and measure seven blocks of 80 calls. For the large Si and
oxide cases use 80 and 45 warmups followed by five blocks of 40 and
32 calls respectively. Use the default spline budget and the native
neighbour backend. Compare the paired JSON reports with
`python -m bench.suite compare base.json final.json`. The smaller cells use ASE
and the larger cells use end-to-end calls. Si has 64, 512 or 4,096 atoms
and SrTiO₃ has 8,640. Each row compares baseline with candidate. Peak RSS
includes imports and validation. Torch peaks exclude native CUDA allocations.

| Model | System | Precision | Time (µs) | Million atom-steps/s | Peak RSS (MiB) | Peak Torch (MiB) | Time change |
|---|---|---|---:|---:|---:|---:|---:|
| MPA-0 | Si 64 | fp32 | 164.72 → 166.10 | 0.389 → 0.385 | 1132 → 1289 | 0.16 → 0.16 | +0.83% |
| MPA-0 | Si 64 | fp64 | 195.80 → 194.65 | 0.327 → 0.329 | 1083 → 1244 | 0.16 → 0.16 | -0.58% |
| MPA-0 | Si 512 | fp32 | 325.48 → 325.94 | 1.573 → 1.571 | 1155 → 1159 | 1.26 → 1.26 | +0.14% |
| MPA-0 | Si 512 | fp64 | 481.95 → 480.97 | 1.062 → 1.065 | 1110 → 1111 | 1.26 → 1.26 | -0.20% |
| MPA-0 | Si 4096 | fp32 | 2166.36 → 2161.45 | 1.891 → 1.895 | 1864 → 1862 | 4.08 → 4.08 | -0.23% |
| MPA-0 | Si 4096 | fp64 | 3159.10 → 3174.25 | 1.297 → 1.290 | 1819 → 1819 | 4.08 → 4.08 | +0.48% |
| MPA-0 | SrTiO₃ 8640 | fp32 | 6305.42 → 6285.91 | 1.370 → 1.375 | 3379 → 3376 | 13.58 → 13.58 | -0.31% |
| MPA-0 | SrTiO₃ 8640 | fp64 | 9350.61 → 9330.94 | 0.924 → 0.926 | 3334 → 3335 | 13.58 → 13.58 | -0.21% |
| MP-0 | Si 64 | fp32 | 140.23 → 140.16 | 0.456 → 0.457 | 978 → 1090 | 0.16 → 0.16 | -0.05% |
| MP-0 | Si 64 | fp64 | 184.28 → 184.63 | 0.347 → 0.347 | 938 → 1053 | 0.16 → 0.16 | +0.19% |
| MP-0 | Si 512 | fp32 | 222.27 → 222.99 | 2.304 → 2.296 | 1069 → 1069 | 1.26 → 1.26 | +0.32% |
| MP-0 | Si 512 | fp64 | 450.05 → 449.44 | 1.138 → 1.139 | 1027 → 1027 | 1.26 → 1.26 | -0.14% |
| MP-0 | Si 4096 | fp32 | 1556.61 → 1553.39 | 2.631 → 2.637 | 1779 → 1779 | 4.08 → 4.08 | -0.21% |
| MP-0 | Si 4096 | fp64 | 3078.10 → 3071.77 | 1.331 → 1.333 | 1732 → 1739 | 4.08 → 4.08 | -0.21% |
| MP-0 | SrTiO₃ 8640 | fp32 | 4429.94 → 4440.58 | 1.950 → 1.946 | 3214 → 3215 | 13.58 → 13.58 | +0.24% |
| MP-0 | SrTiO₃ 8640 | fp64 | 8870.56 → 8914.16 | 0.974 → 0.969 | 3173 → 3171 | 13.58 → 13.58 | +0.49% |

All 16 comparisons passed the 3% gate with `python -m bench.suite compare`.
The median change was -0.09% and the largest slowdown was 0.83%.
The earlier run at `e373ca38` (1020452), before the singleton bias adjustment,
also passed all 16 checks. Median time rose 0.11% and the largest increase was 1.46%.
The small shifts on ordinary calls do not establish an inference improvement.

Peak RSS grew by 112 to 161 MiB in the four Si 64 rows. Job 1020471
repeated just those rows in reverse order with both kernel caches populated.
For MPA-0, peak RSS in MiB went from 1132.9 to 1133.2 in fp32 and 1085.6 to
1085.1 in fp64. MP-0 went from 980.6 to 982.2 and 939.2 to 940.8 respectively.
The increase did not reproduce. The repeat changes both order and cache
state, so it cannot isolate the cause. All four timings passed the 3% gate.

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

B200 job 1020463 ran the combined checkout at `be9666fe` with 268 passed, 6 skipped.
CPU job 1020465 ran the non-slow MD, relaxation and domain suites plus
committee fitting and PIMD neighbour checks with 867 passed, 30 skipped.
The two runs cover overlapping tests. The B200 checks included halo geometry,
checkpoint redistribution, native bias and MD, Hessian storage, committee
fitting and PIMD candidate screening.
The strict Sphinx build emitted the same 38 warnings as `a4c1f14c`.
The documentation check therefore remains unsuccessful.
