# First mixed calculation on B200 (#807)

With empty caches, the first evaluation of MPA-0 medium on 512 Si atoms
took 1.79 s instead of 3.37 s. The same change saved about 1.54 s for
MP-0 medium. These savings apply to compilation. Subsequent calculations
use the same GPU binaries.

The CUDA compiler spilled registers under the default four-block launch
bound for the second convolution. The engine detected the spill after
loading the program, removed the bound and compiled the program again.
With automatic tuning, eligible 128-channel mixed layers with ten paths
now prefetch the final program directly. The paired kernel retains its
own launch bound. Explicit `TM_CONV_FWD_BOUNDS` settings keep their
previous behaviour.

## First evaluation

Baskerville jobs 1012631 (MPA-0) and 1012633 (MP-0), 15 December 2026.
Each comparison used one B200 on a shared node with CUDA 13.3 and
`controlled=false`. Compare [92227a35](https://github.com/SMTG-Bham/TurboMACE/commit/92227a356e19c4883b63fe12a5ec4c8bb4565cc2)
with the same source plus the prefetch change. Use the [medium exports](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-spline-shells-2026-12-15.md#reproduce-the-experiment)
and alternate which build goes first. The [samples](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-mixed-startup-2026-12-15.csv)
include first-call throughput, process peak RSS, device usage snapshots
and compilation counts. Device snapshots include other allocations and
do not measure peak memory.

| Model | Caches | Baseline ms | Candidate ms | Median paired change | Faster pairs |
|---|---|---:|---:|---:|---:|
| MPA-0 | cold | 3,367.21 | 1,790.79 | -46.76% | 6/6 |
| MPA-0 | warm | 484.70 | 479.85 | -1.03% | 6/6 |
| MP-0 | cold | 3,270.30 | 1,733.01 | -46.24% | 4/4 |
| MP-0 | warm | 258.73 | 259.01 | +0.33% | 2/4 |

Use a fresh process for each observation. Set both `TM_KERNEL_CACHE` and
`CUDA_CACHE_PATH` to new directories per build and repetition, then reuse
those directories in the warm process. Clearing only the TurboMACE cache
leaves compiler artefacts available. Earlier trials 1012627 and 1012628
shared a CUDA cache and gave inconsistent first-call times.

Build 4 x 4 x 4 conventional diamond Si cells at 5.43 angstrom, rattle
by 0.02 angstrom with ASE seed 0 and add uniform noise up to 0.003 angstrom
per component with NumPy generator seed 29. Create the model, graph with
0.012 angstrom skin and resident graph with repeated environments disabled
before timing. Synchronise the device around the first position update and
`compute_graph` call returning energy, node energies, forces and strain
derivatives. Exclude Python imports and graph creation.

Job 1012632 profiled two process pairs with `TM_PROFILE=1`. The discarded
163,988-byte source took 1.56 and 1.72 s to compile. Both builds compiled
the 163,962-byte final source. All six retained cubins had identical SHA-256
hashes to their baseline counterparts in every automatic pair. With
`TM_DETERMINISTIC=1`, all four outputs matched byte for byte in two pairs.
Ordinary atomic reductions can differ in their low bits. Two explicit
`TM_CONV_FWD_BOUNDS=4` pairs retained all seven baseline binaries.
The existing sampled float32 spline warnings remained.

## Steady-state check

Job 1012629 ran resident MPA-0 calls with five samples per case. The local
runner accepts mixed precision and silicon bulk fixtures. The stock
`python -m bench.suite compare` passed all four comparisons. The table
reports time and atom-steps/s per build and process peak RSS including
validation. Small changes at this scale do not establish a throughput gain.

| Case | Baseline µs | Candidate µs | Change | Atom-steps/s before / after | Peak RSS MiB before / after |
|---|---:|---:|---:|---:|---:|
| mpasi4-fp32 | 246.523 | 246.556 | +0.013% | 2,076,886 / 2,076,610 | 1,182 / 1,183 |
| mpasi4-mixed | 236.059 | 235.976 | -0.035% | 2,168,953 / 2,169,714 | 1,185 / 1,185 |
| mpasi8-mixed | 1078.827 | 1078.780 | -0.004% | 3,796,717 / 3,796,881 | 2,046 / 2,049 |
| mpasto12-mixed | 3118.269 | 3118.068 | -0.006% | 2,770,768 / 2,770,946 | 3,557 / 3,558 |

Job 1012634 repeated the fp32 control with the stock runner and comparator
and passed (+0.009%). These results do not qualify a change on A100.
