# SM86 backward convolution and atomic updates

On the RTX 3060, scheduling the mixed-precision receiver by channel
improved step time. Combining edge derivatives across warps reduced
the count of atomic updates but took longer. The engine keeps the
per-warp updates.

## Builds and method

17 December 2026, RTX 3060 12 GiB under WSL2. Use the same CUDA 12.3,
GCC 11 and [local build setup](sm86-forward-edges-2026-12-17.md).
The previous PR head `e53211a7446d7c5eca0de14014ff96d4b7b8444d` uses
the engine from `8744c772e9d61739f1e32ca58c1e6ce47c38232e`.
The mixed receiver revision is `8396350c7e6603aeba5c5a9ce6421ccafc84f19d`.
Workers checked the extension hashes. The shared desktop limits
timing precision. Repeat on an idle system before qualification.

| Build | cuda_conv.cu SHA-256 | Extension SHA-256 |
|---|---|---|
| Previous | `ed58618c18c92039f04b93826863ff9a3cb95dc90aa516d2459cefbc8d703b7a` | `cc83af73ecb36bdf1d5111dd43a43da4ed051d6a78788f29c2c745eea430b3ca` |
| Mixed receiver | `7282384f95701cda762ac44f2911a8f6c6cf762d055f96651a3b68b74f440cf0` | `7fd5495d0e7780ab34e216d5776e118539e30a87f2576a767aeec44f5b19a060` |
| Edge aggregation probe | `ad8b1a32fa300b6aef04230859dd177281c58b723445fb39ee91f17b192db0a3` | `3a11ec9a3c44f5d0173213e3d85707404125f5eb3867571e03977a3bc3581995` |
| Sender timing probe | `2ec3e42b1ae679afcee07c6c802b2ea7a6af85de14f7c16d41fb1d6c690bbfd7` | `2dd26892d75fa9e0a9542906e9f6ce203dac3d946074b71f480904b37f9b8cc1` |

Use the [saved trajectories](sm86-thermal-2026-12-17.md) for 13,824
silicon atoms with MPA-0 and 10,985 SrTiO₃ atoms with OMAt-0. Include
neighbour maintenance, energy, forces and stress in the ASE step.
Report median wall time over 32 moving frames after 30 warm-ups.
Receiver times are means over six separate profiled steps. Run
instrumented instruction counts separately with graph replay off.

## Where the atomic updates go

Use the [CUPTI method](sm86-receiver-reuse-2026-12-17.md) on frame 31,
summing active thread executions of SM86 `RED` instructions in
`conv_recv_ga_jit_ordered`. Four sites update the sender features,
one updates the 15 nonconstant harmonics and one updates the radius.
For these models each active edge contributes 512 sender and 64
edge updates. Grouping the edge terms can remove at most one ninth
of the receiver updates. Counts measure work, not time spent waiting.

| Previous fp32 case | Sender | Harmonics and radius | All receiver updates |
|---|---:|---:|---:|
| Quenched Si | 316,967,936 | 39,620,992 | 356,588,928 |
| SrTiO₃ 1,200 K | 421,875,712 | 52,734,464 | 474,610,176 |

In local builds based on the previous revision, stage one 16-value
partial per warp per edge in shared memory and synchronize before
the block combines them. With 64 threads there are two channel
blocks per edge and each still needs an atomic update. With 128
threads one block owns the edge and adds directly to the existing
gradient. The sender still uses atomics in both cases. Counts on
the same SrTiO₃ frame confirmed both reductions with zero dropped
records.

| SrTiO₃ 1,200 K, fp32 | Receiver updates | Receiver ms | Step ms |
|---|---:|---:|---:|
| 64 threads, per warp | 474,610,176 | 28.98 | 67.289 |
| 64 threads, combined | 448,242,944 | 41.10 | 80.504 |
| 128 threads, per warp | 474,610,176 | 31.26 | 69.696 |
| 128 threads, combined | 421,875,712 | 50.46 | 88.797 |

The per-warp counts follow from the original four warps per edge.
A second 64-thread control measured 66.586 ms. The extra shared
memory, barrier and final write pass together cost more than the
savings here. The production silicon receiver has only one warp per
block, so it has no second warp to combine with. In the separate
sender probe, issuing each sender block's atomics after its last
contributing path changed the quenched Si receiver from 22.53 to
23.09 ms and the hot SrTiO₃ receiver from 28.25 to 28.86 ms.
Neither experiment is enabled.

## Mixed-precision ASE results

The default mixed forward pass reads compact coefficients. The atomic
receiver reads fp32 coefficients, so it can use the fp32 edge split
and channel grouping without changing its inputs. The 32-channel
single-species schedule and 64-channel three-species schedule apply to
the existing SM86 graph ranges. Set `TM_MX_H16=2` explicitly in a fresh
process to keep the compact forward path with the previous receiver.

Both builds ran with default mixed precision in separate processes
in the order below. The columns show previous → mixed receiver. Peak
host RSS includes profiling and earlier cases in that process.

| Case | Wall ms | Time saved | Atom-steps/s | Receiver ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| Quenched Si | 89.089 → 78.064 | 12.4% | 155,170 → 177,086 | 44.93 → 33.50 | 1,147 → 1,148 |
| Crystalline Si | 71.440 → 55.867 | 21.8% | 193,505 → 247,446 | 34.66 → 18.82 | 1,167 → 1,167 |
| SrTiO₃ 300 K | 88.208 → 66.953 | 24.1% | 124,535 → 164,069 | 44.69 → 23.58 | 1,435 → 1,435 |
| SrTiO₃ 1,200 K | 103.765 → 78.919 | 23.9% | 105,864 → 139,194 | 54.57 → 27.16 | 1,435 → 1,435 |

On timed frames 1, 16 and 32, total energies matched exactly. The
largest absolute force and stress differences from the previous mixed
build were below 9.20e-7 eV/Å and 3.42e-10 eV/Å³. The existing OMAt
stored spline error warning persisted at 1.37e-7 against a 1e-7 target.
These checks measure consistency between builds. The focused CUDA and
HIP transpilation run passed 27 tests, including mixed graph replay,
overrides, both species counts and the list-order fallback.

Frame 31 of quenched Si and hot SrTiO₃ had the same mixed receiver
atomic counts before and after, respectively 356,588,928 and
474,610,176. CUPTI dropped no records. Active thread executions of
global loads (`LDG`) rose from 1,198,576,216 to 1,449,969,024 and
from 1,556,014,116 to 1,777,426,272 respectively. Instruction counts
do not measure DRAM traffic. The gain is in the schedule. These
measurements cannot isolate latency due to atomic contention.

## Larger mixed-precision cells

Use the [small-displacement protocol](sm86-forward-edges-2026-12-17.md)
with the same two builds and default mixed precision. Each process ran
SrTiO₃ then Si. The final-frame energy matched exactly in both cases,
with maximum absolute force and stress differences below 9.79e-7 eV/Å
and 1.39e-10 eV/Å³. These are different trajectories from the thermal
cases, so the difference in speedup cannot be attributed to size alone.

| Case | Wall ms | Time saved | Atom-steps/s | Receiver ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| SrTiO₃ 40,000 | 222.545 → 196.227 | 11.8% | 179,739 → 203,846 | 103.98 → 76.43 | 1,258 → 1,270 |
| Si 64,000 | 260.922 → 229.672 | 12.0% | 245,284 → 278,658 | 120.69 → 89.48 | 1,431 → 1,445 |

## Resident comparisons

Use the [thermal fixture hook](sm86-thermal-2026-12-17.md) on frame
31 with a 6.5 Å list, resident inputs and a cached graph. For mixed
precision only, the local copy of the suite also accepted `mixed`
in the precision list and applied the fp32 repeat tolerances.
Use one thread, fresh workers, alternating build order, 32 warm-ups
and three samples of 30 calls. Check both sets of reports with the
unmodified `python -m bench.suite compare`. A positive delta means a
slower step. RSS covers the worker lifetime. Torch peak allocation
excludes native CUDA workspace.

| Case | Precision | Wall ms | Delta | Atom-steps/s | Peak RSS MiB | Peak Torch MiB |
|---|---|---:|---:|---:|---:|---:|
| Quenched Si | mixed | 90.188 → 78.247 | -13.2% | 153,280 → 176,671 | 4,263 → 4,266 | 25.03 → 25.03 |
| Quenched Si | fp32 | 55.119 → 55.214 | 0.2% | 250,804 → 250,372 | 4,202 → 4,202 | 25.03 → 25.03 |
| Crystalline Si | mixed | 70.845 → 55.082 | -22.2% | 195,129 → 250,969 | 4,248 → 4,249 | 22.1 → 22.1 |
| SrTiO₃ 300 K | mixed | 87.343 → 66.914 | -23.4% | 125,768 → 164,165 | 4,372 → 4,373 | 34.01 → 34.01 |
| SrTiO₃ 1,200 K | mixed | 104.115 → 78.303 | -24.8% | 105,508 → 140,287 | 4,371 → 4,374 | 33.6 → 33.6 |
| SrTiO₃ 1,200 K | fp32 | 66.607 → 66.419 | -0.3% | 164,924 → 165,389 | 4,372 → 4,376 | 33.6 → 33.6 |

All six cases passed the 3% comparison. No A100 or B200 was tested.

## Host memory check

Repeat the four fp32 ASE cases on the previous PR build in three
fresh processes, using a new empty `TM_KERNEL_CACHE` directory and then
reusing it twice. Measure the process high-water mark with
`getrusage(RUSAGE_SELF).ru_maxrss`. Each row includes earlier stages
of the same process.

| Peak RSS, MiB | Empty cache | Warm 1 | Warm 2 |
|---|---:|---:|---:|
| Si model loaded | 833.4 | 833.5 | 833.6 |
| First Si step | 1,171.0 | 992.7 | 982.9 |
| After Si profiling | 1,272.3 | 1,115.8 | 1,106.1 |
| End of all four cases | 1,541.4 | 1,385.1 | 1,375.9 |

The first cold step peaked 178–188 MiB above the warm runs. The
previously observed 62 MiB gap is smaller than this effect. The
original cache states were not recorded, so the cause of that gap
remains uncertain. Compare warm-cache processes separately from
cold starts and exclude profiler setup when measuring inference RSS.
