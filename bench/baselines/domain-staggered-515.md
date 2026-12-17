# Load balancing across two split axes

Baskerville job 1020387, exclusive node ncr-gpu16, four NVIDIA B200 GPUs,
17 December 2026. The implementation is 553bee9f. The benchmark at
33fea741 adds the NVE and fp32 checks. Both use the same native library
built at b6dea549, with MP-0 medium export SHA-256
`da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2`.

Run the following on an idle node, with one NCCL rank per GPU.

```sh
for opt in "--steps 256" "--precision fp32" "--steps 256"; do
    torchrun --standalone --nproc-per-node=4 -m bench.domain_staggered mp0_medium.tmace $opt
done
```

The control uses ordinary edge-weighted cuts. The candidate requests
staggered cuts, also edge-weighted, in the same process. Both use a
2 × 2 × 1 grid, a 0.4 Å skin and identical structures. Compare a perfect
silicon crystal, the same crystal retaining 30% of sites in two opposite
quadrants, and a cylindrical cavity. These are synthetic scaling tests.

For each shape the order is control, candidate, candidate, control.
Each static energy, force and stress result uses the median of five
synchronised blocks of 32 calls after five warmups, taking the slowest
rank per block. Report the median per mode across both fp64 runs (four
measurements) or the single fp32 run (two measurements). Setup is excluded
from these warm calls. In fp64 the extra median repartitioning time was
0.65 ms for diagonal variation and 0.45 ms for the cavity.

| Silicon geometry | Atoms | Max/mean edges | fp64 ms | fp32 ms |
|---|---:|---:|---:|---:|
| Uniform | 32,768 | 1.000 → 1.000 | 9.178 → 8.915 | 5.571 → 5.511 |
| Diagonal variation | 21,390 | 1.753 → 1.036 | 8.174 → 6.091 | 3.859 → 3.512 |
| Cavity | 24,672 | 1.249 → 1.054 | 7.935 → 7.646 | 3.989 → 4.017 |

The uniform case selects the same partition either way. Its timing spread
gives context for the small effects. In particular, fp32 cavity time rose
by 0.70%. The diagonal case saved 25.48% in fp64 and 8.99% in fp32.

## Complete trajectories

Each NVE arm starts from the same positions and seeded velocities at 300 K.
The timed section starts before the initial redistribution and ends after
256 steps at 0.5 fs. It includes list rebuilds, migration and integration.
The median includes both evaluation orders in both fp64 runs.

| Geometry | ms/step | Million atom-steps/s | Time saved |
|---|---:|---:|---:|
| Uniform | 10.156 → 9.972 | 3.227 → 3.286 | 1.81% |
| Diagonal variation | 9.887 → 7.906 | 2.163 → 2.705 | 20.03% |
| Cavity | 9.455 → 8.993 | 2.610 → 2.744 | 4.88% |

The largest device memory sample was 6,208 MiB on one GPU (100 ms sampling
over the entire job). The highest per-rank Torch allocation recorded in the
static loops was 315 MiB. This excludes the engine's own allocations.
Sampling can miss short peaks. These figures do not establish a memory saving.

Against the initial uniform decomposition, maximum absolute changes across
all static calls were as follows.

| Precision | Energy (eV/atom) | Force component (eV/Å) | Stress component (eV/Å³) |
|---|---:|---:|---:|
| fp64 | 6.81e-16 | 1.28e-15 | 1.74e-18 |
| fp32 | 5.22e-9 | 7.27e-7 | 5.72e-10 |

After each fp64 trajectory the maximum difference in concatenated unwrapped
positions and velocities in ASE units was below 7.2e-14. Every atom ID
appeared once. Job 1020333 passed 82 CPU checks including periodic halo
coverage, changed cells and checkpoint redistribution. The existing
distributed load balance regression passed on two GPUs in job 1020360.

The earlier fp32 probe (1020359) applied the fp64 force check of 1e-9
even to ordinary slab rebalancing and stopped before comparing the two
partitions. The current benchmark reports absolute differences for both
modes and tests precision-specific limits. No engine tolerances changed.

Keep staggered cuts opt-in. A poor choice of axes can increase halo traffic.
The extra histogram and redistribution must pay for themselves over the
remaining steps. These single-node measurements do not establish multi-node
performance or speedups for independent inference calls.

## Automatic selection

Commit `a74ec0e9` adds the automatic policy to requested load balancing.
The earlier manual results above used the same partition geometry on the
diagonal case. They exclude the cost of choosing between geometries.

Start from shared cuts. On CUDA with four ranks, two split axes, at least
16,384 atoms and peak edge count at least 1.2 times the mean, compare both
orientations with the shared option. Count the target work, incoming ghost
rows including periodic images and atoms to migrate before moving any data.
A candidate needs over 10% less peak work and over 10% lower combined cost.
The estimate weights an incoming ghost as half an average owned row and
amortises migration over 16 calls. Neither factor is a fitted latency.
The cost gate can decline a useful move. For instance, on the cavity it
retains shared planes even though the earlier manual fp64 trajectory saved
4.88%. Initial selection has no measured timing reference. For a later switch
in balanced MD, a measured rise above 3% in the slowest mean engine time
(including halo waits, at least eight calls per interval) disables further
automatic trials and requests shared cuts at the next balance check.

Baskerville job 1021058 passed 89 focused CPU tests. These include
reconstruction from cut rows in both orders, exact ownership of boundary
atoms, skewed periodic cells and a forced slowdown on just one rank.
Job 1021081 independently reproduced the selector's choices on the three
benchmark geometries with a periodic CPU neighbour search at 6.4 Å.

Job 1021097 ran the same four ranks with Gloo on a single B200 for accuracy
only. It checked one warm call per configuration and eight MD steps in fp64.
With the diagonal structure the automatic partition reduced the peak/mean
edge count from 1.753 to 1.036. Relative to the initial uniform partition
its maximum force component differences were 1.14e-15 eV/Å in fp64 and
7.27e-7 eV/Å in fp32. A pre-existing sampled fp32 spline warning reported
1.1e-7 against a requested 1e-7. Compared with shared cuts, the maximum
difference in final positions and velocities in ASE units was 7.11e-15.
Uniform and cavity runs retained shared planes. The single-device Gloo
check provides no estimate of multi-GPU throughput.

### Exclusive four-GPU check

Job 1021061 on ncr-gpu16, 17 December 2026, completed with exit code
zero. Four B200s ran the benchmark at `a74ec0e9` with the unchanged
native engine from `b6dea549`. The order was fp64 with 256 NVE steps,
fp32 static, then fp64 with 256 NVE steps. Pass `--auto` to the command
above to compare automatic selection with shared cuts.

The supplied log excerpt covers the final fp64 run in full. The table
takes the median of the two timings per mode in that run (shared, auto,
auto, shared). The NVE timer includes redistribution. Warm calls exclude
setup. These figures do not pool both fp64 runs.

| Silicon geometry | Selected staggered cuts | Warm ms/call | NVE ms/step | NVE time saved | Million atom-steps/s |
|---|---|---:|---:|---:|---:|
| Uniform, 32,768 | No | 9.009 → 8.877 | 10.190 → 10.018 | 1.69% | 3.217 → 3.271 |
| Diagonal variation, 21,390 | Yes | 7.997 → 5.919 | 9.870 → 7.921 | 19.75% | 2.167 → 2.701 |
| Cavity, 24,672 | No | 7.925 → 7.923 | 9.449 → 9.452 | −0.03% | 2.611 → 2.610 |

Only the diagonal case changed geometry. Its 25.98% warm saving came
with setup increasing from 6.82 to 8.88 ms and peak Torch allocation
changing from 257.46 to 256.82 MiB. The maximum-to-mean edge ratio fell
from 1.753 to 1.036. The maximum absolute force-component difference
against the initial partition was 1.14e-15 eV/Å. Both schedules rebuilt
23 times and ended with the same printed total energy. The largest
change across positions and velocities was 5.69e-14 in ASE units.
The uniform and cavity timings compare the same partition, so their
small differences do not establish an improvement.
