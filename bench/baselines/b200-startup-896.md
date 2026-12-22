# CUDA startup on Baskerville B200 (#896)

15 December 2026. CUDA 13.3, Python 3.12, one B200 per process. The
baseline is 69398726. The candidate adds device preparation for large
linear products, mixed weights, the readout and hidden-basis checks,
validated per-pair grid hints and Cartesian references for fixed-cell
CUDA MD. No model approximation or tolerance change is involved.

## Complete NVE integrations

Each cell below is a median of 36 paired measurements. Speedup is
Symmetrix time divided by TurboMACE time, computed per case before
taking the median. A win means the measured time was lower.

| Scope | TurboMACE via ASE | Native TurboMACE vs Symmetrix via ASE |
|---|---:|---:|
| Constructor plus first integration | 3.801× (36/36) | 3.264× (36/36) |
| First integration after loading | 1.305× (36/36) | 1.453× (24/36) |
| Warm integration | 1.614× (36/36) | 1.877× (36/36) |
| Previous estimated overhead | 353.58 ms | 445.95 ms |
| New estimated overhead | 69.99 ms | 64.01 ms |
| Median warm time per step | 0.590 ms | 0.519 ms |
| Median warm atom-steps/s | 1,232,506 | 1,482,832 |

The matched driver comparison uses ASE 3.30.0 VelocityVerlet for both
calculators. Native TurboMACE uses its own NVE driver against the same
Symmetrix 0.3.1 public MACEFoundation calculator with ASE. Symmetrix
took 0.918 ms/step and 720,149 atom-steps/s warm, with 5.53 ms estimated
overhead. Constructor medians were 77.13 ms for the first TurboMACE
object, 1,146.44 ms for Symmetrix and 61.28 ms for the second TurboMACE
object, in that fixed order. These include reading different model
formats and are sensitive to filesystem stalls. Imports and CUDA context
initialisation precede both timers. The constructor-inclusive comparison
does not measure cold process launch.

The [driver matrix](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-896-drivers.csv) uses MP-0 medium and
MPA-0 in fp32, mixed and fp64. Each trajectory starts from the last
stored MD frame with matched initial velocities (seed 893 + atom count),
one femtosecond steps and no trajectory logging. Silicon and glass
(512 atoms at 300 K), molten Al (500 at 1,700 K) and CrMnFeCoNi
(500 at 700 K) run for 500 steps. Si 4,096 and 32,768 run for 160 steps
at 300 K. The first run includes driver construction, integration,
neighbour rebuilds, stalls, final output access and synchronisation.
Each arm has a separate model. Two processes vary arm order and run
four warm orders each. Overhead is mean first-run wall time minus median
warm wall time for the same number of steps. Prior results use the
matching input digests from the earlier #893 matrix on separate jobs.
Peak process RSS across all three arms was 4.88 GB. PyTorch's largest
reported allocation peak was 82.3 MB, excluding native CUDA allocations.

Silicon 512 and 4,096 were first in their respective processes. All 12
native first-run losses were on those two sizes. Their median native
overheads were 333 and 329 ms. The four later fixtures had medians
between 42 and 54 ms. The overall 50 ms goal is still open. In a
separate fresh 80-step MPA-0 mixed run (1015260), the first run took
482 ms versus 35 ms warm. Python profiling attributed 76 ms inclusive
to the first pair of bad-state checks. Other first-use costs included
reductions, finite checks and tensor indexing. These times overlap.

## Load plus first compute

Job 1015259 ran builds in ABBA BAAB order sequentially on one GPU
with a fresh Python process each time, prepopulated node-local kernel
cache and local weights. Each measured call returned energy, forces and
stress for the same moving Si 512 frame. The timer starts after imports
and CUDA initialisation. Values are median milliseconds across four
processes per build. Warm timing takes the median of the last 30 of
35 repeated calls in each process.

| Model | Precision | Previous load + call | New load + call | Previous warm | New warm |
|---|---|---:|---:|---:|---:|
| MP-0 | fp32 | 395.04 | 216.54 | 0.2778 | 0.2782 |
| MP-0 | mixed | 403.03 | 222.53 | 0.2652 | 0.2656 |
| MP-0 | fp64 | 391.58 | 195.44 | 0.4161 | 0.4151 |
| MPA-0 | fp32 | 530.96 | 279.85 | 0.2797 | 0.2796 |
| MPA-0 | mixed | 730.05 | 289.12 | 0.2769 | 0.2767 |
| MPA-0 | fp64 | 495.77 | 246.28 | 0.4351 | 0.4334 |

[All process timings](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-896-compute.csv) also include the
second model instance and the earlier concurrent jobs 1015252–57,
which had shared-node stalls of up to 2.23 s. The sequential study
is reported separately. Kernel cache hits still require model-specific
setup. In job 1015264 the first process with an empty cache compiled
six kernels for each model and precision, taking 1.50–1.91 s for load
and compute. The second process recorded six hits and zero compiles,
taking 196–288 ms. More aggressive
split compilation cost warm throughput and was left out. A 5,208-byte
grid entry on the five-element alloy reduced repeated search time from
19.2 to 8.8 ms including validation. A miss cost another 4–5 ms.
The stored values are interval counts only.

## Regression and accuracy checks

The [suite results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-896-suite.csv) contain 42 original
same-GPU comparisons and four exclusive-node checks. Each model ran
the host, graph and large-size tests. Median first-call time fell 47.36%.
Median warm wall time changed by −0.006%. The only shared-node result
above 3% was MP-0 fp32 BaTiO₃ at +3.16%. Its exclusive replay (1015263)
measured 6.3525 vs 6.3533 ms (+0.012%). Exclusive MPA-0 Si 512
replays (1015261) were within 0.17%. Maximum pre-validation process RSS
was 1.190 vs 1.151 GB and peak PyTorch allocation was 50.8 MB for both.
Shared-node results are indicative. Suite metadata is uncontrolled.
Before running `python -m bench.suite compare` we verified that the two
CUPTI include paths resolve to the same directory, checked that all
other cache settings match and normalised that path on a copy. Raw
reports are preserved.

All [300 comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-896-accuracy.csv) against stored
mace-torch 0.3.17 float64 outputs passed. Structures, coordinates and
cells were checked before comparison. Maximum absolute differences were

| Precision | Energy (eV/atom) | Force component (eV/Å) | Stress component (eV/Å³) |
|---|---:|---:|---:|
| fp32 | 1.29e-7 | 7.61e-6 | 8.98e-9 |
| mixed | 1.99e-7 | 4.68e-6 | 5.28e-8 |
| fp64 | 6.67e-10 | 8.49e-7 | 2.73e-9 |

Deterministic Si and eight-element alloy outputs were byte-identical
against 69398726 in all 12 model/precision/material combinations.
A separate 18-case deterministic MD study also matched final positions,
velocities, forces and energy with the Cartesian references enabled
and disabled. Near a skin boundary, rounding can change a rebuild
decision. Job 1015221 passed 447 targeted tests with four skips.
Job 1015262 passed 42 additional test invocations with four OpenMP
threads and interleaved spline coefficients requested. These include
repeated cases from the main test set.
