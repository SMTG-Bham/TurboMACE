# Automatic CUDA neighbour-list reuse for compute(atoms)

On 15 December 2026, the proposed #880 default cut warm wall time by
40.42% at the median compared with explicit zero on gently moving inputs.
Against the public Symmetrix 0.3.1 evaluator it won 29 of 30 pairs and
saved 9.43% at the median. The exception was MPA-0 mixed on 64 silicon
atoms at 175.00 versus 168.34 µs. The MPA-0 fp32 win there was just 0.28%.
These are measurements on shared B200 nodes at Baskerville.

## What the default does

The first eligible structure uses a fresh list. A similar next input
can build a padded list. Sampling only guides admission and padding.
Reuse requires a full position check plus the cell, atomic numbers and
periodic flags. Each step recomputes all requested physical outputs.
The automatic list is separate from the user's positive skin. Use
`model.compute(atoms, skin=0)` for unrelated structures or to disable
the automatic list. The independent crystal optimisation takes priority.

The measured scope is SM100, MP-0 medium and MPA-0, one ASE structure,
forces and stress. The native comparison excludes model loading and
initialisation. All 7,680 timed default evaluations reused the list.
The sequence controls below include builds and changes in topology.

[Native results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-skin-880-native.csv) · [Full sequences](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-skin-880-controls.csv) · [Small-system repeats](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-skin-880-recheck.csv) · [Si 32768 repeat](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-skin-880-jump.csv) · [Regression suite](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-auto-skin-880-suite.csv)

## Engine and end-to-end regression checks

The comparison used the Python sources from 4a3a4f33 and this change
with the same native build. Jobs 1014221–1014224 ran 30 graph comparisons.
The largest slowdown was 0.20%. Jobs 1014235–1014236 ran 18 end-to-end
comparisons on fixed rattled Si 512, Si 4096 and SrTiO₃ 8640. The suite
passes a one-element list, so this exercises the unchanged batch path.
The median wall time change was -0.29%, ranging from -7.96% to +1.12%.
The native benchmark and sequence controls pass a single Atoms object.
The CSV includes per-arm wall time, atom-steps/s, peak process RSS,
peak PyTorch allocation and device memory after timing. Device snapshots
include other processes and the PyTorch peak excludes native allocations.
These shared runs have `controlled=false`. An idle exclusive node would
be needed for a controlled release gate.

A separate TM_PROFILE run on mixed MPA-0 Si 4096 with a changing coordinate
recorded 38 hits in 40 calls (job 1014227). The targeted CUDA and neighbour
tests passed 222 with two SM80 skips (1014225). All 18 new tests also
passed separately under TM_DETERMINISTIC=0 (1014226).

## Limits on unrelated and fast-moving inputs

Screening unrelated inputs adds overhead even when the list is never
used. Of 180 sequence pairs, 21 ran over 3% slower in total time and
three exceeded 3% by median call time. All three median misses cleared on
independent repeats. Among 108 repeated small cases four exceeded 3% in
total time, none in both rounds. The remaining targeted large Si jump
repeat (1014237) ran 1.021× faster overall and 1.059× by median call time.
Individual outliers remain in the original results. Users processing
unrelated structures can skip screening with explicit zero.


## Direct single-structure comparison

Baskerville, 15 December 2026. Paired jobs 1014203–1014214. One B200 per job on shared nodes. For each
case, three arms ran in the same process. The candidate used plain
`compute(atoms)` with the skin argument omitted. The control used
`compute(atoms, skin=0)`, forcing a fresh neighbour search. Each used a
separate TurboMACE instance prewarmed on a different geometry. The third arm called the
public Symmetrix 0.3.1 MACEFoundation evaluator directly. No ASE calculator
or user-prepared graph was used.

## Warm results over five sizes, two models and three precisions

- Candidate versus Symmetrix won 29/30, median saving 9.43%.
- Candidate versus fresh search won 30/30, median saving 40.42%.
- Fresh search versus Symmetrix won 0/30, median saving -49.25%.
- Candidate won all four timing blocks against Symmetrix for 28/30 cases.

Automatic reuse covered every timed call in 30/30 cases.
A padded list was present after the first call in 0/30 cases.
The per-block changes in the internal reuse counter were read outside
the timed sections. Logs preserve the observations before and after both
blocks, including the selected skin width in Å.

Positive values below give percent of Symmetrix time saved by the candidate.

| Model | Precision | Si 64 | Si 512 | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 6.61 | 9.48 | 12.34 | 8.18 | 11.45 |
| MP-0 | mixed | 2.81 | 12.04 | 6.94 | 13.02 | 12.77 |
| MP-0 | fp64 | 11.06 | 11.48 | 8.23 | 9.66 | 10.06 |
| MPA-0 | fp32 | 0.28 | 6.78 | 9.81 | 6.63 | 10.30 |
| MPA-0 | mixed | -3.95 | 11.44 | 5.02 | 10.86 | 11.04 |
| MPA-0 | fp64 | 5.88 | 9.39 | 6.59 | 7.55 | 8.52 |

## First calls

Median first-call microseconds over six model and precision pairs.
Each model instance receives the reference geometry after three untimed
calls on a different size of the same material. Loading and exports are
excluded. The first call on the new size can include shape-specific setup.
Each row uses both initial observations per case, reversing first and
last method between jobs. Initial calls remain sensitive to allocation
and timing order even after prewarming.

| Atoms | Default | Symmetrix | Explicit zero |
|---:|---:|---:|---:|
| 64 | 1059.6 | 1083.2 | 1061.1 |
| 512 | 2703.6 | 4742.8 | 2719.6 |
| 4096 | 7011.6 | 26098.6 | 7166.4 |
| 32768 | 42364.1 | 187485.7 | 48600.1 |
| 20480 | 15297.2 | 183565.6 | 15162.2 |

## Numerical checks

Maximum absolute component differences versus the explicit-zero control.
Every frame was compared, including the initial reference, outside warm
timings. This includes 131 frames through 512 atoms and 71 above. Stress
uses the evaluator's virial sign and component order converted to a
3 by 3 tensor and divided by volume. The public TurboMACE call returns
stress directly. Shape, finiteness and nonconstant forces are checked.

| Method | Precision | eV/atom | eV/Å | eV/Å³ |
|---|---|---:|---:|---:|
| default | fp32 | 9.79814e-08 | 1.07375e-06 | 5.20998e-09 |
| default | mixed | 4.4893e-08 | 1.04214e-06 | 5.34557e-09 |
| default | fp64 | 2.84217e-15 | 2.69229e-15 | 2.77556e-17 |
| sym | fp32 | 2.34457e-07 | 8.70422e-06 | 4.14854e-08 |
| sym | mixed | 1.7359e-07 | 8.61472e-06 | 6.97105e-08 |
| sym | fp64 | 9.18695e-10 | 1.69113e-06 | 5.1028e-09 |

## Protocol

The fixtures are the same as the 30-case b200-paths-877 native suite.
Cubic diamond Si at 5.43 Å and cubic BaTiO₃ at 3.905 Å have a 0.02 Å
rattle with seed 0. From that reference, independently move each coordinate
by up to 0.003 Å with NumPy seed 29. The cell stays fixed. All methods
use the same frames and return host energy, forces and stress or virial.

After the initial observation, each method receives 30 warmups followed
by 100 measured calls for 64 and 512 atoms or 40 for larger cases. Repeat
in reverse method order. Host timers include the calls and omit building
input frames. In each of two jobs take the mean of both block medians.
Average that time over the two jobs for each arm and derive paired
savings before taking medians over cases. Warm timings cover short bounded
motions. Different displacements, chemistry or cell changes can affect reuse.

The native CSV reports per-case means over both jobs for all three methods,
with paired differences and counts of blocks won. The relative savings are computed from the mean timings. Each
error and memory field reports the worse of the two observations. The
combined hit counts sum those in both jobs. Jobs with odd IDs started with default in the first block. Jobs with even
IDs started with explicit zero. Both jobs reversed the order for the
second block. Symmetrix ran in the middle in all blocks. The raw archive includes separate.csv for individual orders and jobs.

The CSV records microseconds, atom-steps/s and memory in bytes. Process peak
RSS and current device usage cover all engines. The PyTorch peak during the
case omits direct native allocations. Logs include all raw warm timings,
initial observations, output discrepancies, GPU identities and input hashes.

## Timing order and first calls

For the new Si 32,768 geometry, the first TurboMACE method can pay
substantial setup costs shared by both TurboMACE instances. Median first
calls in milliseconds over all six model and precision pairs are below.
The apparent initial difference between the two TurboMACE methods
changes sign with the order. This comparison does not isolate the
incremental overhead of the automatic list policy.

| Initial method | Default | Symmetrix | Explicit zero |
|---|---:|---:|---:|
| Default | 68.479 | 187.209 | 17.046 |
| Explicit zero | 16.987 | 187.516 | 73.369 |

## Whole-sequence controls

The ratio is total explicit skin=0 time divided by total default time for the same sequence. Above 1 favors the default. These are end-to-end synchronous CUDA model.compute(atoms) calls for energy, force and stress with separate model instances, on a shared NVIDIA B200 node for each model and precision. MP-0 medium and MPA-0 each ran fp32, mixed and fp64. The default and explicit control within a pair shared a GPU. Shared-node measurements are exploratory.

Each row includes two successive 72-frame trials with opposite call orders and distinct recorded seeds. Ratios include all calls, reference setup, rebuilds, and automatic policy checks. Both models warm on 30 unrelated explicit zero-skin calls per size. Only the first default frame of each process pays any lazy imports. No cache clearing between sequences. Frame creation, output copying for validation and post-call cache inspection excluded. The output snapshot of every measured call is shape and finiteness checked and compared with its full-control counterpart. RSS is the process high-water mark including saved outputs. GPU bytes are a device usage snapshot after each pair of trajectories.

## Median speedup across six model and precision pairs

| Motion | Si64 | Si512 | Si4096 | Si32768 | BaTiO3 20480 |
|---|---:|---:|---:|---:|---:|
|shuffle|0.979|0.989|0.985|1.032|0.989|
|drift|2.213|1.885|1.441|1.225|1.493|
|large|0.966|0.978|0.991|1.002|0.999|
|cell|3.542|2.375|1.434|1.020|1.053|
|jump|1.958|1.537|1.310|1.212|1.307|
|quiet|3.657|3.020|1.758|1.394|1.585|

The starting structures have a fixed 0.03 Å Gaussian rattle. Shuffle permutes atoms independently and adds 0.02 Å Gaussian noise at each frame. Drift adds independent isotropic steps of length 0.01 Å per atom. Large uses fresh 0.12 Å Gaussian perturbations around the common initial frame. Cell oscillates in isotropic strain up to 2.5% and shear up to 1.3% with 0.001 Å of independent motion. Jump shuffles every 18th frame with drift in between. Quiet uses fresh 0.001 Å Gaussian noise. All noise scales are per Cartesian component. These stress tests are synthetic.

## Drift costs

Medians of six pair-level measurements. Counts cover 144 calls. Fresh is an unpadded search, promotion enters the automatic skin list, rebuild replaces a live padded list, and reuse keeps its graph version. Rebuild share is the fraction of total wall time spent in whole calls that replaced the padded list. The first two columns time the first and second calls of each trajectory, whether promoted or not.

| Case | First µs | Second µs | Rebuild µs | Reuse µs | Fresh | Promote | Rebuild | Reuse | Rebuild share % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|si64|881.2|1614.4|839.6|185.7|2.0|2.0|26.0|114.0|43.1|
|si512|1091.2|843.8|1137.7|307.2|1.0|1.0|19.0|123.0|33.2|
|si4096|2812.4|2426.5|2871.0|1334.3|1.0|1.0|21.0|121.0|24.1|
|si32768|16922.4|14892.9|13524.8|9660.3|1.0|1.0|21.0|121.0|27.2|
|bto20480|16103.2|13634.1|11855.9|8349.4|1.0|1.0|22.0|120.0|25.4|

## Error audit

Max absolute differences across 25,920 timed calls, then a separate 432-call in-place mutation test. Every stress component is checked. The latter edits one atom outside the probe, periodic flags, the cell, site ordering, species on BaTiO3 and output flags including node energies. Errors are against skin=0 in the same precision.

| Precision | Scope | Energy eV/atom | Forces eV/Å | Stress eV/Å³ | Node eV |
|---|---|---:|---:|---:|---:|
|fp32|sequences|1.21e-07|1.18e-05|6.06e-09|—|
|fp32|mutation|8.65e-09|9.76e-06|6.65e-10|0|
|mixed|sequences|5.22e-08|8.01e-06|5.65e-09|—|
|mixed|mutation|4.14e-09|9.21e-06|5.71e-10|0|
|fp64|sequences|2.84e-15|2.84e-14|2.78e-17|—|
|fp64|mutation|1.42e-15|2.84e-14|5.55e-17|0|

## Cases with default wall time above 103% of explicit zero

The count uses total wall time. The median-call comparison helps separate first-call overhead and outliers. The second column is the number of the 30 cases per motion pattern where the default was more than 3% slower overall.

| Motion | Total time | Median call | Both rounds individually |
|---|---:|---:|---:|
|shuffle|8|0|2|
|drift|1|0|0|
|large|7|2|2|
|cell|3|0|1|
|jump|2|1|0|
|quiet|0|0|0|

## First-call check

Median first-frame times and warm median of per-call default divided by explicit zero, grouped over the six model and precision combinations. Warm excludes only the first frame of the first round per case. Only Si64 shuffle starts with no prior default invocation. Here a warm ratio above 1 means default takes longer.

| Case | Motion | First default µs | First explicit zero µs | Warm ratio |
|---|---|---:|---:|---:|
|si64|shuffle|986.9|795.0|1.0159|
|si64|large|928.4|800.8|1.0199|
|si512|shuffle|943.7|1020.3|1.0145|
|si512|large|1094.0|1039.5|1.0178|
|si4096|shuffle|2765.9|2202.2|1.0074|
|si4096|large|2393.7|2111.8|1.0076|
|si32768|shuffle|12934.5|13021.0|1.0013|
|si32768|large|16086.5|15856.3|0.9987|
|bto20480|shuffle|12618.6|11365.5|1.0020|
|bto20480|large|14838.5|11886.1|1.0008|

## Independent smaller-system repeats

Original jobs had isolated delays up to 858.0 ms. Timing alone does not establish their cause. The original statistics include all delays. A separate run of every Si64, Si512 and Si4096 pair excluded the three nodes originally used. Seeds, warmup, guards and ordering match. See the small-system repeat CSV.

| Motion | Si64 | Si512 | Si4096 |
|---|---:|---:|---:|
|shuffle|0.982|0.985|0.992|
|drift|2.162|2.015|1.428|
|large|0.984|0.985|0.993|
|cell|3.542|2.379|1.154|
|jump|1.953|1.601|1.335|
|quiet|3.660|3.033|1.690|

## Initialization

PyTorch is imported before model construction in this test. The candidate can therefore import its admission policy at model load. Model load and the explicit zero-skin warmup are outside compute timings. This does not measure first process startup.

## Median-call sensitivity check

For each model and precision, divide the median zero call by the median default call across all measured frames. The table gives the median of the six resulting ratios. This measure can hide periodic rebuild costs. Use the total wall-time table for projected throughput.

| Motion | Si64 | Si512 | Si4096 | Si32768 | BaTiO3 20480 |
|---|---:|---:|---:|---:|---:|
|shuffle|0.984|0.986|0.993|0.999|0.998|
|drift|3.892|2.865|1.608|1.311|1.362|
|large|0.981|0.982|0.992|1.001|0.999|
|cell|4.054|3.300|1.037|1.003|1.037|
|jump|3.334|2.320|1.592|1.234|1.220|
|quiet|3.742|3.184|1.677|1.351|1.396|

The auto arm had 48 of 25,920 calls longer than 100 ms.

The zero arm had 60 of 25,920 calls longer than 100 ms.
