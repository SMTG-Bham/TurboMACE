# Performance

## Typical speed

These runs used one A100-SXM4-80GB and a 40,000-atom SrTiO₃ cell with MACE-OMAT-0 medium in fp32. Each evaluation requested energy, forces and stress. The LAMMPS row includes integration and neighbour-list updates over 100 steps.

| Timed workload | TurboMACE (atom-steps/s) | Comparator | Speed ratio | Measured | TurboMACE commit |
| --- | ---: | --- | ---: | --- | --- |
| Prepared graph | 547,000 | mace-torch + cuEquivariance 0.13 | 5.97× | 30 November to 2 December 2026, 21 rounds | `572d2feb` |
| Whole call including neighbours | 508,000 | Symmetrix-XL 0.2.0 through ASE | 2.03× | 2 December 2026, 3 rounds | `5630f7a5` |
| LAMMPS MD loop | 507,000 | Symmetrix-XL 0.2.0 in LAMMPS | 1.94× | 3 December 2026, 3 rounds | `4e37a1b2` with the fix from [#690](https://github.com/SMTG-Bham/TurboMACE/pull/690) |

Later CUDA changes are not included in these rates. The [comparison on RTX 3060, A100 and B200](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-workloads.md) of 19 December 2026 covers MPA-0 and Symmetrix 0.3.1 at commit `c21894d1`.

The {download}`figure provenance record <_static/paper/PROVENANCE.txt>` identifies the paper figures, benchmark inputs and plotting script.

![Prepared-graph throughput on one A100 by size and precision](_static/paper/throughput.svg)

For the [B200 paired convolution comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-medium-pair.md),
time resident graphs on both sides of six and 24 atoms per SM. Include
[single cells and batches around the lower boundary](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-pair-crossover.md).
Warm up until GPU clocks stabilise. Short runs after idle periods can include frequency changes.

When comparing wide fp64 layers across GPUs, check `TM_DEBUG=1` in a
separate run. A message about the shared bytes required by a forward split
means the timed layer uses one warp per channel group on that device.

## Timing a calibrated calculator

This section covers the ASE search. For native `compute` calls on a small
periodic structure, see [`model.autotune(atoms)`](guide/compute.md).

[Calibration](guide/interfaces.md#tune-a-cuda-calculator) measures wall time
through synchronous ASE calls on one fixed structure. The `timings_ms` field
gives medians for completed screens after warm-up. `screen_calls` gives
the number of calls behind each median. The default always runs 32 calls.
A challenger finishes after 16 calls if its median differs by more than
3% from the fastest completed median in either direction. This is a
heuristic. Timing noise can change which challenger reaches confirmation.

Closer races reuse the first 16 calls and continue up to 32. If 17 calls
are slower than the leader, both middle values must be slower too.
The search skips any remaining calls and records the count in
`pruned_calls`. Each confirmation still uses 32 fresh calls per schedule.

The fastest alternative must save at least 1.5% to qualify for a fresh
comparison. This time the candidate runs first. A saving of at least 2%
in screening and 3% in confirmation is sufficient.

A smaller win can require another comparison with the default running first.
If both savings are below 2%, the median can no longer reach 2%, so
the search stops and keeps the default.
Both confirmations must save at least 1%, and the median percentage saved
over all three comparisons must reach 2%. The `confirmation_ms` list holds
the completed comparisons. A cache hit has no timing samples.

The `seconds` field includes setup and cache access. Measure the first
cache hit in a new process separately from
subsequent hits, which can reuse the native library digest.
When a shorter list is available, `inner` has its own timings and
`cached` flag. The top-level `cached` flag requires a hit for every list.

Compare the selected schedule against a separately loaded model on the same
moving frames. Include list rebuilds. Divide calibration time by the observed
time saved per step to estimate the number of steps needed to break even.
For short runs or frequent changes in size, the default can be cheaper overall.

## Measuring CUDA host preparation

Set `TM_TABLE_DEVICE=0` and time the first call and each extension of the element set. The fp32 host builder retains one upload-ready coefficient array for reuse. Measure host RSS and peak VRAM separately.

Time the first call with the element set you will use. CUDA stops a cubic search that cannot
fit the table budget and tries [B-spline tables](accuracy.md#b-spline-tables)
([measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/bspline-tables-2026-12-30.md)), then
quintic tables ([search measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-quintic-search.md)).
A100 and B200 validate the hidden basis on the GPU ([A100 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-sm80-splines.md)).
With quintic tables, time energy-only calls separately. Passing `forces=False, stress=False`
skips the derivatives ([evaluation measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-quintic-evaluation.md)).

## Timing the SM100 mixed projection

Compare defaults with `TM_SM100_MIXED_PROJECTION=0` in fresh processes.
Use identical input frames, test both sides of 1,024 atoms and include
a single-species control. Confirm execution separately with `TM_DEBUG=1`.
Use synchronized wall time with debug output disabled for timing.

## Moving structures on CUDA

For an eligible SM80 graph replacement, the host submits the current
evaluation before it records the next graph. The current call runs once.
Measure the first capture, subsequent replacements and replay hits separately.
Use `TM_GRAPH_OVERLAP=0` as the serial control in a fresh process.

For fp32 on an A100, compare the default and `TM_LIN_TC=0` in separate
processes. On other SM80 cards do so for density models. Check the number of
padded edges per atom on rebuilds there, and use a separate `TM_DEBUG=1` run
to confirm `SM80 compensated density` in both passes. Profiling changes graph
replay.

On eligible 16–128 atom fp32 and mixed resident graphs, embedding can upload the pinned coordinates before geometry runs. The first list build and calls with device positions use different transfer paths.

For short force and stress calls, record the edge count as well as the atom count. Above 4,096 edges the independent force rows no longer apply. A larger skin can change both the list length and the reduction method.

Report preparation, warm calls and whole trajectories separately. A
small first projection can need up to 32 MiB of extra coefficients.
Include a change of element and a return to the original one when timing
the table build. Record which elements the model has already prepared.
They can affect the spline grid and the time to evaluate the same geometry.

On B200, measure fresh and cached builds of three-element MPA-0 fp64
systems separately. The six-pair grid search can reuse validated interval
counts. Keep the kernel cache warm when isolating the table cost.

Measure the resident native graph separately from `compute(atoms)`
and ASE. For trajectories, include neighbour rebuilds and synchronisation
stalls. The [moving-structure report](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-round44-929.md)
gives the protocol and separates the two checkpoints.

When timing MPA-0 in mixed precision, record the number of systems in
each call. At 2,048 atoms, a single system can switch to the Cartesian
receiver. A batch with the same total atom count keeps the full reduction.

To time a moving system, report the median of complete timed streams as
well as the median individual call. A memory query during a list rebuild
can stall the host for much longer than one evaluation. For previously
untiled CUDA systems up to 8,192 atoms with at most 1,048,576 edges, a
shorter list with at least half as many edges can reuse that decision.
The atom count, gradient request and checkpoint choice must match.
Tile, offload, halo and long-range paths keep their existing checks.

## Measuring relaxation memory

RFO and trust-region relaxation select compact storage automatically for [large CUDA batches](guide/relax.md). Use `TM_RELAX_SUBSPACE=1` as the dense storage control while keeping the same projected steps. For D padded coordinates and K allocated directions, the basis and matrix use D × K + K² values per system. Compare time to the same force threshold against the default and L-BFGS. Include spare columns, dense fallback and model workspace when measuring peak memory.

## Measuring Metal spline memory

Time the first call, the first call after adding elements and repeated calls
separately. The [Metal memory report](reference/configuration.md#metal-spline-memory)
tracks coefficient storage. Sample the process footprint separately to include
workspaces and driver allocations. The [Metal spline benchmark](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md#metal-spline-memory-and-throughput)
compares the automatic limits with a fixed 512 MiB budget on the same Mac.

## Measuring CPU spline preparation

Time the first evaluation after loading a fresh engine separately from warm calls.
Compare full tables, `TM_TABLE_REACH=1` and `radial="exact"` over the intended
number of steps. Include changes of cell and species in the timed sequence.
`TM_PROFILE=1` reports the search and fill times of a table build, and how many
pairs kept their rows. Set `TM_BSPLINE=0` to compare with cubic tables.
`TM_DEBUG=1` reports the initial coverage and subsequent misses for partial grids.
Measure process peak memory separately from coefficient storage. During growth
old and new buffers can coexist.

## Timing your own runs

Record the exporter revision alongside the engine revision. Symmetric
contraction compaction can reduce file size and the number of intermediate
products. Measure warm inference separately because kernels can use
different representations of the same contraction.
For optional column merging, compare the number of stored weight slices
and coefficient entries as well. The CPU engine combines the weights
before the atom loop, so fewer columns need not reduce per-step work.
For `--factor-symcon`, compare the number of distinct products across
blocks of each operation. The [r2SCAN measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/moment-factoring.md)
show faster CPU contractions with little effect on full calls. CUDA's
coupling trees can reconstruct the same calculation from either file.

For [single-element exports](guide/export.md#export-for-one-element),
time the complete warm call with the same species, coordinates, precision
and thread placement. In [r2SCAN silicon tests](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/single-element-cpu.md)
the Python CPU loader reduced inference time by 6–15%. The first convolution
used 64 channels. The second kept 128. Restricting the element tables
alone gave no consistent GPU gain. In [CUDA exact-mode tests](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/single-element-exact-cuda.md),
the loader also narrowed the first convolution. Compare the same restricted
file across revisions and keep the exact and spline timings separate.

For [two-element exports](guide/export.md#export-for-a-subset-of-elements),
the first convolution can share 128 radial columns in place of 512 in
CUDA exact fp32 and fp64. The [H/O comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/binary-exact-cuda.md)
uses the same file in both loaders. Keep spline mode as a separate
baseline when choosing the fastest mode for your workload.

For default fp32 spline inference, the
[CUDA row alignment comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/spline-row-alignment.md)
measures a three-element graph with the original r2SCAN export.
The B200 already used this layout and serves as a control.

Run the same workload on an idle machine. Keep the model, precision, thread count,
batch size, graph construction and requested outputs fixed. Warm up the model before
timing 30 or more calls. For CUDA, use events or synchronise before starting and stopping
the wall clock. A prepared-graph measurement excludes neighbour-list construction.

From the repository root, run the smoke workload on the baseline and candidate builds,
changing the output filename on the second run. The smoke configuration uses seeded synthetic models. Install the `test` extra for the smoke dependencies. Use `build_tools/build.sh` or run `python build_tools/record_build.py --build-dir /path/to/exact-build` for each installed native build before timing it. Record from the build environment, where the matching `nanobind` and `scikit-build-core` versions are installed. `compare` reports runs without recorded or compatible build provenance as incomparable.

```bash
python -m bench.suite run --config bench/configs/smoke.json --output baseline.json --require-all
# Repeat on the candidate build with --output candidate.json
python -m bench.suite compare baseline.json candidate.json
```

Record wall time, atom-steps/s and peak memory. The smoke suite checks synthetic workloads. For an engine timing on a compatible Sr/Ti/O checkpoint, run `turbomace bench engine model.tmace --device cuda`. Use `TM_PROFILE=1` separately to inspect per-op
timings because profiling disables CUDA graph replay.
For SM80 fp32 ASE systems of 1,280–2,048 atoms with prepared image shifts,
measure calls one through five separately from replay. Use `TM_GRAPH_MAX=1280`
for a comparison without extended replay.
[Benchmark suite](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md)

## Timing shared OPES walkers

Measure elapsed time across the slowest MPI rank. Report both the trajectory
length per walker and the sum across walkers. Ranks compare model identities once
at startup using the existing checkpoint digests. The group coordinates before each
bias evaluation and update. This path skips speculative PLUMED evaluation on CUDA.
The independent walker benchmark excludes these communication costs.
Include the checkpoint interval when reporting throughput. Each rank reads
the shared OPES state to verify its digest at every checkpoint.

## Choosing settings for speed and memory

- **CPU.** Set `OMP_NUM_THREADS` to the cores available to the process. The engine takes [as many of them as are fastest](reference/configuration.md#threads). For several CPU jobs, bind each job to its own cores. On NUMA machines also bind its memory to the same socket.
- **GPU.** Batch independent small structures. Request only the outputs you need. Validate fp32 against a representative fp64 calculation before switching precision. See [accuracy targets](accuracy.md).
- **Large systems.** CUDA selects tiles when a full call exceeds device memory. Check `model.engine.memory_report()` for engine allocations. PyTorch's memory counters cover only allocations through its allocator. See [large systems](guide/large-systems.md).
- **AMD GPUs.** Use the MI210 reports for the measured model, hardware and software configuration. See [the HIP guide](guide/hip.md).

## Repeated calls through ASE

The [CPU workflow comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/ase-workflows-2026-12-28.md)
times whole scans, relaxed surface grids, adaptive bands, saddle searches
and independent walkers. It also measures post-processing of existing
phonons separately from generating their force constants. Check both
one- and four-thread results for the intended batch size.

For the [moving-frame comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-portable-929.md)
time the ASE calculator and native resident graph separately. The ASE
calculator checks the host coordinates and can reuse pinned input and
output slots on the current CUDA stream. The native benchmark supplies a
valid topology. Include the cost of building it for a cold-call measurement.

When testing B200 mixed precision, include partial species ranges near
512 and 768 atoms. For large fp32 and mixed structures, compare single-
and multi-element inputs. Record compiler flags and basis register use
alongside end-to-end time, since a rebuild can change occupancy. Include
a return to pure silicon after a multi-element input on the same model.

On B200, record the number of edges before and after list shortening.
Small MPA-0 systems can switch density kernels as this count changes.
Report time per call across the transition as well as the steady state.

For dense fixed cells, time the full sequence including both list builds
before comparing warm calls. For 384 to 2,047 atoms on A100, compare
automatic skin with a fixed skin over at least 128 calls. Use `skin=1.0`
below 1,024 atoms and `skin=0.5` from 1,024 atoms. MP-0 and MPA-0 models can
have automatic lists of up to 2 Å on A100 and B200. For these, use the width in
`calc.neighbors.skin` after a call. If displacement
invalidates the new list soon after call 16, the extra build can cost
more than it saves. For the [call 128 trial](guide/compute.md#ase-calculator-lists),
time at least 310 calls and compare with a run that leaves the inner skin
soon after call 128. For 64 to 1,023 atoms on B200, compare
`skin="auto"` with `skin=1.0` after 330 warm-ups. See the
[small-system measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-929.md).
For 4,096 to 65,536 atoms on CUDA, use `skin=0.5` and at least 30 warm-ups. Also test moving frames that leave the
[shorter list](guide/compute.md#ase-calculator-lists).

## Choosing an NEB batch size

Time a full optimisation with the same initial path and force tolerance. A
larger batch saves calls but needs room for more neighbours and intermediate
results. Check the peak image, both barriers and the number of steps before
comparing times. For dynamic relaxation also count frozen images and any
trial evaluations that were discarded.

For example, use the [copper vacancy hop](guide/neb.md) with a 3 × 3 × 3
supercell, seven internal images, no trajectory output and MP-0b2 small in
fp64. On four pinned AMD EPYC 9V74 CPU threads with ASE 3.30.0, all the
settings below gave 34 FIRE steps to 0.025 eV/Å, peak image 4 and a forward
barrier of 0.64083 eV. Each path evaluated 247 images including the endpoints.

| 107-atom Cu band | Model calls | Default OpenMP wait (s) | Passive wait (s) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: |
| ASE, independent calculators | 247 | 2.698 | 3.117 | 345.4 |
| TurboMACE NEB, default | 35 | 2.632 | 2.662 | 414.5 |
| `batch_size=2` | 141 | 2.576 | 2.814 | 345.7 |
| `batch_size=3` | 105 | 2.612 | 2.755 | 345.8 |

These are median wall times after warm-up, rotating the first variant.
There were 12 rounds with `OMP_WAIT_POLICY` unset and eight with
`OMP_WAIT_POLICY=passive`. The timer included calculator and band setup,
neighbour search, model calls and FIRE. Model loading, endpoint relaxation,
interpolation and verification were outside the timer. The ordinary ASE
calculator also cached stress. The band requested energy and forces only.
Each peak resident set size came from a fresh process with passive waiting.

Here a two-image cap saved about 69 MiB against the default. It was 2% faster
with the runtime's waiting policy and 6% slower with passive waiting.
On a single CPU thread the default already submitted one image per call for this band and
the times were within 1% of ASE. Repeat the comparison on your own cell and
thread layout. See the [timing and accuracy checks](https://github.com/SMTG-Bham/TurboMACE/pull/1258)
for more paths and a comparison with identical model outputs.

## Choosing an NEB optimiser

Batching saves calls within a step. Changing the optimiser can reduce the
number of steps. For example, on the 107-atom copper vacancy above, FIRE
evaluated 331 images to reach 0.005 eV/Å. [Anderson](guide/neb.md#choose-an-optimiser)
evaluated 79, including the endpoints. Both selected image 4.

These are median times for complete paths with the batched TurboMACE band.
We used MP-0b2 small in fp64 with seven moving images, climbing enabled and
the four CPU threads above. The force target was **0.005 eV/Å** for all
four optimisers. For DyNEB we rattled the interpolated images by 0.012 Å
(seeds 551 through 557) and used the same target on every image. The aluminium
paths are hollow-site hops on three-layer Al(100), with the bottom two
layers fixed. The copper paths are vacancy hops.

| Path and atoms | Band | FIRE (s) | MDMin (s) | L-BFGS (s) | Anderson (s) | Steps with FIRE → Anderson | Barrier shift (meV) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Al(100) 13 | NEB | 0.480 | 0.152 | 0.266 | 0.088 | 64 → 10 | 0.0129 |
| Cu 31 | NEB | 1.157 | 0.431 | 0.602 | 0.254 | 57 → 12 | 0.0109 |
| Al(100) 28 | NEB | 0.816 | 0.293 | 0.401 | 0.141 | 56 → 9 | 0.0010 |
| Cu 107 | NEB | 3.100 | 1.407 | 2.199 | 0.740 | 46 → 10 | 0.0815 |
| Al(100) 13 | DyNEB | 0.530 | 0.152 | 0.309 | 0.092 | 65 → 11 | 0.0278 |
| Cu 31 | DyNEB | 1.102 | 0.427 | 0.609 | 0.257 | 59 → 14 | 0.0114 |
| Al(100) 28 | DyNEB | 0.810 | 0.275 | 0.467 | 0.156 | 58 → 10 | 0.0205 |
| Cu 107 | DyNEB | 4.324 | 2.416 | 3.276 | 1.176 | 84 → 27 | 0.0591 |

Each row uses identical starting coordinates across optimisers. We combined
four optimisers with two calculator choices and rotated the starting
combination each round. The table shows the batched runs from eight rounds
after warm-up, with the default OpenMP waiting policy. The timer excludes
model loading, endpoint relaxation, initial interpolation and validation.

The last column is the larger absolute change in the forward or reverse
barrier when switching from FIRE to Anderson. The largest shift was
0.082 meV. At the looser 0.025 eV/Å target it was 4.892 meV. Compare
the final path and peak geometry, then repeat at a tighter target to check
the energy. A faster solver can also find a different saddle.

### Balancing the springs

Try [spring preconditioning](guide/neb.md#when-image-spacing-is-slow-to-relax)
when the spacing of the images is slow to settle. This changes Anderson's
mixing residual. Both runs test convergence using the original band force.

The following paths start with 15 moving images bunched near the middle.
Replace the usual fraction `s` along the minimum-image line with
`s + 0.095 sin(2πs)`. The default uses Anderson with its original settings.
The half step uses `spring_step=0.5`. The target is 0.001 eV/Å.

| Path | Band | Steps | Default (s) | Half step (s) | Speed ratio | Δ barrier (meV) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Al(100) | NEB | 57 → 14 | 0.999 | 0.262 | 3.81× | 0.00051 |
| Al(100) | DyNEB | 118 → 14 | 1.601 | 0.256 | 6.25× | 0.00023 |
| Cu vacancy | NEB | 115 → 21 | 4.839 | 0.991 | 4.88× | 0.00001 |
| Cu vacancy | DyNEB | 240 → 23 | 7.710 | 0.915 | 8.42× | 0.00134 |

Both runs use MP-0b2 small fp64 with `elements=[13, 29]`, climbing,
0.1 eV/Å² springs and endpoints relaxed to 0.0002 eV/Å. The systems
are the 13-atom aluminium slab and 31-atom copper vacancy above. Times
include setup and optimisation on four pinned EPYC 9V74 CPU threads,
with default OpenMP waiting and one BLAS thread. The two settings
alternate over six timed rounds after warm-up. The speed ratio divides
the default median by the half-step median. The last column gives the
larger absolute change in forward or reverse barrier.

We also tested equally spaced images and paths perturbed by 0.012 Å
with seeds 551–565. At 0.001 eV/Å the half step had a lower median on
all 12 paths and won 69 of 72 timed pairs. Each peak index agreed and the
largest barrier shift was 0.00134 meV. At 0.005 eV/Å the half step had a
lower median on only three paths, one by less than 0.1%. The largest
barrier shift was 0.0218 meV.

For a hydrogen peroxide torsion with OFF23 small, nine moving images
and a 0.01 eV/Å target, the half step was slower in all four comparisons
on one CPU thread (speed ratios 0.66–0.88×). Try the default first
for this kind of path.

### Repeated reads in DyNEB

For a [dynamic band](guide/neb.md#dynamic-relaxation) without observers,
`run_fire` and `run_anderson` reuse the projection at a fixed state. They
also avoid checking every other image when a single accepted move needs
an energy. The number of model calls stays the same.

We repeated the bunched 31-atom Cu vacancy above with ASE 3.30.0 and one
pinned CPU thread. Here the default batch size is one. Each row compares
the optimiser used directly with the corresponding band method at the
same settings. All proposed moves, accepted positions, peak indices,
energies and returned forces agreed exactly.

| Optimiser | Target (eV/Å) | Steps | Calls | Geometry checks | Driver (ms) | Whole solve (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anderson, half step | 0.001 | 23 | 283 | 5,746 → 635 | 143 → 68 | 2.390 → 2.124 |
| Anderson, default | 0.005 | 13 | 159 | 3,111 → 350 | 78 → 31 | 1.187 → 1.055 |
| FIRE | 0.025 | 37 | 548 | 10,965 → 1,124 | 222 → 92 | 4.523 → 5.155 |

We timed the optimisation through the final residual check, starting
after interpolation. Driver times replay the recorded model outputs,
after checking every input against the original calls. They include
the ordered decisions, calculator bookkeeping and optimiser. Wall times
include inference. The table gives medians of 12 replay pairs and six
full pairs after warm-up, alternating the order. The driver took less
time in every replay pair. Inference dominated the full solves on this
shared CPU and FIRE had a higher median with reuse.

With `batch_size=17`, the half step used just 25 calls for 283 images
in both cases. Reuse reduced full band reads from 95 to 24 and geometry
checks from 1,615 to 392. Measure on your own band and backend before
choosing a batch size.

## Single-call timing on A100

The [combined A100 results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-combined-2026-12-15.md)
compare moving inputs against Symmetrix and include a separate check against the
main branch at `40a7e123`. The [convolution trials](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-trials-2026-12-15.md)
isolate the effect of grouping channels and sharing density lookups. For example, on
MPA-0 fp64 the channel schedule alone reduced Si 32,768 time from 49.43 to 47.52 ms.
These are shared-node measurements. Recheck small differences on an idle GPU.

The [native A100 comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-native-2026-12-15.md)
covers both medium models, three precisions and five systems. It includes an isolated comparison of density and repulsion fusion at 512 atoms. Each pair uses the same GPU,
input frames and outputs. Compare runtime ratios within a row. A faster MP-0 result does
not establish the same speedup for MPA-0.

The [A100 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-small-2026-12-15.md)
compare warmed MP-0 and MPA-0 calls with changing positions on a resident topology.
Include the time to return energy, forces and virial to the host when comparing with Symmetrix.

In mixed precision, eligible linear layers can switch to the large matrix kernels at 256 atoms.
The [mixed basis trial](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-mixed-basis-2026-12-15.md)
tests a separate first-layer schedule from 512 active rows. Its effect on whole calls
was below one percent in both orders. Recheck with your own structure and GPU.

On A100 at 48–96 atoms, using one channel per lane can expose more parallelism
in a mixed forward convolution. Measure a warm graph and the first call
separately because compiling both widths can increase startup time. The
previous schedule remains in use at 32 atoms, where the trial slowed MPA-0.

The [128-column mixed linear trial](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-mixed-linear-2026-12-15.md)
reduced single-call wall time by 0.77–1.17% for MP-0 and MPA-0 on two silicon
cells and one oxide. Compare builds with the same automatic settings because
explicit tuning can change several kernels at once.

To reproduce the [B200 first-call timings](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-mixed-startup-2026-12-15.md),
start a fresh process with separate empty directories for `CUDA_CACHE_PATH`
and `TM_KERNEL_CACHE`. Repeat in another process with the same directories
to measure a cache hit. Time subsequent calls separately.

For the [B200 mixed forward comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-mixed-forward-2026-12-15.md),
use moving inputs and leave `TM_MX_H16` unset in both builds. Measure on either
side of 24 atoms per streaming multiprocessor. Setting the variable explicitly
also changes the kernel schedule.

The backward convolution has a separate threshold. At four to twelve atoms per streaming
multiprocessor, two blocks per receiver can reduce repeated loads of gradient rows.
On a 108-SM A100, this range covers 432–1,296 atoms. Check the average neighbour count
and [kernel settings](reference/configuration.md) before comparing two systems of the same size.

For small fp32 calls, [matched A100 and B200 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-small-fp32-2026-12-15.md)
separate the effect of pinned host outputs from matrix tile selection.
On A100 the changes together reduced the time for a 512-atom silicon cell by 4.2%
with MP-0 and 3.7% with MPA-0. The neighbouring 511- and 513-atom cells benefited less.

## Radial inference on MP-0

In the [MP-0 medium comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-radial-prefix.md),
the CUDA fp32 loader reduced radial output width from 1,792 to 768.
At 1,000 atoms, cached-graph wall time for energy, forces and stress
fell by 15% on RTX 3060, 25% on A100 and 23% on B200. Both runs already
skipped zero angular projections. These measurements use `radial="exact"`.
The default spline path keeps the original grid.

For [fp32 spline measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-spline-prefix.md),
check `TM_DEBUG=1` in a separate run for `packed 768 columns at stride 776`.
Compare steady-state latency separately from table preparation, which
temporarily holds both layouts.

For the [three-element MP-0 comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-edge-pullback.md),
the first convolution takes over part of the final force calculation.
Compare the sum of `bwd conv` and `bwd final` in separate profiles.
Use unprofiled wall time for the overall speedup.

## Single-call timing on B200

In the [B200 projection measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-projection-929.md),
MP-0 medium benefited from zero angular weights in fp32 and mixed precision.
Report the model and precision separately, since MPA-0 keeps the full
calculation, as fp64 did in these measurements.

For [B200 angular packing](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-packing-929.md),
alternate `TM_PACK_ANGULAR=1` and the default in separate model loads
for each of fp32 and mixed precision.
Keep the native and ASE measurements separate. The XL comparison uses
ASE only and reports the default and staged pipelines independently.

Small B200 ASE calls can also save a device-to-host copy on static replay.
Include the calculator snapshot and completion wait in the wall time.
Measure moving coordinates separately from fixed-geometry timing checks.

See the [B200 tensor-core study](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-tensor-929.md)
for results with and without `TM_LIN_TC=3`. Compare both to the same
precision first. Mixed precision also changes convolution arithmetic.

The [B200 replay of the five A100 structures](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/a100-fixtures-b200-2026-12-15.md)
uses moving inputs and default Symmetrix calculator settings. With matching exports,
run `python -m bench.compare_native` with `--case si512 --burn 0.6 --rounds 3`
and repeat with `--first sym`. Use `--mode ase` to time the calculator separately.

For [first-call measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-prepare-2026-12-15.md),
record the number of OpenMP threads and the state of the CUDA kernel
cache. A fresh model can spend time composing the per-element matrices
and transferring the spline columns for the first convolution even
when the compiled kernels are cached. Time the first call on a new model
separately from calls that reuse those results.

Measure the one-time cost of CUDA fp64 Bessel grid refinement separately
from warm inference. To measure shared small projections, compare identical
single-species graphs in fp32 and mixed with 512, 768 and 769 atoms. Keep
the output requests and reduction mode fixed. The
[Round 42 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-round42-929.md)
separate native resident calls from ASE and include accuracy checks.

For single-element MPA-0 medium in fp64, time preparation separately
from warm calls. On B200 the [single-pair grid study](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-grid-2026-12-15.md)
reduced the silicon table from 2,248 to 1,541 intervals. Compare with
`TM_GRID_STEPS=2` and the default in fresh processes. The smaller grid
improved the first call. Warm diamond carbon calls were slightly slower.

On A100, compare the 128- and 2,048-row fp64 forward schedules on the
same thermal frames and lightly displaced crystals. Keep the neighbour skin
fixed. The [BlueBEAR measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/sm80-fp64-2026-12-17.md)
show small gains on thermal frames and small slowdowns on some crystals.
Setting `TM_FWD_CPT=1` bypasses both tile sizes.

On SM86, include sizes on either side of 216 atoms for one species and
512 for three in fp32. At 216–511 atoms, compare the
[ordered receiver timings](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/sm86-short-shell.md)
on a single species with the same skin and mean degree. Check the 8,192-atom threshold in
mixed precision. Record the active edge count, since changes to the
neighbour skin can also change the schedule. Time the default against `TM_FWD_CPT=1` in fresh
processes with the same prepared species and neighbour lists. Compare the
forward kernel and full step separately. The 2,048-receiver schedule targets
reuse of spline coefficients between receivers with the same channels.
The SM86 forward kernel can also reuse a row within one receiver.
Check for `SM86 spline row reuse` with `channels=16` in an untimed run.
Include nearly equal bond lengths and disordered structures. Compare
with the preceding revision to isolate the effect of processing two
receivers per warp.
Time the receiver independently with `TM_RECV_STAGE=32`. The automatic
edge split can cover up to 64 edges per receiver in one stage per block.
Check for `SM86 receiver slabs` and measure the 32-thread single-species
or 64-thread three-species receiver separately from the full step.
For mixed precision, compare automatic settings with `TM_FWD_CPT=2`
to isolate the forward change. Compare `TM_FWD_CPT=2` alone against
`TM_MX_H16=2` alone to isolate the receiver with compact forward rows.
Use fresh processes and verify the schedules with `TM_DEBUG=1` before timing.
Compare crystalline and quenched silicon at fixed atom count. The
distribution of distances affects spline locality even at similar density.
The density check uses the mean, so individual receivers can need more stages.
For dense three-species cells such as SrTiO₃, expect some blocks to process
a second stage. Compare both schedules on identical moving frames.
Record the mean directed edge count including the skin. A thermal
SrTiO₃ list with a 0.5 Å skin can approach the upper limit of 100.
To isolate the ordered receiver, compare the same frames against the
preceding revision. `TM_CONV_ORDER=0` changes the forward pass too.

At 1,024–2,048 atoms on A100, use `TM_LIN_BIG_BN=64` to compare the
automatic fp32 linear kernels with their generic counterparts. Include
partial species tiles as well as multiples of 128 rows.

On SM80, check `SM80 slab grid` with `TM_DEBUG=1` around the fp32
forward threshold of 1,024 atoms, or 896 for eligible dense binary graphs.
On SM100 check `SM100 medium paired` and `SM100 dense receiver` separately.
Turn debugging off before timing. The [dense MgO comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-dense-schedule.md)
includes both static calls and replay of identical moving frames.

For [SM80 harmonic loads](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-receiver-loads.md)
check `conv recv pass` within `bwd conv` separately from full wall time.
Use a long warm-up on A100 to avoid timing clock changes during sampling.

For [compact centred lists](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-compact.md),
include the one-time host copies and filtering in a short trajectory
measurement. Compare a second trajectory whose list stays unfiltered.

When measuring [native host overhead](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-host.md),
alternate both implementations on a warmed graph as well as running
the two independent processes. Record the cost of copying results.
For [checked CUDA submission](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-fixed-call.md)
time the complete public call. Kernel timings alone omit the host
checks, argument conversion and selection of the current stream.

For the [first convolution](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-early.md),
compare the default with `TM_CONV_BASIS_MIN=200` in separate processes.
Time warm calls separately from the cost of constructing the products.

For [small binary graphs](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-small-joint.md),
check whether the default already used the joint kernel. At two or more
atoms per SM the lower bound is unchanged.

For the CUDA fp32 joint angular receiver, compare the same dense system
on both builds with automatic settings. Check `TM_DEBUG=1` for
`small joint receiver` outside the timed loop. Measure both the backward
convolution and the full energy, force and virial call. Alternate builds
after warm-up to check for clock drift. See the [two-GPU comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-joint-receiver.md).

For [radial accumulation](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-receiver-radial.md),
check for `factored joint radial derivative` before timing. The joint
kernel can also run above 2,048 atoms. Compare against the previous
build or use `TM_RECV_RADIAL=0` in a separate process. Profile
`conv recv pass` separately from warmed wall time.

Some changes to the CUDA convolution did not help enough to keep. Before trying a
similar one, see the trials of [factored and fused kernels](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-convolution-trials.md),
[shared spline locations](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-basis-location.md)
and [reordered receivers and reused coefficients](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-portable-screen.md).

On SM80, include 216–2,047 atom fp32 cells and graphs above 2,048
atoms. Bracket 12 atoms per SM and check for `SM80 joint block sums`
to identify the four-warp reduction in a separate debug run.

On SM80 and SM86, compare the default fp32 single-pair grid against
`TM_GRID_STEPS=1`. Use `TM_DEBUG=1` separately to verify whether the
1,792-interval trial passed. Measure preparation separately from warm
calls. A rejected trial adds preparation work and keeps the ordinary grid.

The [fixed grid measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-fixed-grid-2026-12-15.md)
use `TM_GRID_STEPS=3` with the original MPA-0 medium export. This reduces
the silicon table to 1,792 intervals in all three precisions. Compare on
moving coordinates with the same graph and outputs. Small graphs can be
slower even when the table takes less memory.

On full single-element B200 graphs with at least 4,096 atoms, the first
convolution can skip sender species lookups. In fp64 the reverse pass can
combine the radial and harmonic reductions. Time the [independent grid
experiment](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-independent-2026-12-15.md)
separately because it also changes the model export and table preparation.
For [fp32 and mixed precision](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-split-float-2026-12-15.md),
measure both the first call and warm calls on moving frames. Compare the
two builds with the same split file before comparing to the original model.

For [B200 fp64 density scaling](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-reciprocal-2026-12-15.md),
include calls below and above 4,096 atoms and check complete and partial
species groups. Compare both matrix kernel time and the whole call.

The [B200 comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-native-2026-12-15.md) times native calls on moving coordinates. It separates the cost of switching from MP-0 to MPA-0 from the time each engine takes on the same model.

On B200, the [same fp32 study](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-small-fp32-2026-12-15.md)
found a 2.3% reduction for both models at 512 atoms. The 64-by-64 tile reuses each input
block for twice as many output columns. Compare complete and partial species ranges
separately. These shared-node timings cover warmed calls with changing positions.

Pairing harmonic sums on BaTiO₃ with 20,480 atoms reduced first-layer basis kernel time by
11.1–11.3% forward and 2.2–2.4% reverse. Complete warm calls saved 0.35–0.48% on MP-0 and
MPA-0 in fp32 and mixed precision. These shared-node measurements include moving host coordinates,
energy, forces and strain derivatives. Graph upload and initial preparation were excluded.

For [B200 density fusion](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-wide-807.md),
compare equal skins on the same moving frames. Time both density and
repulsion together because the candidate can combine their kernels.

For the [B200 packed density measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-packed-2026-12-15.md),
test both single-element and multi-element graphs in all three precisions.
Measure both first-call preparation and warm calls. For the
[ZBL pair table](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-pair-table-2026-12-15.md),
include compressed cells with active repulsive pairs.
To measure [location reuse](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-density-locations-2026-12-15.md),
sum the forward density and standalone convolution location timings.
Check wall time on moving inputs with the same graph and output flags.

For [B200 density column packing](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-density-columns-2026-12-15.md),
measure both density passes and total wall time. The reduction in kernel time
is a small fraction of a complete call. Use the same graph and varying positions.

For [single-element B200 calls](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-single-density-2026-12-15.md),
use a fresh model and record its prepared element set. A smaller set can
also affect spline construction. To isolate the cost of species reads,
compare builds on the same material and alternate their timing order.

The [B200 density and repulsion timings](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-density-pair-2026-12-15.md)
compare the two builds separately for the standard and experimental split
exports. Compare like exports to isolate the effect of the kernel changes.

The [density contraction measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-density-2026-12-15.md)
cover fp32 and mixed. The [fp64 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-density-fp64-2026-12-15.md)
use separate processes for each build. The change in full-call time was usually below
1%, so compare paired runs on the same GPU and check the kernel times separately.

For [MPA-0](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-mpa-2026-12-15.md), check the complete call alongside forward and backward convolution times. Use changing coordinates and report whether the spline budget permitted aligned receiver rows.

For fp32 linears, include 768, 769, 1,024 and 1,025 atoms to measure the transition from small to large tiles. Compare single and multiple species at the same atom count.

The [small-material comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-small-materials.md) covers changing coordinates on a resident topology. Test sizes close to four, five and six rows per streaming multiprocessor. Above four rows, a partial wave can leave much of the device waiting for its last receivers. The forward and backward kernels use different thresholds. Include host reads in latency measurements. A mapped replay may show no separate device-to-host copy in a CUDA trace. For [host launch and mapped output measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-host-2026-12-15.md), time changing coordinates and include the return of host arrays. The resident tensor benchmark omits this work.

For the first interaction, time a pristine cell and a vacancy at the same
composition. The vacancy can introduce a partial fp32 species tile. Test mixed
projections on both sides of 8,192 atoms. Measure the full backward pass as
well as the fp64 spline derivative and the fp32 or mixed receiver.

For small fp32 calls, compare 512 and 1,000 atoms to check both sides of the forward scheduling threshold. Measure complete and partial 128-channel tiles separately. For grouped fp64 products, compare a complete crystal with a vacancy and report the linear kernels separately from the full call. To measure the effect of fp64 forward staging, also profile the convolution with interleaved spline rows.

Report the first evaluation separately from subsequent calls. The first evaluation can include fitting and checking a basis for the first convolution. For startup measurements, use a fresh model on an uploaded topology and check that the same basis was selected in both runs. For large mixed calls, compare the forward convolution with and without ordered spline records. For fp64, time the receiver with the default atomics as well as checking accuracy in deterministic mode.

To isolate the grouped fp32 products on CUDA 13, compare the default with `TM_LIN_BIG_BN=64` in a fresh process. Include graphs just above and below a multiple of 128 rows per species. Keep the same precision, spline tolerance and set of requested outputs. The receiver uses paired arithmetic only in eligible atomic calls. Report deterministic checks separately from default timings.

For current builds, measure graph creation, the first five calls and sustained reuse separately. In the extended mixed replay range on SM100, a sequence of four calls can finish before capture. Include host outputs and use changing coordinates when assessing dynamics. See the [combined native results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-native-2026-12-14.md) for current dispatch measurements.

These measurements use one NVIDIA B200 on a shared Baskerville node with CUDA 13.3.
Each mixed-precision `compute_graph` call reads new host positions for a resident neighbour
graph and returns energy, forces and the strain derivative to the host. The timer excludes
position generation and neighbour construction. Each entry averages two medians in reverse
run order, after warm-up. Times are in microseconds.

| Model | Silicon atoms | Before (53bed10e) | Earlier default (e0f3314) | Earlier build with `TM_FWD_STAGE=1` |
|---|---:|---:|---:|---:|
| MP-0 medium | 512 | 300.60 | 288.84 | 278.15 |
| MPA-0 medium | 512 | 324.77 | 312.26 | 300.02 |
| MP-0 medium | 4,096 | 1321.56 | 1286.88 | 1267.10 |
| MPA-0 medium | 4,096 | 1378.97 | 1342.18 | 1326.04 |

These measurements predate automatic mixed staging. Compare overrides in separate processes.
For large fp32 systems `TM_FWD_CPT=2` can also help. In a separate B200 sweep on 53bed10e
it saved 2.5–4.4% on these models at 4,096 and 32,768 silicon atoms but cost 2.5% on MPA-0
at 512 atoms. These figures apply to the tested hardware and workloads.

For large mixed layers, compare the automatic 128-column kernel with `TM_MX_BN=128` only when every layer under test already selects this width.
On B200, set `TM_SM100_MIXED_PROJECTION=0` in both runs of this kernel comparison.
Forcing the width also disables compensated TF32 for the shared scalar and vector projection, so otherwise a multispecies graph can use different arithmetic in the two runs.
For a whole-model comparison, use the same default settings in both builds. See the [B200 mixed linear measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-mixed-linear-2026-12-15.md).

### Compact edge gradients

Eligible SM100 calls use compact gradients by default. Below 2,048 atoms,
fp32 and mixed graphs with more than 128 edges per atom on average retain
the full gradient to limit stress roundoff on compressed cells.
SM80 also enables compact gradients in fp32 and mixed precision from four
atoms per SM with an average of 32–128 edges per atom. Set `TM_RECV_COMPACT_GY=0` to disable them.
On SM80, `TM_RECV_COMPACT_GY=1` requests the original override with
a minimum of 2,048 atoms. The joint receiver stores its radial derivative and three
angular components in one row. The first convolution contributes directly
to the edge-vector gradient. The forward harmonics still use 16 columns.
Only these four columns are allocated until a call writes whole rows.
This saves 48 bytes per stored edge in fp32 and mixed precision.
Check for `compact joint gradient` with `TM_DEBUG=1` outside the timed loop.
The SM80 block kernel overwrites all four columns, including zeros on
inactive edges. The warp kernel clears four floats per edge and uses atomics.
The automatic mixed SM80 kernel collects live spline records in the
original order within each tile. It skips inactive records before
reading their angular data and retains the original edge index for writes.

An eligible SM80 forward kernel reuses a weighted input across angular
outputs, then restores the common coupling scale after reduction.
This changes fp32 rounding. Look for `SM80 scaled forward` with
`TM_DEBUG=1`. An explicit `TM_FWD_CPT` or deterministic mode keeps
the original forward reduction.

For three-element SM100 systems with at least two and fewer than three
atoms per SM, benchmark the full force call with 32–128 edges per atom.
A receiver in this range divides its edges over five blocks in fp32 or
three in mixed precision. Each block works on a disjoint set of edges.
The first layer can also group edges by sender element at these sizes.

On SM100, the compact warp kernel uses four adjacent output lanes. It can
pair each sender update with its radial derivative in one vector FMA.
Use `TM_RECV_RADIAL=0` to compare per-path sums. For calls above 1,280 atoms
with forces and a virial, `TM_DVEC_DEFER=0` isolates the cost of finishing
the reduction in the original edge kernel. The new schedule reserves six
blocks in the force launch and keeps the original order of FP64 sums.

The figures below measure the earlier **layout-only experiment**. They
predate the SM100 changes to forward scheduling, radial arithmetic and
virial reduction. Measure the combined effect with the same coordinates,
precision, requested outputs and warm-up on both builds.

The table gives milliseconds per energy, force and strain-derivative call
with the switch off → on. The percentage is the change in elapsed time.
The 20 December 2026 measurements used MPA-0 for Si and OMAT-0 for
SrTiO₃, spline radial evaluation and a resident graph with changing host
coordinates. The graph included a 0.012 Å skin. Each frame displaced the
initial coordinates by at most 0.003 Å per component.
Each pair ran on one GPU in off, on, on, off order in separate processes.
After at least 0.75 seconds of warm-up, each process took the median of
four block medians with 64 frames per block through 5,000 atoms and 24
above that. Each table entry averages two process medians. Compilation
and graph construction are excluded. Small differences can reflect clock
variation. That experiment kept the switch off by default.

| System | Precision | A100 80 GB (ms) | B200 (ms) |
| --- | --- | ---: | ---: |
| Si 4,096 | fp32 | 3.174 → 3.158 (−0.48%) | 1.159 → 1.157 (−0.16%) |
| Si 4,096 | mixed | 2.660 → 2.647 (−0.49%) | 1.035 → 1.023 (−1.16%) |
| Si 32,768 | fp32 | 24.056 → 24.024 (−0.13%) | 7.891 → 7.881 (−0.12%) |
| Si 32,768 | mixed | 20.063 → 19.961 (−0.50%) | 7.245 → 7.174 (−0.99%) |
| SrTiO₃ 5,000 | fp32 | 5.743 → 5.694 (−0.85%) | 1.956 → 1.950 (−0.28%) |
| SrTiO₃ 5,000 | mixed | 4.877 → 4.861 (−0.33%) | 1.786 → 1.768 (−1.00%) |
| SrTiO₃ 40,000 | fp32 | 44.030 → 43.780 (−0.57%) | 14.782 → 14.775 (−0.05%) |
| SrTiO₃ 40,000 | mixed | 36.446 → 36.369 (−0.21%) | 13.031 → 12.941 (−0.70%) |

For 4,096-atom Si in mixed precision, throughput rose from 1.540 to 1.547
million atom-steps/s on A100 and from 3.959 to 4.005 million on B200.
Separate CUDA traces showed the edge-vector and virial kernel falling
from 36.7 to 31.9 µs on A100 and 22.4 to 20.4 µs on B200. The receiver
still accounted for most of the backward convolution time.

The allocation stays full-sized so the same model can switch back to the
general receiver. On 4,096-atom Si, sampled peak GPU memory was unchanged
at 1,842 MiB (fp32) and 1,854 MiB (mixed) on A100 and
2,105 MiB and 2,107 MiB respectively on B200.
The initial and final frames had identical energies per atom across settings.
Maximum absolute differences were below 1.2 × 10⁻⁶ eV/Å for force
components and 10⁻⁹ eV/Å³ for strain derivatives divided by volume.

### Large fp32 graphs

The following B200 results compare the earlier receiver and mixed-kernel build
(`e0f3314`) with automatic channel scheduling, packed receiver loads and grouped
basis kernels. The graph is resident and each call uses new host positions.
The two builds ran in A, B, B, A order on the same GPU. Each entry averages two
medians after 1.5 seconds of burn-in and 30 warm-ups. The median covers 200 calls
at 512 atoms and 40 calls for larger systems. Compilation and neighbour
construction are excluded.

| Model | Atoms | Earlier build (µs) | Combined (µs) | Time saved | Atom-steps/s |
|---|---:|---:|---:|---:|---:|
| MP-0 | Si 512 | 289.13 | 288.48 | 0.23% | 1,774,820 |
| MP-0 | Si 4,096 | 1,577.42 | 1,492.34 | 5.39% | 2,744,692 |
| MP-0 | Si 32,768 | 10,749.72 | 9,991.03 | 7.06% | 3,279,740 |
| MP-0 | BaTiO3 20,480 | 10,515.70 | 9,622.54 | 8.49% | 2,128,336 |
| MPA-0 | Si 512 | 312.66 | 312.52 | 0.04% | 1,638,295 |
| MPA-0 | Si 4,096 | 1,635.41 | 1,562.01 | 4.49% | 2,622,271 |
| MPA-0 | Si 32,768 | 10,989.33 | 10,323.82 | 6.06% | 3,174,019 |
| MPA-0 | BaTiO3 20,480 | 10,773.96 | 9,905.81 | 8.06% | 2,067,474 |

At 512 atoms the differences are within timing noise. On the BaTiO₃
case the MPA-0 device memory snapshot was 3,589 MiB for both builds.
Peak process RSS across the sweep increased from 1,693 to 1,786 MiB.
These are shared-node measurements. The automatic channel schedule is specific
to SM100.

### Mid-sized mixed graphs

Record the average neighbour count inside the cutoff, which `TM_DEBUG=1`
prints as `edges active`. With `TM_SKIN_ROWS=0` include the skin. The [dense mixed comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/mixed-crossover-2026-12-15.md)
measures the cost of retaining small-row arithmetic for compressed cells.

This paired B200 comparison uses the previous large-graph
schedule (`b7e9dee`) and the combined changes for mixed staging, receiver
loads, basis reductions and fp64 linears. Both models use mixed precision.
The timing order matches the large fp32 comparison above. Each median covers
200 calls for 512 and 1,000 atoms and 40 calls for 4,096 atoms.

| Model | Si atoms | Earlier (µs) | Combined (µs) | Atom-steps/s |
|---|---:|---:|---:|---:|
| MP-0 | 512 | 288.33 | 276.64 | 1,850,781 |
| MPA-0 | 512 | 312.44 | 300.38 | 1,704,508 |
| MP-0 | 1,000 | 437.90 | 405.31 | 2,467,278 |
| MPA-0 | 1,000 | 474.01 | 442.06 | 2,262,162 |
| MP-0 | 4,096 | 1,259.86 | 1,260.24 | 3,250,187 |
| MPA-0 | 4,096 | 1,317.09 | 1,318.43 | 3,106,737 |

At 4,096 atoms the default mixed path stays unstaged and both differences are
under 0.2%. A100 retains staging for fp64 only. These are warmed single calls
on a shared node. They exclude the first compilation and neighbour search.

## Timing grouped fp64 products

On a shared B200, the four-stage kernel reduced the time for three fixed
128 by 128 products on Si 32,768 from 1.573 to 1.529 ms. Full calls improved
by about 0.2%. The larger difference between grouped products and separate
cuBLAS launches includes earlier optimisations. See the [grouped linear
benchmark](https://github.com/SMTG-Bham/TurboMACE/tree/b884fcb5/scripts/experiments/grouped_763)
for the comparison protocol and per-case results.

## Timing repeated crystals

For 512 to 4,095 atoms, record at least eight calls to include the automatic
grouping trial. Report the setup cost and the number of calls needed to recover
it. For arrays with a repeating motif, count distinct absolute displacement
values separately on each axis. A large total can still fit all three tables.

Measure the first several calls together when benchmarking the automatic path.
On SM100, regular crystals from 4,096 atoms can pay for classification
on the first call. Time a fresh device graph separately from reuse of its
classification. For an isolated call or a changing trajectory, use `repeated=False` as the control. For moving
cells compare `compute(atoms, skin=0.5)` with fresh evaluations including all
uploads, neighbour rebuilds and returned forces and stress.

Time the [repeated graph option](guide/compute.md#repeated-crystals) on the
actual structure and precision. Measure neighbour construction, upload and
the first call separately from warm calls. A changed geometry can require
a fresh classification. Include both exactly translated cells and the
original unmodified structures in a benchmark. Report how often grouping succeeds. Compare energy, all site energies, forces and strain
derivatives against the same graph with grouping disabled. Use a separate
run for `TM_PROFILE=1`. The [benchmark](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/repeated_788.py)
reports construction and first-call costs and compares warm calls in both
orders on perfect, defective and disordered silicon.

For a [strain scan](guide/compute.md#homogeneous-strain), time
`model.prepare_crystal_strain` separately. Compare against a full
resident graph with the same enlarged cutoff, transforming positions
and shifts on every frame. Also measure the ordinary changing-cell
interface when comparing total cost. The scan assumes fixed fractional
coordinates. Independent motion can destroy all of these repetitions.

Benchmark [automatic cell recognition](guide/compute.md#automatic-cell-recognition)
on ordinary `compute(atoms)` calls with and without `TM_CRYSTAL_AUTO=0`.
Include an initial repeat before applying strain. Independently moving
controls measure the cost of declining the optimisation. Compare the
same input interface on both sides. For large periodic motifs include a
control with one site displaced and report how many copies are evaluated.
See the [B200 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-general-877.md). A resident graph already has a
neighbour list and measures a different scope.

### Trajectory replay

Time complete integrations separately from replay. The
[B200 driver comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-drivers-893.md)
uses the same ASE integrator for both calculators and shows native MD
separately. Include integrator setup and distinguish the first run after
loading from subsequent runs. For host calls, the
[fixed-cell rebuild measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-fixed-880.md)
and [large trajectory results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-large-final-893.md)
report total call time including list changes.

The [B200 trajectory comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-trajectory-880.md)
includes force calls on identical MD frames. Compare total wall time over
the whole sequence so neighbour rebuilds count. For small perturbations
where every list is reusable, report the median call separately.
For static defects include the classification call in short-run timings.

### Fixed-cell NVT timing

Compare `TM_MD_NVT_TUNE=0` with the unset default on the same GPU.
Keep the initial state, seed, bath, timestep, logging and COM setting
fixed. Include neighbour rebuilds and rejected chunks. See the
[B200 NVT results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-nvt-893.md)
for separate native comparisons and full simulation timings against
Symmetrix through ASE. The latter also change the integrator implementation.

### Sparse-output NVE timing

When comparing `TM_MD_NVE_TUNE=0` with automatic tuning, start each run from the
same positions and velocities. Include rebuilds, speculative replays,
pressure logging and final output retrieval. Compare each seed separately
and report the actual skin and the number of host synchronisations.

### CUDA MD with collective motion

Compare `TM_MD_STRETCH=0` against the default on identical trajectories.
Include graph capture, retries and rebuilds. Record `rebuilds`, `replays`
and `host_syncs` with `return_stats=True`. Separate imposed drift and
cell rotation from ordinary thermal motion. The extra graph has a setup
cost, so a short run may end before it saves time.

### CUDA MD startup

Use a separate process for each CUDA preload setting and include
model loading in the total. See the
[SM100 file load measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-overlap-896.md).
On SM100, graph-only preparation defers JIT source generation to
the first evaluation. A cold compiler cache can still dominate it.

For a single periodic NVE system on B200, profile the initial reductions
and graph setup separately. The [native reduction measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-reduce-896.md)
use a separate process for each run, including the tensor control.

Use a fresh process for each value of `TM_TABLE_FIXED` on B200. The
specialised kernels avoid the first use of some cuBLAS routines. When
the library is warm, the general products can prepare a table faster.
Measure setup and integration separately.

A first trajectory in a process can initialise operations that later
models share. Report the first case in each process separately from
the median across all cases. Include the same logging, rebuilds, final
force access and initial velocities in both arms. The
[B200 NVE comparison](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-nve-896.md)
reports the ASE and native drivers separately.

### First calls and unrelated structures

Measure the first integration on a newly loaded model and a warm
integration of equal length from identical inputs. Report model loading
separately. Their time difference estimates startup overhead, including
stalls. Keep process order and disk cache state explicit. The host times
printed by `TM_PROFILE=1` include waits and can overlap asynchronous GPU
work. Disable profiling for throughput measurements.

See the [B200 startup measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-startup-896.md)
for the complete integration and load-plus-first-compute protocols.

For [B200 first-call measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-startup-882.md)
the model was already loaded and had evaluated a different size.
Measure each implementation in a fresh process when comparing two builds
of TurboMACE. Reverse the order of the two evaluators. Check the returned
energy, forces and stress on exactly the same coordinates.
For unrelated structures, keep both neighbour policies at their defaults
and verify that actual neighbours change between frames.

### Repeated cells and local movement

Time the first call separately from subsequent verified reuse. In a
changing-cell comparison, distinguish automatic verification of all
coordinates from passing a known deformation to a prepared scan.
For small independent movements, compare both default ASE calculators
with the same requested properties. Benchmark direct `compute(atoms)` separately.
For CUDA fp32 spline MP-0, MPA-0 and OMAT-0 with 8–32,768 atoms, measure both
`compute([atoms])` and `compute(atoms)` with the same outputs. The
[limits differ](guide/compute.md#automatic-neighbour-list-reuse) for mixed
precision and for larger structures passed directly on A100 and B200. Compare
[automatic reuse](guide/compute.md#automatic-neighbour-list-reuse) with `skin=0` on
identical frames. Report the first call, list build, warm hits and
unrelated inputs separately. Independent perturbations around one geometry
can still share a list. For [bounded motion](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-auto-motion.md),
compare each default with its own zero-skin control before attributing
a gap to neighbour search. For [centred lists](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-auto-centre.md),
include the extra search on hit 32 when measuring short trajectories.
Compare the number of stored edges before and after the search.
See the [MPA-0 and OMAT-0 results](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-density-auto.md),
the [MP-0 results on three GPUs](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-mp0-auto.md)
and [B200 moving-frame measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-auto-skin-880.md).
See the [native results for small cells](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-auto-small.md)
for moving frames and unrelated inputs.
See the [native results for large cells](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-auto-large.md)
for moving frames and unrelated inputs.
The [8- and 32,768-atom measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-auto-limits.md)
include a sheared cell and memory checks at the upper limit.
For [direct submission after a rebuild](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cuda-cell-submission.md),
compare fixed and changing cells at the same list hit count. Time the
native sequence call separately from the integrator.
See the [B200 comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-promotion-877.md).

For a fixed repeated crystal, time ordinary cell recognition against a
resident graph with unchanged geometry. For a known deformation scan,
include the cost of preparing the reference and report the number of
calls. For independent motion, state whether each method reuses a
neighbour list. See the [paired B200 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-paths-877.md).

Time shape changes separately from independent motion, which usually
fails automatic recognition. For a known symmetry constraint, working
directly on the periodic basis also avoids rebuilding the supercell.
For bounded local movement, compare preparation and warm calls against
the same padded full graph. Scattered mobile sites can remove the saving.
See the [B200 measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/b200-reuse-877.md).

## Initial MI210 measurements

On 11 November 2026, a 512-atom synthetic model on one shared ARCHER2 MI210
(`gfx90a`, ROCm 6.3.4) took 5.59 ms per call in fp64 spline mode and 4.69 ms in fp32
spline mode. Exact radial evaluation took 6.14 ms and 5.18 ms respectively. These
graph-scope timings include transfers and outputs with the neighbour graph cached.
The report records owned device memory and process RSS separately. The later controlled MI210 baseline covers 124 cases on an exclusive allocation. [MI210 baseline tracker](https://github.com/SMTG-Bham/TurboMACE/issues/203)

## Initial Gaudi2 measurements

Warm `compute()` calls in fp32 on one Intel Gaudi2 card (`device="hpu"`, in development), energy, forces and stress, on ASU Sol (gaudi001, November 2026). The first call at a new size compiles device recipes, which are cached on disk; see the [Gaudi2 guide](guide/gaudi.md).

| Model | System | Time per call | Atom-steps/s |
| --- | --- | ---: | ---: |
| MACE-MP-0 medium | 97,556 atoms | 0.42 s | 233k |
| MACE-MP-0 medium | 7,212 atoms | | 306k |
| MACE-OFF23 small | water, 98,304 atoms | 150 ms | 655k |
| MACE-MH-1 | 7,212 atoms | 110 ms | 66k |

## Single-GPU capacity and multi-GPU scaling

When the work varies along two axes, compare ordinary and staggered cuts on
the same ranks. Time the slowest rank and include the initial redistribution
cost over the intended number of steps. Check ghost memory as well as the
ratio of maximum to mean edge count. For an automatic trial on four
ranks, the selector adds half the maximum incoming ghost count and one
sixteenth of the maximum incoming migration count, each divided by mean
owned atoms, to peak work divided by mean work. These weights are
heuristics. Check the actual cost on your interconnect.

On an 80 GB A100, the tiled engine completed three consecutive energy, force and stress
calls on 25.74 million atoms in fp32 and 13.05 million in fp64 (SrTiO₃, MACE-OMAT-0
medium). Untiled capacities were 1.60 million and 0.847 million respectively. The 25,738,940-atom probe took 118.97 s for its third call and used 65.89 GB of pinned host memory. The 26.19 million-atom probe exceeded available memory.

Under the same three-call capacity protocol, untiled Symmetrix-XL 0.2.0 reached 1.352 million (speed profile) and 1.080 million (capacity profile) in fp32, and 0.541 million and 0.446 million respectively in fp64. Tiled Symmetrix-XL 0.2.0 reached 8.86 million in fp32 and 5.46 million in fp64 through its LAMMPS pair style. These capacities were measured by 9 December 2026.

From 131,072 atoms, and before any tiles where memory is short, untiled calls run each wide convolution together with the
linear map after it in blocks of atoms ([`TM_CONV_BLOCKS`](reference/configuration.md)). The largest SrTiO₃ cells
that complete the three calls without tiles with MACE-MPA-0, measured on 1 January 2027:

| GPU | Precision | Without blocks | With blocks | With the harmonics in blocks too |
| --- | --- | --- | --- | --- |
| B200, 183 GB | fp32 | 2,756,840 atoms | 3,893,440 atoms | 4,423,680 atoms |
| B200, 183 GB | fp64 | 1,437,480 atoms | 2,109,375 atoms | 2,372,760 atoms |
| A100, 40 GB | fp32 | 552,960 atoms | 787,320 atoms | 925,965 atoms |
| A100, 40 GB | fp64 | 296,595 atoms | 425,920 atoms | 486,680 atoms |

Where a cell would need tiles even in blocks, the spherical harmonics of the edges stay in memory for one block at a time
([`TM_SPH_BLOCKS`](reference/configuration.md), measured on 2 January 2027). Each pass of a convolution then makes them
again, which costs 1 to 2% of a step but saves the tiles: 4,021,785 atoms in fp32 on the B200 take 1.68 instead of 2.51 s,
and 455,625 atoms in fp64 on the A100 take 0.93 instead of 1.68 s.

With 625,000 atoms on the B200, the peak of the whole GPU falls from 36.6 to 27.3 GiB in fp32 and from 64.6 to 46.0 GiB
in fp64, and a step takes 229 instead of 228 ms and 402 instead of 401 ms. On the 40 GB A100 the fp32 cell fits without
tiles, and a step takes 683 instead of 1,025 ms. Below 131,072 atoms nothing changes unless memory is short: two
blocks cost 0.5 to 2.4% at 20,480 atoms and eight blocks 4 to 12%.

The last layer of these calls also runs its forward and backward passes in the same blocks
([`TM_LAST_BLOCKS`](reference/configuration.md)). MACE-MPA-0 and SrTiO₃ with a new neighbour list in every call, peak of
the whole GPU, measured on 2 January 2027:

| GPU | Precision | Atoms | Blocks | ms, one pass | ms, in blocks | MiB, one pass | MiB, in blocks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B200 | fp32 | 135,000 | 2 | 53.3 | 53.8 | 9,103 | 8,599 |
| B200 | fp32 | 274,360 | 4 | 108.5 | 108.9 | 15,133 | 13,559 |
| B200 | fp32 | 486,680 | 7 | 193.6 | 193.6 | 24,363 | 21,157 |
| B200 | fp64 | 135,000 | 2 | 92.0 | 92.3 | 14,787 | 13,779 |
| B200 | fp64 | 196,520 | 2 | 133.3 | 133.9 | 20,479 | 19,009 |
| A100, 40 GB | fp32 | 274,360 | 4 | 325.6 | 327.1 | 14,556 | 12,982 |
| A100, 40 GB | fp64 | 135,000 | 2 | 276.9 | 278.0 | 15,470 | 14,462 |

![Single-GPU cell capacity by precision, implementation and memory mode](_static/paper/capacity.svg)

Largest completed SrTiO₃ cells on one A100. Every bar is a three-call result.

The domain-scaling runs of November 2026 used one to thirty 40 GB A100 GPUs connected over PCIe and InfiniBand. For a fixed 2.03 million-atom cell, 30 GPUs achieved 90.4% strong-scaling efficiency relative to one GPU. A separate 30-GPU capacity probe completed two MD steps at 270.05 million atoms with host offload. See the [large systems guide](guide/large-systems.md) and the [checked-in scaling records](https://github.com/SMTG-Bham/TurboMACE/tree/452e07e1/tests/fixtures/benchmarks/sulis-dd-2026-11).

![Strong and weak scaling of molecular dynamics from one to thirty A100 GPUs](_static/multi_gpu/speedup30.png)

Strong scaling keeps the total system size fixed. Weak scaling keeps the work per GPU fixed.

The [domain scaling tables](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/domain-scaling-2026-12.md)
compare repeated SrTiO₃ runs within a single B200 node and across A100 nodes.
On eight B200s, strong-scaling efficiency reached 89.38% at 172k atoms per
GPU and 60.72% at 15k. Weak scaling at 1M atoms per GPU reached 86.92%.
Use `turbomace bench domain --scaling` to check energy traces and reproduce the rates.
For a separate `--prof` run, check `turbomace bench domain --rank-summary`
before attributing time to imbalance or transfers. The [archived profiles](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/domain-scaling-2026-12.md#check-profile-coverage)
include an eight-GPU case with measurements from only one rank.

## CPU engine

On AVX-512, compare force and stress calls with the default and
`TM_CONV_BWD_ZMM=0` in separate processes. The receiver and paired-edge
backward kernels use 64-byte vectors from 64 channels when a row fits
whole pairs of vectors. Energy-only calls skip that work. Keep the forward
kernel setting fixed. See the [r2SCAN measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cpu-conv-backward-avx512.md).

The AVX-512 backward kernels evaluate an edge's radial spline in
registers. The kernels for AVX2 and older read the weights of a path,
which are formed once just before them (`TM_ISA=v3` and `TM_ISA=base`
select these kernels on an AVX-512 machine). Compare `TM_CONV_BWD_ROWS=0` and `TM_CONV_BWD_ROWS=1` in separate
processes, first with `TM_BSPLINE=1` (quintic) and then with
`TM_BSPLINE=0` (cubic). Use `engine.memory_report()` to check the table
format. Request forces and stress, and change the coordinates between
calls so that the edges read different rows. Energy should keep the same
bits within each format. The order of the backward sums changes.

In fp32, AVX-512DQ builds reduce each 16-lane angular derivative in
registers. The additions still pair the lower half with the upper half
at every step. See the [reduction measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cpu-angular-sums.md).

The CPU one-pass backward kernel skips the angular sum for identity
couplings. The [paired-edge measurements](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/cpu-direct-harmonics.md)
compare the same files with identical folding and precision settings.
The shortcut does not apply to energy-only calls.

The generated measurements below cover energy, forces and stress on a prebuilt graph
on one Xeon socket. The controlled CPU runs use commit `30d33575` and GCC 13.3. These are historical measurements. Later CPU changes are outside their scope, and the CPU code comparison used Symmetrix-XL 0.1.2. Each comparison names its model, CPU and thread count.

<details>
<summary>CPU throughput by model, socket and precision</summary>

[View the full table](_generated/cpu.md)

</details>

<details>
<summary>CPU comparison with Symmetrix-XL and mace-torch</summary>

[View the full table](_generated/cpu_codes.md)

</details>

## Batched relaxation and MD

Independent [umbrella windows](guide/md.md#batch-independent-umbrella-windows)
can share a force evaluation. A single window uses scalar parameters even
when supplied as one-element lists. Time the whole batch and divide by its window
count for amortised time per window. Compare `MDStats.graph_chunks` and
`host_syncs` at matching log intervals and include any automatic splits.

For rattled 512-atom MgO cells, fp32 on one A100-80GB, the native drivers took
0.668 s per structure for relaxation and 2.13 s per structure for 1,000 MD steps
(29–30 October 2026).
These were single runs on a shared cluster. The following tables include neighbour
lists and show the exact workloads, structure sizes and software versions.

[View the MD and relaxation measurements](_generated/benchmarks.md)

For [quartic NVE](guide/md.md#opt-in-quartic-nve), measure physical time simulated
per wall second including fitting and graph capture. Compare from the same initial
state at a full-force timestep that passes the same accuracy checks. Report the
observation interval and any differences in logging. An outer step spans 8 fs.

## Match the work in each comparison

Measure a force call on a fresh composition and again after another composition has used the same model. CUDA selects the first-layer basis from the active species. The prepared spline tables can still grow. Include alternating compositions to measure cache reuse. Keep graph construction, requested outputs, model precision and repeated-environment settings identical. Separate setup from steady-state calls.

For displacements include graph searches and unpacking. For constrained relaxation time the full run to the same force threshold and record rebuilds. For large CUDA systems report device memory, host pinned memory and elapsed time separately. Streamed offload trades additional transfers for a smaller node arena.

For CUDA device builds, compare element additions with and without `TM_TABLE_INCR=0`. The profile reports how many pair tables were copied. Include both buffers in peak VRAM measurements.

For MACE-OMAT-0 medium, run `python -m bench.cuda_spline_tables grow "$TM_OMAT_TMACE" --verify-growth --sets 8 12 --add 3 --repeats 4 --output growth.json` on an idle CUDA device. This compares the same final element set across incremental preparation, a forced rebuild and a fresh engine. It checks logical coefficients and deterministic outputs separately before timing. Both growth paths search the grid from scratch. Inspect the reuse count even when the timing comparison passes.

Compare CUDA table choices with `TM_CUDA_QUINTIC=0`, `=1` and the default. Use the same element sequence, report time spent on both searches and include the materialised per-edge weights in peak memory. Check `TM_DEBUG=1` for the selected polynomial and coefficient bytes.
