# CUDA spline search and quintic reads

Compared with #1036 (`bd644417`) on a single GPU in each allocation.
All three changes were built separately from the same source, then together.
The default spline budget and tolerance stayed fixed. These results cover
MPA-0 medium with 1,794 radial outputs. They do not predict gains on every
model or GPU.

## Individual changes

Before and after, 1,536 atoms and 30 elements. The first column times the
first compute after loading in automatic mode with a fresh grid search.
The second times repeated calls with quintic forced. The last compares the
median of two validated cache hits with a subsequent uncached build on the
same binary, again with quintic forced. The independent runs included debug
diagnostics and are indicative. Use the combined runs for absolute timings.

| Device | Precision | Early stop, ms | Paired reads, µs | Grid reuse, ms |
| --- | --- | ---: | ---: | ---: |
| A100 | fp32 | 2,218 → 892 | 4,966 → 4,852 | 517 → 506 |
| A100 | fp64 | 3,275 → 698 | 9,935 → 9,716 | 471 → 454 |
| B200 | fp32 | 1,502 → 447 | 2,123 → 2,051 | 150 → 143 |
| B200 | fp64 | 1,905 → 320 | 3,398 → 3,257 | 152 → 144 |

Forced quintic on small A100 tables was close to flat in steady state.
Individual startup samples varied by up to 12% for the 2- and 8-element
forced cases. Paired reads apply to evaluation after construction.

## Combined build

Automatic table selection with `TM_TABLE_CACHE=0`. Timings exclude model
loading and use a warm kernel cache. Each row compares the two binaries
on the same device, in baseline, candidate, candidate, baseline order.
On each fresh model we timed the first energy, force and stress call,
warmed up with 12 moving frames and took the median of three medians
of 48 calls. The table shows medians across the two processes per build.

| Device | Precision | Elements | First call, ms | Repeated, µs | Atom-steps/s, millions |
| --- | --- | ---: | ---: | ---: | ---: |
| A100 | fp32 | 2 | 737.6 → 963.9 | 1,621.7 → 1,668.2 | 0.947 → 0.921 |
| A100 | fp32 | 8 | 1,089.9 → 1,043.8 | 2,204.6 → 2,203.4 | 0.697 → 0.697 |
| A100 | fp32 | 12 | 1,631.3 → 1,675.6 | 2,339.9 → 2,340.8 | 0.656 → 0.656 |
| A100 | fp32 | 30 | 1,453.8 → 889.1 | 4,968.4 → 4,852.3 | 0.309 → 0.317 |
| A100 | fp64 | 2 | 703.2 → 669.2 | 3,394.7 → 3,387.0 | 0.452 → 0.453 |
| A100 | fp64 | 8 | 1,363.2 → 1,337.8 | 4,092.7 → 4,091.1 | 0.375 → 0.375 |
| A100 | fp64 | 12 | 3,221.6 → 2,257.4 | 5,376.3 → 5,378.9 | 0.286 → 0.286 |
| A100 | fp64 | 30 | 3,254.6 → 699.6 | 9,947.0 → 9,749.6 | 0.154 → 0.158 |
| B200 | fp32 | 2 | 58.8 → 60.9 | 671.6 → 671.0 | 2.287 → 2.289 |
| B200 | fp32 | 8 | 123.9 → 124.0 | 953.4 → 952.4 | 1.611 → 1.613 |
| B200 | fp32 | 12 | 237.1 → 235.2 | 883.0 → 882.2 | 1.740 → 1.741 |
| B200 | fp32 | 30 | 782.9 → 395.9 | 2,123.1 → 2,057.0 | 0.723 → 0.747 |
| B200 | fp64 | 2 | 56.5 → 55.8 | 1,129.9 → 1,130.5 | 1.359 → 1.359 |
| B200 | fp64 | 8 | 177.1 → 171.8 | 1,452.7 → 1,451.6 | 1.057 → 1.058 |
| B200 | fp64 | 12 | 548.2 → 362.0 | 1,713.2 → 1,713.2 | 0.897 → 0.897 |
| B200 | fp64 | 30 | 1,898.4 → 313.8 | 3,406.0 → 3,262.6 | 0.451 → 0.471 |

A 3.7% first-call increase on B200 fp32 with two elements was 0.4% in a
separate check over 20 fresh models per build (44.29 → 44.49 ms).
The matching eight-element check gave 120.10 → 120.68 ms.
On A100 the same check showed a startup cost at two elements (563 → 612 ms)
and eight elements (958 → 1,009 ms). This is a tradeoff for short runs.
The two-element case retains its cubic table and is ineligible for grid reuse.

In the first automatic A100 small-cell comparison, 512-atom fp32 took
636 → 697 µs (+9.6%) and fp64 took 1,030 → 947 µs (−8.1%).
To check whether the changes persisted, we ran both orders after 600 warm-up
calls with 41 samples of 32 iterations. All eight comparisons were between
−0.27% and +0.15%, including the original fp32 case (634 → 633 µs and
633 → 633 µs). The forced quintic A100 suite and both B200 suites passed
the 3% threshold in the original configuration.

## Memory and validation

A separate `TM_PROFILE=1` run sampled GPU memory with NVML every
millisecond. Host RSS is the process high-water mark through the second
30-element automatic call sequence, including the earlier cases. Both
columns are in MiB. Shorter allocation spikes can escape sampling.

| Device | Precision | Peak GPU | Peak RSS |
| --- | --- | ---: | ---: |
| A100 | fp32 | 4,342 → 4,342 | 2,987 → 2,843 |
| A100 | fp64 | 7,384 → 7,384 | 8,505 → 8,356 |
| B200 | fp32 | 4,517 → 4,517 | 1,191 → 1,076 |
| B200 | fp64 | 7,561 → 7,561 | 1,449 → 1,339 |

The 30-element B200 profiles retained 230 pair tables and 41,954 intervals
in fp64. The first automatic radial preparation fell from 1,869 to 294 ms.
The checked grid stores interval counts only. Coefficients are rebuilt
and tested. The deterministic checks compare energies, forces and stress
with the alternative path, including a corrupted hint and tiled replay.

## Reproduction

Use four OpenMP threads, one BLAS thread, a release build and a single
visible GPU. The B200 ran CUDA 13.3 on Baskerville, the A100 ran CUDA 12.6
on BlueBEAR. Use `bench/cuda_spline_tables.py` from main at `50d10a15`
for the `cell(SETS[n])` fixtures. They are rattled 8 × 8 × 6 conventional
fcc cells with deterministic element assignments. Update positions by
uniform displacements within ±0.003 Å of the initial positions using
NumPy's default random generator with seed zero. Call `model.compute`
with forces and stress enabled on a CUDA spline model.

Set `TM_CUDA_GRID_PRUNE=0` or `TM_CUDA_QUINTIC_PAIRS=0` before loading
to disable one optimisation. Force quintic with `TM_CUDA_QUINTIC=1`.
For the independent small-cell regression check, run `bench.suite` with
graph scope, EFS outputs, structure repeats 4 and 5, fp32 and fp64,
20 warm-ups, 15 samples and 16 iterations. Compare baseline and candidate
with a 3% threshold separately for automatic and forced quintic.
