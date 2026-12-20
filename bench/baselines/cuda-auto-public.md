# CUDA default comparison after extending checked reuse

19 December 2026. The [size](cuda-auto-limits.md) and
[motion](cuda-auto-motion.md) changes apply to native force calls on
existing exports. The acceptance gates compare successive versions of
TurboMACE. Here we remeasure the two changes together against the
public Symmetrix 0.3.1 API. The [element-history experiment](cuda-auto-refit.md)
is excluded.

## Native wall time

Each entry is Symmetrix time divided by TurboMACE time for
**MPA-0 / OMAT-0**. Above 1 means TurboMACE finished sooner. A difference
near 1 should be treated cautiously. The [48 comparisons](cuda-auto-public.csv)
give milliseconds, atom-steps/s, matched fixture and file hashes, reuse
counts and errors. Peak process RSS, PyTorch peaks and device snapshots
cover both engines in one process. They cannot be used to compare their
individual allocations.

| MgO atoms and motion | RTX 3060 | A100 | B200 |
|---|---:|---:|---:|
| 8 smooth | 1.13× / 1.24× | 1.08× / 1.08× | 1.24× / 1.25× |
| 64 smooth | 0.86× / 0.92× | 0.96× / 0.94× | 1.25× / 1.20× |
| 128 smooth | 0.84× / 0.87× | 0.87× / 0.89× | 1.12× / 1.11× |
| 216 smooth | 1.08× / 1.12× | 0.98× / 0.98× | 1.05× / 1.08× |
| 1,000 jump | 1.11× / 1.20× | 0.93× / 0.94× | 0.96× / 0.96× |
| 1,000 fast | 1.14× / 1.22× | 0.93× / 0.94× | 0.97× / 0.95× |
| 17,577 smooth | 1.11× / 1.14× | 1.11× / 1.12× | 1.28× / 1.28× |
| 32,768 smooth | 1.11× / 1.14× | 1.12× / 1.12× | 1.29× / 1.30× |

The two ends of the tested size range now favour TurboMACE on all
three GPUs. At 64 and 128 atoms both models still trail on the desktop
and the A100. At 1,000 atoms with jumps or fast motion, both cluster
GPUs still trail despite the reduction in searches.

For OMAT-0 at 32,768 atoms on the RTX 3060 the table uses four cycles
per engine in a fresh process. The initial run after MPA-0 measured
182.215 / 422.589 ms (2.32×) with 12,139 of 12,288 MiB in use. The
same frame and model hashes in isolation gave 180.493 / 205.380 ms
(1.14×) with 8,904.5 MiB in use. The change coincided with much lower
device usage. These observations do not establish the cause.

Each pair runs on the same GPU, alternating order. Request energy,
forces and stress with fp32 features and one MgO system. Compare
`compute([atoms])` to `MACEFoundation(...).evaluator.compute(...)`.
Use both defaults. Discard the first call and one warm cycle, then
time six 32-frame cycles per engine through 1,000 atoms and two above
that except for the isolated repeat. Synchronise the device at the cycle boundaries. For the large
cases the small sample count limits precision. No ASE timings here.

On frames 0, 15 and 31 the maximum absolute differences against
a fresh TurboMACE list were 3.458e-07 / 1.21e-06 / 4.716e-08 for TurboMACE and 3.444e-07 / 6.288e-06 / 8.561e-08 for Symmetrix,
in eV/atom, eV/Å and eV/Å³. This cross-check uses the same input
frames. It does not establish agreement with an independent oracle. The fp32
stored-table diagnostics still include coefficient rounding. For
example the isolated OMAT-0 run reported 1.6e-7 against the 1e-7
spline target. No fitting or validation threshold changed.

## Matching the skin

Symmetrix 0.3.1 already uses a 1 Å default skin. Its internal rebuild
counts are unknown. The following earlier MPA-0 screen uses 1,000
atoms and shows **TurboMACE / Symmetrix ms**. For this table only,
the TurboMACE default predates both changes. Use explicit zero on
both sides for a fresh search. For positive values the experimental
driver fixes TurboMACE's automatic build width and passes the same
skin to the public Symmetrix constructor. This retains each engine's
own validity checks and submission path. The [width data](cuda-auto-widths.csv)
also show the 0.8 Å trial. This screening loop sampled TurboMACE
list metadata during timing. Use the separate gates for decisions.

| GPU | Motion | Prior default | Fresh | 0.16 Å | 1.0 Å |
|---|---|---:|---:|---:|---:|
| RTX 3060 | smooth | 5.907 / 6.435 | 8.171 / 12.005 | 5.881 / 6.332 | 6.243 / 6.405 |
| RTX 3060 | fast | 8.302 / 9.232 | 9.961 / 15.056 | 8.657 / 11.180 | 8.305 / 9.141 |
| RTX 3060 | jump | 10.896 / 10.025 | 11.130 / 16.222 | 11.308 / 15.964 | 9.183 / 10.005 |
| A100 | smooth | 1.532 / 1.735 | 2.344 / 11.093 | 1.521 / 1.580 | 1.667 / 1.746 |
| A100 | fast | 1.718 / 1.713 | 2.347 / 10.986 | 1.863 / 4.922 | 1.688 / 1.573 |
| A100 | jump | 2.688 / 1.587 | 2.463 / 10.971 | 2.452 / 11.102 | 1.702 / 1.706 |
| B200 | smooth | 0.618 / 0.695 | 1.230 / 8.013 | 0.618 / 0.693 | 0.728 / 0.698 |
| B200 | fast | 0.767 / 0.689 | 1.241 / 7.942 | 0.887 / 3.208 | 0.735 / 0.685 |
| B200 | jump | 1.258 / 0.687 | 1.242 / 7.944 | 1.224 / 8.043 | 0.733 / 0.687 |

## Remaining small systems

The [control screen](cuda-auto-controls.csv) varied one setting per
process on MPA-0 with a default repeat at the end. Each case used
one warm cycle and seven timed 32-frame cycles. The [device profiles](cuda-auto-profiles.csv)
come from separate `TM_PROFILE=1` runs, averaging 32 calls after 32
warm-ups. Profiling disables graph replay. The receiver pass is part
of the backward convolution time. Device sums cannot be substituted
for end-to-end time.

At 128 atoms the profiled forward and backward convolutions together
took 0.874 ms on the RTX 3060 and 0.270 ms on the A100. These calls
already reuse the list. The forward channel override
`TM_FWD_CPT=2` took 1.146 ms end to end on the RTX 3060 compared
with 1.209 and 1.173 ms in the default runs. It also raised the
216-atom time from 1.426 to 1.553 ms. On the A100 it raised the
128-atom time from 0.441 to 0.487 ms, with a 0.468 ms default repeat.
The A100 default drift alone exceeds 3%. None of the controls gave
consistent improvements across these sizes and devices. Keep the
current schedule. Profile convolution kernels with the same topology
before testing another portable schedule.

## Provenance

- Combined branch revision `ba24f2b62c58d56da15a0e2068e262a7b5aa890b`.
  Staging used identical inference files to that revision. The
  [workload driver](../cuda_workloads.py) uses `case_run` and
  `Case("MgO", n, motion)`. Some export digests differ
  across machines. Only compare engines and revisions within a row.
- Public rechecks used `rtx-refit`, BlueBEAR 65140783 and Baskerville
  1023909 before enabling the discarded refit trial. Profile and
  scheduling runs used `rtx-checkpaths`, 65140924 and 1023910.
- Width screen on `c3693cac251c7e7a4aff524fe5f508aa5b74c1cb` in
  `widths.jsonl` on the desktop and jobs 65140467 and 1023899.
  Median of three cycles after discarding the first. All timings
  exclude model loading and compilation.
