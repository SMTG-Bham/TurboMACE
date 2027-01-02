# Dense two-species CUDA fp32 spline convolution

19 December 2026. [Automatic neighbour reuse](cuda-density-auto.md)
left a gap on fixed-cell MgO with MPA-0 and OMAT-0 medium. Both builds
here already reuse lists. The only engine change is how existing
convolution kernels divide work. Existing exports, fit, validation,
cutoff and neighbour-list policy are unchanged.

At 1,000 atoms the B200 saved 4.86–5.58% on fixed-cell trajectories
and moved ahead of Symmetrix. All three A100 allocations showed a
2.04–3.15% saving there, with Symmetrix still ahead. At 1,728 atoms
the B200 saved 7.02–7.45%. The A100 results at 1,728 atoms and on
moving cells changed sign when we swapped processes. We count neither
as an A100 speedup. At 1,728 atoms the A100 schedule is unchanged.

## Native trajectories

Times are median milliseconds per frame for energy, forces and stress.
The ratio divides Symmetrix wall time by TurboMACE wall time, so values
above one favour TurboMACE. Compare the old and new times **within**
each row. The baseline here is a fresh run. The ratios in the earlier
study came from separate runs.

### Fixed cell, 1,000 atoms

| GPU | Model | Old ms | New ms | Saved | Hits | Symmetrix ms | Old ratio | New ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 0.7090 | 0.6746 | 4.86% | 64/64 | 0.6968 | 0.983× | 1.033× |
| B200 | OMAT-0 | 0.7091 | 0.6695 | 5.58% | 64/64 | 0.6972 | 0.983× | 1.041× |
| A100 | MPA-0 | 1.6571 | 1.6171 | 2.41% | 64/64 | 1.5744 | 0.950× | 0.974× |
| A100 | OMAT-0 | 1.6652 | 1.6127 | 3.15% | 64/64 | 1.5764 | 0.947× | 0.978× |
| A100 repeat | MPA-0 | 1.6749 | 1.6314 | 2.60% | 64/64 | 1.5639 | 0.934× | 0.959× |
| A100 repeat | OMAT-0 | 1.6454 | 1.6119 | 2.04% | 64/64 | 1.5563 | 0.946× | 0.966× |
| A100 control | MPA-0 | 1.6753 | 1.6359 | 2.35% | 64/64 | 1.5694 | 0.937× | 0.959× |
| A100 control | OMAT-0 | 1.6440 | 1.6091 | 2.12% | 64/64 | 1.5617 | 0.950× | 0.971× |

### Fixed cell, 1,728 atoms

| GPU | Model | Old ms | New ms | Saved | Hits | Symmetrix ms | Old ratio | New ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 1.1588 | 1.0775 | 7.02% | 42/48 | 1.0822 | 0.934× | 1.004× |
| B200 | OMAT-0 | 1.1581 | 1.0718 | 7.45% | 42/48 | 1.0819 | 0.934× | 1.009× |
| A100 | MPA-0 | 2.5996 | 2.6545 | -2.11% | 42/48 | 2.5404 | 0.977× | 0.957× |
| A100 | OMAT-0 | 2.6027 | 2.6412 | -1.48% | 42/48 | 2.5535 | 0.981× | 0.967× |
| A100 repeat | MPA-0 | 2.6495 | 2.6834 | -1.28% | 42/48 | 2.5080 | 0.947× | 0.935× |
| A100 repeat | OMAT-0 | 2.6725 | 2.7146 | -1.58% | 42/48 | 2.5150 | 0.941× | 0.926× |
| A100 control | MPA-0 | 2.6487 | 2.6018 | 1.77% | 42/48 | 2.5046 | 0.946× | 0.963× |
| A100 control | OMAT-0 | 2.6379 | 2.6058 | 1.22% | 42/48 | 2.5033 | 0.949× | 0.961× |

### Moving cell, 1,000 atoms

| GPU | Model | Old ms | New ms | Saved | Hits | Symmetrix ms | Old ratio | New ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | 0.8717 | 0.8405 | 3.58% | 55/64 | 9.3079 | 10.678× | 11.075× |
| B200 | OMAT-0 | 0.8708 | 0.8360 | 3.99% | 55/64 | 9.3453 | 10.732× | 11.178× |
| A100 | MPA-0 | 1.8520 | 1.8861 | -1.84% | 55/64 | 12.2913 | 6.637× | 6.517× |
| A100 | OMAT-0 | 1.8519 | 1.8748 | -1.24% | 55/64 | 12.2878 | 6.635× | 6.554× |
| A100 repeat | MPA-0 | 1.8964 | 1.9126 | -0.86% | 55/64 | 12.4158 | 6.547× | 6.491× |
| A100 repeat | OMAT-0 | 1.9092 | 1.9342 | -1.31% | 55/64 | 12.6974 | 6.651× | 6.565× |
| A100 control | MPA-0 | 1.9213 | 1.8338 | 4.55% | 55/64 | 12.1070 | 6.302× | 6.602× |
| A100 control | OMAT-0 | 1.9036 | 1.8180 | 4.50% | 55/64 | 12.3322 | 6.478× | 6.783× |

[Native samples](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-dense-replay.csv) include atom-steps/s, input
hashes, skin widths, list hits, memory and maximum absolute differences.
Both builds saw identical frames and had the same list hit counts and
widths on the verification pass. The large moving-cell ratio already
existed before this change. The fixed-cell B200 lead at 1,728 atoms is
below 1% and too small to call a reliable win.

### Protocol

Use the [previous MgO frame recipe](cuda-density-auto.md) with 5 or 6
repeats of cubic rocksalt per axis, 4.21 Å lattice spacing and 0.01 Å
rattle (seed 13). Generate each trajectory once using `skin=0` in
the process that also hosts Symmetrix. Use 300 K Maxwell velocities (NumPy RandomState 31),
remove centre-of-mass motion and take 1 fs velocity Verlet or Berendsen
NPT steps. Replay positions and cell in order. Time native
`compute([atoms], forces=True, stress=True)` with default skin and the
public Symmetrix 0.3.1 experimental float32 evaluator (energy, forces
and virial). Exclude model loading, frame generation and integration.

Use separate processes for the two builds, with Symmetrix in the
baseline process except in the A100 control. Clear both lists before the initial untimed
pass. At 1,000 atoms in NVE also exercise five untimed three-frame
starts with cleared lists. Run all six permutations of the three arms,
30 warm-ups per block, then 64 frames (48 at 1,728 atoms), CUDA
synchronisation at both ends and a monotonic wall clock. Take the
median of the six block means. The B200 trajectory results use job
1023584 throughout. Discard the earlier replay in 1023583 because only
one process reset its list on changing trajectories. The static suite
and profiles in 1023583 ran in independent processes.

BlueBEAR jobs 65126397 (A100) and 65128078 (A100 repeat) use the
same process assignment. Job 65128262 (A100 control) reverses that
assignment. The candidate generates the frames with `skin=0` and
shares a process with Symmetrix. Both builds still evaluate exactly
the same frames within each comparison. Only the static gate changes
its warm-up count. No process shares a live model between builds.

## Static comparison and 3% gate

Signed change in median wall time, negative for a speedup. The last
column gives the maximum worker RSS before validation across the four
sizes and scopes, old → new. The 512-atom row and SM86 are controls.
The A100 change ends at 1,023 atoms.

| GPU | Model | 512 | 1,000 | 1,000 graph | 1,728 | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B200 | MPA-0 | +0.04% | -5.91% | -5.79% | -8.78% | 988.9 → 989.9 |
| B200 | OMAT-0 | -0.18% | -5.94% | -5.84% | -8.79% | 988.5 → 987.6 |
| A100 | MPA-0 | +0.06% | -0.86% | -1.68% | -0.06% | 1040.5 → 1041.3 |
| A100 | OMAT-0 | +9.40% | -1.88% | -1.47% | +0.58% | 1062.3 → 1064.2 |
| RTX3060 | MPA-0 | -1.28% | +1.08% | -0.28% | +0.34% | 4454.8 → 4455.6 |
| RTX3060 | OMAT-0 | +0.22% | -1.21% | -0.68% | +0.46% | 4481.2 → 4477.1 |
| A100 repeat | OMAT-0 | +9.04% | -1.39% | -1.47% | +0.11% | 1061.7 → 1062.3 |
| A100 control | MPA-0 | +0.01% | -1.69% | -1.75% | +0.01% | 1041.1 → 1043.7 |
| A100 control | OMAT-0 | -0.10% | -2.09% | -1.55% | +0.21% | 1060.8 → 1061.3 |

The initial comparison passed 23 of 24 rows. BlueBEAR job 65126397
failed the 3% gate for OMAT-0 at 512 atoms. The baseline went from
about 0.972 to 0.887 ms after three samples, and the trial reached
0.887 ms only on the last sample. The medians differed by 9.4%.
Neither build takes the new A100 branch at 512 atoms. The cause of
the timing transition is unknown. Job 65128078 repeated the four
OMAT-0 cases with the same binaries on another allocation, trial
first, including a separate untimed warm-up process before each suite.
The 512-atom median difference repeated at 9.04%. Both sets of
samples again reached 0.887–0.888 ms, with the transition straddling
the median. Keep both failures in the record. For job 65128262
change only `defaults.warmup` from 40 to 640 in the suite configuration
for **both** builds and run all eight cases, trial first. This checks
the steady state after the transition inside each worker. All eight
comparisons passed, including OMAT-0 at 512 atoms (0.88470 → 0.88377 ms).
The 1,000-atom end-to-end reductions of 1.69% and 2.09% persisted.
Use the longer warm-up for A100 steady-state comparisons on these nodes.
The longer configuration has SHA-256
`d5d9b3ac5686f1dd56e19e6a4ae20724396258fa3304ba141b46b376404868cd`.

[Static samples](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-dense-schedule.csv) give each wall time, rate,
peak RSS, peak Torch allocation, device snapshot, parity and gate
result. Device snapshots include other processes and are not peaks.
Torch excludes native CUDA allocations. Native CUDA peak usage was
unavailable. The native replay uses cumulative process peaks, including
the other evaluator in the process that generates frames. Use the isolated suite for
memory comparisons.

Run the [MgO matrix](../configs/cuda_mgo.json) separately for each
export, with one host thread, 40 warm-up calls and nine blocks of 40
synchronised calls. The graph case uses a prebuilt graph. Other static
cases include neighbour handling and transfers. Run the following in
each build and compare on the same machine, GPU, model and settings.

```sh
python -m bench.suite run --config bench/configs/cuda_mgo.json --model "$MODEL" --require-all --output "$REPORT"
python -m bench.suite compare base.json trial.json --output diff.json
```

### Accuracy

The maximum absolute differences from the old build on identical
trajectory frames were 2.31e-08 eV/atom, 8.83e-07 eV/Å, 4.39e-09 eV/Å³ for
energy per atom, force and stress components. For the candidate against
TurboMACE CPU exact radial on the static suite they were
1.23e-07 eV/atom, 2.56e-06 eV/Å, 7.36e-09 eV/Å³. This checks backend parity.
Symmetrix supplied timing only. Both builds report the same sampled
stored spline errors, about 1.18e-7 for MPA-0 and 1.60e-7 for OMAT-0.
The fp32 coefficient rounding diagnostic exceeds the requested 1e-7
fit tolerance on these exports. No validation criterion was relaxed.

## Why these schedules

CUDA event medians for a separate 1,000-atom moving MgO probe, in ms
before → after. Use `TM_PROFILE=1 TM_DEBUG=1`, the same starting cell
and a cumulative uniform displacement in [−0.003, 0.003] Å on each
coordinate (NumPy default_rng seed 29). Discard 32 calls and take the
last 32, ignoring empty profile flushes. Each convolution time covers
both layers. Device sums with profiling enabled exclude host overhead
and do not represent graph replay wall time.

| GPU | Model | Forward ms | Backward ms | Device sum ms |
| --- | --- | ---: | ---: | ---: |
| B200 | MPA-0 | 0.1850 → 0.1570 | 0.2440 → 0.2360 | 0.9680 → 0.9210 |
| B200 | OMAT-0 | 0.1850 → 0.1550 | 0.2440 → 0.2360 | 0.9655 → 0.9175 |
| A100 | MPA-0 | 0.4520 → 0.4580 | 0.5810 → 0.6320 | 2.1690 → 2.3290 |
| A100 | OMAT-0 | 0.4850 → 0.4575 | 0.6420 → 0.6420 | 2.3780 → 2.3475 |
| RTX3060 | MPA-0 | 1.6620 → 1.8120 | 2.5310 → 2.7360 | 7.8985 → 8.5455 |
| RTX3060 | OMAT-0 | 1.6005 → 1.6090 | 2.5685 → 2.5830 | 7.9225 → 7.9605 |
| A100 repeat | OMAT-0 | 0.4840 → 0.4425 | 0.6340 → 0.6130 | 2.3550 → 2.2540 |
| A100 control | MPA-0 | 0.4880 → 0.4580 | 0.6310 → 0.6310 | 2.3480 → 2.3200 |
| A100 control | OMAT-0 | 0.4850 → 0.4570 | 0.6360 → 0.6360 | 2.3600 → 2.3280 |

The RTX 3060 control has an outlying first MPA-0 profile. A second
sequence on the same desktop gave device sums of 7.9675, 7.9475,
7.9570 and 7.9860 ms (trial, base, base, trial). The 8.2% increase
in the first profile did not repeat. The gate above uses the original
unprofiled wall times. Neither new schedule runs on SM86.

A [screen of MPA-0 device graphs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-dense-screen.csv) varied the
number of atoms from 896 to 1,728 and the mean stored degree from
80.6 to 126.2, including skin. Scale the lattice and pad the 6 Å list
using (1, 0.04), (1, 0.61), (0.96, 0.14) and (1.08, 0.35), with
0.035 Å rattle and seed 13. Time 45 calls after 30 warm-ups in each
of three passes (forward, reverse, forward arm order). Check force
differences below 1e-5 eV/Å. These exploratory trials select settings
only. The clean production builds above provide the acceptance tests.

- On A100, ordering 128-row slabs by channel with one forward group
  (`SLAB1,F1`) saved 2.00–2.94% at 896 and 1,000 atoms. Larger cases
  already used this schedule. Four forward groups (`F4`) lost time
  on larger cases and were discarded.
- On B200, two channels per lane (`PAIR1`) plus four receiver groups
  (`J4`) saved 4.26–10.54% across the 24 graphs. Pairing applies above
  six through twelve atoms per SM. Only the region below eight needed
  a reduction from eight to four receiver groups.
- Both changes require automatic fp32 spline tuning on an eligible
  complete binary graph. See [configuration](../../docs/reference/configuration.md)
  for restrictions. [Lean](https://github.com/SMTG-Bham/TurboMACE/blob/1d37e3a67/proofs/DenseSchedule.lean) checks
  channel and row indexing and the interleaved sum over an exact ring.
  Atomic additions can round differently. The [CUDA test](../../tests/backends/cuda/test_cuda_dense_schedule.py)
  checks dispatch, fallback and position changes on a retained graph.

## Revisions and environments

- Base `834e025dd07fb70086bb4c2ce27fae48e5222569` adds the fixture
  to `8d78f6e1433de5b926ca4ac39fd966194c789d88` with identical engine.
  Candidate is that base with only `cpp/src/cuda/cuda_conv.cu` replaced
  by Git blob `515ed34dcb94dac59368eba519d4bd2050b1ff0f` (SHA-256
  `e92941f23b10c89893f5dd0e8a3a3cbb3300c0a085d778d98812c77023447cf5`).
  Recompile the fp32 convolution translation unit and relink using the
  same native build. Cluster staging directories have no Git metadata.
- [Run manifest](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-dense-runs.csv) records job IDs, hardware, driver,
  compiler, packages, model, program and both extension hashes. Models
  are paired within a row. Export bytes can differ between sites.
  BlueBEAR A100 jobs 65126397, 65128078 and 65128262 ran on
  bear-pg0102u30a, bear-pg0102u31a and bear-pg0102u10a respectively.
  Baskerville B200 jobs 1023583 and 1023584 ran on different GPUs on
  ncr-gpu02. The RTX 3060 control ran under WSL2 on a desktop
  without a competing CUDA compute job.
- SHA-256 of the suite is `33b049a893947cd9e9da4750592fccb4bde52751701e5f3dd6a42e17429b06fa`.
  The matched replay harness was `cf9194936027c005a70d55149a5ec7920073d2195d5a7b3777ba287eb740a58f`
  with frame driver `1594b4ad1b2c8932e822bb7b056e1f2f3a9d827d08524cd1ab488bcde00de8a7`.
- The exploratory screen used `8d78f6e1433de5b926ca4ac39fd966194c789d88`
  with temporary schedule overrides (convolution source SHA-256
  `ddd3dac6147b168c1cf0a613578bb579a241b6d25087ad7d544c6c3a0b7484c5`).
  Jobs 65126038 and 1023574 built the variants. Jobs 65126194 and
  1023580 ran the screen with driver SHA-256
  `84b230a69262716406778096e4183f01215825423b8871955c0ad3f61b5618a7`. No experimental switches remain.
