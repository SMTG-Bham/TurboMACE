# Native NVE reductions in fresh CUDA processes (#896)

Baskerville B200, 16 December 2026, Python 3.12.16, CUDA 13.3 and
PyTorch 2.15.0+cu132. The baseline is b2c82a26, including the
[SM100 spline products](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-fresh-896.md). Both variants use the
same table settings. These measurements compare native TurboMACE
before and after the driver change.

| Statistic | 16 steps, base | 16 steps, new | 500 steps, base | 500 steps, new |
|---|---:|---:|---:|---:|
| Model loading (ms) | 122.25 | 104.69 | 98.70 | 97.63 |
| First trajectory (ms) | 143.97 | 117.58 | 311.17 | 277.85 |
| Warm trajectory (ms) | 8.88 | 8.82 | 168.49 | 160.82 |
| Startup overhead (ms) | 135.37 | 109.20 | 130.98 | 109.02 |
| Loading and first trajectory (ms) | 266.17 | 230.13 | 417.86 | 393.18 |
| Warm atom-steps/s | 922,330 | 929,166 | 1,526,398 | 1,592,596 |
| Maximum RSS (bytes) | 1,049,452,544 | 998,375,424 | 1,051,541,504 | 998,367,232 |
| Maximum PyTorch allocation (bytes) | 919,040 | 919,552 | 1,539,584 | 1,540,096 |

[All 48 processes](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-reduce-896-runs.csv) used 512 Si atoms, 300 K
velocities from seed 1405, a 1 fs step, centre-of-mass projection off,
logging at both endpoints and retrieval of the final outputs. Repeat
each trajectory four times from the same initial state. For each process
subtract the warm median from the first trajectory, then report the median
of each metric independently across 12 processes per column except where
marked maximum. PyTorch allocations exclude native CUDA memory.
Separate processes exclude imports and CUDA context initialisation from
the timer and use populated kernel caches. No initialisation was added
to loading.

Jobs 1015725 and 1015729 ran 16 steps in candidate, base, base, candidate
order for each MP-0 medium or MPA-0 and precision combination. Jobs
1015726 and 1015730 ran 500 steps in reverse order. The base is labelled
`v4` in the CSV. Cases used the same GPU within a job. Nodes were
shared and the 16-step load times were noisy. Loading itself is unchanged.
On the 500-step tests median startup overhead fell 16.8%. The 50 ms
target remains open.

## Mechanism and numerical checks

On eligible single-system SM100 runs the driver uses CUB's generic
segmented reduction with a double-precision addition operator for the
mass and kinetic terms. CUB's built-in Sum produced different low bits
above 256 terms in an initial test. The generic operation matched every
tested sum across 25 lengths from 1 to 32,768. A 256-byte scratch buffer
is reused. If the requested workspace is larger or segment offsets are
absent, the driver keeps the tensor reduction. One launch resets the
snapshot slot and step number together.

Job 1015721 attributed 13 ms to the first tensor reductions and 5 ms to
tensor fills on MPA-0 mixed. The replacement reductions took about
2 ms. The largest remaining cost was CUDA graph preparation.

- All [36 deterministic trajectory checks](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-reduce-896-parity.csv)
  in jobs 1015723 and 1015727 were bit-identical to b2c82a26 for the
  same fields and fixtures as in the spline study. The engine and spline
  calculations are unchanged.
- All [six performance comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-reduce-896-suite.csv) passed
  on the same GPUs in jobs 1015724 and 1015728. The largest positive
  runtime change was 0.067%.
- The extended MD suite passed 92 tests with two skips. A separate
  120-step smoke test with `TM_DET_SUM=0` passed.
- The focused CUDA tests passed all 46 cases, including the counter
  reset, the non-default stream and the disabled segment-offset path.

## Separate build experiments

Two [build experiments](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-reduce-896-builds.csv) on the candidate
used the 16-step protocol. Each alternate build changed the two
`cuda_node_ops` translation units only. The alternate build ran
first and fourth. Both tests kept imports and context initialisation
outside the timer, so neither measures full program launch time.

| Build option | Median extra time, control → alternate | Loading and first run, control → alternate |
|---|---:|---:|
| Fast fatbin compression without line info | 106.74 → 87.09 ms | 197.46 → 201.89 ms |
| Fast fatbin compression with line info | 106.37 → 97.19 ms | 203.78 → 214.96 ms |

Jobs 1015739 and 1015740 label the first variant `lean`. Jobs 1015744
and 1015745 label the second `speed`. Jobs 1015732 and 1015743
profiled graph setup separately. A warm-filesystem mixed MPA-0
process spent 33 ms in initial graph preparation in the lean
build against 53–54 ms in the control. A second lean process took
105 ms. Neither option improved the measured median including
loading. The module grew from 105.4 MB to 113.5 or 109.4 MB.
The build settings remain unchanged.
