# Precision through the first POLAR charge update

Keep **fp64** for stress-sensitive runs on compressed H/O cells. In a CPU
experiment for [#1119](https://github.com/SMTG-Bham/TurboMACE/issues/1119),
keeping geometry, the feature backbone, initial charges and the first
charge update in fp64 passed every case. The short-range
readout, second update and final charge-dependent energy ran in fp32.

This setting uses a pair of instrumented workers. It gives a boundary to
test in a future single-engine implementation. No mixed-precision mode,
automatic switch or timing estimate follows from this comparison.

## Which operations matter?

The earlier [energy-term comparison](polar-channels-2026-12-30.md) found
that most of the stress error came through the local-electron energy.
Promoting that whole branch after the backbone still left the same
number of failed predictions. Promoting the preceding geometry and
feature operations changed the outcome.

Each row counts checkpoint and cell pairs outside any of the energy,
force or stress limits. The fixed panel has 101 cells per MACE-POLAR-1
export. After choosing the precision boundary on those cases, I checked
64 new displacements per export. S passed throughout.

| Operations in fp64 | Fixed M | Fixed L | Fresh M | Fresh L |
|---|---:|---:|---:|---:|
| None | 47 | 57 | 16 | 27 |
| Just the three charge normalizations | 47 | 57 | — | — |
| Just the two charge updates | 47 | 56 | — | — |
| Everything from the initial charge source onward | 47 | 57 | — | — |
| Geometry and feature backbone | 22 | 12 | 7 | 3 |
| Same plus initial charges | 22 | 14 | 6 | 3 |
| Same through the first update | 0 | 0 | 0 | 0 |
| Same through the second update | 0 | 0 | 0 | 0 |
| All | 0 | 0 | 0 | 0 |

The fp32 runs missed the stress limit 147 times and the force limit 99
times. The force failures were all among the stress failures. Energy per
atom passed throughout. The fixed panel had one fewer
L stress failure than in the December study. On this build the
original L cell passed, but 57 other fixed cells failed. Test
displacements as well as the reproducer.

With the first update in fp64 as described above, the maximum scaled
errors were 5.65e-9 for energy per atom, 2.73e-5 for forces and 1.12e-5
for stress. Starting there, returning only the first convolution to fp32
caused 21 failures on fresh cells, returning the last caused 16, and
returning the two early charge normalizations caused one. The precision
of the operations before charge correction matters as well.

## Recheck the evidence

[Recorded observations, precision masks and scripts](https://github.com/SMTG-Bham/TurboMACE-data-store/tree/5c1132b73a2e9070f08d70eac09bd1f168b37475/bench/baselines/polar-stages-2027-01-02)
include 6,930 paired evaluations at [this revision](https://github.com/SMTG-Bham/TurboMACE/tree/7e66bef154a8cbf14c92bd29cf1f059aa983381d).
Run `python3 summarize.py` from that directory for the table or add
`--json` for the worst frame in each observable. The check uses only the
Python standard library.

Each worker ran one CPU thread with exact radial weights on an AMD EPYC
9V74. One worker used the native fp32 operations, the other fp64. After
each operation the selected worker supplied the result to its peer.
The reverse pass followed the same choices for input gradients and
long-range position and strain contributions. Both homogeneous cases
reproduced their ordinary engine controls byte for byte on all frames.

The fp64 reference executor supplied the comparison values. For each
observable the test divides the maximum absolute error by the larger of
one and the maximum absolute reference component. Energy uses per-atom
values. The limits in [the precision check](../polar_precision.py) remain
2e-5 for energy per atom, 2e-4 for forces and 2e-5 for stress. These
measurements cover fully periodic two-atom H/O cells and three specific
exports. Larger systems, different chemistry, splines and accelerator
backends need independent checks.
