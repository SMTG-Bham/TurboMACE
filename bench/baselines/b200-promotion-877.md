# Verified reuse in ordinary compute and matched ASE calls on B200

Baskerville, 15 December 2026. Jobs used one B200 on shared nodes with
the MP-0 medium and MPA-0 exports in fp32, mixed and fp64. Treat the
timings as paired measurements subject to node variation.

## Which interface is timed?

The [earlier moving-input measurements](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-paths-877-paired.csv)
compared three different TurboMACE entry points with the same Symmetrix
0.3.1 MACEFoundation native evaluator. Each row below uses the 30 native
cases with small independent displacements. Savings are medians across
cases, relative to the time taken by Symmetrix. The input graph for the
first row was built outside the timer. No crystal grouping occurred.

| TurboMACE call | Faster cases | Time saved |
|---|---:|---:|
| `model.compute_graph(resident)` with new positions | 30/30 | 13.55% |
| `model.compute(atoms, skin=0.012)` | 26/30 | 7.15% |
| `model.compute(atoms)` | 0/30 | −49.42% |

The ordinary direct call rebuilds neighbours for independent movements.
It also performs input handling and stress conversion. These results do
not isolate kernel time or establish how the other evaluator manages its
neighbours. The skin used here covers this benchmark's displacements
and is not a general recommendation.

## Public ASE calculators on both sides

We also requested energy, forces and stress from both calculators via
`calculate` with their default settings. Each case used the same host
frames. Rattle the 5.43 Å diamond Si or 3.905 Å perovskite by 0.02 Å
with seed 0. Displace each coordinate from that reference by at most
0.003 Å with seed 29. Use 30 warmups then 100 timed calls through
512 atoms and 40 above that. Average the two opposite-order medians
then average each calculator's times over two independent jobs.
These calculator paths use the a9df379e build before promotion.

[Default ASE results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-promotion-877-ase.csv) show median savings of
10.54% across 30 cases. TurboMACE won 59 of 60 individual pairs and all
30 two-job averages. MPA-0 fp64 Si 32,768 lost by 0.56% on the second
run. Maximum observed inter-implementation differences were below
1.78e-7 eV/atom, 7.41e-6 eV/Å and 6.49e-8 eV/Å³.

[Setting skin to zero in both public calculators](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-promotion-877-zero.csv)
on the same movement protocol gave 25/30 wins and a median saving of
65.57% in one paired job per case. All five losses involved Si 64.
This control measures the public setting, without assuming identical
implementation of neighbour lists.

## Automatic promotion in model.compute(atoms)

[Timings](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-promotion-877.csv) compare a9df379e with a prepared periodic
basis retained after the first verified repeat. One reference evaluation
precedes each block. Every call still checks the input geometry and
species and recomputes energies, forces and stress. For 70 frames per
block, use 30 warmups and time the next 40 calls. Average block medians
in baseline, candidate, candidate, baseline order. The table gives the
median milliseconds across six model and precision pairs. Generate
strain with seed 42 and independent entries within ±0.006 of identity,
using ASE cell scaling or explicit matrix products. For shared basis
motion use ±0.03 Å before repeating each unit. For independent motion,
rattle with seed 0 by 0.03 Å, then use ±0.003 Å displacements.

| Input | Si 4,096 | Si 32,768 | BaTiO₃ 20,480 |
|---|---:|---:|---:|
| Static, before → after | 0.449 → 0.262 | 0.989 → 0.443 | 0.814 → 0.392 |
| ASE strain | 0.412 → 0.334 | 0.662 → 0.556 | 0.615 → 0.496 |
| Direct matrix products | 0.646 → 0.475 | 1.464 → 0.789 | 1.133 → 0.644 |
| Shared internal movement | 0.448 → 0.345 | 0.978 → 0.848 | 0.810 → 0.666 |

The independent-motion control had no prepared basis and median paired
time changes within 0.31% at each size. The hits column records the
number of sampled checks retaining the initial plan object, out of ten.
Validation compares energy, forces, stress and site energy against
ordinary ungrouped compute on five frames per block. The largest
differences were below 7.40e-7 eV/atom, 3.56e-6 eV/Å, 1.20e-7 eV/Å³
and 2.98e-6 eV/site. In fp64 the force discrepancy was below
3.66e-13 eV/Å. This is numerical agreement, not bitwise identity.

The [suite results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-promotion-877-suite.csv) include wall time,
atom-steps/s, peak process RSS and device snapshots. All four comparisons
passed, with maximum slowdown below 0.061%. The promotion CSV also
records peak PyTorch allocation in bytes, excluding native allocations.
The targeted CUDA selection passed 162 tests with two SM80-only skips.
