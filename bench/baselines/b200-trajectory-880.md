# B200 single-structure inference and trajectory replay

On 15 December 2026 we tested the combined CUDA changes on shared
Baskerville B200 nodes (`controlled=false`). MP-0 medium and MPA-0 each
ran in fp32, mixed and fp64. Both implementations received the same
positions and cell, with host energy, forces and stress or virial outputs.
We timed the ordinary TurboMACE `compute(atoms)` and the public Symmetrix
0.3.1 MACEFoundation native evaluator with arrays already available.
Each managed its own neighbours. No external graph or symmetry hints
were provided to either default call.

## Results against Symmetrix

Time saved is the median of 100 × (1 − TurboMACE time / Symmetrix time)
over matched pairs. A negative value means TurboMACE took longer.

| Workload | Faster pairs | Median time saved |
|---|---:|---:|
| [First call on a new size](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-first.csv) | 30/30 | 63.66% |
| [Small independent motions](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-move.csv) | 30/30 | 11.24% |
| [Independent displacements changing neighbours](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-fair.csv) | 30/30 | 89.60% |
| Randomised Si 512 with a minimum separation | 6/6 | 66.25% |
| [Static perfect crystals](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-crystalsym.csv) | 18/18 | 95.05% |
| Same crystals under homogeneous strain | 18/18 | 99.62% |
| [Four MD trajectories](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-md.csv) | 18/24 | 13.64% |

The main matrix uses Si 64, 512, 4,096 and 32,768 plus BaTiO₃ 20,480.
First-call measurements use a Gaussian rattle of 0.02 Å with seed 0.
Three unrelated calls at another size prime each model. We average
the two measurement orders and exclude loading, process startup and
construction of the input arrays. The earlier [first-call study](b200-startup-882.md)
describes the baseline. Small motions add independent uniform offsets
within ±0.003 Å per coordinate to that rattled reference. No crystal
reduction was used. MPA-0 mixed Si 64 won by just 1.65% at 165.30 versus
168.07 µs, so a reversal on another node would be unsurprising. The 20%
median savings target remains open. The fresh column forces `skin=0`
in TurboMACE only.

Independent frames use displacements uniform in balls of radii 0.38 Å
for Si and 0.28 Å for BaTiO₃. Each library chooses when to rebuild.
Warm moving and independent tests average four block medians over
opposite orders, each with 30 warmups and 100 timed calls below 4,096
atoms or 40 otherwise. The last three sizes also ran perfect and
strained cells with 30 warmups and 40 timed calls per block in both
orders. The crystal CSV includes separate resident graph and prepared
strain times for context. Their setup is outside those warm timings.

## Physical trajectories

We generated four fixed-cell ASE Langevin trajectories using 2 fs steps
and fresh MPA-0 fp64 forces at each step. We saved 160 consecutive frames.
For each model and precision we replayed those identical inputs with both
libraries in both orders. We warmed on 40 frames and averaged all 120
subsequent elapsed times per order, including rebuilds and stalls.
These measure force evaluation throughput, excluding the integrator.

| Material | Atoms | Target K | Mean K | Wins | Median time saved |
|---|---:|---:|---:|---:|---:|
| Crystalline Si | 512 | 300 | 307 | 1/6 | −3.97% |
| Melt-quenched Si | 512 | 300 | 300 | 6/6 | 9.85% |
| Liquid Al | 500 | 1,700 | 1,701 | 6/6 | 23.80% |
| Equiatomic CrMnFeCoNi | 500 | 700 | 695 | 5/6 | 24.07% |

Si was melted at 4,000 K for 5 ps, quenched over 10 ps and held at
300 K for 2 ps before sampling. Its normalised (111) amplitude dropped
from 0.707 to about 0.05. Liquid Al showed a 1 ps mean squared
displacement of 2.89 Å². These are short benchmarks. They do not
establish equilibration or validate the potentials for those phases.

One MPA-0 fp64 alloy call took 80.9 ms. The original result, 13.08%
slower, remains in the table. [Three complete repeats](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-recheck.csv)
of this model and precision saved 25.71–26.02% on the alloy and lost
0.92–2.13% on crystalline Si. An earlier [padding comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-width.md)
isolates the change in neighbour-list lifetime.

## Generalised symmetry

The [combined-build controls](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-rect.csv) compare the
default against `TM_CRYSTAL_AUTO=0` with automatic neighbour reuse on
both sides. We averaged the medians of two 40-call blocks per arm after
15 warmups, in ABBA order. Median speedups were 6.53× for unequal
repeats, 5.86× for the open slab, 10.77× for a repeating vacancy,
8.78× for periodic Si/C substitution and 3.69× for a single stationary
vacancy. Maximum absolute force change was 1.33 × 10⁻⁶ eV/Å or less.
Disordered Si stayed on full evaluation and cost 2.08% extra at the
median. In the separate [symmetry study](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-symmetry-877.md) the
isolated vacancy gave 2.74× including setup over 55 calls. Its
[direct Symmetrix comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-symmetry-877-native.md) covered
silicon only and preceded integration of the final list changes.

## Accuracy, profiling and regression checks

[All 300 checks](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-accuracy.csv) passed against
mace-torch 0.3.17 in float64 with the corresponding source checkpoints.
We checked two frames per standard size and ten per physical trajectory,
in each of six model and precision combinations. Si 32,768 needed the
CPU reference after GPU memory exhaustion. The large BaTiO₃ reference
offloaded saved tensors to host memory.

| Precision | Max eV/atom | Max force component eV/Å | Max stress component eV/Å³ |
|---|---:|---:|---:|
| fp64 | 6.67e-10 | 8.49e-7 | 2.73e-9 |
| mixed | 1.99e-7 | 4.89e-6 | 5.29e-8 |
| fp32 | 1.29e-7 | 7.56e-6 | 7.65e-9 |

Bounds for energy per atom, force and stress were 1e-6, 1e-4, 1e-5 for
fp64 and 2e-5, 5e-4, 2e-4 for mixed and fp32. The symmetry controls
separately compare against full TurboMACE on the same inputs.

[All 42 bench.suite comparisons](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-trajectory-880-suite.csv) passed
against the immediately preceding combined revision 5d5bc954. The largest
slowdown was 0.46%. The CSV names that baseline `combined` and this
revision `candidate`. Shared-node results are indicative. A separate
`TM_PROFILE=1` run (1014609) on MPA-0 mixed showed the stationary
Si vacancy device sum dropping from 10.50 to 2.40 ms after classification.
The moving Si 32,768 MPA-0 fp64 wall time was 16.376 ms, or 2.00 million
atom-steps/s, with shared process peak RSS 1.45 GB. Process memory spans
all arms in the job. PyTorch allocation peaks omit native allocations.
Device memory samples are snapshots. Empty fields indicate unavailable
measurements.

The targeted suite passed 303 tests with three skips. A further 39
checks passed under default reductions. Two tests require SM80 and one
optional torch-sim test could not import PyTables. The strict Sphinx
build reported the same four missing API references as main.
