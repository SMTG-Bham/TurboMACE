# SM100 first-call latency and independent structures

Baskerville B200, 15 December 2026. Jobs 1014341–1014352 measured
direct single-structure energy, forces and stress or virial in both orders.
The combined implementation won 30/30 pairs against the public Symmetrix
0.3.1 MACEFoundation evaluator in each order. Median paired time saved
was 67.56% against Symmetrix and 23.17% against the preceding combined
build on the same upstream main. These are shared-node timings.

## First call at a new size

Milliseconds per synchronous call. The time columns are medians across
MP-0 medium and MPA-0 in fp32, mixed and fp64. The speedup is the median
of the six paired Symmetrix times divided by TurboMACE times.

| System | Previous | Combined | Symmetrix | Speedup |
|---|---:|---:|---:|---:|
| Si 64 | 1.203 | 0.913 | 1.076 | 1.26× |
| Si 512 | 2.879 | 2.994 | 5.041 | 1.85× |
| Si 4,096 | 9.038 | 8.086 | 26.282 | 3.08× |
| Si 32,768 | 76.577 | 16.268 | 180.464 | 11.12× |
| BaTiO₃ 20,480 | 20.983 | 15.243 | 184.602 | 12.01× |

[Individual pairs](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-882-first.csv) · [Small-input repeats](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-882-supplement.csv) · [Regression suite](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-882-suite.csv)

Each job ran a baseline process and a separate candidate process on the
same GPU. Both processes created one TurboMACE model and one Symmetrix
evaluator per case. The two methods each evaluated an unrelated size
three times before measuring the first call on the target size. Loading,
exports and frame creation are excluded. The sequence was cubic diamond Si
at 5.43 Å with repeats 2, 4, 8 and 16, followed by cubic BaTiO₃ at
3.905 Å with 16 repeats. The preconditioning case used 3 repeats.
All target structures used a 0.02 Å Gaussian rattle with seed 0. Inputs
were identical to the moving-structure benchmark's reference coordinates.
Each call was synchronised before reading the clock. We reversed evaluator
order in the second job and averaged the two observations for each pair.
Neither an automatic list nor a crystal plan was retained on the first
target evaluation. The CSV includes atom-steps/s for that call, process
peak RSS, PyTorch allocation peak and a device-wide memory snapshot.
Memory metrics include the other evaluator. PyTorch excludes native allocations.

Results do not describe cold process startup, other GPUs or every input.
A different shape can trigger a new kernel or allocation. GPU libraries
can share setup between evaluators within a process. Timing varies with
the order of the sizes and with activity on the host.

## Changes and controls

- For 64–127 atoms on eligible SM100 calls a single packed transfer
  carries the fresh native list and integer shifts. The 64-atom median
  paired improvement over the preceding build was 24.33%.
- Mixed 20-channel readouts stay on the fp32 small-row kernel through
  32,768 atoms. Eligible fp32 linears keep SIMT kernels through that size.
  Profiling had attributed about 60 ms to the first element-specific linear
  on mixed Si 4096 and fp32 Si 32768.
- Eligible single-system searches above 4096 through 131072 atoms use
  a stable radix sort and the existing scan. The native sort reuses count
  and offset arrays as scratch. The additional radix workspace is temporary.
  In the mixed profile, Si 32768 neighbour preparation fell from about
  75 ms to 1 ms. The older 750 ms fp32 spike varied between runs.
- At Si 512 the primary comparison took 4.76% longer at the median than
  the previous build. The new small-input packing stops at 127 atoms and
  the new bin sort begins at 4097. Jobs 1014372–1014377 and 1014381–1014386
  reversed build order. Median change at 512 was -0.06%.
  The candidate won 23/24 supplemental observations.
  The exception was a mixed MPA-0 run at 290.7 ms versus 268.2 ms.
  Its repeat was 3.12 ms versus 5.14 ms. All observations are retained.
- After the first call we moved one coordinate by 0.00001 Å per step,
  warmed up 30 times and measured 35 calls per process. No paired warm
  median regressed by more than 3%. This control targets reuse.

## Output checks

Maximum absolute first-call differences from the preceding implementation.

| Precision | Energy (eV/atom) | Force (eV/Å) | Stress (eV/Å³) |
|---|---:|---:|---:|
| fp32 | 2.67e-9 | 2.77e-6 | 8.82e-10 |
| mixed | 1.19e-9 | 6.95e-7 | 1.17e-9 |
| fp64 | 0 | 1.78e-15 | 4.34e-18 |

Tests compared bin order and image shifts exactly against the torch path
at 4097, 8192 and 32768 atoms. They also covered nonfinite positions,
coincident sites, non-orthogonal cells, partial periodicity, a retained
result and out-of-memory fallback. Jobs 1014337 and 1014371 passed 281
tests and skipped four. Job 1014338 repeated all 30 automatic-compute
tests with deterministic mode disabled.

## Suite comparison

Jobs 1014353–1014358 ran 42 matched graph and end-to-end batch controls
on MP-0 and MPA-0, including graph calls on Si 32768. Both arms used the
same CUDA 13.3 toolkit, build flags and hardware. Initial comparison
rejected different spellings of the CUPTI include directory. Job 1014379
compared copies after verifying the same filesystem object and identical
resolved path and normalising only that path. All six comparisons passed.
The maximum measured median slowdown was 1.69%. The original reports
are retained. These jobs have controlled=false. A controlled release
gate still requires an idle node.

## Independent inputs

[Independent per-case results](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-startup-882-independent.csv)


Baskerville, 15 December 2026. Both native interfaces ran with their default
neighbour policies on identical input frames. TurboMACE won 30/30
warm comparisons, saving 89.51% at the median of
the paired savings. It won 120/120 timing blocks.
The additional disordered Si comparison gave 6/6 wins
and 66.28% median saving.

## Warm wall time

Microseconds per synchronous call. The two time columns are medians over
the six model and precision combinations. Savings and speedups are
medians of matched pairs, which can differ from ratios of the time columns.

| Structure | TurboMACE | Symmetrix | Saving | Speedup | Wins |
|---|---:|---:|---:|---:|---:|
| Si 64 | 526.88 | 880.98 | 40.93% | 1.69× | 6/6 |
| Si 512 | 948.11 | 2866.91 | 66.91% | 3.03× | 6/6 |
| Si 4096 | 2129.43 | 21478.49 | 90.09% | 10.09× | 6/6 |
| Si 32768 | 11477.28 | 172461.89 | 93.34% | 15.03× | 6/6 |
| BaTiO₃ 20480 | 11276.98 | 180777.83 | 93.76% | 16.03× | 6/6 |
| Random Si 512 | 933.82 | 2769.23 | 66.28% | 2.97× | 6/6 |

## Percentage of Symmetrix time saved

| Model | Precision | Si 64 | Si 512 | Si 4096 | Si 32768 | BaTiO₃ 20480 | Random Si 512 |
|---|---|---:|---:|---:|---:|---:|---:|
| MP-0 | fp32 | 42.02 | 68.61 | 90.17 | 93.52 | 93.85 | 66.79 |
| MP-0 | mixed | 41.96 | 68.78 | 90.62 | 93.75 | 94.10 | 66.74 |
| MP-0 | fp64 | 41.59 | 65.48 | 86.58 | 89.69 | 89.96 | 63.37 |
| MPA-0 | fp32 | 40.27 | 65.70 | 90.00 | 93.16 | 93.67 | 66.24 |
| MPA-0 | mixed | 39.85 | 68.11 | 90.44 | 93.56 | 93.96 | 66.32 |
| MPA-0 | fp64 | 39.38 | 64.28 | 86.43 | 89.34 | 89.88 | 62.34 |

## Output checks

Maximum absolute differences against a separate TurboMACE evaluation
with explicit zero skin. Energy is in eV/atom, force in eV/Å and stress
in eV/Å³. The check covers all frames including warmup and each
reference geometry. Differences against Symmetrix measure agreement
between engines and do not establish accuracy against mace-torch.

| Scope | Precision | Evaluator | Energy | Force | Stress |
|---|---|---|---:|---:|---:|
| Main | fp32 | TurboMACE | 0 | 4.593e-06 | 3.458e-09 |
| Main | fp32 | Symmetrix | 2.402e-07 | 6.392e-05 | 5.845e-08 |
| Main | mixed | TurboMACE | 0 | 5.717e-06 | 4.514e-09 |
| Main | mixed | Symmetrix | 2.132e-07 | 6.756e-05 | 7.163e-08 |
| Main | fp64 | TurboMACE | 0 | 1.421e-14 | 5.551e-17 |
| Main | fp64 | Symmetrix | 1.229e-09 | 6.084e-05 | 2.487e-08 |
| Random | fp32 | TurboMACE | 0 | 2.882e-06 | 2.328e-09 |
| Random | fp32 | Symmetrix | 1.913e-07 | 0.0001733 | 4.823e-08 |
| Random | mixed | TurboMACE | 0 | 3.721e-06 | 2.301e-09 |
| Random | mixed | Symmetrix | 4.6e-07 | 0.0001711 | 9.502e-08 |
| Random | fp64 | TurboMACE | 0 | 1.066e-14 | 5.551e-17 |
| Random | fp64 | Symmetrix | 1.624e-09 | 0.0001752 | 4.382e-08 |

## Scope

The fixed-composition series keeps the same cubic cell and atom ordering
within each case. Each frame independently draws all displacements
uniformly inside spheres of radius 0.38 Å around diamond Si sites or
0.28 Å around BaTiO₃ sites. The conventional lattice constants are
5.43 and 3.905 Å. The extra case regenerates all 512 Si positions
in a periodic box of side 21.72 Å by random proposals with a 1.70 Å
distance exclusion. It is a synthetic disordered input. Seed 880
reproduces each series.

Independent regeneration matched every saved frame digest. Across all
transitions, including the wrap to the next block, at least one of the
first five receivers changed neighbour membership inside 6 Å. Even
the least displaced admission sample exceeded the 0.12 Å component
threshold. No input passed automatic crystal recognition. There were
zero automatic list hits on the measured sequences. The hit counter
in the raw logs starts at one because initialization used three
identical calls on an unrelated smaller or larger cell.
Symmetrix 0.3.1 ran via its public MACEFoundation evaluator. We make
no assumptions about its caching or implementation.

Each job used one B200 on a shared node. The two methods shared a GPU
and input frames. Both returned energy, forces and stress or virial
to the host. Timers exclude frame creation, loading, initialization,
the first call at each new size and output conversion for validation.
Each block used 30 warmups and 100 measured frames through 512 atoms
or 40 above. The second block reversed order. Jobs 1014359–1014364
ran TurboMACE first and 1014365–1014370 ran Symmetrix first, using
the same input seeds. Per-case time is the mean of four block medians.
All 7,680 primary observations per engine are retained
plus 2,400 in the disordered series.
These are shared-node measurements. They do not predict steady-state
MD or first-call latency.

The CSV includes microseconds, atom-steps/s and simultaneous process
peak RSS. CUDA usage is a device-wide snapshot. The PyTorch allocation
peak omits native allocations. Neither isolates one engine's GPU peak.
The archive includes full timings, input and model hashes, audit,
launch and analysis scripts.
