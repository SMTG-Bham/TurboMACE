# Five CUDA motion experiments on Baskerville B200, 15 December 2026

Use `model.prepare_crystal_strain(atoms)` when fractional coordinates remain
fixed. Keep ordinary full evaluation for independent motion. The strain
path is explicit and the other four experiments do not affect inference.

One B200 per job, shared nodes, CUDA 13.3, one Conda environment per study.
Results compare MP-0 medium and MPA-0 with forces and strain derivatives.
Automatic policies were those of 22a9d788, which adds the decimal-lattice
work from #876 to the code in main 4f79547d. The public Symmetrix 0.3.1
MACEFoundation evaluator used matching exports and precision. These are
shared-node observations. No A100 results are implied.

## Homogeneous deformation

[All 18 results](b200-motion-877-strain.csv) include three precisions
and both models. Each column below is a median across six configurations.
The speedup column is the median of paired full / compact ratios. Times
in ms are for one warm call. Preparation is paid once per reference.

| System | Compact setup | Full resident | Compact resident | Speedup | Ordinary compute | Symmetrix |
|---|---:|---:|---:|---:|---:|---:|
| Si 4,096 | 28.43 | 1.329 | 0.262 | 5.30× | 2.305 | 21.130 |
| Si 32,768 | 85.72 | 9.099 | 0.366 | 25.36× | 13.320 | 161.792 |
| BaTiO₃ 20,480 | 93.83 | 8.287 | 0.353 | 24.34× | 11.817 | 171.377 |

**Timing scope matters.** The first two evaluation arms start from a
resident reference graph, expanded for a 2% strain bound. The full arm
transforms all positions and shifts on the GPU. The compact arm transforms
the representative vectors. The two general interfaces receive new
coordinates and a changed cell every call. Neither was supplied with the
prepared graph. Compare the resident arms to isolate grouping and the two
general interfaces to compare changing-cell calls. These large differences
do not describe independent atom motion.

Jobs 1013599–604 ran `bench.crystal_strain`. The multiplication convention
is row vectors times F. We used 70 seeded matrices with each element of
F − I uniform in ±0.006, including shear. Each of three blocks changed
method order, warmed up 30 times and measured 40 calls with host results.
The CSV gives the median of block medians. Its RSS and peak Torch allocation
are process figures spanning the benchmark arms. For MPA-0 fp64 Si 32,768
the full call took 15.910 ms, the compact call 0.382 ms or 85.77 million
atom-steps/s, with peak RSS 1553 MiB and peak Torch allocation 214 MiB.
The latter excludes native allocations. Job 1013585 profiled the MPA-0
fp64 paths with TM_PROFILE=1 separately.

Every frame plus 2% contraction and expansion was checked against the full
resident graph. Three frames also used independent rebuilds and the public
Symmetrix interface. Errors in the CSV are absolute maxima in eV/atom,
eV/Å and eV/Å³ (strain derivative divided by current volume). Against the
full resident graph they stayed below 1.31e-6, 2.99e-6 and 1.83e-7 across
precisions. In fp64 they stayed below 1.60e-14, 3.82e-13 and 5.60e-16.
The gates were 1e-10 for fp64 and 2e-5 for fp32 and mixed. Equality of
vectors is preserved under the deformation, subject to rounding. The
regression test also compresses 5.6 Å silicon through a neighbour shell
and checks against a fresh search, including individual site energies.

## Independent motion

The moving controls start with the archived structures (0.03 Å standard
deviation of the displacements) and add independent uniform ±0.003 Å
per coordinate per frame at fixed cell. The topology uses a 0.012 Å skin.

1. **Reuse spline coefficients.** The [paired forward CUDA experiments](b200-motion-877-spline.csv)
   compared register caches of two, six and ten paths. About 13.2% of MPA-0
   Si edges shared an interval with the previous active edge on the receiver.
   Ten paths increased registers from 168 to 247. Si 32,768 fp32 forward
   convolution rose from 1.845 to 1.991 ms, with 1.54% more total time.
   All 15 active first-round fp32 comparisons slowed down. The working
   mixed variant added 1.31–2.26%. An L1 retention hint saved 0.36% median
   in fp32 but caused a slower generic fallback in mixed. A noisy +8.1%
   fp32 observation reversed on retest. Deterministic checks agreed exactly.
2. **Reorder similar environments.** The [layout results](b200-motion-877-locality.csv)
   include shuffled Si/C as a fourth control. Grouping receivers by species,
   degree and nearest shell and restoring atom order cost 2.49% median wall
   time. Sorting edges once by distance saved 0.16% warm across 24 cases
   and cost 0.12% including upload and the first 32 calls. A large fp64
   retest saved 1.05% warm and 0.79% over 32 calls. The broad screen included
   one noisy MPA-0 fp32 job. Its repeat changed the warm median to 0.24%.
   Run `python -m bench.crystal_locality /path/to/mpa0.tmace fp64 --methods shell distance envdist resident`.
3. **Incremental geometry and radial work.** The [63 stage comparisons](b200-motion-877-delta.csv)
   used MPA-0, eight frames, three precisions, three structures and seven
   mobile fractions. All four variants matched recomputed stage output
   bitwise. No edge vector stayed fixed with all atoms moving. Checking
   endpoint movement cost 2.51% and checking intervals cost 2.00% on the
   two large fixtures. At 10% and 1% mobile, endpoint flags saved 58.88%
   and 80.12% of the isolated geometry, harmonics and two density-column
   stage. This stage measured below 1% of a separate full inference call.
   There is no demonstrated whole-call saving.
4. **Taylor expansion.** The [fp64 screen](b200-motion-877-taylor.csv)
   differentiated each basis coordinate in one representative cell by
   central differences. Periodic convolution applies the reciprocal force
   Jacobian with FFTs, giving quadratic energy, linear forces and a
   separately linearised strain derivative. Eight frames per amplitude
   were compared with full evaluation on the same enlarged list. After
   854 ms preparation, MPA-0 Si 32,768 ran in 0.415 ms versus 15.986 ms
   in job 1013526. The moving force error was 0.508 eV/Å and remained
   that large with a fivefold smaller difference step. Even ±0.003 Å
   about ideal Si reached 8.98e-4 eV/Å. The approximation fails the
   accuracy requirement. Its timing is excluded from inference gains.

On matched moving graphs the original order beat Symmetrix in 18/18 cases
at a median 1.120×. In MPA-0 fp64, Si 32,768 took 16.106 ms versus 17.510 ms
and BaTiO₃ took 14.334 ms versus 15.622 ms (1013540). The distance sort
gave 15.952 ms and 14.182 ms respectively. These are fixed-cell native
measurements with independently changing positions.

## Regression checks

Job 1013583 passed 139 tests with two SM80-only skips. Job 1013584 repeated
the symmetry subset under default reductions and passed all 85. The
[30 ordinary graph comparisons](b200-motion-877-suite.csv) all passed
`bench.suite compare` against main-equivalent 5d92665a with a maximum
slowdown of 0.13%. Jobs 1013567–68 used the stock runner. Jobs 1013569–70
used the same comparator with a local runner for rattled Si and mixed
precision. The CSV records wall time, throughput, peak RSS and device
snapshots for both builds.
