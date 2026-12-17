# B200 density and fp64 basis measurements

Baskerville, 16 December 2026. Baseline #954 at f89ff30e, CUDA 13.3,
SM100. The combined build (extension d9df095f) uses the existing compact
density rows for eligible small graphs and aligned four-double loads in
the first-layer fp64 basis derivative. It preserves the precision of
both inputs to the tensor-core product. No approximate weights or MD
shortcuts were used. Jobs ran on shared nodes. Treat sub-percent differences
as provisional.

## Effect of the changes

[Paired fp64 ASE results](b200-density-paired-929.csv) from job 1016827
use five rounds in alternating order, 30 warm-ups and 64 timed frames
through 4096 atoms or 32 above. Each frame perturbs positions by up to
0.003 Å per coordinate with seed zero. The profile averages 14 separate
frames. Times are in µs. Positive savings use 100 × (1 − combined / baseline).

| MPA-0 | Previous ASE | Combined ASE | Time saved |
| --- | ---: | ---: | ---: |
| Si 64 | 210.96 | 205.33 | 2.67% |
| Si 512 | 515.63 | 513.14 | 0.48% |
| Si 4096 | 2170.37 | 2174.15 | −0.17% |
| Si 32768 | 15887.66 | 15852.62 | 0.22% |
| BaTiO₃ 20480 | 14136.43 | 14061.82 | 0.53% |

The BaTiO₃ MPA-0 basis backward kernel took 588.2 → 487.9 µs.
Across both models, seven of ten wall times improved, with 0.16%
median savings. MP-0 Si 512 slowed by 1.71%. Maximum force-component
difference from the previous fp64 build was 3.39e-15 eV/Å.

## Sensitivity to motion

Job 1016795 separately screened the density change alone on
[18 MPA-0 ASE cases](b200-density-motion-929.csv) with independent offsets
of up to 0.04 Å per component. Each arm used 30 warm-ups followed by
12 blocks of 64 calls in all six orders twice, with the default neighbour
policies. Median time fell 2.46% relative to f89ff30e. Sixteen cases
improved. Eleven beat experimental Symmetrix 0.3.1. All six Si 1000 and
BaTiO₃ 625 comparisons and fp32 BaTiO₃ 320 were slower than Symmetrix.
Maximum force-component change was 7.51e-7 eV/Å.

Job 1016763 used the same timing protocol with 0.003 Å offsets on Si 64
and Si 512. After ASE switched to a shorter list, some early gains
disappeared. The median change across 12 native and ASE cases was a
0.04% slowdown. The small fp64 Si 64 gain persisted. In the motion CSV,
early and late refer to the first three and final eight blocks, excluding
the fourth block that can contain the list transition. E, F and S are
maximum component differences from the prior build in eV/atom, eV/Å and
eV/Å³ over six initial and four final frames.

## Regression checks

Job 1016816 ran `bench.suite compare` on the same B200 with MPA-0.
All eight cases passed. The largest slowdown was 0.86% for Si 512 fp32 ASE.
Si 64 fp64 ASE went from 216.57 to 209.95 µs, or 295,518 to 304,829
atom-steps/s. Si 4096 and SrTiO₃ 8640 fp64 end-to-end calls saved 0.75%
and 0.43%. Peak worker RSS across the suite including validation was
3.538 → 3.535 GB. Peak Torch-tracked allocation was 14.24 MB in both
builds and excludes native CUDA allocations.

Job 1016817 passed 21 CUDA tests. Job 1016844 repeated the three density
tests after adding 1023 and 1024 atom boundary cases. The tests check
the selected path as well as output parity against explicit controls.

## Full comparison against experimental Symmetrix

[All 60 paired measurements](b200-density-symmetrix-929.csv) come from
job array 1016823. The [three-way protocol](b200-packing-929.md#combined-b200-validation-16-december-2026)
uses experimental Symmetrix 0.3.1, both packing settings on the combined
build, seed-zero displacements of up to 0.003 Å per coordinate, six timing
orders, 30 warm-ups per order and 96 timed calls through 4096 atoms or
32 on larger systems. Native compares the resident graph and the public
evaluator. ASE compares calculators. The script requests energy, forces
and stress. Packing applies only to MP-0 medium fp32 and mixed here.

| Scope | Wins | Default median savings | Packing enabled | At least 50% saved |
| --- | ---: | ---: | ---: | ---: |
| Native | 30/30 | 16.44% | 16.72% | 6/30 |
| ASE | 30/30 | 15.62% | 16.04% | 6/30 |

The combined median across all 60 measurements was 16.07% by default
and 16.59% with packing enabled. Only MP-0 medium fp32 and mixed on Si
4096, Si 32768 and BaTiO₃ 20480 reached 50%. Against full TurboMACE
fp64 on nine frames per case, the maximum differences with packing
enabled were 1.97e-7 eV/atom, 7.23e-6 eV/Å and 4.13e-8 eV/Å³.
These comparisons use TurboMACE fp64 as the numerical reference.
