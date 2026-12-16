# CUDA spline accuracy and small projections for #929

16 December 2026 · Baskerville B200 · CUDA 13.3 · driver 610.57.04.
The main result is better **MP-0 fp64 accuracy** and a small speedup
on Si 64. Half time remains out of reach at the median. Shared nodes,
`controlled=false`. Small timing differences remain provisional.

## Moving structures

[All 60 timings](cuda-round42-matrix-929.csv) compare the combined default
(`base_us`) against experimental Symmetrix 0.3.1 MACEFoundation
(`sym_us`). Savings equal 100 × (1 − TurboMACE time / Symmetrix time).
Positive `remaining_us` gives the further time to remove per call to hit
50%. The packed arm sets `TM_PACK_ANGULAR=1`. It stays opt-in.

| Interface | Faster | Median saved | At least 50% saved | Packed median saved |
|---|---:|---:|---:|---:|
| Native resident graph | 30/30 | 18.19% | 6/30 | 18.72% |
| ASE calculators | 30/30 | 22.01% | 6/30 | 22.47% |

Median time saved against experimental Symmetrix by case, in percent.

| Interface | Model | Precision | Si 64 | Si 512 | Si 4096 | Si 32768 | BaTiO₃ 20480 |
|---|---|---|---:|---:|---:|---:|---:|
| Native | MP-0 | fp32 | 31.29 | 43.19 | 56.06 | 62.72 | 60.01 |
| Native | MP-0 | mixed | 33.37 | 42.59 | 56.13 | 62.32 | 60.02 |
| Native | MP-0 | fp64 | 24.53 | 16.52 | 12.17 | 10.84 | 12.19 |
| Native | MPA-0 | fp32 | 17.84 | 14.18 | 16.10 | 17.49 | 18.55 |
| Native | MPA-0 | mixed | 19.57 | 19.27 | 13.64 | 15.67 | 15.27 |
| Native | MPA-0 | fp64 | 23.12 | 13.83 | 10.91 | 8.96 | 10.28 |
| ASE | MP-0 | fp32 | 36.54 | 44.74 | 55.36 | 61.79 | 58.97 |
| ASE | MP-0 | mixed | 36.65 | 44.46 | 54.18 | 61.29 | 58.97 |
| ASE | MP-0 | fp64 | 29.37 | 19.18 | 10.93 | 10.78 | 12.28 |
| ASE | MPA-0 | fp32 | 25.29 | 19.72 | 17.14 | 17.51 | 18.34 |
| ASE | MPA-0 | mixed | 25.51 | 24.31 | 13.99 | 15.95 | 15.10 |
| ASE | MPA-0 | fp64 | 27.48 | 17.58 | 10.23 | 8.79 | 10.55 |

Array 1017689 follows the [earlier protocol](b200-portable-929.md).
Match precision and request energy, forces and virial or stress through
the public interfaces in `bench.compare_native`. Use changing positions
with seed-zero uniform offsets within ±0.003 Å. Run Si 64, 512, 4096,
BaTiO₃ 20480, then Si 32768. Rotate through all six permutations of the
three implementations. Each block warms 30 times and times 96 calls
through 4096 atoms or 32 above. Take the median of the six block medians.
The table excludes preparation, cold starts, fixed crystals and Symmetrix XL.
[Input hashes and nine-frame checks](cuda-round42-diagnostic-929.csv)
use TurboMACE fp64 as an internal reference unless the column names both
arms. Only the separate checkpoint test uses mace-torch as its oracle.

The 12 rows already saving half the time stayed there. MP-0 Si 512
fp32 native took 168.79 µs against 297.12 µs and still needs to lose
20.24 µs. ASE needs to lose 17.64 µs. MPA-0 Si 32768 mixed native
took 7.422 ms against 8.800 ms, leaving 3.022 ms to remove.

## Changes relative to the previous draft

[Matched pairs](cuda-round42-paired-929.csv) isolate the change against
`6ad13f77` on the same GPU with four alternating rounds per case
(array 1017694). The new build took **0.22% more time at the median**,
0.20% more on native calls and 0.23% more on ASE. The largest increase
was 2.12% on MP-0 Si 64 fp64 ASE. Comparing medians against Symmetrix
from two separate allocations would overstate the benefit.

- Shared projections saved a median 2.83% on the eight Si 64 fp32
  and mixed cases. MP-0 fp32 native went from 127.67 to 121.41 µs,
  or 501,282 to 527,139 atom-steps/s in this pair. Independent tests
  of this change alone saved 2.30–3.16% across those eight rows
  (1017682 and 1017700). The Si 512 median saving was only 0.30%.
- The readout and interaction can share a launch on eligible small
  single-species graphs. Forward requires compatible reduction groups.
  Reverse completes both scalar reductions separately before the add.
  Merging partial sums earlier increased MP-0 mixed stress error on
  compressed Al at 3.02 Å from 4.29×10⁻⁷ to 5.20×10⁻⁷ eV/Å³.
  The ordered version returned to 4.28×10⁻⁷. Keep the original paths
  for deterministic mode, unsupported layouts and unsafe buffer overlap.
- MP-0 fp64 adds 56 intervals to 7,408 and about 3.06 MiB to its table.
  The limited recheck costs roughly 0.2–0.3 ms at preparation and a median
  0.56% warm runtime on affected rows in isolation (1017651).
  Refinement in mixed passed the original screen but increased the energy
  error on strongly displaced Si from 1.31×10⁻⁷ to 6.85×10⁻⁷ eV/atom.
  It is excluded.

[Suite results](cuda-round42-suite-929.csv) from `bench.suite compare`
passed 8/8 against the prior draft in job 1017690. The worst slowdown
was 0.77% on Si 512 fp32 ASE. Peak worker RSS rose from 3,537.22 to
3,540.16 MB. Torch peak allocation stayed at 14.24 MB. The largest
device-wide post-timing sample was 2,673.54 MB on both. Torch excludes
native allocations and device snapshots include other processes.
No per-process native GPU peak was available. CUDA tests passed 153 with
two SM80-only skips. HIP generation passed 22 tests without a HIP runtime.
Strict Sphinx reported the same 19 warnings on both revisions.

## Accuracy and trajectories

[Checkpoint errors](cuda-round42-oracle-929.csv) in job 1017688 compare
`active` (previous draft) with `fast` (combined) against mace-torch fp64.
Each arm has 60 spline rows and 60 exact radial controls. Use two seed-553
frames of Si 512, 513, 768, BaTiO₃ 2560 and Si 4096, both models and all
three precisions. Limits for energy per atom, force component and stress
component in eV and Å units are 5×10⁻¹⁰, 10⁻⁶ and 10⁻⁸ for fp64,
and 5×10⁻⁷, 10⁻⁵ and 5×10⁻⁸ for the other modes.

| MP-0 fp64 maximum | Previous | Combined |
|---|---:|---:|
| Energy (eV/atom) | 1.08×10⁻⁹ | 4.56×10⁻¹⁰ |
| Force (eV/Å) | 5.63×10⁻⁷ | 2.26×10⁻⁷ |
| Stress (eV/Å³) | 1.09×10⁻⁸ | 4.89×10⁻¹⁰ |

The default improved from **48/60 to 58/60**. Two MP-0 mixed BaTiO₃
stresses still miss, at 5.57×10⁻⁸ and 5.42×10⁻⁸ eV/Å³. Exact radial
passed 48/60 on each build, missing 12 MPA-0 fp32 and mixed rows.
This remains an open qualification issue.

[Additional adverse inputs](cuda-round42-adverse-929.csv) in 1017695
cover four Al lattice parameters, Si with one large displacement or
strong disorder, displaced Cu and an Al/Cu alloy. Across 16 repetitions,
the strict pass count rose from 13/48 to 15/48. No new threshold failure
or increased failing error outside repeat spread was observed. The force
error on strongly displaced MP-0 fp64 Si fell from 7.75×10⁻⁵ to
2.63×10⁻⁵ eV/Å, still above the screen. These are separate systems from
the 60 primary comparisons.

[State changes](cuda-round42-checks-929.csv) also exercised 767–769 atoms
and a return to Si 512. On one highly distorted Si frame MP-0 mixed
differed by 9.43×10⁻⁴ eV/Å between builds. Replaying the setup and that
frame 128 times showed a within-build force spread above 0.002 eV/Å
and mean-force errors near 0.027 eV/Å against mace-torch for both builds.
With deterministic reductions the mixed difference between builds
was below 10⁻¹² eV/Å. The large absolute error remains.

[Initial replay](cuda-round42-motion-929.csv) includes all stalls on the
same 64 hot and quenched frames of Al 500 and Si 512 with neighbour
rebuilds. Time the last two of three passes. Job 1017691 produced
outliers in both directions, including a 130.32% slowdown on quenched
MPA-0 mixed Al. [Longer repeats](cuda-round42-repeat-929.csv) on another
node timed 512 steps per build in each order (1017707 and 1017708).
Pooling the two orders gave 392.08 → 391.48 µs on that Al case, 0.16%
median saving overall and a worst pooled slowdown of 0.50%. The largest
slowdown in either order was 1.83%. The original spikes did not recur.

[ASE versus experimental Symmetrix](cuda-round42-live-929.csv) on hot
and quenched Si used the first 32 frames for warm-up and timed the next
32 together, alternating order for six rounds. The median of the per-case
savings was 30.98%, with 12/12 wins and two cases above 50%. Output
differences cover the last frame. These rows stay outside the main score.

## Build identity

The [previous report](b200-portable-929.md) records the source of the
exported programs. Build 1017687 reused the matching CUDA build flags
and relinked the changed translation units. `TM_PROFILE=1` timings were
collected separately in 1017699. The additional Si repeats used 1017716
and 1017717. SHA-256 digests follow.

| File | SHA-256 |
|---|---|
| MP-0 medium | `da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2` |
| MPA-0 medium | `786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f` |
| Extension at 6ad13f77 | `c729fd6e0f39ef74e66162cb2f535c4c65ebc61d12c1222180c9642cc3b1400e` |
| Combined extension | `85a39e63cec8ff70f0c0ca0e02b2c2fb20b7ab88aa545dff3d271059bed1b704` |
