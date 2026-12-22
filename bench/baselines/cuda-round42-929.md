# CUDA spline accuracy and small projections for #929

16 December 2026 · Corrected timings for draft #954 at `8125cec8`.

**Keep both changes.** Across 60 paired cases the median time change
was +0.001%, well within measured variation. The combined build saved
3.51% on Si 64 fp32 and mixed. The 0.28% cost on MP-0 fp64 accompanies
ten recovered accuracy checks. The worst per-case median slowdown was
0.48%. The 50% median target against experimental Symmetrix remains open.
All timing comparisons used shared nodes and are provisional.

## Why the earlier comparison changed

I used two stale engine objects in the first Round 42 candidate builds.
The previous draft at `6ad13f77` had the degree-three force projection
in `cuda_engine.cu`. Its rebuilt candidates reused the older fp32 and
fp64 objects from the build preceding that change. The source tree
still contained the optimisation. The earlier 0.22% median slowdown
describes those binaries. It cannot isolate the two changes in this PR.

Job 1017776 relinked the baseline and all three variants. The baseline
matched the previous SHA-256 byte for byte. Among 66 object files, only
`cuda_node_ops.cu.o` and its fp32 counterpart changed for projection
sharing, only `cuda_radial.cu.o` and its fp32 counterpart changed for
the spline grid, and precisely their union changed for both together.
All four used the same linker command and environment. The engine
objects now match the baseline in all four.

A repeat of the **old** combination against the original, using the
balanced design below, gave 0.23% more time overall and 0.34% more on
the 24 large fp32 and mixed cases. All 24 slowed down. A separate
[direct test](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-engine-929.csv) compared the old combined
extension with the relinked combination. The two engine objects were
the only object differences. Job 1017816 used two processes per binary,
placed in opposite slots. Use the average of the two process timings
for each binary. The corrected
link saved 0.22% at the median and was faster on 19/24 cases.

## Four-way comparison

[Paired calls](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-paired-929.csv) use array 1017784 on
Baskerville B200 nodes, CUDA 13.3, driver 610.57.04. Use one GPU per
task with all four workers resident. Only one worker times calls at a
time. Rotate the four implementations through every timing position
and balance which implementation precedes which. For each model and
precision repeat on four allocations, rotating process launch order so
each build occupies each slot once. Each block uses the warm-up and
frame counts below. First take the median of four block medians per
worker. Then compute percentage changes within each allocation versus
its original worker, and take the median of these four paired changes.
Summarise the resulting per-case changes by their median.

The following table gives **runtime change relative to the previous
draft**. Negative values mean faster. The first three groups cover
fp32 and mixed across both interfaces and models.

| Group | Cases | Projection alone | Grid alone | Both |
|---|---:|---:|---:|---:|
| Si 64 | 8 | −3.21% | −0.12% | −3.51% |
| Si 512 | 8 | −0.37% | +0.14% | −0.62% |
| Si 4096, Si 32768, BaTiO₃ 20480 | 24 | +0.02% | 0.00% | −0.01% |
| MP-0 fp64 | 10 | +0.01% | +0.36% | +0.28% |
| MPA-0 fp64 | 10 | +0.04% | −0.04% | +0.01% |
| All cases | 60 | 0.00% | +0.01% | 0.00% |

MP-0 fp32 native Si 64 went from 112.97 to 108.66 µs, or
566,523 to 588,988 atom-steps/s. All eight Si 64 fp32 and mixed rows
improved. Among the 24 large cases, 13 improved and 11 slowed slightly.

The paired CSV labels the previous draft `original`. Columns ending
in `_pct` show paired time changes. The `_lo` and `_hi` columns give
the range of the four allocations. The `_wins` columns count decreases.
`projection_on_grid` compares both changes with grid alone.
`grid_on_projection` compares both with projection alone. Differences of
marginal median times may differ from the median of paired changes.
Array 1017724 ran four copies of the same baseline on fp32 and mixed.
On large systems the median absolute difference across 72 comparisons
was 0.12%. This gives a scale for timing noise on shared nodes,
not a confidence interval.

## Changes retained

- Share eligible small readout and interaction projection launches.
  The forward projections require compatible reduction groups.
  Reverse finishes both scalar reductions independently before adding
  them. The early partial-sum version increased the compressed-Al
  stress error and was discarded. Deterministic mode, incompatible
  shapes and overlapping storage retain independent operations.
- Recheck coarse fp64 Bessel segments if the extra intervals fit the
  memory budget and add at most 1%. MP-0 adds 56 rows to 7,408,
  about 3.06 MiB. The timing cost is justified by the ten recovered
  fp64 checks. Keep the original mixed grid. The trial that also refined
  mixed traded those stress improvements for a new displaced-Si
  energy failure.

## Moving structures against experimental Symmetrix

[All 60 timings](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-matrix-929.csv) compare the combined default
(`base_us`) against experimental Symmetrix 0.3.1 MACEFoundation
(`sym_us`). Savings equal 100 × (1 − TurboMACE time / Symmetrix time).
Positive `remaining_us` gives the additional time to remove per call to
reach 50%. Angular packing stays opt-in.

| Interface | Faster | Median saved | At least 50% saved | Packed median saved |
|---|---:|---:|---:|---:|
| Native resident graph | 30/30 | 18.20% | 6/30 | 18.05% |
| ASE calculators | 30/30 | 22.12% | 6/30 | 22.08% |

Time saved against experimental Symmetrix in percent, higher is better.

| Interface | Model | Precision | Si 64 | Si 512 | Si 4096 | Si 32768 | BaTiO₃ 20480 |
|---|---|---|---:|---:|---:|---:|---:|
| Native | MP-0 | fp32 | 33.22 | 43.85 | 56.34 | 62.81 | 60.14 |
| Native | MP-0 | mixed | 32.53 | 42.83 | 55.84 | 62.43 | 60.14 |
| Native | MP-0 | fp64 | 24.31 | 16.06 | 12.06 | 10.95 | 12.25 |
| Native | MPA-0 | fp32 | 20.47 | 14.47 | 16.11 | 17.35 | 18.66 |
| Native | MPA-0 | mixed | 17.74 | 19.72 | 13.12 | 15.05 | 14.73 |
| Native | MPA-0 | fp64 | 21.90 | 13.58 | 11.17 | 9.10 | 10.53 |
| ASE | MP-0 | fp32 | 37.93 | 44.75 | 55.50 | 61.94 | 59.16 |
| ASE | MP-0 | mixed | 36.40 | 44.84 | 54.04 | 61.38 | 59.07 |
| ASE | MP-0 | fp64 | 29.36 | 18.44 | 10.92 | 11.04 | 12.37 |
| ASE | MPA-0 | fp32 | 26.61 | 19.79 | 17.39 | 17.63 | 18.43 |
| ASE | MPA-0 | mixed | 25.29 | 24.45 | 13.79 | 15.96 | 15.19 |
| ASE | MPA-0 | fp64 | 26.64 | 18.47 | 10.35 | 8.93 | 10.53 |

Array 1017796 follows the [earlier protocol](b200-portable-929.md).
Match precision and request energy, forces and virial or stress through
the public interfaces in `bench.compare_native`. Native uses a resident
graph and ASE uses calculators. Run Si 64, 512 and 4096, BaTiO₃ 20480,
then Si 32768. Use changing positions with seed-zero uniform offsets
within ±0.003 Å. Rotate all six orders of the default, optional
`TM_PACK_ANGULAR=1` and the comparison calculator. Each block warms
30 times and times 96 calls through 4096 atoms or 32 above. Take the
median of the six block medians. This excludes cold starts and static
crystals. [Input hashes and nine-frame checks](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-diagnostic-929.csv)
use TurboMACE fp64 as an internal reference unless the column names
both arms. The separate checkpoint tests use mace-torch fp64.

## Accuracy and regression checks

The [checkpoint screen](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-oracle-929.csv) in 1017794 used
two seed-553 frames each of Si 512, partial Si 513 and 768, BaTiO₃ 2560
and Si 4096. Each arm has 60 spline comparisons. The absolute limits
for energy per atom, force and stress in eV and Å units are 5×10⁻¹⁰,
10⁻⁶ and 10⁻⁸ in fp64, and 5×10⁻⁷, 10⁻⁵ and 5×10⁻⁸ in fp32 and mixed.

The original and projection-only builds passed 48/60. Grid alone and
both together passed 58/60. MP-0 fp64 peak energy error decreased from
1.08×10⁻⁹ to 4.56×10⁻¹⁰ eV/atom, force from 5.63×10⁻⁷ to
2.26×10⁻⁷ eV/Å and stress from 1.09×10⁻⁸ to 4.89×10⁻¹⁰ eV/Å³.
Two MP-0 mixed BaTiO₃ stress results remain above 5×10⁻⁸ eV/Å³.

The [adverse cases](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-adverse-929.csv) in 1017795 cover
four Al lattice parameters, Si with one large displacement or strong
disorder, displaced Cu and an Al/Cu alloy. The strict count over 16
repeats rose from 13/48 to 15/48. The peak force error on strongly
displaced MP-0 fp64 Si fell from 7.75×10⁻⁵ to 2.63×10⁻⁵ eV/Å and
remains above threshold.
[State changes](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-checks-929.csv) include 767–769 atoms and
a return to Si 512. On a further highly distorted Si frame, 128 repeats
with the same history gave a peak error in the mean MP-0 mixed force
of about 0.027 eV/Å on both builds (1017826). Accuracy on strongly
distorted inputs remains an open issue.

[Suite data](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-suite-929.csv) use `bench.suite compare`.
The MP-0 suite in 1017788 compares all three candidates with the original
on eight cases each. The largest increase was 2.39% on the projection
arm. Baseline stalls distorted one SrTiO₃ fp64 result. Its five samples
ranged from 8.81 to 34.13 ms. Disregard the apparent 32% benefit.
A targeted reverse-order repeat (1017820) measured a 1.27% increase
for both changes together. The MPA-0 suite in 1017806 passed all eight
with a worst slowdown of 0.89%.
For the MP-0 suite, peak worker RSS rose from 3,366.45 to 3,368.24 MB.
Torch peak allocation stayed at 14.24 MB. The largest device-wide
post-timing sample rose from 2,570.78 to 2,574.97 MB. Torch excludes
native allocations and device-wide snapshots include other processes.

Job 1017789 passed 153 CUDA tests with two SM80-only skips. Earlier HIP
generation checks passed 22 tests without a HIP runtime. Strict Sphinx
reported the same 19 warnings on both revisions. No source code changed
during the build correction.

[Hot and quenched ASE replays](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-motion-929.csv) on Si 512
and Al 500 include neighbour rebuilds and stalls. Use a 64-frame warm-up
and 512 timed frames per build, then reverse the build order on another
allocation (1017807, 1017808). [Pooled means](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-repeat-929.csv)
show 0.48% median savings and a worst slowdown of 0.31%.
The apparent 13.66% improvement on quenched Al MPA-0 fp64 includes
a baseline stall. The two orders gave 0.30% and 23.86% savings.
Do not extrapolate that outlier.
[ASE against experimental Symmetrix](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/cuda-round42-live-929.csv)
on hot and quenched Si warmed 32 frames and timed the next 32 together
in each of six alternating rounds (1017809). The
median saving was 32.18%, with 12/12 wins and two at or above 50%.
Output comparisons refer to the last frame.
These results are separate from the main score.

## SHA-256 identities

| File | SHA-256 |
|---|---|
| MP-0 medium | `da2a718a5b5325a7e01d6d39aabcb41a4000effa4deee34a74f4df6303f176e2` |
| MPA-0 medium | `786188bd874031ee8b2ac45c24af2403a2c1cc11db116940eb0ba34f61696c7f` |
| Original at 6ad13f77 | `c729fd6e0f39ef74e66162cb2f535c4c65ebc61d12c1222180c9642cc3b1400e` |
| Projection alone | `863d3865a9bd62aaf637a84a3b08792a280439e534c5e61a5e0f106566eea220` |
| Grid alone | `71fc2f609a818eb774aed1e9dd3138504699f6826f1065546d2e3b92d38df585` |
| Combined at 8125cec8 | `24565fcfbfcf2d74d19ce047f6c874004f1713152dbc5b23ddeb6d88952ec62e` |
| Superseded combined build | `85a39e63cec8ff70f0c0ca0e02b2c2fb20b7ab88aa545dff3d271059bed1b704` |
