# Reducing edge updates in the SM80 joint receiver

18 December 2026 · CUDA fp32 splines · energy, forces and stress

The joint receiver computes a distance derivative and three angular
derivatives for each active edge. Each of four warps used to issue one
atomic add per derivative. On SM80 the new kernel writes four partials
per warp into shared memory, synchronizes once per 32-edge tile, then
issues four atomic adds per active edge instead of sixteen. Sender
feature gradients still use their original atomics. The tile takes
5,120 bytes from the existing 7,168-byte allocation.

The final selection requires the existing automatic SM80 joint kernel
with 128 channels, four warps and fp32 spline features. The graph must
be untiled, without checkpointing, with more than 12 atoms per streaming
multiprocessor and at least 32 edges per atom on average. The earlier
per-warp path stays available for smaller and sparser calls on the same
model. The extra kernel is compiled with the model on eligible GPUs.
Cold compile time was not part of the comparisons. Explicit overrides,
mixed and deterministic runs retain their previous paths. The shared
memory layout and summation order change only inside this selection.

## Matched A100 timings

BlueBEAR A100-SXM4-80GB, driver 620.70.10. All runs used
`ba6cdecd2f83ead665db287211816a0a86095bd1` as the baseline.

[Final comparison](guarded.csv) for
`46c749eb59cd74c370fea0d99983837f0e7f650c`, convolution source SHA-256
`ee58d2a3cb32b2daaf51f32f47f3896086a3ace7fd1bd8c86ef2c237c008a7b6`.
Across four runs with 96 warm-ups, 15 of 16 eligible pairs were faster.
The median paired time change was −1.62%. The table gives medians for
each build separately. The last column uses paired percentage changes.

| System | Prior ms | New ms | Prior atom-steps/s | New atom-steps/s | Change |
|---|---:|---:|---:|---:|---:|
| Si 1,728 | 1.585 | 1.558 | 1,090,390 | 1,108,954 | −2.20% |
| Si 8,000 | 6.251 | 6.133 | 1,279,709 | 1,304,471 | −1.95% |
| SrTiO3 1,715 | 2.238 | 2.215 | 766,175 | 774,399 | −1.05% |
| SrTiO3 5,000 | 5.868 | 5.778 | 852,058 | 865,327 | −1.62% |

The single eligible slowdown was Si1728 at +5.57%. Seven of the
16 smaller comparisons also exceeded 3%, including SrTiO3 at 625
atoms with a paired median of +5.35%, even though they retained
the old kernel. One mixed Si512 control was +4.95%. All four fp64
controls passed. These single-run gates did not all pass.

Peak host RSS across these fp32 cases was 1,353,564,160 bytes before
and 1,353,486,336 bytes after. Both builds peaked at 17,823,744 bytes
in the PyTorch allocator with a maximum post-timing device reading
of 1,428,226,048 bytes.

In a separate `TM_PROFILE=1` replay, the median SrTiO3 1,715-atom
receiver time went from 0.707 to 0.667 ms. The backward convolution
went from 0.866 to 0.826 ms. For Si512 both runs took 0.169 ms in the
receiver and 0.212 ms in the backward convolution. Each profile used
96 moving frames after 48 warm-ups on the same device.

### Same-core control

[Three additional runs](pinned.csv) bound all workers to the same
allocated CPU core. They rotated the baseline, a second copy of the
baseline and the final candidate. Each worker ran 160 warm-ups and
nine samples of 60 calls. In rows ending in `same`, the `joint` columns
refer to the second baseline. The extension digests match. Rows ending
in `plain` compare the candidate against the first baseline.

All 18 candidate comparisons passed. The median paired changes were
−1.29% on Si1728 and −1.68% on SrTiO3 at 1,715 atoms. On the four
smaller cells the medians ranged from −0.21% to +0.06%. Two of the 18
baseline-versus-baseline pairs exceeded 3% on Si216 (+8.20%) and
Si512 (+4.38%). This demonstrates timing variability on the same binary
and supports keeping the existing schedule for the smaller cells.
These controls do not rule out a regression on every workload.

## Why keep the earlier schedule for smaller cells?

The first implementation was
`a671e11187efd48762d437729b478fb3b95dfbcb`. The first measurements
used a source archive before commit. The SHA-256 of
`cpp/src/cuda/cuda_conv.cu` was
`e4ce633088075ea28d58e3b3361888a80ee924a59e5f0dc821bbf2f08a84a9d8`.
Both variants ran on the same device within each job. The initial GPU
utilization reading was zero. Shared cluster measurements can still
vary with CPU scheduling and clocks.

[Four longer runs](steady.csv) with 96 warm-ups confirmed the improvement
on all 16 large-cell pairs. However SrTiO3 at 625 atoms was over 7%
slower in three runs and 9% faster in one. The first implementation
also changed the two-block split used on some smaller graphs. The
final change keeps the previous kernel throughout that size range.
All eight mixed and fp64 controls passed in this experiment.

[First two comparisons](joint.csv) used 48 warm-ups. Fourteen of
sixteen timings improved. Si216 was 4.11% slower in the first run and
8.16% faster in the second. SrTiO3 at 625 atoms was 7.22% faster, then
7.62% slower. Keep both failed comparisons in the record. The runs
reversed the order of the builds for each case.

With `TM_PROFILE=1`, median receiver time went from 0.169 to 0.161 ms
on Si512 and from 0.775 to 0.666 ms on SrTiO3 at 1,715 atoms. Median
backward convolution time went from 0.211 to 0.204 ms and 0.946 to
0.824 ms respectively. These two runs measured 96 frames after 48
warm-ups, separately from end-to-end timing. They used the baseline
first. The earlier experimental build measured 0.709 ms for its
unmodified SrTiO3 receiver, so the size of the apparent saving varies
between runs.

Unless indicated otherwise, each fixed-geometry row uses a fresh worker, five samples of 36
synchronous ASE calls and the median sample wall time. The `si` and
`sto` prefixes identify silicon with MPA-0 and SrTiO3 with OMAT-0.
The number is the atom count. Use the [same exports and
structures](../cuda-autotune-2026-12-18/README.md), with 0.03 Å
displacements from seed 0. The CSVs include atom-steps/s and process
peak RSS. PyTorch peak allocation omits native CUDA allocations.
The device snapshot includes other device users and is not a peak.
The harness ran the ASE worker from `bench.suite` with those structures
and compared each pair with `python -m bench.suite compare`.
Negative time changes are faster.

## Numerical checks

The focused test for the final version exercised both exports with a vacancy, a change in
density, a displacement and return, a large graph and a small graph.
The explicit atomic override agreed within the test limits. Repeating the
same positions in deterministic mode gave identical values. BlueBEAR
ran the subprocess bodies and assertions directly, without pytest.

[Reference errors](oracle.json) for the first implementation compare 511 Si and 624 SrTiO3 atoms
with saved float64 mace-torch outputs for the same rattled vacancy cells
across the available forward schedules. The error array gives maximum
absolute differences in eV/atom, eV/Å and eV/Å³ in that order. These cases exercise the earlier
per-warp path on the final revision. The large-graph tests compare
against the explicit override on the same inputs.

## Experiments before selection

The exploratory build used the same baseline with convolution source
SHA-256 `1756743f8d810e37814b2542a619eb27af0f2ae94073eee2c928d245726d481c`.
Only the SM80 joint implementation went forward. The other schedules
were local experiments and have no public controls.

- [Moving cells](receiver.csv) used 144 matching frames from the
  [trajectory harness](../cuda-autotune-2026-12-18/replay.py). Each
  timing is the median of five replays after discarding 48 calls per
  replay. Deltas use the mean of the opening and closing controls.
  Host peak RSS is cumulative within each variant process.
- Variant 1 rotated the first edge processed by each receiver to spread
  sender accesses. Variant 2 combined warp partials where the joint
  derivative was available. Variant 3 combined both changes. Variant 4
  reused the packed staging layout. A compiled variant need not run on
  every graph. In particular the joint path below 2,048 atoms is specific
  to SM80 in this comparison.
- [Separate profiles](profile.csv) report medians over the last 96
  frames with `TM_PROFILE=1`. Variant 0 is the unmodified dispatch.
  [Alternating A100 comparisons](recheck.csv) used three replays per
  timing over four pairs on each case. Variant 2 won 22 of 24 pairs.
- [Large cells](large.csv) cover the joint path above the crossover.
  Order was base, 2, 12, control. Both 2 and 12 enabled aggregation.
  The mean time increased by 5.10% for B200 SrTiO3 at 2,560 atoms.
  No new path was enabled on B200 or the RTX 3060.
