# B200 mixed linear layers, 15 December 2026

Baskerville jobs on shared B200 nodes compared `9c9a3748` with fixed matrix dimensions for eligible mixed linear layers. Each comparison used one GPU, CUDA 13.3 and an isolated tm-810 environment. The automatic candidate keeps the tile width and specialises 128-channel products only where the existing schedule selects 128 columns, with no folded density scaling. These measurements are indicative. The jobs did not control node activity.

## Changing host coordinates

Use MP-0 medium and MPA-0 with mixed precision. Build cubic diamond silicon at 5.43 Å and rattle by 0.02 Å with seed 0. Build BaTiO₃ with `bench.ase_overhead.srtio3(16)` and replace Sr with Ba. Use a 0.012 Å skin. Vary each Cartesian component independently by up to 0.003 Å each call with NumPy seed 0. Return energy, forces and strain derivative to the host. Time 40 calls (200 below 2,000 atoms) after a 0.52 second burn and 30 warm-ups. The table averages two process medians in A, B, B, A order. Savings in the two individual pairs count a shorter candidate time as positive. Peak RSS includes earlier cases in the process. Device use is a snapshot after timing.

Job 1011680 tested the initial selector. Job 1011695 tested the final selector which also preserves explicit 128-column overrides. Both used the default settings.

| Job | Model | Cell | Base µs | Fixed µs | Pair 1 saved | Pair 2 saved | Atom-steps/s before → after | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1011680 | MPA-0 | Si 1,728 | 585.35 | 585.26 | +0.02% | +0.01% | 2,952,105 → 2,952,534 | 1,166 → 1,169 | 1,081 → 1,081 |
| 1011680 | MPA-0 | Si 4,096 | 1,158.88 | 1,159.33 | -0.14% | +0.06% | 3,534,432 → 3,533,075 | 1,173 → 1,174 | 1,249 → 1,251 |
| 1011680 | MPA-0 | BaTiO₃ 20,480 | 7,456.69 | 7,436.18 | +0.22% | +0.33% | 2,746,525 → 2,754,104 | 1,605 → 1,607 | 3,205 → 3,205 |
| 1011680 | MPA-0 | Si 32,768 | 7,896.89 | 7,857.38 | +0.55% | +0.45% | 4,149,482 → 4,170,347 | 1,605 → 1,607 | 3,811 → 3,811 |
| 1011680 | MP-0 | Si 1,728 | 565.29 | 563.49 | +0.25% | +0.38% | 3,056,838 → 3,066,630 | 1,605 → 1,607 | 1,353 → 1,353 |
| 1011680 | MP-0 | Si 4,096 | 1,123.71 | 1,122.87 | +0.09% | +0.06% | 3,645,052 → 3,647,795 | 1,605 → 1,607 | 1,517 → 1,517 |
| 1011680 | MP-0 | BaTiO₃ 20,480 | 7,279.17 | 7,252.56 | +0.39% | +0.34% | 2,813,508 → 2,823,832 | 1,605 → 1,607 | 2,885 → 2,885 |
| 1011680 | MP-0 | Si 32,768 | 7,721.18 | 7,682.20 | +0.52% | +0.49% | 4,243,908 → 4,265,445 | 1,605 → 1,607 | 3,195 → 3,195 |
| 1011695 | MPA-0 | Si 4,096 | 1,134.49 | 1,133.79 | +0.09% | +0.04% | 3,610,417 → 3,612,662 | 1,179 → 1,182 | 1,241 → 1,243 |
| 1011695 | MPA-0 | BaTiO₃ 20,480 | 7,426.32 | 7,407.06 | +0.25% | +0.27% | 2,757,759 → 2,764,932 | 1,601 → 1,604 | 3,201 → 3,201 |
| 1011695 | MPA-0 | Si 32,768 | 7,865.75 | 7,826.26 | +0.47% | +0.53% | 4,165,909 → 4,186,932 | 1,601 → 1,604 | 3,807 → 3,807 |
| 1011695 | MP-0 | Si 4,096 | 1,100.37 | 1,097.90 | +0.22% | +0.23% | 3,722,401 → 3,730,742 | 1,601 → 1,604 | 1,509 → 1,509 |
| 1011695 | MP-0 | BaTiO₃ 20,480 | 7,251.81 | 7,226.63 | +0.32% | +0.37% | 2,824,123 → 2,833,963 | 1,601 → 1,604 | 2,883 → 2,883 |
| 1011695 | MP-0 | Si 32,768 | 7,691.35 | 7,653.10 | +0.48% | +0.52% | 4,260,373 → 4,281,664 | 1,601 → 1,604 | 3,193 → 3,193 |

All four large model and cell combinations improved in each direction of the two paired runs. The MPA-0 Si 4,096 change varied around zero. The first-frame energies were identical and the largest absolute force difference across both default-mode runs was 7.27e−7 eV/Å.

## MPA-0 resident tensor comparison

Job 1011691 ran `bench.suite` on the same GPU for both builds. As in the [main comparison](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/bench/baselines/b200-combined-2026-12-15.md), the local precision parser accepted mixed and the compare command used the original 3% gate. All four accuracy checks passed. Both builds used 70 warm-up calls and five samples of 30 iterations. This measures resident device inputs and outputs.

| Cell | Base µs | Fixed µs | Change | Atom-steps/s before → after | Peak RSS MiB | Device MiB |
|---|---:|---:|---:|---:|---:|---:|
| H/C/O 4,096 | 1,186.26 | 1,182.13 | -0.35% | 3,452,866 → 3,464,933 | 2,037 → 2,040 | 1,572 → 1,574 |
| SrTiO₃ 20,480 | 7,300.12 | 7,277.22 | -0.31% | 2,805,434 → 2,814,260 | 6,781 → 6,782 | 2,878 → 2,878 |

The deterministic run on the same allocation matched all 144 energy, force and strain derivative arrays byte for byte. The checks used six changing frames per model on Si 512, 4,096 and 32,768 and BaTiO₃ 20,480. Default atomic reductions can differ in the low bits. Sampled float32 spline warnings remain. The K32 error bound, mixed tile width parity and ordered large graph tests passed in the same job.

Separate `TM_PROFILE=1` runs used CUDA events. Each entry sums median linear and element-dependent linear times over eight calls after discarding the first call, in µs. The CUDA compiler reported 128 registers per thread for both new shapes. Single-term spill stores and loads were 12 and 12 bytes, respectively. The multi-term specialisation reported 40 and 88 bytes.

| Cell | Forward before → after | Backward before → after |
|---|---:|---:|
| BaTiO₃ 20,480 | 576.0 → 566.5 | 621.0 → 607.0 |
| Si 32,768 | 691.0 → 679.0 | 735.0 → 708.0 |

## Paired calls against Symmetrix

These comparisons use the MPA-0 checkpoint exported together with the Symmetrix model. Its export hash differs from the checkpoint in the earlier A/B tests. Compare times within a pair. The standalone paired runner uses 30 warm-ups and 32 timed calls per round.

Job 1011695 ran `bench.compare_native` in mixed precision against Symmetrix 0.3.1 with the public MACEFoundation calculator on MPA-0 Si 32,768. The three-round medians were 7,873.26 µs for TurboMACE and 8,841.06 µs for Symmetrix (-10.95% time).

Job 1011695 ran `bench.compare_native` in mixed precision against Symmetrix 0.3.1 with the public MACEFoundation calculator on MPA-0 BaTiO₃ 20,480. The three-round medians were 7,408.72 µs for TurboMACE and 8,295.49 µs for Symmetrix (-10.69% time).

Jobs 1011671 and 1011677 also screened alternative shared-memory matrix loads, paired input scaling, packed exponent reductions, loop unrolling and launch bounds. These alternatives were slower or failed to show convincing gains and are excluded.
