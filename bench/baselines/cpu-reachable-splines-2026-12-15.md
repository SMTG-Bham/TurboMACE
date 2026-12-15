# On-demand CPU spline segments, 15 December 2026

## Scope

Baskerville shared compute nodes, Intel Xeon Platinum 8568Y+, native Release CPU build, four OpenMP threads bound to cores, one BLAS thread. Timings are uncontrolled. The baseline was `9c9a3748`. The candidate adds `TM_TABLE_REACH=1` to the same sources. The CPU implementation was also checked on `b8b01ff8` and built with CUDA for sm_100. This is an opt-in CPU fp64 result.

The per-table mask includes both pair directions when they share a transform. At 6 Å with 128 segments the margin is eight segments on either side. A larger move is safe because the engine checks current edge distances even on a reused graph and before energy-only evaluations. An uncovered bin has zero intervals. New bins enter the existing incremental preparation with the original full-range column scales. Coverage at or above 7/8 triggers a full grid. Budget checks and fallback remain active.

## First evaluation

Job 1011729, four paired rounds in alternating order with fresh processes. Each case starts with a loaded model. Wall time includes neighbour construction at cutoff plus 0.30 Å and the first energy, node energies, forces and strain evaluation. Warm times are medians over the last six of eight subsequent calls with uniform coordinate perturbations up to 0.03 Å per component (NumPy generator seed 31). Pairs below are **full → partial**. Peak RSS is the largest process high-water mark in MiB through that case, including preceding cases.

| Model and structure | First ms | First atoms/s | Warm ms | Peak RSS | Segments | Packed rows | Packed MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OMAT-0 SrTiO₃ 135 | 854.3 → 233.0 | 158 → 579 | 21.32 → 21.43 | 705 → 375 | 279/768 | 8480 → 1559 | 365.3 → 67.1 |
| OMAT-0 NaCl 216 | 459.6 → 113.6 | 470 → 1901 | 18.52 → 18.52 | 705 → 375 | 132/384 | 4517 → 720 | 194.6 → 31.0 |
| MPA-0 BaTiO₃ 135 | 799.3 → 271.4 | 169 → 497 | 21.68 → 21.52 | 705 → 409 | 279/768 | 6732 → 1928 | 290.0 → 83.0 |

Use `bench.ase_overhead.srtio3(3)`, substitute Ba for Sr for the third case, and repeat a conventional rocksalt NaCl cell (5.64 Å) three times per axis with a 0.025 Å rattle, seed 1. In job 1011748, one OpenMP thread and `TM_GRID_PROBE=0` on both arms, four-round first medians in the same order were 3740 → 785, 2051 → 390 and 3218 → 1005 ms. First and final outputs matched exactly in both experiments.

Profile job 1011730 (`TM_PROFILE=1 TM_DEBUG=1`) timed SrTiO₃ column scaling at 10.5 → 10.3 ms, search at 625.4 → 151.5 ms and fill at 193.2 → 44.5 ms. The packed payload uses 1794 columns at 24 bytes each rounded to a 64-byte row boundary. Missing segments occupy no coefficient rows.

## Short jobs and complete trajectories

Job 1011747 alternated six SrTiO₃ and six NaCl jobs per round, a new engine per job and 12 energy, node energy, force and strain calls on one graph per job. NaCl rattle seeds are the odd zero-based job indices. Perturbation seeds are 31 plus job index. The median of four rounds for 25,272 atom-steps fell from **10.181 s to 4.642 s** (2482 → 5444 atom-steps/s). All output entries matched. Both arms shared one process peaking at 783 MiB. Two exact-radial rounds averaged 5.957 s (4242 atom-steps/s). Exact was fastest for just the first evaluation in job 1011729, at 52, 40 and 52 ms respectively.

The following OMAT-0 runs used two rounds per arm in opposite order, skin 0.30 Å and fresh engines. NPT and NVE used 96 steps of 0.5 fs from 500 K with hashed noise, seed 97. NPT used 20 GPa, `Langevin(.02)` and `CRescale(tau=50, compressibility=.008, pressure=20)`. Fixed-cell `LBFGSLineSearch` converged at 0.01 eV/Å in 14 and 6 steps. Throughput uses reported steps. Peak RSS is for both cases together in each process.

| Job | SrTiO₃ s | Atom-steps/s | NaCl s | Atom-steps/s | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| NPT 1011732 | 11.964 → 9.704 | 1083 → 1336 | 9.042 → 7.906 | 2293 → 2623 | 1040 → 848 |
| NVE 1011735 | 11.306 → 9.140 | 1146 → 1418 | 8.387 → 7.219 | 2472 → 2872 | 1040 → 846 |
| Line search 1011733 | 4.404 → 1.948 | 429 → 970 | 2.117 → 0.842 | 612 → 1539 | 1035 → 749 |

Final positions, forces and energies matched, as did MD cells and energies logged every eight steps. Debug rerun 1011752 recorded growth from 279 to 370 segments for SrTiO₃ and 132 to 192 for NaCl under pressure.

## Fallbacks and controls

Job 1011731 inserted a 0.45 Å contact, rebuilt the graph, evaluated energy first, checked all outputs and then restored the original graph. At 1 GiB both paths used splines with identical outputs, including the contact. Coverage grew to 409/768 and 217/384. At 16 MiB both fell back to exact with identical results. At 128 MiB only the partial tables fit initially. SrTiO₃ switched to exact on growth. NaCl remained on splines, giving a maximum force difference from exact of 1.95e-7 eV/Å initially and 4.87e-5 eV/Å at the artificial contact. This is the difference between the ordinary spline and exact radial evaluations at very short range. A coefficient budget does not cap process memory.

Job 1011734 tested transformed-distance preparation on an artificial eligible variant with `apply_cutoff=False` in memory for all arms. Full, partial, `TM_XTABLE=1` and exact first times averaged 699, 116, 359 and 54 ms for SrTiO₃ and 381, 57, 266 and 41 ms for NaCl. Partial results matched full. The [B200 study](b200-reachable-splines-2026-12-15.md) separately compared device-side construction (#507) against a CUDA prototype. Its full GPU preparation gave 550 and 443 ms first results on these two OMAT cases. The CUDA prototype slowed warm calls by synchronising the stream to verify coverage. This CPU implementation leaves CUDA preparation unchanged.

## Warm regression check

Job 1011738 ran `bench.suite compare` against the unmodified baseline, once with the feature on and once off. All accuracy checks and both four-case comparisons passed. The OMAT-0 perovskite fixture used repeat 3, seed 0, eight warmups and nine samples of eight iterations. Values are baseline / enabled / disabled. Differences below 3% on this shared host are inconclusive.

| Scope | Median ms | Atom-steps/s | Peak RSS MiB |
| --- | ---: | ---: | ---: |
| Graph | 19.902 / 19.742 / 19.708 | 6783 / 6838 / 6850 | 1208 / 893 / 1199 |
| ASE | 20.328 / 20.203 / 20.119 | 6641 / 6682 / 6710 | 1218 / 897 / 1211 |
| End to end | 20.452 / 20.226 / 20.129 | 6601 / 6675 / 6707 | 1242 / 892 / 1210 |
| fp32 graph | 13.674 / 13.612 / 13.624 | 9873 / 9918 / 9909 | 1179 / 1177 / 1177 |
