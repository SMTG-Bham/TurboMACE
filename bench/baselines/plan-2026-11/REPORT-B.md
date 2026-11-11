# Benchmark plan, capacity rows (B2)

Setup: one A100-SXM4-80GB (GPU 1 of node bear-pg0102u29a), host cores c[7:14], MACE-OMAT-0 medium, rattled SrTiO3 (5 n^3 atoms), energy + forces + stress, steady-state call is the last of 2-4 calls, fresh process per probe. Raw rows: `bench/baselines/plan-2026-11/{C1,C2,C3,C4}-*.jsonl`, fidelity `C1-fidelity.json`, driver log `driver_b2.log`. A100-40 is not available, so there are no 40 GB rows. Capacity sizes are discrete supercells, bisection tolerance 5%.

Scope: tm and tm-tiled = TurboMACE e2e (native GPU list); mt, mt-cueq = mace-torch 0.3.17 / cuEquivariance 0.11.1 through the ASE calculator; sx-cap, sx-thr = Symmetrix-XL 0.1.1 through its ASE calculator (direct streamed edges, profile capacity / speed, `neighbor_skin` 0.5, no tiling). Do not mix these scopes with the paper's ASE tiled Symmetrix row.

## C1 largest system (atoms)
| package | fp32 | fp64 |
|---|---:|---:|
| tm tiled | 16,208,960 | 8,567,405 |
| tm untiled | 1,210,860 | 612,500 |
| mt-cueq | 60,835 | 29,160 |
| mt | 11,830 | 6,000 |
| sx-cap (ASE, untiled) | 1,026,895 | 716,560 |
| sx-thr (ASE, untiled) | 1,026,895 | 530,160 |

Limiting failure per package: mt fp32 12,740 atoms is a real CUDA out of memory (re-run in this session with 2 calls: "... 48.05 GiB is allocated by PyTorch, and 24.20 GiB is reserved by PyTorch but unallocated"; with a single call that size passes, the second call fails on fragmentation, so the figure is for repeated calls). sx fp32: Kokkos allocation failures at and above 1.48M; between 1.07M and 1.23M the ASE path aborts with cudaErrorIllegalAddress (recorded `failed`, treated as not fitting); sx fp64: Kokkos allocation failures. In capacity and speed profiles Symmetrix picks the same plan whenever it fits, so fp32 is identical.

Symmetrix caveats. The paper's 2.03M atoms / 14.45 s number is ASE with `execution_profile="capacity", allow_fixed_workspace=True` (tiling/PERF_NOTES.md). It could NOT be reproduced here: every tiled attempt (1.3M and 2.0M, several variants) died with cudaErrorIllegalAddress, and the LAMMPS tiled option at 2.03M failed with "Single-layer tiled geometry has invalid edge bounds". LAMMPS Kokkos (pair style `symmetrix/mace/float32/kk`, capacity, skin 0.5) cross-check without tiling ran 1 step at up to 1,310,720 atoms (5.76 s), i.e. more than the ASE interface, see `C1-sx-lammps-crosscheck.log`; the LAMMPS maximum was not bisected. The old 1,026,895 files are kept as `*.invalid-config.jsonl`; the new run gives the same fp32 value but with the plan recorded and a torch-free process.

Fidelity gate (135 atoms, max force error vs mace-torch fp64, eV/A): tm fp32 3.7e-6, tm fp64 1.8e-7 (tiled identical), mt fp32 2.2e-5, mt-cueq fp32 2.1e-5, sx 4.1e-5 (fp32 and fp64). All pass.
Symmetrix fp64 = fp32 error: not a precision fallback. sx fp32 vs sx fp64 differ by 2.8e-6 in force, the extracted JSON stores 16-17 digit doubles, and the fp64 artefact is built and used (fp64 capacity is 30% lower). The shared 4.1e-5 offset against mace-torch fp64 is therefore a systematic difference of the Symmetrix model evaluation (inferred, e.g. an internal approximation of the model; the source was not read, black box), not rounding.

## C2 bytes per atom (fp32, peak device memory incl. context)
| package | 5,000 atoms | ~50,000 | ~500,000 |
|---|---:|---:|---:|
| tm | 1,380 MB (289 kB/atom) | 4,362 MB (90 kB/atom) | 34,628 MB (71 kB/atom) |
| tm tiled | same as untiled at these sizes (tiles not needed) | same | 34,632 MB |
| mt-cueq | 6,674 MB (1.40 MB/atom) | 67,638 MB at 50,820 (1.40 MB/atom) | oom (above C1 max) |
| mt | 40,168 MB (8.4 MB/atom) | oom (above C1 max) | oom |
| sx-cap | 928 MB | 3,678 MB (76 kB/atom) | 30,402 MB (63 kB/atom) |
| sx-thr | 926 MB | 3,672 MB | 30,332 MB |

The fixed costs (context, tables) dominate at 5k atoms; the slope is about 63 kB/atom for sx, 71 kB/atom for tm untiled, 1.4 MB/atom for mt-cueq. The tm memory_report category breakdown is stored in each C2-tm* record (`provenance.memory_report`). Symmetrix's slope is lower than tm untiled but it fails earlier because of its allocation pattern (large single buffers, 12-40 GiB), not its average. mt at 5,000 atoms is 8.4 MB/atom. 500k is shown as "oom (above C1 max)" without running.

## C3 speed near the limit (fp32, atom-steps/s at fraction of own max)
| fraction | tm untiled | tm tiled | sx-cap |
|---|---:|---:|---:|
| 0.50 | 378,327 | 272,293 | 213,847 |
| 0.70 | 377,692 | 270,191 | 211,179 |
| 0.85 | 376,961 | 260,914 | 211,333 |
| 0.95 | 253,948 | 179,269 | 210,621 |

tm untiled drops 33% at 95% of its max (memory pressure, tiling/fallbacks turn on), tm tiled drops 34% at 95% (smaller tiles), sx-cap is flat (its crash, not slowdown, is the limit). Tiled is slower than untiled at equal size where untiled fits (see 0.5 row: the fractions refer to different sizes).

## C4 radial tables (tm, 1,080 atoms, graph e2e, ms per call; error = max force vs fp64 exact, eV/A)
fp32 / 3 elements (SrTiO3): exact 13.15 ms 2,408 MB; spline 1e-5: 6.13 ms, 384 MB, err 1.2e-5; 1e-7: 6.36 ms, 1,120 MB, err 3.7e-6; 1e-10: falls back to exact (13.2 ms), tables would need 5,299 MB > default 4,096 MB budget.
fp32 / 8 elements: exact 13.76 ms 2,410 MB; spline 1e-5: 6.80 ms, 1,284 MB, first call 29 s; 1e-7 and 1e-10 fall back to exact (tables 5,227 MB and 32,552 MB).
fp64 / 3 elements: exact 19.6 ms 3,634 MB; spline 1e-5: 8.98 ms, 646 MB, err 1.2e-5; 1e-7: 9.29 ms, 2,116 MB, err 1.9e-7; 1e-10 falls back (10,598 MB).
fp64 / 8 elements: exact 20.8 ms; spline 1e-5: 9.72 ms, 2,444 MB, first call 29 s; 1e-7 (10,454 MB) and 1e-10 (65,104 MB) fall back to exact.
Shared grid (TM_PAIR_GRID=0) vs per-pair grid gave identical memory, time and error in every case here (no difference at this size / tolerance). First-call time grows with table build: 3.7 s exact, 7 s (1e-5), 14 s (1e-7) for 3 elements and 29-51 s for 8 elements; the default spline budget (4 GiB) makes the tolerance sweep partly measure the fallback, so rows marked "falls back" are not spline results. A budget sweep was not run. Spline speed-up over exact is 2.1x (fp32) and 2.2x (fp64) when the tables fit.

## Not done / open
No A100-40 rows; Symmetrix tiled capacity not reproducible here (see above); LAMMPS capacity not bisected; C2 breakdown by category only for tm; C4 budget sweep and tm at larger n not run.
