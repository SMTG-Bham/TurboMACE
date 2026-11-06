# CPU benchmarks, run 2 (4 November 2026)

Ice Lake Xeon 8360Y node, MACE-OMAT-0 medium on SrTiO3 (rattled), energy + forces + stress, atom-steps/s. Main with the skin-edge fix (`TM_CONV_SKIP`). Each case is a fresh process, 15-50 sample median, no confidence intervals. Symmetrix-XL 0.1.1 is untuned, sx-cap is its capacity profile and sx-thr its throughput profile. Stages 1 and 3 ran two streams in parallel on separate sockets (timings may be perturbed slightly); S1 at 64 threads ran alone. Some cells still hold run-1 data (3 November, other node, pre-fix) where run 2 did not repeat them: S1 at 200 and 4000 atoms (fp64, up to 16 threads) and F3/K9 on OMAT-0 at 200 and 1000 atoms; those are not comparable with run 2.

## Result in one line
Above about 300 atoms at 16 threads TurboMACE is 1.06-1.22x Symmetrix. At 5-200 atoms in ASE scope it is 0.77-0.98x. There is no 2x result. See [CPU-SPEEDUP.md](../../../archive/cpu-vs-sx/CPU-SPEEDUP.md) for why.

## P1: speed vs size (16 threads, ASE scope)
| atoms | fp64 tm | fp64 sx-cap | tm/sx-cap | fp32 tm | fp32 sx-cap | tm/sx-cap |
|---|---|---|---|---|---|---|
| 5 | 743 | 939 | 0.79 | 1072 | 1123 | 0.95 |
| 40 | 3576 | 4357 | 0.82 | 5628 | 5840 | 0.96 |
| 135 | 6131 | 6666 | 0.92 | 10565 | 10840 | 0.97 |
| 200 | 7356 | 7497 | 0.98 | 12737 | 13244 | 0.96 |
| 320 | 8580 | 7842 | 1.09 | 14883 | 14222 | 1.05 |
| 1000 | 9999 | 8547 | 1.17 | 17757 | 16751 | 1.06 |
| 10000 | 10401 | 8697 | 1.20 | 19114 | 17871 | 1.07 |

- Against sx-thr at 1000-10000 atoms: 1.20-1.22x (fp64), 1.14-1.16x (fp32).
- Graph and ASE scope agree within about 2% from 1000 atoms (the skin overhead is gone); at 135 atoms ASE is about 10% below graph.
- Against mace-torch: 8x (5 atoms) to 63x (1000-10000 atoms) in fp64, 10x to 77x in fp32.

## S1: strong scaling (OMAT-0)
1000 atoms, fp64, tm: 726 / 1481 / 2839 / 5432 / 10028 / 14726 / 20628 at 1/2/4/8/16/32/64 threads, 28.4x at 64 threads (44% efficiency); sx-thr reaches 34.6x (54%). At 64 threads:

| case | tm | sx-thr | result |
|---|---|---|---|
| 1000 atoms fp64 | 20.6k | 22.1k | Symmetrix 7% ahead |
| 1000 atoms fp32 | 35.7k | 39.3k | Symmetrix 9% ahead |
| 10000 atoms fp64 | 24.2k | 22.0k | tm 1.10x |
| 10000 atoms fp32 | 48.3k | 47.2k | tie |
| 98415 atoms fp64 | 22.4k | 22.8k | tie |
| 98415 atoms fp32 | 45.0k | 46.8k | Symmetrix 4% ahead |

No sx-cap series in S1. The cause of tm's weaker scaling beyond 16 threads was not investigated. mace-torch at 10k atoms below 16 threads was skipped (calls of 100-300 s): not run.

## F3: switch ablations (time off / default)
| switch off | MPA-0 | OFF23 small |
|---|---|---|
| TM_CONV_SKIP=0 | 1.16 (fp64), 1.18 (fp32) | 1.13, 1.14 |
| TM_CONV_FUSE=0 | up to 1.08 | up to 1.04 |
| TM_SYMCON_DFS=0 | 1.05 | up to 1.09 |

Other switches are within 0-2%; default repeat spread is under 1.5%. The 20 failed F3 records in the files are run-1 cells (missing `mpa0.tmace`, `FileNotFoundError`), superseded by 44 ok run-2 cells.

## K9: ISA levels
base is 1.13-1.35x slower than v3. v4 is within 1-4% of v3 (faster by 1-3% in run 2). Two run-1 outliers (OMAT-0 200 fp32 v4 6% faster; OMAT-0 1000 fp64 v4 14% slower) did not reproduce and were not repeated. `auto` is within 3% of v3/v4.

## P6: structure kinds at about 1000 atoms (tm / sx-cap)
| structure | fp64 | fp32 |
|---|---|---|
| srtio3 | 1.18 | 1.07 |
| slab | 1.20 | 1.07 |
| triclinic | 1.21 | 1.09 |
| water | 1.27 | 1.14 |
| droplet | 1.44 | 1.31 |

Every tm cell passes the fidelity gate. Symmetrix fails it on OFF23 water and droplet (force error about 1.3e-3 eV/A, same in fp64 and fp32) and on P1 fp64 at 5 atoms (4e-5 against the 1e-6 gate); mace-torch fp32 fails the energy gate. Speeds of flagged cells are reported as measured.

## U1: setup, seconds to first call (135 atoms, fresh process)
| case | s |
|---|---|
| tm from .tmace | 2.2 |
| tm exporting from the model in process | 27 |
| mace-torch | 5.0-5.3 |
| sx-cap warm JIT | about 17 |
| sx-cap cold JIT | 158 (fp64), 166 (fp32) |
| sx-thr cold / warm JIT | 18 / 17 |

Symmetrix load is about 16 s even warm. Why sx-thr shows no cold penalty was not investigated. Eight U1 Symmetrix cells first failed (`_JitRequiredError`: the JIT cache directory was under a group-writable, non-sticky path); the cache moved to `/tmp/ogs353_jit/` and all eight reran ok. The failed records are in `failed-harness/`.

## D1: MD throughput, 1000 atoms (atom-steps/s)
| ensemble, precision | turbomace.md | ASE + tm | ASE + Symmetrix | tm_md / sx |
|---|---|---|---|---|
| NVE fp64 | 10085 | 9663 | 7962 | 1.27 |
| NVE fp32 | 17742 | 17219 | 14534 | 1.22 |
| Langevin fp64 | 9939 | 9656 | 7825 | 1.27 |
| Langevin fp32 | 17737 | 17152 | 14262 | 1.24 |

0.69-0.88 ns/day (fp64) and 1.23-1.53 ns/day (fp32). `turbomace.md` is only 3-4% faster than ASE driving the tm calculator (near noise). The MD gap to Symmetrix is larger than the static-call gap and the data does not show why (one run per cell, no profile).

## Where TurboMACE is not faster
- 5-200 atoms in ASE scope: 0.77-0.98x (fp64), 0.95-0.97x (fp32); graph scope is at parity or slightly ahead, so part of that gap is the ASE side.
- 64 threads: Symmetrix ahead or tied at 1000 atoms and at 98415 atoms fp32.

## Not run
CPU rows on M1 Max; S1 for sx-cap; mace-torch S1 at 10k atoms below 16 threads; multi-node or LAMMPS CPU scaling.
