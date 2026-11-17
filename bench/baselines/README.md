# Recorded baselines (issue #7, item 7)

Baselines for the 3% gate in `CONTRIBUTING.md`. Compare a candidate run on the same hardware and
build configuration with `python -m bench.suite compare bench/baselines/<file> <candidate.json>`.

| File | Config | Hardware | Notes |
|---|---|---|---|
| `a100-cuda.json` | `bench/configs/cuda.json` (17 cases, 64 to 1000 atoms, fp64 and fp32) | one A100-40GB, CUDA 12.6 | git revision and build provenance are in the file |
| `icelake-cpu-controlled-2026-11/` | the controlled Ice Lake set of #283: `bench/configs/cpu.json`, `cpu-fp32.json`, `cpu-16t.json`, `cpu-sweep.json`, `cpu-large.json` (53 cases) and the SrTiO3 matrix on MACE-OMAT-0 medium (`cpu-real.json`, 20 cases), 3 interleaved rounds, base and candidate built in the job | Xeon 8360Y, exclusive node, one socket pinned | recorded with `scripts/cluster/cpu_gate.slurm` and `BASE=CAND` on the merged #283/#284/#313 tree (`39fc387`: the engine of `43d2fdf` plus #284's time record), so the comparisons measure the node's noise (jobs 61619782, 61622341; #283's own runs 61599236, 61594188, 61600863 are kept as tables in `earlier-runs/`). `synthetic/base.json` and `srtio3-omat/base.json` are the reference reports; `manifest.json` lists the cases too noisy to gate on. It replaced `icelake-cpu.json` (a shared-node record, removed in #318) |
| `icelake-cpu-controlled-2026-11-15/` | the #283 procedure repeated on main `30d33575` after the CPU roadmap (#318), on a clean worktree: the SrTiO3 matrix on MACE-OMAT-0 medium (`cpu-real.json` without the sweep, 20 cases) under the default module (`srtio3-omat-v4/`), `TM_ISA=v3` and `TM_ISA=base`, the same cases at 320-10985 atoms with `radial="exact"` (`srtio3-omat-exact/`), and the synthetic matrix (`synthetic/`, 53 cases) | Xeon 8360Y, exclusive node, one socket pinned | `scripts/cluster/cpu_gate.slurm` with `BASE=CAND` (jobs 61846955, 61846956); `*/base.json` are the reference reports for gating CPU changes on present main, and the source of `docs/_generated/cpu.md` and the CPU table of the README (`python -m bench.report`). Paths are replaced by `<project>`, `<worktree>`, `<bear-apps>` |
| `icelake-cpu-advice-2026-11-15/` | the measurements behind the CPU advice of the docs, repeated on main `30d33575` with their archived harnesses: small structures and wait policy, thread scaling, two sockets, LAMMPS, host dispersion, atom order (`README.md` there) | Xeon 8360Y, exclusive nodes | jobs 61846959-61846963, 61847093; the dispersion rows feed `docs/_generated/cpu_dispersion.md` |
| `sapphire-rapids-cpu-controlled-2026-11-15/` | the SrTiO3 matrix of the Ice Lake set on Sapphire Rapids under `v4`, `v3` and `base` (`srtio3-omat-*`), and in `relax/` the CPU rows of the batched-relaxation tables (`bench/sweep_relax.py`, 16 threads) | Xeon 8480CL, exclusive node, one socket pinned | `cpu_gate.slurm` with `BASE=CAND` and the node type's software tree (job 61849855); relax job 61849857; main `30d33575`, clean worktree (#372) |
| `m1max-metal.json` | `bench/configs/metal.json` (20 cases, 64 to 1000 atoms, fp32, 32- and 128-channel models, host arrays, resident MPS tensors, end-to-end, ASE, torch-sim) | Apple M1 Max (32-core GPU), macOS | recorded from a clean tree at revision `f52691f`, `dirty: false`; a laptop with Spotlight and the desktop app running, so single cases vary by up to 2x between runs: compare minima or rerun noisy cases before acting on a 3% difference |

## Published result sets

`hip-mi210-2026-11/` retains the initial 11 November MI210 qualification (30 native tests),
four synthetic 512-atom graph benchmarks, build provenance and a `TM_PROFILE=1` trace.
The `gpu-shd` allocation was shared: these measurements are not a controlled 3% gate baseline.
See [the performance page](../../docs/performance.md#initial-mi210-measurements) for scope and memory exclusions.

A directory per set of comparison runs (`bench/compare_*.py`, `bench/sweep_*.py`), with the raw JSONs and a
`manifest.json` that gives every file its kind, Slurm job, commit and hardware. `python -m bench.report --set <dir>`
turns a set into the tables and plots of `docs/performance.md` and the README summary; nothing is copied by hand.

| Set | Content | Hardware | Status |
|---|---|---|---|
| `cuda-md-skin-2026-11-16/` | Verlet skin 0.5-1.25 A in `turbomace.md` at 64-5000 atoms (crystals at 300 and 600 K, disordered Si at 3000 K), the device graph build threshold, and the new defaults (`skin="auto"`, 256 edges) against main `d647c6e9` in `turbomace.md`, ASE MD, single calls and one relaxation (#118) | one A100-SXM4-80GB | jobs 61923912, 61925331, 61930412, 61930799 and 61937030 with the archived scripts; the source of the fp32 host-array figures of `docs/performance.md` (`README.md` there has the tables) |
| `cuda-tiled-r2-2026-11-17/` | Tiled `compute()` calls, #105 round 2: the profile of a 10.0M and a 25.4M-atom fp32 call on main `e140c456` (`profile/`), Morton-sorted atoms and forced planner alternatives at 2-25.4M atoms (job 61978201), `TM_REGEN_ONCE` / `TM_TILE_DEV_KEEP` / the counts-only graph at the capacity limit against main alternated (10.0M and 25.4M fp32, 6.5M and 13.0M fp64, capacity runs) | one A100-SXM4-80GB, 240 GB host memory | jobs 61977414, 61978201, 61982350, 61983920, 61986433, 61990937 with the archived `prof.py`; the source of the round-2 figures of `docs/performance.md` and `CHANGELOG.md` (`README.md` there has the tables) |
| `cuda-tiled-defaults-2026-11-17/` | `TM_REGEN_ONCE` and `TM_TILE_DEV_KEEP` as defaults (#105): every case with the defaults and with both switches off in one build: `compute()` at 10.0-22.1M atoms fp32 and 6.5-11.1M fp64, 10.0M and 25.4M calls mixed in one process, MD at 10.0-20.1M fp32 and 6.5M fp64, L-BFGS and FIRE relaxations at 2.2-16.1M atoms | one A100-SXM4-80GB, 240 GB host memory | jobs 62004341, 62004343, 62011809 with the archived `cap.py` and job scripts (`prof.py` is the one of `cuda-tiled-r2-2026-11-17/`); the source of the default-switch figures of `docs/performance.md` and `CHANGELOG.md` (`README.md` there has the tables) |
| `cuda-rebuild-r2-2026-11-17/` | Neighbour-list rebuilds on CUDA, second round (#118): each part of a rebuild in host and wall time (CUDA events per step), the attempts on the window (one-call search, search graph, MD prefetch: not kept; folded graph check and table skin reference: kept), the skin at 0.5-1.5 A over 135-2560 atoms and an adaptive skin, `"auto"` on water, clusters, molecules, NPT, fp64 and long relaxations, and the CPU skin | one A100-SXM4-80GB; one Xeon 8360Y (16 cores) | jobs 61977375, 61977462, 61977467, 61978202 and 61981311 with the archived scripts (`README.md` there has the tables) |
| `cuda-tiled-host-keep-2026-11-16/` | Tiled `compute()` calls with a partial host keep (#105): 10.0M atoms fp32 and 6.5M atoms fp64 on main `9dc6bba5` and the #105 branch alternated, the branch with `TM_TILE_HOST_SHARE=0.5`, and the capacity runs (25.4M fp32, 13.0M fp64) | one A100-SXM4-80GB, 240 GB host memory | jobs 61927215 and 61937029 with the archived `large.py`; the source of the host-keep figures of `docs/performance.md` (`README.md` there has the table) |
| `cuda-host-calls-2026-11-16/` | `compute(atoms)` and the ASE calculator against the engine call alone at 40-1080 atoms (#104): SrTiO3 and Si cells, and clusters, slabs and C60 (no periodic axis); main `71bf9685` and the #104 branch alternated, fp32 and fp64 | one A100-SXM4-80GB | job 61916805 with the archived `meas.py`; the source of the host-array figures of `docs/performance.md` (`README.md` there has the tables) |
| `a100-relax-md-2026-10/` | `turbomace.relax` and `turbomace.md` against torch-sim (TurboMACE and mace-torch) and ASE: speed against size, strained sets, batched vs serial, mixed queue, refill policy, MD settings | A100-SXM4-80GB (BlueBEAR); Xeon 8480CL for the CPU relax runs | single runs on a shared cluster, 29-30 Oct 2026; re-record on an idle node with repeats before a release |
| `pimd-water-2026-11/` | `turbomace.pimd` liquid-water qualification (#146): per-element kinetic energies, bead RDFs, D2O, convergence in P and timestep, throughput (`examples/pimd/liquid_water.py`; read by hand into `docs/accuracy.md`, not by `bench.report`) | A100-PCIE-40GB (ASU Phoenix) | single runs, 11 Nov 2026 |
| `compete-2026-11/` | TurboMACE (main 6f4caaf) against mace-torch + cuEquivariance / OpenEquivariance, Symmetrix-XL 0.1.2, torch-sim, mace-million and ML-IAP on one node type: throughput against N, capacity, batching, MD/relaxation, first call, LAMMPS (rows T1 T2 B1 X1 C1 C2 D1 D4, `tables.md`, `manifest.json`) | A100-SXM4-80GB (BlueBEAR), 16 cores | single runs, 6-9 Nov 2026; competitor rows from 6-7 Nov re-checked within 7% (X1); ALCHEMI published only; no multi-GPU |
| `lammps-2026-11/` | `pair_style turbomace/kk` against the bare engine at 40,000 atoms (throughput, GPU peak with `ghbuf auto` and `no`) and on two nodes (weak and strong scaling to 975,560 atoms, host and device exchange); `REPORT.md`, `manifest.json`, inputs and LAMMPS logs | A100-SXM4-80GB (BlueBEAR), one GPU per node | parity: three interleaved rounds on main 12abbe9 (+ #328 tests), 13 Nov 2026; two nodes: single runs on 013132b (#275), 13 Nov 2026 |
| `cpu-types-2026-11/` | The CPU engine on every CPU type the BlueBEAR account reaches (#315): the #283 SrTiO3 matrix on MACE-OMAT-0 medium (40-10985 atoms, fp64/fp32, 1 and 16 threads) for `TM_ISA` `v4`/`v3`/`base`, `TM_LIN_KERNEL=0`, the other symcon chunk width and two 512-bit builds of `v4`; per-CPU `summary.md`, `timing.jsonl`, job logs, test logs; `README.md` (write-up, what is not measured), `manifest.json`, `scripts/` (not read by `bench.report`) | Xeon 8360Y (Ice Lake), 8480CL (Sapphire Rapids), 8570 (Emerald Rapids); exclusive nodes, one socket pinned | three interleaved rounds per type on main c6f5b6b, 14 Nov 2026; no AMD, aarch64 or Apple CPU was reachable |

## Gate baselines

Recorded on 28 October 2026. The files record revision `0df7941` and `dirty: true`: the two config files with the new 1000-atom cases were not yet committed when the run started (the engine sources were those of `main` at `cf5bc9d`). Re-record from a clean tree when the engine changes.
The 1000-atom cases (`cuda-1000-fp64`, `cuda-1000-fp32`, `graph-1000-spline`) are the ones that are
not launch-bound.

## Combined dispersion measurements

[Pair](rtx4080-dispersion-pair.json) and [ATM](rtx4080-dispersion-atm.json) reports
were produced by `bench.bench_dispersion` on 28 October 2026. They use that
script's report schema, not the `bench.suite compare` schema. The reports compare
resident MACE plus D3/D4, separate host composition, and matched-skin forced rebuilding of the same
migrated engine. They use synthetic MACE and prescribed small cell changes;
they do not time the original Vanderfast package. They include parameters,
hashes, runtime/build provenance, correctness differences, timings and memory
measurement limits. See the [validation report](../../archive/reports/dispersion-validation.md)
before interpreting the speedups, especially for default D4 with ATM.
