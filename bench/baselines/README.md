# Recorded baselines and qualification reports

Retained measurements include regression baselines, whole-workflow comparisons and compact
qualification reports. Their schemas and hardware scopes differ. Only matched `bench.suite`
reports with complete provenance can be compared with
`python -m bench.suite compare bench/baselines/<file> <candidate.json>` on the same hardware and
build configuration. See [the benchmark guide](../README.md) for the 3% gate, including the
repeated-round CPU procedure and its inconclusive/noisy outcomes.

## Suite baselines

| File | Config | Hardware | Notes |
|---|---|---|---|
| `a100-cuda.json` | `bench/configs/cuda.json` (17 cases, 64 to 1000 atoms, fp64 and fp32) | one A100-40GB, CUDA 12.6 | git revision and build provenance are in the file |
| `icelake-cpu-controlled-2026-11/` | the controlled Ice Lake set of #283: `bench/configs/cpu.json`, `cpu-fp32.json`, `cpu-16t.json`, `cpu-sweep.json`, `cpu-large.json` (53 cases) and the SrTiO3 matrix on MACE-OMAT-0 medium (`cpu-real.json`, 20 cases), 3 interleaved rounds, base and candidate built in the job | Xeon 8360Y, exclusive node, one socket pinned | recorded with `scripts/cluster/cpu_gate.slurm` and `BASE=CAND` on the merged #283/#284/#313 tree (`39fc387`: the engine of `43d2fdf` plus #284's time record), so the comparisons measure the node's noise (jobs 61619782, 61622341; #283's own runs 61599236, 61594188, 61600863 are kept as tables in `earlier-runs/`). `synthetic/base.json` and `srtio3-omat/base.json` are the reference reports; `manifest.json` lists the cases too noisy to gate on. It replaced `icelake-cpu.json` (a shared-node record, removed in #318) |
| `icelake-cpu-controlled-2026-11-15/` | the #283 procedure repeated on main `30d33575` after the CPU roadmap (#318), on a clean worktree: the SrTiO3 matrix on MACE-OMAT-0 medium (`cpu-real.json` without the sweep, 20 cases) under the default module (`srtio3-omat-v4/`), `TM_ISA=v3` and `TM_ISA=base`, the same cases at 320-10985 atoms with `radial="exact"` (`srtio3-omat-exact/`), and the synthetic matrix (`synthetic/`, 53 cases) | Xeon 8360Y, exclusive node, one socket pinned | `scripts/cluster/cpu_gate.slurm` with `BASE=CAND` (jobs 61846955, 61846956); `*/base.json` are the reference reports for that revision and configuration, and the source of `docs/_generated/cpu.md` and the CPU table of the README (`python -m bench.report`). Paths are replaced by `<project>`, `<worktree>`, `<bear-apps>` |
| `icelake-cpu-advice-2026-11-15/` | the measurements behind the CPU advice of the docs, repeated on main `30d33575` with their archived harnesses: small structures and wait policy, thread scaling, two sockets, LAMMPS, host dispersion, atom order (`README.md` there) | Xeon 8360Y, exclusive nodes | jobs 61846959-61846963, 61847093; the dispersion rows feed `docs/_generated/cpu_dispersion.md` |
| `sapphire-rapids-cpu-controlled-2026-11-15/` | the SrTiO3 matrix of the Ice Lake set on Sapphire Rapids under `v4`, `v3` and `base` (`srtio3-omat-*`), and in `relax/` the CPU rows of the batched-relaxation tables (`bench/sweep_relax.py`, 16 threads) | Xeon 8480CL, exclusive node, one socket pinned | `cpu_gate.slurm` with `BASE=CAND` and the node type's software tree (job 61849855); relax job 61849857; main `30d33575`, clean worktree (#372) |
| `emerald-rapids-cpu-controlled-2026-11-15/` | the SrTiO3 matrix of the Ice Lake set on Emerald Rapids under `v4`, `v3` and `base` (`srtio3-omat-*`) | Xeon 8570, exclusive node, one socket pinned | `cpu_gate.slurm` with `BASE=CAND` and the node type's software tree (job 61849856, 19 Nov); main `30d33575`, clean worktree (#372) |
| `m1max-metal.json` | `bench/configs/metal.json` (21 cases, 64 to 1728 atoms, fp32, 32- and 128-channel models, host arrays, resident MPS tensors, end-to-end, ASE, torch-sim) | Apple M1 Max (32-core GPU), macOS | round 1 of `m1max-2026-11-17/` (17 November 2026, revision `0ea829c5`, no other benchmark/build/test running); the two rounds agree within 0-7% except `metal-torchsim-64` (18.5%), so rerun matched repeated measurements and inspect median/spread before acting on a 3% difference; selected minima alone do not establish a gate. It replaced the 28 October busy-laptop record |

## Published result sets

`hip-mi210-2026-11/` retains the initial 11 November MI210 qualification (30 native tests),
four synthetic 512-atom graph benchmarks, build provenance and a `TM_PROFILE=1` trace.
The `gpu-shd` allocation was shared: these measurements are not a controlled 3% gate baseline.
See [the performance page](../../docs/performance.md#initial-mi210-measurements) for scope and memory exclusions.

Simulation comparison sets (`bench/compare_*.py`, `bench/sweep_*.py`) keep raw JSONs and a
`manifest.json` describing the files, jobs, revisions and hardware. For a compatible simulation
manifest, `python -m bench.report --set <dir>` generates the performance tables, plots and README
summary. CPU tables use the separate `--cpu-set`, `--codes-set`, `--advice-set` and `--cpu-relax`
inputs described in [the publishing guide](../README.md#comparison-benchmarks-against-other-mace-implementations).
Other schemas below are not generator or suite-comparator inputs merely because they use JSON
or a manifest.

| Set | Content | Hardware | Status |
|---|---|---|---|
| `cuda-md-skin-2026-11-16/` | Verlet skin 0.5-1.25 A in `turbomace.md` at 64-5000 atoms (crystals at 300 and 600 K, disordered Si at 3000 K), the device graph build threshold, and the new defaults (`skin="auto"`, 256 edges) against main `d647c6e9` in `turbomace.md`, ASE MD, single calls and one relaxation (#118) | one A100-SXM4-80GB | jobs 61923912, 61925331, 61930412, 61930799 and 61937030 with the archived scripts; the source of the fp32 host-array figures of `docs/performance.md` (`README.md` there has the tables) |
| `cuda-tiled-r2-2026-11-17/` | Tiled `compute()` calls, #105 round 2: the profile of a 10.0M and a 25.4M-atom fp32 call on main `e140c456` (`profile/`), Morton-sorted atoms and forced planner alternatives at 2-25.4M atoms (job 61978201), `TM_REGEN_ONCE` / `TM_TILE_DEV_KEEP` / the counts-only graph at the capacity limit against main alternated (10.0M and 25.4M fp32, 6.5M and 13.0M fp64, capacity runs) | one A100-SXM4-80GB, 240 GB host memory | jobs 61977414, 61978201, 61982350, 61983920, 61986433, 61990937 with the archived `prof.py`; the source of the round-2 figures of `docs/performance.md` and `CHANGELOG.md` (`README.md` there has the tables) |
| `cuda-tiled-defaults-2026-11-17/` | `TM_REGEN_ONCE` and `TM_TILE_DEV_KEEP` as defaults (#105): every case with the defaults and with both switches off in one build: `compute()` at 10.0-22.1M atoms fp32 and 6.5-11.1M fp64, 10.0M and 25.4M calls mixed in one process, MD at 10.0-20.1M fp32 and 6.5M fp64, L-BFGS and FIRE relaxations at 2.2-16.1M atoms; and three calls in a row at 25.44M, 25.74M and 25.89M atoms with the counts-only graph after a host-offload call, the stored list, and the repeat with the stored list | one A100-SXM4-80GB, 240 GB host memory | jobs 62004341, 62004343, 62011809, 62019956, 62021574, 62023581 with the archived `cap.py` and job scripts (`prof.py` is the one of `cuda-tiled-r2-2026-11-17/`); the source of the default-switch figures of `docs/performance.md` and `CHANGELOG.md` (`README.md` there has the tables) |
| `cuda-rebuild-r2-2026-11-17/` | Neighbour-list rebuilds on CUDA, second round (#118): each part of a rebuild in host and wall time (CUDA events per step), the attempts on the window (one-call search, search graph, MD prefetch: not kept; folded graph check and table skin reference: kept), the skin at 0.5-1.5 A over 135-2560 atoms and an adaptive skin, `"auto"` on water, clusters, molecules, NPT, fp64 and long relaxations, and the CPU skin | one A100-SXM4-80GB; one Xeon 8360Y (16 cores) | jobs 61977375, 61977462, 61977467, 61978202 and 61981311 with the archived scripts (`README.md` there has the tables) |
| `cuda-tiled-host-keep-2026-11-16/` | Tiled `compute()` calls with a partial host keep (#105): 10.0M atoms fp32 and 6.5M atoms fp64 on main `9dc6bba5` and the #105 branch alternated, the branch with `TM_TILE_HOST_SHARE=0.5`, and the capacity runs (25.4M fp32, 13.0M fp64) | one A100-SXM4-80GB, 240 GB host memory | jobs 61927215 and 61937029 with the archived `large.py`; the source of the host-keep figures of `docs/performance.md` (`README.md` there has the table) |
| `cuda-host-calls-2026-11-16/` | `compute(atoms)` and the ASE calculator against the engine call alone at 40-1080 atoms (#104): SrTiO3 and Si cells, and clusters, slabs and C60 (no periodic axis); main `71bf9685` and the #104 branch alternated, fp32 and fp64 | one A100-SXM4-80GB | job 61916805 with the archived `meas.py`; the source of the host-array figures of `docs/performance.md` (`README.md` there has the tables) |
| `a100-relax-md-2026-10/` | `turbomace.relax` and `turbomace.md` against torch-sim (TurboMACE and mace-torch) and ASE: speed against size, strained sets, batched vs serial, mixed queue, refill policy, MD settings | A100-SXM4-80GB (BlueBEAR); Xeon 8480CL for the CPU relax runs | single runs on a shared cluster, 29-30 Oct 2026; re-record on an idle node with repeats before a release |
| `pimd-water-2026-11/` | `turbomace.pimd` liquid-water qualification (#146): per-element kinetic energies, bead RDFs, D2O, convergence in P and timestep, throughput (`examples/pimd/liquid_water.py`; read by hand into `docs/accuracy.md`, not by `bench.report`) | A100-PCIE-40GB (ASU Phoenix) | single runs, 11 Nov 2026 |
| `sulis-dd-2026-11/` | one structure over 1-9 GPUs (#120): strong and weak scaling in fixed engine memory modes, the halo overlap, NCCL transports, host offload and the counts-only graph with a halo, capacity, ghost rows (`records.jsonl` from `bench/domain/collect.py`, `manifest.json`, `README.md`; read by hand into `docs/performance.md`) | A100-PCIE-40GB, 3 per node, InfiniBand (Sulis) | 15-19 Nov 2026; 3 repeats at 1-3 GPUs, single runs at 6 and 9; the 6-GPU fixed-mode points are pending |
| `pimd-a100-80gb-2026-11-16/` | `turbomace.pimd` at revision `71bf968`: the liquid-water qualification rerun with its throughput (#368, `examples/pimd/liquid_water.py`), i-PI 3.3.1 served by `turbomace-ipi` clients against the batched driver (#368, `bench.pimd_ipi`), `bench.pimd` with and without PLUMED (#367), and the Takahashi-Imada water study (#136, `examples/pimd/water_ti.py`); read by hand into `docs/accuracy.md`, `docs/performance.md` and `docs/guide/pimd.md`, not by `bench.report` | A100 80 GB PCIe (ASU Phoenix), 8 cores of a shared node | single runs, 16 Nov 2026 (job 22683967); the GPU was not shared, the node's CPUs were |
| `compete-2026-11/` | TurboMACE (main 6f4caaf) against mace-torch + cuEquivariance / OpenEquivariance, Symmetrix-XL 0.1.2, torch-sim, mace-million and ML-IAP on one node type: throughput against N, capacity, batching, MD/relaxation, first call, LAMMPS (rows T1 T2 B1 X1 C1 C2 D1 D4, `tables.md`, `manifest.json`) | A100-SXM4-80GB (BlueBEAR), 16 cores | single runs, 6-9 Nov 2026; competitor rows from 6-7 Nov re-checked within 7% (X1); ALCHEMI published only; no multi-GPU |
| `lammps-2026-11/` | `pair_style turbomace/kk` against the bare engine at 40,000 atoms (throughput, GPU peak with `ghbuf auto` and `no`) and on two nodes (weak and strong scaling to 975,560 atoms, host and device exchange); `REPORT.md`, `manifest.json`, inputs and LAMMPS logs | A100-SXM4-80GB (BlueBEAR), one GPU per node | parity: three interleaved rounds on main 12abbe9 (+ #328 tests), 13 Nov 2026; two nodes: single runs on 013132b (#275), 13 Nov 2026 |
| `cpu-types-2026-11/` | The CPU engine on every CPU type the BlueBEAR account reaches (#315): the #283 SrTiO3 matrix on MACE-OMAT-0 medium (40-10985 atoms, fp64/fp32, 1 and 16 threads) for `TM_ISA` `v4`/`v3`/`base`, `TM_LIN_KERNEL=0`, the other symcon chunk width and two 512-bit builds of `v4`; per-CPU `summary.md`, `timing.jsonl`, job logs, test logs; `README.md` (write-up, what is not measured), `manifest.json`, `scripts/` (not read by `bench.report`) | Xeon 8360Y (Ice Lake), 8480CL (Sapphire Rapids), 8570 (Emerald Rapids); exclusive nodes, one socket pinned | three interleaved rounds per type on main c6f5b6b, 14 Nov 2026; no AMD, aarch64 or Apple CPU was reachable |
| `m1max-2026-11-17/` | The M1 Max set of #354: `bench/configs/metal.json` in two rounds, TurboMACE Metal against Symmetrix-XL Metal (`d85c905`, two rounds) and the CPU (10 threads) against mace-torch and symmetrix 0.3.0, all on MACE-MP-0 medium except the suite's synthetic models (`README.md`, `manifest.json`) | Apple M1 Max (32-core GPU), 32 GB, macOS | 17 November 2026, revision `0ea829c5`, one session on an otherwise idle machine; the source of the M1 Max rows of `docs/performance.md` |

## Focused qualification reports

Read each report's scope and limitations before reusing a number. Some sets keep compact evidence
indexes and hashes while raw traces/logs remain ignored locally; do not assume those raw files
are publicly downloadable. Synthetic parity, trained-model oracle accuracy, workflow scaling and
before/after regression gates answer different questions.

| Area | Reports |
| --- | --- |
| CPU host preparation and density gradients | [Host tables](cpu-host-tables-2026-11/REPORT.md), [NonLinear determinism](cpu-nl-gate-2026-11/REPORT.md) |
| HIP host inference and displacements | [Controlled MI210 baseline](hip-mi210-controlled-2026-11/REPORT.md), [host workflows](hip-host-workflows-2026-11/REPORT.md), [host tables](hip-host-tables-2026-11/REPORT.md) |
| HIP memory and resident features | [Checkpointing](hip-checkpoint-2026-11/REPORT.md), [resident/tiling/host dispersion](hip-resident-tiling-dispersion-2026-11/REPORT.md) |
| HIP subsequent integrations | [Topology uploads](hip-host-uploads-2026-11/REPORT.md), [first-order autograd](hip-autograd-2026-11/REPORT.md), [independent-batch multi-GPU](hip-multigpu-2026-11/REPORT.md) |
| Refactor preservation | [Consolidation evidence](consolidation-2026-11/README.md) |

MI210 qualification does not establish Radeon/wave32 support. Current user-facing scope is in the
[AMD guide](../../docs/guide/hip.md) and [accuracy documentation](../../docs/accuracy.md).

## Original CUDA gate provenance

`a100-cuda.json` was recorded on 28 October 2026. It records revision `0df7941` and
`dirty: true`: the config changes adding 1000-atom cases were not yet committed when the run
started; engine sources were those of `main` at `cf5bc9d`. Re-record a clean, matched baseline
when the engine, configuration or environment changes. This provenance does not apply to the
newer CPU and Metal sets listed above.

## Combined dispersion measurements

[Pair](rtx4080-dispersion-pair.json) and [ATM](rtx4080-dispersion-atm.json) reports
were produced by `bench.bench_dispersion` on 28 October 2026 (RTX 4080 SUPER workstation). They are a dated
record of that engine, not re-recorded on present main (#367), and no user page quotes them. They use that
script's report schema, not the `bench.suite compare` schema. The reports compare
resident MACE plus D3/D4, separate host composition, and matched-skin forced rebuilding of the same
migrated engine. They use synthetic MACE and prescribed small cell changes;
they do not time the original Vanderfast package. They include parameters,
hashes, runtime/build provenance, correctness differences, timings and memory
measurement limits. See the [validation report](../../archive/reports/dispersion-validation.md)
before interpreting the speedups, especially for default D4 with ATM.
