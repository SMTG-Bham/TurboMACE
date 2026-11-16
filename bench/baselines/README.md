# Recorded baselines (issue #7, item 7)

Baselines for the 3% gate in `CONTRIBUTING.md`. Compare a candidate run on the same hardware and
build configuration with `python -m bench.suite compare bench/baselines/<file> <candidate.json>`.

| File | Config | Hardware | Notes |
|---|---|---|---|
| `a100-cuda.json` | `bench/configs/cuda.json` (17 cases, 64 to 1000 atoms, fp64 and fp32) | one A100-40GB, CUDA 12.6 | git revision and build provenance are in the file |
| `icelake-cpu.json` | `bench/configs/cpu.json` (23 cases, 8 to 1000 atoms, one thread unless the case says otherwise) | Intel Xeon Platinum 8360Y (Ice Lake), same node as the GPU | the job had 8 of the node's 72 CPUs and the node was not exclusive, so other jobs may have shared it; re-record on an idle node before using it to gate a CPU change |
| `icelake-cpu-controlled-2026-11/` | the controlled Ice Lake set of #283: `bench/configs/cpu.json`, `cpu-fp32.json`, `cpu-16t.json`, `cpu-sweep.json`, `cpu-large.json` (53 cases) and the SrTiO3 matrix on MACE-OMAT-0 medium (`cpu-real.json`, 20 cases), 3 interleaved rounds, base and candidate built in the job | Xeon 8360Y, exclusive node, one socket pinned | recorded with `scripts/cluster/cpu_gate.slurm` and `BASE=CAND` on the merged #283/#284/#313 tree (`39fc387`: the engine of `43d2fdf` plus #284's time record), so the comparisons measure the node's noise (jobs 61619782, 61622341; #283's own runs 61599236, 61594188, 61600863 are kept as tables in `earlier-runs/`). `synthetic/base.json` and `srtio3-omat/base.json` are the reference reports; `manifest.json` lists the cases too noisy to gate on. Replaces `icelake-cpu.json` for gating CPU changes |
| `m1max-metal.json` | `bench/configs/metal.json` (20 cases, 64 to 1000 atoms, fp32, 32- and 128-channel models, host arrays, resident MPS tensors, end-to-end, ASE, torch-sim) | Apple M1 Max (32-core GPU), macOS | recorded from a clean tree at revision `f52691f`, `dirty: false`; a laptop with Spotlight and the desktop app running, so single cases vary by up to 2x between runs: compare minima or rerun noisy cases before acting on a 3% difference |
| `gaudi2-hpu.json` | `bench/configs/gaudi2.json` (8 cases: MACE-MP-0 medium, 64 to 10,648 atoms, graph, end-to-end, ASE, a batch of 16, triclinic, a molecule; fp32 on the card) | one Intel Gaudi2 card (ASU Sol gaudi002, SDK 1.24.2), shared node | re-recorded 16 November 2026 at `a0b0dae` on `gaudi_dev` in Slurm job 1651791, because the `main` merge changed the runner and made the 11 November baseline incomparable. `d528e3b` only changes when fusion starts, not the steady step. The run where every small case fused was kept: on a slow scratch day, earlier code could leave a case of about 40 calls unfused. Host-side timings vary by about 10% between processes on the shared node, so A/B in one allocation before acting on a 3% difference |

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
| `a100-relax-md-2026-10/` | `turbomace.relax` and `turbomace.md` against torch-sim (TurboMACE and mace-torch) and ASE: speed against size, strained sets, batched vs serial, mixed queue, refill policy, MD settings | A100-SXM4-80GB (BlueBEAR); Xeon 8480CL for the CPU relax runs | single runs on a shared cluster, 29-30 Oct 2026; re-record on an idle node with repeats before a release |
| `pimd-water-2026-11/` | `turbomace.pimd` liquid-water qualification (#146): per-element kinetic energies, bead RDFs, D2O, convergence in P and timestep, throughput (`examples/pimd/liquid_water.py`; read by hand into `docs/accuracy.md`, not by `bench.report`) | A100-PCIE-40GB (ASU Phoenix) | single runs, 11 Nov 2026 |
| `compete-2026-11/` | TurboMACE (main 6f4caaf) against mace-torch + cuEquivariance / OpenEquivariance, Symmetrix-XL 0.1.2, torch-sim, mace-million and ML-IAP on one node type: throughput against N, capacity, batching, MD/relaxation, first call, LAMMPS (rows T1 T2 B1 X1 C1 C2 D1 D4, `tables.md`, `manifest.json`) | A100-SXM4-80GB (BlueBEAR), 16 cores | single runs, 6-9 Nov 2026; competitor rows from 6-7 Nov re-checked within 7% (X1); ALCHEMI published only; no multi-GPU |
| `lammps-2026-11/` | `pair_style turbomace/kk` against the bare engine at 40,000 atoms (throughput, GPU peak with `ghbuf auto` and `no`) and on two nodes (weak and strong scaling to 975,560 atoms, host and device exchange); `REPORT.md`, `manifest.json`, inputs and LAMMPS logs | A100-SXM4-80GB (BlueBEAR), one GPU per node | parity: three interleaved rounds on main 12abbe9 (+ #328 tests), 13 Nov 2026; two nodes: single runs on 013132b (#275), 13 Nov 2026 |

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
