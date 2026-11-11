# Benchmark plan, agent G1: GPU driver, setup and fidelity rows (A100-80GB, GPU 1, host cores c[16:32], node bear-pg0102u09a)

> Paths below are as run. In the November 2026 cleanup the one-off drivers, summarisers and `ref/` arrays moved to [`archive/bench-plan-2026-11/`](../../../archive/bench-plan-2026-11/) and `logs/` to [`archive/logs/`](../../../archive/logs/); `common.py`, `drv.py`, `kernels.py` and `records.py` stay in `bench/plan/`, and `envs/*.sh` is now `scripts/cluster/envs/`.

Rows run: D1, D2, D3, D4, D5, U2, F1 and the P2 extension (batch 128-1024, plus torch-sim). Rows NOT run (time): the P1 extension toward 1e6-1e7 atoms (`g1_p1.sh`, written, never started), D3 at 10,000 structures (`d3c`), and every `ase-mt` case of D1 and D3 (see Failures).
Records: `bench/baselines/plan-2026-11/<row>-<package>.jsonl` (common schema plus `spec` and `variant`; `variant` holds ensemble, optimiser, spline tolerance, ...), checks in `D3-check.jsonl`, `D4-check.jsonl`, every table in `G1-tables.md` (`python -m bench.plan.summarize D1 D2 ...`), plots in `plots/` (`d1_md_throughput`, `d2_md_breakdown`, `d3_relaxation`, `d4_batching`, `d5_interface_overhead`, `u2_dispersion`, `f1_pareto`, `p2_batch`). Drivers: `bench/plan/common.py` (adapters `ase-tm`, `ts-tm`, `ts-mt`, variants), `drv.py` (MD, relax, dispersion workers), `g1_drv.py`, `g1_f1.py`, `g1_p2.sh`, `g1_master.sh`; logs `logs/`.

Model MACE-OMAT-0 medium, rattled SrTiO3 (5 n^3 atoms) for D1, D2, D5, U2, F1, P2; energy+forces (+stress where the integrator needs it; E+F+S in D5, U2, F1, P2); fp32 unless stated; fresh process per case; tm = TurboMACE (tiling worktree build, spline tol 1e-7).
Fidelity: for systems <= 3000 atoms each package's E/F/S on the start structure was compared with mace-torch fp64 before timing (all passed, `fid=True`); above that `ok` is null. Packages: tm (turbomace.md / relax / compute), ts-tm (torch-sim 0.6.2 + TurboMACE `TorchSimModel`), ts-mt (torch-sim + mace-torch 0.3.16 `MaceModel`), ase-tm (ASE + `TurboMACECalculator`), mt (mace-torch 0.3.16), mt-cueq (0.3.17 + cuEquivariance 0.11.1), sx-cap/sx-thr (Symmetrix-XL 0.1.1, ASE scope).

## D5 interface overhead (us per call over tm graph scope; fp32, E+F+S)
| atoms | ts-tm | ase-tm | tm e2e | mace-torch graph / ASE / ts-mt |
|---|---|---|---|---|
| 40 | 520 | 840 | 1000 | 53k / 61k / 61k |
| 1080 | 670 | 1350 | 2730 | 134k / 181k / 138k |
| 8640 | 2240 | 11,100 | 4890 | not run (OOM above ~5000 atoms) |
| 163,840 | 36,400 | 260,000 | 30,400 | - |
tm graph reaches 4.1e5 atom-steps/s (428 ms at 163,840). ts-tm is cheaper than tm e2e below 20k atoms because torch-sim reuses its skin list (positions jittered 1e-3 A each call). ase-tm is bounded by host transfers: 2.5e5 atom-steps/s from 8640 atoms.

## D1 MD throughput (atom-steps/s; fp32, dt 2 fs, 300 K, chunk-median of 16 chunks after 2 warm-up chunks)
| ensemble | atoms | tm | ts-tm | ase-tm | ts-mt |
|---|---|---|---|---|---|
| NVE | 1080 | 2.32e5 (4.7 ms/step, 37 ns/day) | 1.87e5 | 1.68e5 | 8.8e3 |
| NVE | 8640 | 3.61e5 | 3.28e5 | 2.48e5 | 9.6e3 |
| NVE | 98,415 | 3.85e5 (256 ms/step) | 3.64e5 | 2.41e5 | OOM |
| Langevin / Bussi 98,415 | | 3.82e5 / 3.82e5 | 3.62e5 / 3.60e5 | 2.2e5 / 2.3e5 | OOM |
| NpT 98,415 | | 3.81e5 | 3.58e5 | 1.21e5 (Berendsen) | OOM |
tm is 1.2-1.5x ts-tm below 10k atoms, 1.06x at 98k, 1.5-3x ase-tm, 25-40x ts-mt. Thermostat and barostat cost tm 1-6%. Rebuild fraction of tm: 0.08-0.14 per step. Full table (including fp64 and NpT-Langevin rows where they finished) in `G1-tables.md`. Rebuilds/step for ts and ASE are not observable.

## D2 MD step breakdown (ms per step, NVE; model / neighbour list / integrator+other)
tm: 1080 atoms 3.9 / 0.27 / 0.5 of 4.7; 8640 22.5 / 0.25 / 1.2 of 23.9; 98,415 246 / 1.2 / 9.0 of 257. ts-tm: 1080 4.5 / 0.83 (list build, when it rebuilds) / 1.3 of 5.8. ts-mt: 1080 119 / 2.4 / 1.8 of 123. The model is 83-96% of a tm step; at 135 atoms the integrator+other part is 20% (0.36 of 1.84 ms). Components are timed in separate calls and the integrator is the remainder (not a profiler trace).

## D3 relaxation (100 structures, fmax 0.05, fp32, median of 3 repeats; wall s, calls per structure)
| optimiser, cell | tm | ts-tm | ts-mt | ase-tm |
|---|---|---|---|---|
| L-BFGS, cell | 2.4 (46) | 10.8 (60) | 39.7 (62) | 104 (117) |
| L-BFGS, fixed | 2.1 (45) | 5.3 (49) | 17.2 (50) | 21.2 (103) |
| FIRE, cell | 3.0 (99) | 5.8 (100) | 34.3 (100) | 83.9 (99) |
| BFGS, cell | 2.9 (96) | 52.5 (462) | 165 (462) | 82.7 (93) |
| FIRE2, cell | 3.0 (91) | unsupported | unsupported | 103 (112) |
1000 structures (tm, ts-tm, ts-mt): L-BFGS fixed cell 5.8 / 143 / 117 s, L-BFGS cell 8.8 s / 143 s / failed. tm is 4-25x faster than torch-sim and 8-45x faster than ASE; L-BFGS needs about half the calls of FIRE in tm and torch-sim, but about the same as FIRE in ASE. torch-sim BFGS needs 4.8x the calls of tm BFGS (a different, undamped step convention). torch-sim has no FIRE2 (`unsupported`). Independent check (`drv check`, tm fp64 re-evaluation): 98-100% of structures meet the force criterion for tm, ts-tm and ts-mt; ase-tm L-BFGS cell 80% (the ASE FrechetCellFilter criterion differs from the check's stress x volume rule).
The check also shows the final energies differ between tools in 28-30% of structures at N=100 (mean |dE| 1.3e-2 to 7.7e-2 eV/atom against tm) and 380-415 of 1000: the starts are strongly perturbed random prototypes, optimisers pick different minima, and fp32 amplifies this. Calls per structure and wall time are therefore comparable only as end-to-end cost; this is not an equal-minimum comparison. torch-sim 0.6.2 autobatcher probing (35 GB, ~240 s for ts-tm, ~50 s for ts-mt) was done once per package and reported separately (`autobatcher_setup_s`); the timed wall excludes it.
Structure set: 1-3 element rocksalt/CsCl/zincblende/fluorite/perovskite/metal prototypes from an 8-element pool (Li Mg Sr Ti Zn O F Cl), 2-40 atoms, lattice scale +-6%, cell strain 3%, rattle 0.1 A; generated offline (`drv.relax_set`). It is Matbench-like, not Matbench: 8 elements, not 89 (with many elements TurboMACE's spline tables exceed the budget and it falls back to the slower exact radial MLP).

## D4 batching policy (500 structures of 2-120 atoms, L-BFGS + cell, fmax 0.05; wall s, mean GPU utilisation from nvidia-smi)
tm: serial 280 s (38%), static batches of 32 40 s (49%), refill eager 8.6 s (70%), auto 8.5 s (70%), refill 0.5 10.6 s (68%); static batches of 8 timed out at 3600 s (no result). ts-tm: serial 870 s, static32 240 s, in-flight autobatcher 134 s. ts-mt: serial 2640 s, in-flight 162 s (89% util), static32 failed (`NeighborOverflowError`). In-flight refill is 33x faster than serial in tm and 5x faster than torch-sim's in-flight batcher. ts-tm utilisation (6%) is low because torch-sim's host-side loop dominates.

## U2 dispersion (tm native, pbe parameters, e2e, ms per call; overhead over MACE alone)
| atoms | MACE | +D3 | +D3 ATM | +D4 (no ATM) | +D4 ATM |
|---|---|---|---|---|---|
| 40 | 2.28 | 2.6 (14%) | 7.8 (242%) | 3.15 (38%) | 8.5 (273%) |
| 2560 | 12.8 | 14.9 (17%) | 306 (2290%) | 33.8 (164%) | 350 |
| 20,480 | 56.7 | 69.2 (22%) | 2300 | 1080 (1810%) | 3500 |
Pair D3 costs 12-22%; ATM and D4 cost far more at size (ATM is the dominant term, D4 charges grow at 20k atoms). Cross-package comparison NOT done: simple-dftd3, torch-dftd and dftd4 python are not installed and installing packages was denied (a `dftd4/3.7.0` CLI module exists but was not used). Those cells are unsupported. Accuracy of the dispersion term itself was not re-verified here (only the dispersion-minus-MACE energy and force are stored in the records).

## F1 accuracy against speed (1080 atoms, graph scope, error against mace-torch fp64)
tm fp32: spline 1e-4 3.7 ms F 3.5e-4; 1e-5 4.0 ms 4.4e-5; 1e-6 3.9 ms 7.2e-6; 1e-7 (default) 3.8 ms 3.5e-6; 1e-10 4.5 ms 3.4e-6; exact radial 10.6 ms 9.7e-6. tm fp64: 1e-4 6.7 ms F 3.5e-4; 1e-7 7.2 ms 7.9e-7; 1e-9 6.9 ms 8.7e-9; exact 17.4 ms 1.2e-10 (1e-10 falls back to exact). Replay switch (TM_GRAPH) 4.0 vs 4.2 ms (noise level at 1080 atoms), forced tiling (256 rows) 8.1 ms (2x slower, identical error). mace-torch fp32 138 ms F 4.1e-5, fp64 184 ms; mt-cueq fp32 72 ms F 4.1e-5; TF32: mt 116 ms F 6.9e-3, mt-cueq 69.5 ms F 6.3e-3 (150x worse force error, no speed gain over default for cueq at this size); Symmetrix 8.2-8.8 ms fp32, F 4.7e-5 (fp64 14 ms, F 4.5e-5: precision-independent offset as in REPORT-B). tm fp32 default is 2.1x faster than sx-thr and 36x faster than mt-cueq, with 10x smaller force error than sx. BF16/FP16 are `unsupported` for mace-torch and cueq (only float32/float64 dtypes). 135-atom rows are in `G1-tables.md`.

## P2 extension (fp32, 60 and 180 atoms per structure, batch to 1024; atom-steps/s)
tm graph saturates at 4.3-4.4e5 from batch 128 (60 atoms: 4.08e5 at 128, 4.37e5 at 1024; 180 atoms: 4.21e5 to 4.25e5). ts-tm follows 8% below (3.7e5-4.0e5). mt-cueq saturates at 8.8-9.0e4 (OOM at 180 atoms x 512); mt OOM at batch 256 (60 atoms) and 128 (180 atoms); ts-mt OOM at 256. tm is 4.8x mt-cueq at saturation. Symmetrix batches were not extended (the earlier P2 files hold batch <= 64).

## Failures, unsupported, caveats
- **ase-mt not run in D1 or D3** (and D5 covers ase-mt only up to 2560 atoms): `ENV` had no entry for `ase-mt`, so those cases raised before running; fixed in the last commit, no time to rerun. P1 extension toward 1e7 atoms, D3 at 10,000 structures and D3 `ts-mt` at 1000 + cell (NeighborOverflowError, recorded `failed`) are the other gaps. The master chain stopped itself under 90 minutes remaining.
- ts-tm NpT first run blew up (barostat units); fixed and rerun, final numbers are from the fixed code.
- D4 tm static8 hit the 3600 s timeout (wasted an hour); ts-mt static32 and ts-mt cell relaxations (1000 structures) hit torch-sim `NeighborOverflowError`.
- ASE NpT uses NPTBerendsen, torch-sim `npt_crescale_isotropic` with defaults, tm C-rescale with Bussi: different ensembles, throughput only. ts and ASE rebuild rates are not visible. LAMMPS ML-IAP (`lmp-mliap`) and multi-GPU `md/dd` not run (no build, one GPU).
- MD timings use the log step of `turbomace.md` (log interval = chunk 20/10/4 steps) as the timestamp, so tm host-syncs each chunk; relax timings are single runs or 3 repeats, below the 15-sample rule; speed ratios of 1.0-1.1 are within noise (F4 shows 6-8% bimodal clocks).
- The GPU was exclusive for my cases, but a second agent ran kernels on GPU 0 and cores 0-15 of the same node.
- tm here is the tiling worktree build (kernel-opt), not main.
