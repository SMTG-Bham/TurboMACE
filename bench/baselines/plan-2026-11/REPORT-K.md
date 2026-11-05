# Kernel micro-benchmarks K1-K7 (A100-80, GPU 0), run 2

> Paths below are as run. In the November 2026 cleanup the one-off drivers, summarisers and `ref/` arrays moved to [`archive/bench-plan-2026-11/`](../../../archive/bench-plan-2026-11/) and `logs/` to [`archive/logs/`](../../../archive/logs/); `common.py`, `drv.py`, `kernels.py` and `records.py` stay in `bench/plan/`, and `envs/*.sh` is now `scripts/cluster/envs/`.

Branch `bench-run2-k`. Driver `bench/plan/kernels.py` (`k_sweep.sh`, `k_all.sh`, `k_rerun*.sh`), tables `python -m bench.plan.summarize K1 ... K7`, plots `bench/baselines/plan-2026-11/plots/k1_conv.png ... k7_pair.png` (`python -m bench.plan.plots`). Records: `bench/baselines/plan-2026-11/K<n>-{tm,mt,mt-cueq}.jsonl` (schema of `bench/plan/common.py` plus `kernel`, `params`, `extra`; `metric.us` is fwd+bwd, `us_fwd`, `us_bwd`, `tflops`, `pct_peak`, `pct_roofline`). Node bear-pg0102u29a, GPU 0 only, host cores c[0:16], fresh process per (package, case), >= 15 CUDA-event samples (up to 50), `provenance` per record. CPU (IceLake) rows were **not run**: job 60765486 was occupied by another agent's CPU campaign.

## Method
- **Models.** Random-weight synthetic MACE models (`make_model`-like, 2 layers, hidden `C x 0e + C x 1o`, `max_ell` = l_max, correlation 3 unless stated, radial MLP 64-64-64, 8 Bessel, r_max 6 A except the K2 node sweep, r_max 3 A), on rattled SrTiO3 supercells (5 n^3 atoms; ~74 edges/atom at 6 A, ~12 at 3 A). Same model, same graph for the three packages; one case = one config, one size, one precision.
- **tm (TurboMACE).** `TM_PROFILE=1` CUDA-event time of each engine op over >= 15 steady-state `compute_torch` calls (forces on, no graph replay, `TM_GRAPH=0`), per-call sums over the two layers; median across calls. Tiled plans ("tile fwd ...") are summed the same way.
- **mt / mt-cueq.** The same op (module) of the same model at the same shapes: input tensors captured by forward hooks from one model evaluation, then each module's forward and backward (`autograd.grad` to the same inputs tm differentiates) timed with CUDA events, summed over layers. mt-cueq: `mace.cli.convert_e3nn_cueq.run` (cuequivariance 0.11.1; the cuEquivariance operators are called through mace-torch's public wrappers; with `conv_fusion` the fused gather/TP/scatter operator). mace-torch's conv includes `x[sender]` and `scatter_sum`, like tm's conv.
- **Op mapping.** K1 conv; K2 symmetric contraction; K3 radial = tm radial op (+ conv, because with splines the table lookup lives inside the conv kernel) versus mt `radial_embedding` + `conv_tp_weights` MLP (+ conv); K4 `linear` = all o3.Linear ops (linear_up, message linear, product linear, readout linears), `elem_linear` = the element-dependent skip_tp; K5 `edge_sum` (scatter of the edge density) and `node_div` (message/(density+1)); K6 nonlinear gate, attention edge MLP, multihead readout, embedding, graph-replay gain; K7 ZBL and Agnesi/Soft transforms.
- **FLOPs (nominal, identical for every package; FMA = 2).** Conv per edge: sum over TP instructions of 2 nnz(CG) mul_u, forward F, backward 3F, fwd+bwd 4F. Symmetric contraction: per node 2 C sum_nu nnz(U_nu), backward 2x; this is a *nominal* count, not a lower bound (tm's walk factorises the contraction, so effective TFLOP/s can exceed the A100 peak; reported as "eff. TF", no % of peak). Linear: per node sum over paths 2 mul_in mul_out (2l+1), backward 2x. Peaks: fp32 19.5 TFLOP/s and fp64 9.7 TFLOP/s (CUDA cores, no TF32/tensor cores), HBM 2039 GB/s. Conv "% of roofline" = achieved / min(peak, AI x BW) with compulsory traffic = nodes in/out, edge harmonics and *materialised* radial weights (tm's spline path reads weights from tables instead, so its true traffic is smaller).

## Headlines (fp32 unless stated; ~1.3e5 edges / 1715 atoms, C=128, l_max 3, corr 3)
| kernel (fwd+bwd, both layers) | tm | mace-torch | mt + cuEquivariance |
|---|---|---|---|
| K1 conv | 3.36 ms (3.9 TFLOP/s, 43% of roofline) | 102 ms | 9.0 ms |
| K1 conv fp64 | 7.3 ms (1.8 TFLOP/s) | 171 ms | 9.2 ms |
| K2 symcon, 1e5 nodes (r_max 3) | 7.8 ms (fp64 14.7) | OOM | 50.5 ms |
| K4 linear | 0.98 ms | 19.7 ms | 26.0 ms |
| K4 elem_linear (3 elements) | 0.10 ms | 2.2 ms | 3.7 ms |
- tm conv sustains ~4.3 TFLOP/s fp32 / 1.9 fp64 from 1.3e5 to 1e7 edges; mace-torch OOMs from ~8e5 edges (fp64) / 1e7 (fp32 at 8e5 OK in cueq), cueq OOMs at 1e7. At 1e4 edges all packages are launch-latency bound (mt 16 ms, cueq 9 ms: host overhead of many small kernels).
- mt-cueq conv and symcon are **flat in problem size** (~9 ms and ~50 ms per call at 1e3-1e5 nodes): per-call overhead dominates, so cueq is 10-100x slower than tm on small/medium sizes and approaches tm only for conv at ~1e6 edges (26 ms vs 20 ms).
- K3: at 1.3e5 edges, radial+conv: tm splines 3.1-3.7 ms (tol 1e-5/1e-7), tm exact MLP 13.5 ms, mace-torch MLP 111 ms (fp32). Splines sustain ~1.5-4e7 edges/s up to 1.4e8 edges (65^3 cells, completed in 2-7 s per call); the exact MLP and mace-torch run out of memory at 1e7 edges. fp64 tol 1e-10 hits the 4096-interval cap in one segment (notice recorded); first-call cost (table build) 2.8 s exact (setup), 3.3-6.0 s splines 1e-5..1e-10 (fp64, 8e5 edges).
- K4 finding: tm `elem_linear` grows with the number of elements (104 us at 3, 244 us at 8, 866 us at 32, 2132 us at 89, fp32) while mace-torch is flat (~2.2 ms) and `linear` is flat everywhere; at 89 elements tm is ~parity with mt on this op (grouped-by-element GEMMs get small).
- K5/K6/K7: see tables; tm density `node_div`+`edge_sum` 0.14 ms vs mt 1.2 ms (1.3e5 edges, fp32); tm nonlinear gate (fused node_div+add+gate) 0.22 ms vs mt gate module 5.1 ms; attention edge MLP tm 14.6 ms vs mt 28 ms (fp32, 1.3e5 edges); ZBL tm 0.19 ms vs mt 4.8 ms (8e5 edges); the Agnesi/Soft transform costs nothing measurable in tm (radial op with transform minus ZBL-only model < 1 us in exact mode; spline tables absorb it) vs 0.8-1.4 ms in mt. Embedding: tm per-system cached rows 0.1-0.17 ms vs mt 0.27 ms; tm per-atom NumPy path 24 ms at 1.35e5 atoms. Graph replay (fp32, C=128): 40 atoms 1.138 -> 1.017 ms, 135 atoms 1.324 -> 1.206 ms, 320 atoms 1.731 -> 1.608 ms (7-11% faster).

## Gaps and caveats
- **No CPU rows** (IceLake node busy with another campaign). OpenEquivariance/FlashTP excluded per plan.
- **tm multihead readout is not isolable**: readout linears are merged with the other `linear`/`act` entries of the TM_PROFILE table and no single-op program was built; recorded as `unsupported` (K6-tm.jsonl). mt readout time (all 4 heads) is given.
- tm `edge_sum` reads ~11 us constant because rho's edge_sum is fused into `node_div` by default (`TM_NODE_DIV`); compare the sum `edge_sum + node_div`. tm `gate` = fused `node_div + add + gate` (`nl_gate`), mt = the gate module only (mt is thus a lower bound for that fused work). tm K7 Agnesi/Soft entries are the *radial op* (basis + transform + MLP or tables), not the transform alone; the plot uses the difference to the ZBL-only model.
- Spline **table MB** was not captured (the engine's size line did not reach the captured stderr); only load + first-call time is recorded (`extra.load_s`, `extra.first_call_s`, `extra.notices`).
- mt-cueq at l_max 4 fails to convert (e3nn Wigner-3j limit in the conversion path), recorded as `failed`; mt l_max 4 works (model built once in the fp64 tm process; the fp32 l_max 4 case was re-run afterwards, later records supersede earlier `failed` ones in the tables).
- OOM entries "not run: out of memory or failure at a smaller size of this series" were not attempted (monotone ladder), the first OOM of a series is a real one. mt OOM at capture counts for all rows of that case. Receiver-tiled tm plans (e.g. 1e6 nodes fp64 K2) include tile replay overhead.
- cueq timings at small sizes are host/launch bound; the whole set is a kernel-level comparison through mace-torch's public API, not a tuned-cuEquivariance study. No fidelity gate was run at kernel level (model-level fidelity is in the P rows). Peak/roofline use FP32/FP64 CUDA-core peaks; A100 tensor-core/TF32 would raise the ceilings.
- GPU 0 and cores 0:16 of the shared node; another agent used GPU 1 and other cores concurrently (host clocks/L3 shared), plus a D5 sweep ran on the node.

## Generated tables (`python -m bench.plan.summarize K1 K2 K3 K4 K5 K6 K7`)

### K1


**conv** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt | mt-cueq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 1181 (2.81 TF, 32%) | 3.05e+04 (0.11 TF, 1%) | 9208 (0.36 TF, 4%) |
| fp32 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 621.5 (1.46 TF, 49%) | 1.082e+04 (0.08 TF, 3%) | 7015 (0.13 TF, 4%) |
| fp32 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 1256 (2.38 TF, 41%) | 2.948e+04 (0.10 TF, 2%) | 6383 (0.47 TF, 8%) |
| fp32 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 2026 (3.27 TF, 36%) | 4.996e+04 (0.13 TF, 1%) | 9183 (0.72 TF, 8%) |
| fp32 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 2829 (4.18 TF, 34%) | 7.699e+04 (0.15 TF, 1%) | failed: NotImplementedError: Wigner 3j symbols m |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 616 (1.69 TF, 18%) | 1.615e+04 (0.06 TF, 1%) | 9052 (0.12 TF, 1%) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 3360 (3.95 TF, 43%) | 1.021e+05 (0.13 TF, 1%) | 9041 (1.47 TF, 16%) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1.965e+04 (4.32 TF, 47%) | oom | 2.653e+04 (3.20 TF, 35%) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 2.456e+05 (4.25 TF, 46%) | oom | oom |
| fp32 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6494 (4.08 TF, 44%) | 2.002e+05 (0.13 TF, 1%) | 9568 (2.77 TF, 30%) |
| fp64 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 2417 (1.37 TF, 31%) | 4.67e+04 (0.07 TF, 2%) | 9004 (0.37 TF, 8%) |
| fp64 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 1336 (0.68 TF, 45%) | 1.572e+04 (0.06 TF, 4%) | 7451 (0.12 TF, 8%) |
| fp64 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 2500 (1.20 TF, 41%) | 4.87e+04 (0.06 TF, 2%) | 7764 (0.38 TF, 13%) |
| fp64 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 3802 (1.74 TF, 39%) | 8.753e+04 (0.08 TF, 2%) | 8997 (0.74 TF, 16%) |
| fp64 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6001 (1.97 TF, 32%) | 1.366e+05 (0.09 TF, 1%) | failed: NotImplementedError: Wigner 3j symbols m |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 1033 (1.01 TF, 22%) | 1.834e+04 (0.06 TF, 1%) | 9129 (0.11 TF, 2%) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 7274 (1.82 TF, 40%) | 1.713e+05 (0.08 TF, 2%) | 9198 (1.44 TF, 31%) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 4.429e+04 (1.92 TF, 42%) | oom | 4.835e+04 (1.76 TF, 38%) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 5.591e+05 (1.87 TF, 41%) | oom | oom |
| fp64 | residual | 128 | 3 | 3 | 16 | 3 | 13 | 6.0 | 10985 | 812890 |  | oom |  |
| fp64 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 1.449e+04 (1.83 TF, 39%) | 3.407e+05 (0.08 TF, 2%) | 1.382e+04 (1.92 TF, 41%) |

### K2


**symcon** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt | mt-cueq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 126 (9.54 eff. TF) | 1.08e+04 (0.11 eff. TF) | 5.012e+04 (0.02 eff. TF) |
| fp32 | residual | 32 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1802 (38.28 eff. TF) | 4.319e+05 (0.16 eff. TF) | 5.049e+04 (1.37 eff. TF) |
| fp32 | residual | 64 | 1 | 2 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 560 (1.28 eff. TF) | 1.05e+05 (0.01 eff. TF) | 6472 (0.11 eff. TF) |
| fp32 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 36 (1.65 eff. TF) | 1.117e+04 (0.01 eff. TF) | 8658 (0.01 eff. TF) |
| fp32 | residual | 64 | 1 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 611 (5.57 eff. TF) | 2.821e+05 (0.01 eff. TF) | 8672 (0.39 eff. TF) |
| fp32 | residual | 64 | 1 | 4 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 664 (18.21 eff. TF) | 5.467e+05 (0.02 eff. TF) | 1.338e+04 (0.90 eff. TF) |
| fp32 | residual | 64 | 2 | 2 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1044 (1.85 eff. TF) | 1.209e+05 (0.02 eff. TF) | 7532 (0.26 eff. TF) |
| fp32 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 68 (7.01 eff. TF) | 1.141e+04 (0.04 eff. TF) | 1.718e+04 (0.03 eff. TF) |
| fp32 | residual | 64 | 2 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1306 (20.95 eff. TF) | 3.783e+05 (0.07 eff. TF) | 1.721e+04 (1.59 eff. TF) |
| fp32 | residual | 64 | 2 | 4 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 2918 (103.71 eff. TF) | oom | 8.237e+04 (3.67 eff. TF) |
| fp32 | residual | 64 | 3 | 2 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1726 (2.34 eff. TF) | 1.466e+05 (0.03 eff. TF) | 8759 (0.46 eff. TF) |
| fp32 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 146 (16.47 eff. TF) | 1.36e+04 (0.18 eff. TF) | 5.032e+04 (0.05 eff. TF) |
| fp32 | residual | 64 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 3864 (35.71 eff. TF) | oom | 5.009e+04 (2.75 eff. TF) |
| fp32 | residual | 64 | 3 | 4 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1.895e+04 (184.72 eff. TF) | oom | 5.068e+05 (6.91 eff. TF) |
| fp32 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 365.5 (16.93 eff. TF) | 3.175e+04 (0.19 eff. TF) | failed: NotImplementedError: Wigner 3j symbols m |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 85 (4.45 eff. TF) | 1.057e+04 (0.04 eff. TF) | 5.038e+04 (0.01 eff. TF) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 6 | 3.0 | 1080 | 12960 | 218 (13.89 eff. TF) | 1.555e+04 (0.19 eff. TF) | 5.043e+04 (0.06 eff. TF) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 252 (19.08 eff. TF) | 2.499e+04 (0.19 eff. TF) | 5.041e+04 (0.10 eff. TF) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 3.0 | 10985 | 131820 | 1042 (29.57 eff. TF) | 1.759e+05 (0.18 eff. TF) | 5.053e+04 (0.61 eff. TF) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1021 (30.17 eff. TF) | 1.76e+05 (0.18 eff. TF) | 5.033e+04 (0.61 eff. TF) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 7834 (35.22 eff. TF) | oom | 5.051e+04 (5.46 eff. TF) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 1.05e+04 (36.05 eff. TF) | oom | oom |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 58 | 3.0 | 975560 | 11706720 | 7.682e+04 (35.61 eff. TF) | oom | oom |
| fp32 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 446.5 (21.54 eff. TF) | 5.093e+04 (0.19 eff. TF) | 5.036e+04 (0.19 eff. TF) |
| fp32 | residual | 256 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1.796e+04 (30.73 eff. TF) | oom | 5.015e+04 (11.01 eff. TF) |
| fp64 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 129 (9.32 eff. TF) | 1.087e+04 (0.11 eff. TF) | 4.922e+04 (0.02 eff. TF) |
| fp64 | residual | 32 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 2830 (24.38 eff. TF) | oom | 4.959e+04 (1.39 eff. TF) |
| fp64 | residual | 64 | 1 | 2 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1029 (0.70 eff. TF) | 9.113e+04 (0.01 eff. TF) | 7130 (0.10 eff. TF) |
| fp64 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 48 (1.23 eff. TF) | 1.077e+04 (0.01 eff. TF) | 8460 (0.01 eff. TF) |
| fp64 | residual | 64 | 1 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1032 (3.30 eff. TF) | 1.956e+05 (0.02 eff. TF) | 9043 (0.38 eff. TF) |
| fp64 | residual | 64 | 1 | 4 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1078 (11.22 eff. TF) | 4.443e+05 (0.03 eff. TF) | 1.409e+04 (0.86 eff. TF) |
| fp64 | residual | 64 | 2 | 2 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1916 (1.01 eff. TF) | 1.204e+05 (0.02 eff. TF) | 7763 (0.25 eff. TF) |
| fp64 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 89 (5.36 eff. TF) | 1.106e+04 (0.04 eff. TF) | 1.719e+04 (0.03 eff. TF) |
| fp64 | residual | 64 | 2 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 2059 (13.29 eff. TF) | oom | 1.802e+04 (1.52 eff. TF) |
| fp64 | residual | 64 | 2 | 4 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 4776 (63.36 eff. TF) | oom | 8.307e+04 (3.64 eff. TF) |
| fp64 | residual | 64 | 3 | 2 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 3201 (1.26 eff. TF) | 1.504e+05 (0.03 eff. TF) | 9132 (0.44 eff. TF) |
| fp64 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 191.5 (12.56 eff. TF) | 1.491e+04 (0.16 eff. TF) | 4.888e+04 (0.05 eff. TF) |
| fp64 | residual | 64 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 6070 (22.73 eff. TF) | oom | 4.979e+04 (2.77 eff. TF) |
| fp64 | residual | 64 | 3 | 4 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 3.247e+04 (107.81 eff. TF) | oom | 4.959e+05 (7.06 eff. TF) |
| fp64 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 553 (11.19 eff. TF) | 4.166e+04 (0.15 eff. TF) | failed: NotImplementedError: Wigner 3j symbols m |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 114 (3.32 eff. TF) | 1.078e+04 (0.04 eff. TF) | 4.89e+04 (0.01 eff. TF) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 6 | 3.0 | 1080 | 12960 | 256.5 (11.81 eff. TF) | 1.776e+04 (0.17 eff. TF) | 4.887e+04 (0.06 eff. TF) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 351 (13.70 eff. TF) | 2.878e+04 (0.17 eff. TF) | 4.908e+04 (0.10 eff. TF) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 3.0 | 10985 | 131820 | 1694 (18.19 eff. TF) | 2.024e+05 (0.15 eff. TF) | 4.842e+04 (0.64 eff. TF) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1676 (18.38 eff. TF) | oom | 4.957e+04 (0.62 eff. TF) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 1.465e+04 (18.83 eff. TF) | oom | 4.978e+04 (5.54 eff. TF) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 2.003e+04 (18.90 eff. TF) | oom | oom |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 58 | 3.0 | 975560 | 11706720 | 1.466e+05 (18.66 eff. TF) | oom | oom |
| fp64 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 658.5 (14.61 eff. TF) | 5.683e+04 (0.17 eff. TF) | 4.976e+04 (0.19 eff. TF) |
| fp64 | residual | 256 | 3 | 3 | 8 | 3 | 27 | 3.0 | 98415 | 1180980 | 3.508e+04 (15.73 eff. TF) | oom | oom |

### K3


**radial** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | tm exact | tm spline tol 1e-05 | tm spline tol 1e-07 | tm spline tol 1e-10 | mt | mt-cueq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 6931 | 6994 |
| fp32 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 5 |  |  |  |  | 6904 | 6201 |
| fp32 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 7186 | 7217 |
| fp32 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 7577 | 7546 |
| fp32 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 8068 | failed: NotImplementedError: Wigner 3j symbols m |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 6 | 880 | 6 | 6 |  | 6917 | 6839 |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 | 9494 | 6 | 6 |  | 9293 | 9403 |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 5.5 | 6.101e+04 | 5 | 5 |  | 4.024e+04 | 4.01e+04 |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 6 | oom | 6 | 6 |  | oom | oom |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 65 | 6.0 | 1373125 | 101611248 |  | oom | 5 | 5 |  | oom |  |
| fp32 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 1.302e+04 | 1.309e+04 |
| fp64 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 8847 | 8869 |
| fp64 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 8744 | 8627 |
| fp64 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 9293 | 9346 |
| fp64 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 6 |  |  |  |  | 9848 | 9991 |
| fp64 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 5 |  |  |  |  | 1.07e+04 | failed: NotImplementedError: Wigner 3j symbols m |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 6 | 1418 | 5 | 6 | 6 | 7288 | 7123 |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 5 | 1.639e+04 | 5 | 5 | 6 | 1.258e+04 | 1.251e+04 |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 5 | 1.063e+05 | 5 | 5 | 6 | oom | 6.086e+04 |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 5 | oom | 6 | 5 | 5 | oom | oom |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 65 | 6.0 | 1373125 | 101611248 |  | oom | 5 | 5 | 6 | oom |  |
| fp64 | residual | 128 | 3 | 3 | 16 | 3 | 13 | 6.0 | 10985 | 812890 |  | 1.086e+05 | 5 | 5 | 6 | oom |  |
| fp64 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 5 |  |  |  |  | 1.754e+04 | 1.756e+04 |

**radial+conv** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | tm exact | tm spline tol 1e-05 | tm spline tol 1e-07 | tm spline tol 1e-10 | mt | mt-cueq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 |  | 1632 | 597 | 621 |  | 2.342e+04 |  |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 |  | 1.353e+04 | 3144 | 3656 |  | 1.114e+05 |  |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 |  | 8.532e+04 | 1.85e+04 | 1.965e+04 |  |  |  |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | oom | 2.321e+05 | 2.455e+05 |  | oom |  |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 65 | 6.0 | 1373125 | 101611248 |  | oom | 2.355e+06 | 2.512e+06 |  | oom |  |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 |  | 2482 | 877 | 1039 | 1280 | 2.574e+04 |  |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 |  | 2.355e+04 | 6824 | 7282 | 8303 | 1.838e+05 |  |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 |  | 1.525e+05 | 4.183e+04 | 4.429e+04 | 5.273e+04 | oom |  |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | oom | 5.268e+05 | 5.584e+05 | 6.747e+05 | oom |  |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 65 | 6.0 | 1373125 | 101611248 |  | oom | 5.307e+06 | 5.644e+06 | 6.651e+06 | oom |  |
| fp64 | residual | 128 | 3 | 3 | 16 | 3 | 13 | 6.0 | 10985 | 812890 |  | 1.549e+05 | 4.28e+04 | 4.528e+04 | 6.163e+04 | oom |  |

### K4


**elem_linear** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt | mt-cueq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 75 (0.28 TF, 1% peak) | 2147 (0.01 TF, 0% peak) | 3718 (0.01 TF, 0% peak) |
| fp32 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 76 (1.11 TF, 6% peak) | 2112 (0.04 TF, 0% peak) | 3675 (0.02 TF, 0% peak) |
| fp32 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 84 (1.00 TF, 5% peak) | 2032 (0.04 TF, 0% peak) | 4177 (0.02 TF, 0% peak) |
| fp32 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 82 (1.03 TF, 5% peak) | 2108 (0.04 TF, 0% peak) | 3672 (0.02 TF, 0% peak) |
| fp32 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 82 (1.03 TF, 5% peak) | 2046 (0.04 TF, 0% peak) | failed: NotImplementedError: Wigner 3j symbols m |
| fp32 | residual | 128 | 3 | 3 | 8 | 1 | 7 | 6.0 | 1715 | 126910 | 44 (7.66 TF, 39% peak) | 2036 (0.17 TF, 1% peak) | 2391 (0.14 TF, 1% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 94 (0.28 TF, 1% peak) | 2066 (0.01 TF, 0% peak) | 3646 (0.01 TF, 0% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 104 (3.24 TF, 17% peak) | 2231 (0.15 TF, 1% peak) | 3727 (0.09 TF, 0% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 172.5 (12.52 TF, 64% peak) | 2088 (1.03 TF, 5% peak) | 3755 (0.58 TF, 3% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 975 (27.22 TF, 140% peak) | oom | oom |
| fp32 | residual | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 244 (1.38 TF, 7% peak) | 2172 (0.16 TF, 1% peak) | 3645 (0.09 TF, 0% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 32 | 7 | 6.0 | 1715 | 126910 | 866 (0.39 TF, 2% peak) | 2152 (0.16 TF, 1% peak) | 3873 (0.09 TF, 0% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 89 | 7 | 6.0 | 1715 | 126910 | 2132 (0.16 TF, 1% peak) | 2241 (0.15 TF, 1% peak) | 3790 (0.09 TF, 0% peak) |
| fp32 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 147 (9.18 TF, 47% peak) | 2077 (0.65 TF, 3% peak) | 3682 (0.37 TF, 2% peak) |
| fp64 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 87 (0.24 TF, 2% peak) | 2152 (0.01 TF, 0% peak) | 3901 (0.01 TF, 0% peak) |
| fp64 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 68 (1.24 TF, 13% peak) | 2090 (0.04 TF, 0% peak) | 3683 (0.02 TF, 0% peak) |
| fp64 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 67 (1.26 TF, 13% peak) | 2138 (0.04 TF, 0% peak) | 3743 (0.02 TF, 0% peak) |
| fp64 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 62.5 (1.35 TF, 14% peak) | 2150 (0.04 TF, 0% peak) | 3727 (0.02 TF, 0% peak) |
| fp64 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 61 (1.38 TF, 14% peak) | 2128 (0.04 TF, 0% peak) | failed: NotImplementedError: Wigner 3j symbols m |
| fp64 | residual | 128 | 3 | 3 | 8 | 1 | 7 | 6.0 | 1715 | 126910 | 41 (8.22 TF, 85% peak) | 1960 (0.17 TF, 2% peak) | 2381 (0.14 TF, 1% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 74 (0.36 TF, 4% peak) | 2078 (0.01 TF, 0% peak) | 4126 (0.01 TF, 0% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 77 (4.38 TF, 45% peak) | 2077 (0.16 TF, 2% peak) | 3749 (0.09 TF, 1% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 182 (11.87 TF, 122% peak) | oom | 3681 (0.59 TF, 6% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 1327 (20.00 TF, 206% peak) | oom | oom |
| fp64 | residual | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 162 (2.08 TF, 21% peak) | 2125 (0.16 TF, 2% peak) | 3758 (0.09 TF, 1% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 32 | 7 | 6.0 | 1715 | 126910 | 608 (0.55 TF, 6% peak) | 2136 (0.16 TF, 2% peak) | 3717 (0.09 TF, 1% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 89 | 7 | 6.0 | 1715 | 126910 | 1634 (0.21 TF, 2% peak) | 2438 (0.14 TF, 1% peak) | 3885 (0.09 TF, 1% peak) |
| fp64 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 128 (10.54 TF, 109% peak) | 2081 (0.65 TF, 7% peak) | 3707 (0.36 TF, 4% peak) |

**linear** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt | mt-cueq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 397.5 (1.76 TF, 9% peak) | 1.956e+04 (0.04 TF, 0% peak) | 2.606e+04 (0.03 TF, 0% peak) |
| fp32 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 272 (3.45 TF, 18% peak) | 1.313e+04 (0.07 TF, 0% peak) | 1.778e+04 (0.05 TF, 0% peak) |
| fp32 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 410.5 (4.13 TF, 21% peak) | 1.609e+04 (0.11 TF, 1% peak) | 2.201e+04 (0.08 TF, 0% peak) |
| fp32 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 526 (5.31 TF, 27% peak) | 1.945e+04 (0.14 TF, 1% peak) | 2.632e+04 (0.11 TF, 1% peak) |
| fp32 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 668.5 (6.32 TF, 32% peak) | 2.262e+04 (0.19 TF, 1% peak) | failed: NotImplementedError: Wigner 3j symbols m |
| fp32 | residual | 128 | 3 | 3 | 8 | 1 | 7 | 6.0 | 1715 | 126910 | 891 (12.51 TF, 64% peak) | 1.972e+04 (0.57 TF, 3% peak) | 2.607e+04 (0.43 TF, 2% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 460 (1.91 TF, 10% peak) | 1.949e+04 (0.05 TF, 0% peak) | 2.591e+04 (0.03 TF, 0% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 975.5 (11.43 TF, 59% peak) | 1.975e+04 (0.56 TF, 3% peak) | 2.601e+04 (0.43 TF, 2% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 3232 (22.10 TF, 113% peak) | 2.321e+04 (3.08 TF, 16% peak) | 2.747e+04 (2.60 TF, 13% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 3.302e+04 (26.58 TF, 136% peak) | oom | oom |
| fp32 | residual | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 975 (11.44 TF, 59% peak) | 1.979e+04 (0.56 TF, 3% peak) | 2.606e+04 (0.43 TF, 2% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 32 | 7 | 6.0 | 1715 | 126910 | 895 (12.46 TF, 64% peak) | 1.974e+04 (0.56 TF, 3% peak) | 2.624e+04 (0.42 TF, 2% peak) |
| fp32 | residual | 128 | 3 | 3 | 8 | 89 | 7 | 6.0 | 1715 | 126910 | 888 (12.56 TF, 64% peak) | 1.962e+04 (0.57 TF, 3% peak) | 2.634e+04 (0.42 TF, 2% peak) |
| fp32 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 2151 (20.71 TF, 106% peak) | 1.988e+04 (2.24 TF, 11% peak) | 2.648e+04 (1.68 TF, 9% peak) |
| fp64 | residual | 32 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 358 (1.96 TF, 20% peak) | 1.973e+04 (0.04 TF, 0% peak) | 2.652e+04 (0.03 TF, 0% peak) |
| fp64 | residual | 64 | 1 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 286.5 (3.28 TF, 34% peak) | 1.347e+04 (0.07 TF, 1% peak) | 1.831e+04 (0.05 TF, 1% peak) |
| fp64 | residual | 64 | 2 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 404 (4.20 TF, 43% peak) | 1.663e+04 (0.10 TF, 1% peak) | 2.234e+04 (0.08 TF, 1% peak) |
| fp64 | residual | 64 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 494.5 (5.65 TF, 58% peak) | 1.985e+04 (0.14 TF, 1% peak) | 2.632e+04 (0.11 TF, 1% peak) |
| fp64 | residual | 64 | 4 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 660 (6.40 TF, 66% peak) | 2.272e+04 (0.19 TF, 2% peak) | failed: NotImplementedError: Wigner 3j symbols m |
| fp64 | residual | 128 | 3 | 3 | 8 | 1 | 7 | 6.0 | 1715 | 126910 | 888 (12.56 TF, 129% peak) | 1.991e+04 (0.56 TF, 6% peak) | 2.625e+04 (0.42 TF, 4% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 363 (2.42 TF, 25% peak) | 1.97e+04 (0.04 TF, 0% peak) | 2.618e+04 (0.03 TF, 0% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 895 (12.46 TF, 128% peak) | 2.009e+04 (0.55 TF, 6% peak) | 2.634e+04 (0.42 TF, 4% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 4138 (17.26 TF, 178% peak) | oom | 3.076e+04 (2.32 TF, 24% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 4.129e+04 (21.26 TF, 219% peak) | oom | oom |
| fp64 | residual | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 891 (12.51 TF, 129% peak) | 1.99e+04 (0.56 TF, 6% peak) | 2.621e+04 (0.43 TF, 4% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 32 | 7 | 6.0 | 1715 | 126910 | 889 (12.54 TF, 129% peak) | 1.974e+04 (0.56 TF, 6% peak) | 2.621e+04 (0.43 TF, 4% peak) |
| fp64 | residual | 128 | 3 | 3 | 8 | 89 | 7 | 6.0 | 1715 | 126910 | 889.5 (12.53 TF, 129% peak) | 1.992e+04 (0.56 TF, 6% peak) | 2.64e+04 (0.42 TF, 4% peak) |
| fp64 | residual | 256 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 2192 (20.32 TF, 209% peak) | 2.151e+04 (2.07 TF, 21% peak) | 2.632e+04 (1.69 TF, 17% peak) |

### K5


**edge_sum** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 11.5 | 404 |
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 11 | 399.4 |
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 11 | 404.5 |
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 11 | oom |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 11 | 750.6 |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 11 | 401.4 |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 11 | oom |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 11 | oom |

**node_div** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 59 | 706.6 |
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 126 | 813.6 |
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 640 | 1827 |
| fp32 | density | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 7166 | oom |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 66 | 668.2 |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 210.5 | 875 |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1152 | oom |
| fp64 | density | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 1.35e+04 | oom |

### K6


**edge_mlp** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | att | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 1443 | 3738 |
| fp32 | att | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 1.457e+04 | 2.822e+04 |
| fp32 | att | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 9.358e+04 | 1.793e+05 |
| fp64 | att | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 1572 | 3704 |
| fp64 | att | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 1.756e+04 | 3.874e+04 |
| fp64 | att | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1.142e+05 | oom |

**embedding** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | embedding | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 83.29 | 272.4 |
| fp32 | embedding | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 672.7 | 334.3 |
| fp32 | embedding | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 2.399e+04 | oom |

**embedding_per_system** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | embedding | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 168.8 |  |
| fp32 | embedding | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 105.9 |  |
| fp32 | embedding | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 | 168.9 | oom |

**gate** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | nonlinear | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 66 | 5001 |
| fp32 | nonlinear | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 223 | 5143 |
| fp32 | nonlinear | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1031 | 5984 |
| fp64 | nonlinear | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 80 | 4897 |
| fp64 | nonlinear | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 282 | 5165 |
| fp64 | nonlinear | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 1487 | oom |

**readout** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | readout | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | unsupported: readout linears and activation are merge | 4420 |
| fp32 | readout | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | unsupported: readout linears and activation are merge | 4642 |

### K7


**agnesi** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm exact | tm spline | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 884 | 6 | 1374 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 9506 | 6 | 1292 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 6.104e+04 | 5 | 1454 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | 5 | oom |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 3 | 6.0 | 135 | 9990 | 882 | 6 | 1316 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 9506 | 6 | 1415 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 13 | 6.0 | 10985 | 812890 | 6.104e+04 | 5 | 1350 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 30 | 6.0 | 135000 | 9990000 |  | 5 | oom |

**radial_op** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm exact | tm spline | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 882 | 6 |  |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 9492 | 6 |  |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 6.099e+04 | 5 |  |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | 5 | oom |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 3 | 6.0 | 135 | 9990 | 879.5 | 6 |  |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 9494 | 6 |  |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 13 | 6.0 | 10985 | 812890 | 6.098e+04 | 5 |  |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 30 | 6.0 | 135000 | 9990000 |  | 5 | oom |

**soft** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm exact | tm spline | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 882 | 6 | 738.3 |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 9494 | 6 | 829.4 |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 6.101e+04 | 6 | 978.4 |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | 6 | oom |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 3 | 6.0 | 135 | 9990 | 885 | 6 | 789.5 |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 9494 | 6 | 743.4 |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 13 | 6.0 | 10985 | 812890 | 6.102e+04 | 5 | 818.2 |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 30 | 6.0 | 135000 | 9990000 |  | 5 | oom |

**zbl** (fwd+bwd, us; TFLOP/s and % of roofline where counted)

| prec | variant | C | l_max | corr | n_basis | elements | cells n | r_max | atoms | edges | tm exact | tm spline | mt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 46 | 39 | 4831 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 58 | 65 | 4844 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 195 | 191 | 4842 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | 2067 | oom |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 3 | 6.0 | 135 | 9990 | 45 | 39 | 4989 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 45.5 | 45 | 4831 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 13 | 6.0 | 10985 | 812890 | 95 | 91 | 4850 |
| fp32 | agnesi | 128 | 3 | 3 | 8 | 8 | 30 | 6.0 | 135000 | 9990000 |  | 754 | oom |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 45 | 39 | 4901 |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 57 | 60 | 4884 |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 195 | 191 | 4834 |
| fp32 | soft | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | 2064 | oom |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 3 | 6.0 | 135 | 9990 | 46 | 39 | 4873 |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 45 | 46 | 4865 |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 13 | 6.0 | 10985 | 812890 | 95.5 | 91 | 4882 |
| fp32 | soft | 128 | 3 | 3 | 8 | 8 | 30 | 6.0 | 135000 | 9990000 |  | 752 | oom |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 3 | 6.0 | 135 | 9990 | 45 | 39 | 4866 |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 7 | 6.0 | 1715 | 126910 | 58 | 60 | 4876 |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 13 | 6.0 | 10985 | 812890 | 194 | 191 | 4898 |
| fp32 | zbl | 128 | 3 | 3 | 8 | 3 | 30 | 6.0 | 135000 | 9990000 |  | 2066 | oom |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 3 | 6.0 | 135 | 9990 | 45 | 38 | 4881 |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 7 | 6.0 | 1715 | 126910 | 45 | 45.5 | 4870 |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 13 | 6.0 | 10985 | 812890 | 95.5 | 91 | 4881 |
| fp32 | zbl | 128 | 3 | 3 | 8 | 8 | 30 | 6.0 | 135000 | 9990000 |  | 752 | oom |
