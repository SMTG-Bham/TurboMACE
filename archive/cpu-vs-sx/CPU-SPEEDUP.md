# CPU: TurboMACE vs Symmetrix-XL 0.1.1 (branch cpu-vs-sx)

Setup: Ice Lake 8360Y node (job 60706496), 16 threads pinned to cores 0-15, OMAT-0 medium, SrTiO3 (rattled), outputs efs,
fresh process per case, medians of 15 timed calls. Symmetrix: Kokkos-OpenMP, capacity profile (the speed profile is 0-7% slower).
Scripts: `bench/cpu_vs_sx/` (ab.sh, sx.sh, ase_tm.sh, prof*.sh); raw records in `*.jsonl`, logs in `logs/`.

## 1. Regression check: none
Graph scope, interleaved A/B, 3 rounds, 15 samples, fresh process each (ms/call, median of rounds; round spread < 3%):

| atoms | prec | opt-base | main | main/base |
|---|---|---|---|---|
| 135 | fp64 | 33.5 | 20.6 | 0.62 |
| 135 | fp32 | 18.2 | 12.0 | 0.66 |
| 1000 | fp64 | 118.9 | 99.3 | 0.84 |
| 1000 | fp32 | 65.7 | 55.5 | 0.84 |
| 4000 | fp64 | 459.8 | 384.9 | 0.84 |
| 4000 | fp32 | 248.6 | 213.0 | 0.86 |

main (nine opt-* merges) is 15-40% faster than the frozen pre-optimisation tree; no bisect needed. The earlier "tm is
not faster than Symmetrix" came from (a) comparing tm graph scope against Symmetrix on a different node/state (132.8 ms at
1000 atoms fp64 then, 99 ms here) and (b) the ASE-scope skin overhead below. The old "1.11-2.5x faster" claim is not
reproducible on this node: tm and Symmetrix are about equal.

## 2. Change made
Verlet-skin edges (default skin 0.5 A in the ASE calculator, about 27% more edges than the cutoff list) have zero radial
weights but were fully processed by the conv forward and backward (receiver, fused reverse-edge and sender passes). The
conv now skips edges with r >= the radial cutoff (`RadialFn::cutoff()`); results are bit-identical (checked on 135 atoms,
fp64 and fp32, energy/forces/stress diff 0.0). `TM_CONV_SKIP=0` restores the old behaviour (A/B).
ASE scope 1000 atoms fp64: 118 -> 101 ms (now equal to graph scope); OFF23 small water 960 atoms fp64 ASE: 29.9 -> 26.6 ms (-11%).
CPU tests run: test_conv_fuse, test_engine_cpu, test_cpu_exact_radial/fp32/halo/owned_graph/plan/symcon, test_ase, test_att:
142 passed (not slow, not cuda). Not run: full suite, parity-vs-mace-torch qualification.

## 3. Result vs Symmetrix, ASE scope (ms/call)

| atoms | prec | Symmetrix (cap) | TM before | TM now | speedup now |
|---|---|---|---|---|---|
| 40 | fp64 | 9.25 | 11.8 | 11.4 | 0.81x |
| 40 | fp32 | 6.81 | 7.4 | 6.95 | 0.98x |
| 135 | fp64 | 20.7 | 25.4 | 22.1 | 0.94x |
| 135 | fp32 | 12.5 | 14.9 | 12.5 | 1.00x |
| 1000 | fp64 | 116.8 | 118.2 | 101.2 | 1.15x |
| 1000 | fp32 | 60.5 | 66.9 | 56.4 | 1.07x |
| 4000 | fp64 | 459.7 | 461.9 | 386.8 | 1.19x |
| 4000 | fp32 | 226.0 | 255.2 | 211.5 | 1.07x |
| 10000 | fp64 | 1153.7 | 1144.1 | 957.9 | 1.20x |
| 10000 | fp32 | 562.7 | 632.0 | 522.6 | 1.08x |

The >=2x target is NOT met: tm is 0.8-1.0x at 40-135 atoms and 1.07-1.20x above.

## 4. Where the time goes (1000 atoms, fp64, per call, graph scope)
Layer-2 conv forward 16.6 ms + backward 44.3 ms (60% of 103 ms); layer 1: 5.1 + 8.6; symcon ~8; the rest ~15 ms.
Layer 2 has 10 instructions, 76 (M, m1) pairs, 1280 weight columns, 73.9k edges (74 per atom). Per edge the forward takes about 8000 TSC cycles
(weights 3300, hw products 1400, pair accumulation 3000, pair_T 450) against roughly 2500 cycles of AVX2 FMA/load work, so the kernels run at
about a third of the load-port bound. Backward is 2.7x forward (receiver pass with dW, gw read-modify-write, dot with dW/dr, plus the fused sender pass).

Tried and rejected (patch in `bench/cpu_vs_sx/failed_experiments.diff`; none changed timing beyond noise):
- Memory-boundness of the spline table: replaced the edge index by `e & 7` (everything cache resident): fwd 18.5 -> 15.3, bwd 43.6 -> 41.1 ms; so the table gather is at most ~10% of conv.
- Explicit SIMD spline evaluation: 103.6 vs 104.7 ms (noise).
- AVX-512 (512-bit vectors, `TM_SIMD_BYTES=64`, `-mprefer-vector-width=512`) for the v4 module: forward conv equal, backward 20% slower (53 vs 44 ms). Auto stays on v3 (`TM_ISA=v4` is equal to v3 in the default build).
- `TM_ISA=base` is 1.35x slower than v3.

## 5. Remaining gap and suggestions
2x needs the layer-2 conv about 2.5x faster in total, which the above shows is a kernel redesign, not a tuning step:
- tile edges per node (8-16 edges) so the hw products and pair accumulation become small register-blocked GEMM-like micro-kernels (Y-pair coefficients as the A operand, h*w rows as B), removing the per-pair load/store of the accumulator rows;
- fuse the weight evaluation into the first pass so w never round-trips through scratch (saves ~1/3 of the conv instruction count);
- evaluate the backward gw/dW dot (`dot8(gw, dw)`) incrementally per instruction;
- small systems (<=135 atoms) are dominated by per-call overhead (ASE 40 atoms: 11.4 ms vs 9.3 ms), which needs separate profiling.
