# Density blocks on CUDA: what is left to fold (#497)

The measurements behind #497's CUDA items: folding `node_div` into its consumer, `edge_sum`'s forward into the
conv, batching the first plain block's per-element skip GEMMs, and the per-edge spline locate of `k_node_div_*`.

- **Hardware:** one A100-SXM4-80GB (`bear-pg0102u10a`, BlueBEAR, 24 November 2026), job 62846662.
- **Code:** main `7436da74`; the switches of `tried.patch` (not kept) added for the runs.
- **Model:** MACE-MPA-0 medium (`RealAgnosticDensityInteractionBlock` then `...DensityResidualInteractionBlock`,
  spline radial functions), rattled SrTiO3 (`bench.suite.perovskite`) of 1080, 3645 and 10985 atoms.
- **Script:** `ab.py`: one fresh process per variant, size, precision and round; the engine-owned graph
  (`prepare_graph`, then `compute_torch` with forces and virial), 5 warm-up calls and 20 calls timed with CUDA
  events; the variants alternate in every round and their order reverses each round. Energies and a force hash are
  in every record (`bit-identical` below compares them against main).
- **Rule:** the 3% gate (`CONTRIBUTING.md`); a variant is kept only if it is at least 3% faster in every round.

## 1. Where a density call's time goes (`prof-main.jsonl`, `TM_PROFILE=1`, main)

Per-op device time summed over both layers, ms per call (median of 15 profiled calls), against the unprofiled call:

| | fp32 1080 | fp32 10985 | fp64 1080 | fp64 10985 |
|---|---|---|---|---|
| call (unprofiled) | 3.61 | 21.0 | 5.93 | 42.9 |
| node_div fwd + bwd | 0.090 (2.5%) | 0.633 (3.0%) | 0.148 (2.5%) | 1.161 (2.7%) |
| edge_sum fwd + bwd (fused into node_div: empty launches) | 0.012 | 0.011 | 0.012 | 0.011 |
| every elem_linear fwd + bwd | 0.174 | 0.586 | 0.297 | 1.277 |

## 2. Bounds and the batched skip GEMMs (`bound-r1.jsonl`, 3 rounds)

`ndbound` (`TM_ND_BOUND=1`) runs no node_div and no edge_sum at all (wrong results): the most any fold of the two
into their neighbours could save. `elemsmall` (`TM_LIN_ELEM_N=1e9`) runs the per-element linears in one
`k_lin_small` launch (fp64 DMMA) at every size instead of a cuBLAS call per element and path above 512 nodes
(fp32 already runs them in one launch at every size). ms per call, median of the per-round medians [rounds]:

| | main | elemsmall | ndbound (bound) |
|---|---|---|---|
| fp32 1080 | 3.041 | 3.044 (+0.1%, bit-identical) | 2.984 (-1.9%) |
| fp32 3645 | 8.136 | 8.126 (-0.1%, bit-identical) | 7.779 (-4.4%) |
| fp32 10985 | 20.452 | 20.468 (+0.1%, bit-identical) | 19.769 (-3.3%) |
| fp64 1080 | 5.241 | 5.189 (-1.0%, forces differ at rounding) | 5.123 (-2.3%) |
| fp64 3645 | 14.859 [14.86 15.81 14.75] | 14.847 (-0.1%, bit-identical) | 15.576 [15.58 14.37 15.58] (noisy) |
| fp64 10985 | 42.399 | 42.570 (+0.4%, bit-identical) | 40.470 (-4.5%) |

## Conclusions

- **Batching the skip GEMMs: not kept.** The single launch is 1% faster at 1080 atoms in fp64 and no faster from
  3645 atoms; the fp32 path already uses one launch. Grouped cuBLAS was rejected earlier (RECORDS, W3).
- **Folding node_div into its consumer, and edge_sum's forward into the conv: not built.** Removing both entirely
  saves 1.9-4.5% of the call. A fold cannot remove all of it: the per-node dE/drho reduction over the 2048-wide
  message stays (a dot product of dE/dy with y per node, in the consumer's backward), and the scale can only move
  into a linear's epilogue where TurboMACE's own linear kernels run (fp32, and fp64 up to 512 nodes; fp64 above
  that is cuBLAS). The forward alone is 1.3% of the call in fp32. A fold would land under the 3% gate.
- **The per-edge spline locate in `k_node_div_*` (#501 item):** inside the bound above (the fused edge_sum work is
  part of node_div), so under the gate as well.
- **Metal:** the vectorised/fused node_div port is not part of this CUDA work and stays open on #497.
