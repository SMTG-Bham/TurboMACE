# CUDA kernels at large N, #501 (24-25 November 2026)

- **Hardware:** one A100-SXM4-80GB of an Ice Lake node (BlueBEAR); the first harness run also on an A100-SXM4-40GB.
- **Code:** branch `cuda-kernels-501` on main `e96bb84b` (kernels identical to main; the branch adds the NVRTC loader
  and the device allocator callback).
- **Model and system:** MACE-OMAT-0 medium (`spline_tol=1e-7`) unless named, rattled periodic SrTiO3, `compute()` with
  forces and stress and a new neighbour list every call (`tcall.py`: first call, two warm-up calls, five timed calls;
  `KPROF=1` adds a torch.profiler kernel table of one more call, `raw/kp-*.json`).
- **Jobs:** 62872372 (`job-profiles.sh`: kernel profiles at 102k and 1M atoms, fp32 and fp64; `TM_PROFILE` at 1M
  fp64), 62872373 (`job-conv.sh`: conv switches on MP-0 models, two rounds), 62851065 / 62857219 (`persistent-linear/`).

## Persistent tensor-core linear (tried in a harness, not kept)

`persistent-linear/lt.cu`: the `k_lin_tc2` scheme of main (128 x 64 CTA tile, two-stage cp.async pipeline of A and B in
shared memory, hi/lo split in the kernel) against persistent CTAs that keep their 64-column block of W pre-split into
hi/lo B fragments in shared memory (64 KB at K = 128) and read A straight from global memory in a permuted k order (one
float4 feeds four k8 steps; no A shared memory, no per-stage barrier). Same products per output, grouped differently
in the MMAs: errors against fp64 4.6e-7 vs 4.3e-7. Median of 20/50 launches, A100-80:

| Rows x K x N | `k_lin_tc2` scheme | persistent, 220 regs, 1 CTA/SM | persistent, prefetch, 255 regs | persistent, 128 regs, 2 CTA/SM |
|---|---|---|---|---|
| 1.63M x 128 x 128 | 2.179 ms | 1.973 ms (-9.5%) | 2.032 ms | 2.152 ms |
| 102k x 128 x 128 | 0.150 ms | 0.147 ms (-2%) | 0.147 ms | 0.153 ms |

The estimated floor was 1.5-1.7 ms; the kernel reaches 1.97 ms. The linears are 24.8 ms of a 215.8 ms call at 102k atoms
fp32 (11.5%) and 246 ms of 2046 ms at 1M (12%), so the gain is at most 0.2% (102k) to 1.1% (1M) of a call: under the
3% gate, not ported to the engine.

## Bounds from the kernel profiles (job 62872372)

| Item | 102k fp32 (call 215.8 ms) | 1M fp32 (2046 ms) | Bound |
|---|---|---|---|
| fp32 harmonics for `k_geom` + `k_dvec` | 0.92 + 1.22 = 2.14 ms | 8.5 + 11.5 = 20.0 ms | 1.0% even if free (fp64 102k: 3.3 of 423 ms) |
| elementwise `k_add`/`k_axpy`/`k_act_bwd`/`k_zero_multi`/`k_cvt` | 1.0 ms | 11.9 ms | 0.5-0.6% |
| `k_nl_pairs<true>` recount (the fill pass minus the count pass) | 3.48 - 1.78 = 1.7 ms | 33.0 - 17.2 = 15.8 ms | 0.8% |
| linear fused into its producer/consumer | linears 24.8 ms | 246 ms | the A loads are 17% of the linear (no-global-load ablation, PERF_NOTES): about 2% |
| receiver-block lists (`gh_sub_build`) kept for a tile's second layer | not used | block lists 4 ms | 0.2% (1M fp64: path not taken) |
| graph capture with lazy lists | | | the launch gaps it could remove: 60 ms of 23.4 s at 10M (0.3%), 2.0 s of 89 s at 25.4M (2.2%, idle time under the profiler; `cuda-tiled-500-2026-11-24`) |

## Conv measurements (job 62872373; ms per call, two rounds)

fp64: `TM_CONV_SPLIT` automatic (split sender pass, one receiver channel per thread) against `TM_CONV_SPLIT=0`; fp32:
the default receiver (two channels per thread) against `TM_RECV_CPT=1`.

| Model (channels, max L) | Atoms | fp64 auto | fp64 split off | fp32 default | fp32 one channel |
|---|---|---|---|---|---|
| MP-0 medium (128, L1) | 10k | 43.07, 43.67 | 47.64, 47.94 | 22.96, 26.04 | 23.66, 23.87 |
| MP-0 medium | 102k | 386.99, 385.85 | 431.19, 430.65 | 193.37, 191.13 | 198.66, 197.71 |
| MP-0b small (agnesi, 128, L0) | 10k | 28.07, 25.68 | 26.48, 25.93 | 16.18, 15.63 | 15.95, 15.37 |
| MP-0b small | 102k | 221.68, 222.06 | 206.76, 205.91 | 117.38, 116.96 | 116.00, 115.67 |
| MP-0a small (2023-12-10, 128, L0) | 10k | 25.46, 25.59 | 23.82, 23.63 | 14.64, 14.67 | 14.52, 14.43 |
| MP-0a small | 102k | 206.63, 204.35 | 193.55, 189.24 | 110.98, 109.10 | 109.67, 107.63 |

The automatic fp64 split is 10-11% faster on MP-0 medium, as on OMAT-0/MPA-0/OFF23 medium, but 6-8% slower on the two
L0 small models (follow-up: restrict the rule; the conv is outside #501's branch). fp32 with one receiver channel per
thread: +2.7% on MP-0 medium, -1.1 to -1.4% on the small models (under the gate; the default stays). Real attention
models: no published MACE-MP/OFF/MH checkpoint uses `RealAgnosticAttResidualInteractionBlock` (MACE-MH-1 uses the
NonLinear block), so none was measured.
