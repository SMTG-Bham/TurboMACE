# Attention conv on CUDA: dE/dR in R's buffer, and R per edge chunk (#498)

- **Hardware:** one A100-SXM4-80GB (`bear-pg0102u10a`, BlueBEAR, 24 November 2026), job 62846662.
- **Code:** branch `cuda-att-alias-498` on main `e96bb84b`. `ab-r1.jsonl` was recorded with the alias on by default
  (commit `7f940b0e`): variant `separate` is `TM_ATT_ALIAS=0`, `alias` the default of that build. From `bc4cb94a`
  the alias is opt-in (`TM_ATT_ALIAS=1`).
- **Model:** a seeded synthetic attention model (`turbomace._testing.make_model`, both blocks
  `RealAgnosticAttResidualInteractionBlock`, 128x0e+128x1o, max_ell 3, Sr/Ti/O, r_max 6, radial MLP 64x64x64);
  the default export (first layer an element-pair radial, second layer a per-edge `edge_mlp` with 1280 weights per
  edge). Rattled SrTiO3 (`bench.suite.perovskite`), 1080 atoms (79,920 edges) and 10985 atoms.
- **Script:** `ab.py` (as `bench/baselines/cuda-density-2026-11-24/ab.py`, with synthetic models and the engine's
  `memory_report()` in every record): fresh process per variant, size, precision and round, engine-owned graph,
  5 warm-up and 20 CUDA-event-timed calls, 3 alternated rounds.

## 1. dE/dR over R (`ab-r1.jsonl`)

Results are the same bits in every case. ms per call, median of the per-round medians [rounds], and the engine's
edge-value memory:

| | separate buffers | dE/dR over R | edge values, separate -> aliased |
|---|---|---|---|
| fp32 1080 | 12.191 [12.19 13.28 12.14] | 15.621 (+28.1%) [15.62 15.64 15.62] | 858 -> 436 MB |
| fp32 10985 | 114.524 | 147.504 (+28.8%) | 8.72 -> 4.43 GB |
| fp64 1080 | 15.709 [16.43 15.61 15.71] | 18.789 (+19.6%) | 1.72 -> 0.87 GB |
| fp64 10985 | 154.565 | 188.977 (+22.3%) | 17.40 -> 8.81 GB |

Where the time goes (`TM_PROFILE=1`, fp32 1080 atoms, one round): the receiver pass of the conv, 1.26-1.35 ms with
separate buffers against 4.92-4.94 ms aliased; everything else within noise. The generic (non-NVRTC, `TM_JIT=0`)
receiver showed no difference, and storing the gradient with streaming stores (`__stcs`) in the NVRTC receiver
gave 4.73 ms. Each weight is read once, by the thread that then writes its gradient, and the binary is the same in
both modes, so the cost is the memory system's: writing over lines just read in a memory-bound pass.

**Kept as an opt-in (`TM_ATT_ALIAS=1`)** for runs where memory is the limit: half of the attention layer's
per-edge memory at a 17-29% slower call. The default stays the separate buffers.

## 2. R per edge chunk inside the conv (bound)

cuBLAS on the same GPU, the edge MLP's last layer at 1080 atoms (79,920 edges, 64 -> 1280), ms:

| | R = H W | P = dE/dR W^T | R size |
|---|---|---|---|
| fp32 | 0.816 | 0.843 | 409 MB |
| fp64 | 1.230 | 0.835 | 818 MB |

The fp32 GEMMs run at about 16 TFLOP/s, close to the A100's fp32 FMA peak: they are compute-bound, not bound by
writing or reading R. Computing R per edge chunk inside the conv removes these two GEMMs (about 1.66 ms in fp32) but
does the same multiply-adds three times inside the conv kernels: R again in the forward pass, R again in the receiver
pass, and P in the receiver pass (dE/dR is never stored). At cuBLAS's efficiency that is about 2.5 ms, so the change
can only pay through the conv's own reads of R (forward conv 0.44 ms and receiver 1.35 ms in all, of 12.2 ms per
call): at best about 1% of the call, if the in-kernel GEMMs matched cuBLAS. Under the 3% gate: not built. (The
factored-radial prototype of W3 round 5, the same h W structure for the spline radial, measured the forward conv 2-3x
slower; `bench/baselines/todo-records-2026-11-22/RECORDS.md`.)
