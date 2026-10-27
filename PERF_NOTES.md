# CUDA performance work: status notes (2026-10-27)

Hardware used: BlueBEAR A100 (sm_80), MACE-MP-0 medium, fp64. Build with `scripts/cluster/build.sh`
(modules in `scripts/cluster/env.sh`: CUDA 12.6, GCC 13.3, OpenBLAS, BEAR PyTorch 2.7.1).

## Verified
- CUDA backend compiles with nvcc 12.6 and passes `tests/test_cuda.py` (26/26) after the changes below.
- Linux CPU build (OpenBLAS + gcc) passes the CPU tests. torch-sim on GPU: validator + parity vs mace-torch pass.
- Direct CUDA call: 24.8x (216 atoms) / 12.1x (1000 atoms) faster than eager mace-torch.
- torch-sim batching (Binning + InFlight autobatchers, 30 systems, 6432 atoms): 5.1-5.8x vs mace-torch's torch-sim model.

## Changes made this session
- `tests/test_cuda.py`: CPU-vs-GPU tolerance scales with output magnitude; energy-only variants (chebyshev) use the FD-checked reference executor, like `test_engine_cpu.py`.
- `TM_PROFILE=1` now also times every CUDA op (events) and prints a per-call table to stderr (`0`/empty = off).
- `k_conv_bwd_recv`: shared-memory accumulation + warp-shuffle channel reduction, 1 sync/edge. 1.7x faster (34 -> 20 ms at 4096 atoms; step 75 -> 61 ms). Also sets the shared-memory opt-in attribute.
- `k_conv_fwd` / `k_conv_bwd_send`: per-edge T[M,m1] = sum_m2 cg*Y staged in shared memory (tables built in `CConv::build_T_tables`). Correct, but fwd time unchanged and send only ~12% faster.

## Findings (step profile at 4096 atoms, ~60 ms total)
conv bwd_recv 20 ms, conv fwd 13 ms, symcon bwd 12 ms, conv bwd_send 7 ms, symcon fwd 4 ms; everything else < 1 ms each.
- Wall time ~= device time (216 atoms: 8.9 vs 9.2 ms), so the engine is GPU-bound, not launch-bound: CUDA graphs will NOT help at these sizes.
- Spline-table bandwidth is NOT the bottleneck: shrinking the table 53 MB -> 7.7 MB (spline_tol 1e-7 -> 1e-3) changed no kernel time.
- Reducing per-q instruction count (T factorisation) did not speed up fwd either. Cause of the conv fwd/bwd cost is still unknown; ncu counters are blocked (ERR_NVGPUCTRPERM), so only timing experiments are possible. Ideas: occupancy/shared-memory limits (block per node, `out_dim` doubles of smem), low parallelism per SM, fp64 throughput, uncoalesced H gathers.
- symcon kernels use 9-18 KB of per-thread stack (kMaxStore=1024 arrays); untouched so far.
- Memory: TurboMACE's CUDA workspace is allocated with cudaMalloc, outside torch's allocator, so `torch.cuda.max_memory_allocated` under-reports it.

## Not done yet (from the original list)
CUDA graphs (low value at current sizes), device neighbour list (CUB), torch-allocator workspace callback, kernel fusion, threads-per-block autotune, fp32-feature mode, CPU ideas (symcon non-leaf monomials, fuse sender into receiver pass, skin reuse in ASE path), parallel native neighbour list; also: replace host `ones` copy + stream sync in the backward init with a fill kernel, batch the per-value gradient memsets, multi-block `k_sys_virial` (0.9 ms at 4096 atoms, single block per system).
Large-system runs (4096+ atoms) need the mace-torch reference made skippable on OOM in `bench/bench_gpu.py`.

## Dev loop used (scripts live outside the repo in ../ and need a GPU reservation)
`sbatch --wrap "sleep 14400"` on bbgpu (account scanlodo-sse-workflows), then `srun --jobid=<id> --overlap` to run `dev_build.sh` (incremental sm_80 build), `dev_test.sh` (CUDA tests + per-kernel times via torch.profiler), `profile_gpu.py`, `kernel_times.py`.


## Update 2026-10-27 (evening): beating symmetrix-xl (SrTiO3, MACE-OMAT-0 medium, A100-40GB, fp64, E+F+stress)
symmetrix-xl 0.1.1 (`symmetrix bench`, median of 10): 320 atoms 8.09 ms fp64 / 5.82 ms fp32; 1080 atoms 18.27 ms fp64 / 10.06 ms fp32.
TurboMACE steady state (device time per call, `lap.py`-style loop): 320 atoms 8.42 ms (was 18.6), 1080 atoms 24.4 ms (was 32.7).
=> serial 0.96x of symmetrix fp64 at 320 atoms, 0.75x at 1080; batched x8 via torch-sim: 146 system-steps/s at 320 atoms (1.19x), 45.6 at 1080 (0.83x).
Not yet faster than symmetrix fp64 in serial; fp32 symmetrix is further ahead (engine is fp64-only).

What worked (commit cabd813):
- node_div / zbl / edge_sum were one thread per node (3 blocks at 320 atoms): node ops were 27% of the step. Now block/warp per node. 16.1 -> 10.7 ms kernel time.
- Conv forward: (node, 32-channel slab) blocks, warp w owns output components cid%4==w, T/h/weights staged in smem: 2.4 -> 1.75 ms (320 atoms), 7.1 -> 4.6 ms (1080).
- Conv backward receiver: edge split J (template) when N is small; sender: slab/warp kernel for N < 5*SMs, old block-per-sender kernel above (the slab kernel is slower once the GPU is full).
- CUDA graph replay exists but only helps when CPU launch time > GPU time (it is automatic for N < 256; TM_GRAPH=0/1 overrides). At 320+ atoms the engine is GPU-bound: CPU launch is 6.5 ms vs 8.4 ms device.
What did not work (reverted / left as is):
- Staging h and weights per block with one block per node (v2 forward): slower, smem 57 KB -> 2 blocks/SM.
- T-factorisation alone did not speed up the forward; the occupancy/mapping change did.
- Receiver backward rewritten around per-T-entry shuffle reductions (76 reductions per edge): correct but 1.2-1.7x slower than the CG-entry loop. Reverted.
Remaining profile at 1080 atoms (24.4 ms): conv bwd_recv 10.5, conv fwd 4.6, symcon bwd 3.1, conv bwd_send 3.0, symcon fwd 1.0.
Next ideas: cheaper cross-channel reduction in bwd_recv (butterfly transpose-reduce, or channel-parallel blocks with per-slab partials), symcon stack/local-memory use (9-18 KB/thread), fp32 feature mode (symmetrix fp32 is 1.4-1.8x faster than its fp64), slab mapping for symcon.
Dev scripts (outside the repo, in ../): dev_build.sh, dev_test2.sh, kt2.py (OMAT per-kernel), lap.py (device ms/call), bench_vs_symmetrix.py, run_symmetrix_only.sh (needs the BEAR CUDA/12.6.0 module for libcudart).


## Update: fp32 feature mode (commit 8f6d16b) and where we stand vs symmetrix-xl
`turbomace.load(path, device="cuda", precision="fp32")`. The CUDA source is compiled twice (cuda_engine.cu = fp64, cuda_engine_f32.cu
defines TM_REAL=float, namespace f32, class CudaEngineF32). Features/activations/gradients are float32 and cuBLAS uses Sgemm; geometry
(positions, r, vec, Y construction) and outputs (energy, forces, virial) stay float64, so the API is unchanged and energies accumulate in double.
Accuracy (tests/test_cuda.py, 9 variants vs mace-torch fp64): energy <= 2e-5 eV/atom, forces <= 2e-4 eV/A, stress <= 2e-5 (tolerances scale with magnitude).

Steady-state device time per energy+forces+stress call, SrTiO3, MACE-OMAT-0 medium, A100-40GB (symmetrix = `symmetrix bench` median):
| atoms | symmetrix fp64 | symmetrix fp32 | TurboMACE fp64 | TurboMACE fp32 |
| 320   | 8.09 ms (123.6/s) | 5.82 ms (171.7/s) | 8.42 ms (119/s) | 6.64 ms (151/s) |
| 1080  | 18.27 ms (54.7/s) | 10.06 ms (99.4/s) | 24.4 ms (41/s)  | 17.6 ms (57/s)  |
Same-precision serial ratio (TurboMACE/symmetrix): fp64 0.96x / 0.75x; fp32 0.88x / 0.57x. TurboMACE fp32 vs symmetrix fp64: 1.22x / 1.04x.
Batched x8 through torch-sim (system-steps/s, includes warm-up noise): fp64 146 / 45.6, fp32 211 / 67.3.
fp32 speedup over fp64 is only 1.27x / 1.39x (symmetrix: 1.39x / 1.82x) because the conv kernels are instruction/latency-bound, not FP-rate-bound:
at 1080 atoms fp32 profile (17.5 ms): conv bwd_recv 6.8, conv fwd 3.9, conv bwd_send 2.5, symcon bwd 1.7, symcon fwd 0.7.
Tried and dropped: `#pragma unroll 4` on the recv CG loop (+2.6% fp32, -3% fp64: noise level).
Next: cut instruction count in conv recv/fwd (stage CG tables and h/gout in smem, process two edges per iteration, or a specialised path for the
d1 <= 3 / small-l instruction shapes), fuse bwd_send into bwd_recv without atomics, use half the registers in symcon.


## Update: NVRTC-specialised conv kernels (commits 9feffe3, b65b044) -- now faster than symmetrix-xl
The generic conv kernels spent ~3000 instructions per edge on index loads, 64-bit address maths and shared-memory RMW because paths, CG entries and
component indices were runtime tables (layer 2 of OMAT-medium has only Q=86 CG entries and 10 paths). Each conv layer now gets NVRTC-generated kernels
(recv backward, forward, sender backward) with those constants baked in: h/gout/Y live in registers and every accumulator is a register. Forward and
sender kernels need no reductions: one warp per (node, 32-channel slab), no shared memory, no barriers. Receiver keeps block-wide shuffle reductions.
Used only for spline weights (Att block's materialised weights keep the generic kernels); falls back to the generic kernels if NVRTC fails; TM_JIT=0 disables.
Costs: link-time dependency on libnvrtc/libcuda (CUDA::nvrtc, CUDA::cuda_driver), ~1-3 s extra at first call per model.

Steady-state device time per call (SrTiO3, MACE-OMAT-0 medium, A100-40GB, E+F+stress):
| atoms | symmetrix fp64 | TurboMACE fp64 | symmetrix fp32 | TurboMACE fp32 |
| 320   | 8.09 ms | 4.44 ms (1.82x) | 5.82 ms | 3.49 ms (1.67x) |
| 1080  | 18.27 ms | 11.55 ms (1.58x) | 10.06 ms | 7.59 ms (1.33x) |
End-to-end harness (bench_vs_symmetrix.py; system-steps/s, torch-sim path with Verlet skin; includes some warm-up noise):
serial fp64 171 / 80.5 (1.38x / 1.47x vs symmetrix fp64 123.6 / 54.7); serial fp32 183 / 118 (1.07x / 1.19x vs symmetrix fp32 171.7 / 99.4);
batched x8 fp64 306 / 95.4 (2.47x / 1.74x); batched x8 fp32 479 / 162 (2.79x / 1.63x).
CPU launch is still below device time (e.g. 3.4 ms vs 4.4 ms fp64 at 320 atoms), so CUDA graphs (auto below 256 atoms) would save only 2-4% here.
Not covered by the JIT: symcon (still generic, ~1.7 ms fp32 at 1080), the edge-MLP/Att path, node ops. Next candidates: JIT symcon, fuse bwd_send into bwd_recv,
JIT the Att block, ship NVRTC as an optional dependency (dlopen) so wheels without libnvrtc still import.


## Update: JIT symcon + multi-block virial (commits 6b1a3a0, ac813ae)
- symcon forward/backward are NVRTC-generated too (all output blocks in one kernel, one thread per (node, channel), monomials/entries/indices baked in; skipped
  when a block has > 160 stored monomials, > 1500 entries, > 64 input components or > 4000 total: those use the generic kernels). 4.1 ms -> 0.3 ms at 1080 atoms.
- k_sys_virial was one block per system (0.37 ms for one 1080-atom system): now partial sums per (system, chunk) plus a fixed-order finalise kernel.
- Remaining profile, 1080 atoms fp64 (7.3 ms): conv recv 2.6, conv send 1.4, conv fwd 1.3, GEMMs ~0.7, memsets 0.19. Send is memory-bound on the gout[n(e)] gather
  (~3 GB per call, GO is larger than L2 in fp64). Ideas: have recv write per-edge gH contributions (E x nci x C) and make send a plain sender-ordered sum
  (needs a size guard, ~4 KB/edge in fp64), warp-level (no barrier) recv reduction with per-slab partials, fewer memsets (single arena), JIT the Att block.
- MACE-MP-0 medium, 4096 atoms, fp64: 15 ms/step (75 ms at the start of this work).
- Tests: 39 pass (tests/test_cuda.py incl. fp32 + tests/test_torchsim.py); the suite now takes ~3 min because every model compiles its kernels with NVRTC.

Final comparison, SrTiO3 / MACE-OMAT-0 medium, A100-40GB, energy+forces+stress, atom-steps/s (symmetrix = `symmetrix bench` serial; TurboMACE engine = bare engine call,
serial torch-sim = skin-reuse MD path, batched x8 = 8 systems per call through torch-sim):
| atoms | prec | symmetrix | TM serial engine | TM serial torch-sim | TM batched x8 torch-sim |
| 320   | fp64 | 39.6k | 102.0k (2.58x) | 73.0k (1.84x) | 155.1k (3.92x) |
| 320   | fp32 | 54.9k | 126.0k (2.30x) | 85.1k (1.55x) | 229.3k (4.18x) |
| 1080  | fp64 | 59.1k | 148.7k (2.52x) | 135.0k (2.28x) | 165.2k (2.80x) |
| 1080  | fp32 | 107.3k | 214.4k (2.00x) | 187.5k (1.75x) | 262.2k (2.44x) |


## Update: butterfly reduction + single zeroing kernel
- JIT receiver: the per-edge channel reduction of (gY[0..NY), gr) uses a butterfly transpose-reduce (16 shuffles instead of 85 for NY=16; padded to NYP=16/32,
  plain trees above that), 7.26 -> 6.84 ms fp64 at 1080 atoms.
- The ~36 per-value gradient memsets are one k_zero_multi launch (48 regions per launch): 6.84 -> 6.79 ms.
- Current steady-state device time per call (SrTiO3, OMAT-medium, A100-40GB): fp64 2.68 ms (320 atoms) / 6.79 ms (1080); fp32 2.25 / 4.86 ms.
  In atom-steps/s: fp64 119.4k (3.02x symmetrix fp64 39.6k) / 159.1k (2.69x of 59.1k); fp32 142.2k (2.59x of 54.9k) / 222.2k (2.07x of 107.3k).
- Remaining at 1080 atoms fp64: conv recv ~2.3 ms, send 1.4, fwd 1.3, ~70 small cuBLAS GEMM launches ~0.9 (launch/tail-bound; grouped GEMM or a fused JIT linear
  could cut it), small node/edge kernels ~0.5. The send kernel is memory-bound on the gout[n(e)] gather; a per-edge gH buffer written by recv would replace it
  (E x nci x C scalars, needs a size guard). Tests: 39 pass (3 min).


## Update: what is NOT limiting the conv kernels now (measured, 1080 atoms, OMAT-medium, fp64)
- Spline-table traffic: 219 MB (tol 1e-7) -> 65 MB (1e-5) -> 28 MB (1e-3) changes the step only 6.78 -> 6.63 -> 6.61 ms, so the table is not the limit.
- Launch overhead: CPU launch (~2.0 ms at 320 atoms, ~5.0 ms at 1080) is below device time; CUDA graphs save 2-5% (2.67 -> 2.53 ms, 6.77 -> 6.63 ms), roughly the cost of one
  capture per neighbour-list version, so they stay automatic only for N < 256 (TM_GRAPH=1 forces them on).
- Occupancy/issue: layer-2 forward at 1080 atoms is ~33% of peak warp-instruction issue (about 450 instructions per warp per edge: 10 spline evaluations, 86 CG entries).
  Further gains need fewer instructions per edge (2 channels per thread to amortise the uniform cg*y work, T-entry factorisation) or more warps at small N
  (split a node's edges over 2 warps with an in-block combine); each is worth a few percent. The remaining larger items are ~70 small GEMM launches (~0.9 ms) and the
  sender gout gather (1.4 ms).
- Verified on the current head: 71 CPU tests, 39 CUDA/torch-sim tests (fp64, fp32, NVRTC kernels) pass.


## Update: torch-sim wrapper overhead, negative results, current comparison
- TorchSimModel.forward did ~4 device syncs and ~15 tiny torch ops per step; now one sync (fused displacement check), an identity fast path for numbers/system,
  cached int32 system indices and periodicity. The torch-sim path is ~6% faster and within 0.3-0.5 ms of the bare engine call.
- Tried and reverted: splitting a node's edges over J warps in the JIT forward/sender kernels (no change at 320 atoms: 2.68 -> 2.68 ms fp64), so those kernels were not
  limited by warp count. CUDA graphs on the torch-sim path: +11% at 320 atoms fp64, +3-4% elsewhere (still automatic only for N < 256; TM_GRAPH=1 forces them).
- bench_vs_symmetrix.py now warms up with 3 calls (the first torch-sim call per process occasionally stalled for ~10 ms and skewed one row).

Current comparison (SrTiO3, MACE-OMAT-0 medium, A100-40GB, energy+forces+stress), atom-steps/s (multiplier over symmetrix serial of the same precision):
| atoms | prec | symmetrix | TM engine | TM serial torch-sim | TM batched x8 torch-sim |
| 320   | fp64 | 39.6k  | 108.7k (2.74x) | 97.0k (2.45x)  | 167.1k (4.22x) |
| 320   | fp32 | 54.9k  | 130.3k (2.37x) | 115.2k (2.10x) | 240.4k (4.38x) |
| 1080  | fp64 | 59.1k  | 159.3k (2.70x) | 148.3k (2.51x) | 178.3k (3.02x) |
| 1080  | fp32 | 107.3k | 223.6k (2.08x) | 202.7k (1.89x) | 280.4k (2.61x) |
