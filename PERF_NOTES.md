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
