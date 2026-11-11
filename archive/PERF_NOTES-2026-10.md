# Performance notes (CUDA, CPU and Metal)

This file is a chronological log: older sections keep the numbers they were written with, and later sections supersede them. Read **Current status** first; the sections after it are the history of what was tried (including what did not work).

## Current status (2026-10-28)

Audit tooling update (2026-10-30): CPU fp32 benchmark cases now execute instead of
being skipped. Runtime provenance includes the selected CPU ISA and its extension
hash, `TM_ISA` and `TM_PLAN`; old baselines must be regenerated before comparison.
The accompanying correctness fixes affect input validation, program weight
storage and an overflow guard during exact CUDA buffer growth; no numerical
kernels changed. Controlled GPU timing remains part of the existing backlog.

The CPU audit smoke run passed all five execution/accuracy checks on one thread
(`bench/results/audit-smoke.json`). Exact graph: 1.510 ms/call, 5.30k atom-steps/s;
spline graph: 3.047 ms/call, 21.00k atom-steps/s; molecule end-to-end: 0.095 ms/call,
42.20k atom-steps/s; batched triclinic graph: 0.626 ms/call, 12.78k atom-steps/s.
Peak worker RSS including imports, setup and the accuracy oracle was 577–581 MiB
for these inference cases. These are smoke measurements, not a controlled 3%
regression comparison or CUDA performance qualification.

### Integrated D3/D4 (RTX 4080 SUPER, synthetic MACE + periodic water)

Vanderfast's native D3/D4/EEQ/ATM source now lives in `cpp/dispersion` and is
linked into `_core`. Warm combined calls keep coordinates and corrections on
the GPU; neighbor rebuilds download coordinates, and small validity/solver
checks still synchronize with the host. Dispersion neighbors can survive small
cell strains. Changing-cell benchmarks measured 1.57–6.40× for pair-only D3/D4
(81/192 atoms), and about 1.06× with ATM (81 atoms), against the same migrated
engine with host composition and forced rebuilding every frame at the same skin.
These are not timings of the original Vanderfast package. Resident composition
alone showed no clear gain over host composition using the same cache; the
full-range ATM kernel dominates these cases. The workload uses synthetic MACE
weights and prescribed frames, not a production potential or full NPT trajectory.

The full suite passed 976 tests (90 skipped), and the final focused dispersion
suite passed 89. Native CUDA memcheck found no errors or leaked allocations.
All 17 MACE-only CUDA benchmark cases passed accuracy; a borderline +3.35%
timing variation did not reproduce in an alternating original/integrated binary
probe. The strict performance gate remains incomparable because build provenance
changed. See the [validation report](docs/workflow/dispersion-validation.md)
for timings, throughput, memory, profiling evidence and comparison limits.

### Host (CPU) D3/D4 dispersion (#23, A100 node bear-pg0102u10a, Ice Lake host, 2 November 2026)

CPU models evaluate D3/D4/EEQ/ATM with the host contexts (`cpp/dispersion/src/host`). The node was shared
with other jobs (load 10+, steps overlapping on the same CPUs), so 8-thread wall times varied by 5x between
repeats; the numbers below are process CPU time at one thread (`python -m bench.dispersion_cpu --cpu-time`,
`OMP_NUM_THREADS=1`), stable to 1-2% between alternating runs. SrTiO3 from `bench.memory_breakdown.perovskite`,
default PBE parameters and cutoffs, energy + forces + virial, warm calls with the cached 0.5 A skin list
(`*_rebuild` includes a neighbour rebuild), default ISA module (v4):

| atoms | MACE-OMAT-0 CPU `compute` | D3 | D3 rebuild | D4 no ATM | D4 no ATM rebuild | D4 + ATM |
|---|---|---|---|---|---|---|
| 40 | 61 ms | 17 ms | 39 ms | 18 ms | 39 ms | 2.9 s |
| 135 | 196 ms | 56 ms | 103 ms | 102 ms | 148 ms | 9.8 s |
| 320 | 470 ms | 132 ms | 252 ms | 302 ms | 420 ms | 23.2 s |

The CUDA contexts on the A100 take 0.2-0.7 ms (D3), 1.3-8.7 ms (D4 no ATM, 135-1080 atoms) and 5.8-16.5 ms
(D4 + ATM, 40-135 atoms). Pair-only D3 and D4 add 25-65% to a single-thread MACE-OMAT step; ATM with its
default 40 bohr cutoff costs about 50 MACE steps (about 0.1 us per accepted triangle; ~1.5e6 candidate
triangles per atom in SrTiO3).

Kept (alternating A/B, CPU time, 1 thread, 320 atoms unless stated):
- Host dispersion compiled into each ISA module (`_core_v3/_v4`, chosen by `_isa`): base -> v4 D3 178 -> 132 ms,
  rebuild 495 -> 269 ms, D4 no ATM 371 -> 302 ms (the baseline module calls libm `fma` for the exact
  displacement/`r^2` arithmetic shared with the device code). ATM gains only ~5% (40 atoms: 3207 -> 3037 ms).
- EEQ lattice sums as the optimised CUDA tiles: translations sorted by length with the exact `erf == 1`
  screen, reciprocal sums through per-atom structure factors and precomputed `e_G`: D4 no ATM
  990-1161 -> 302-325 ms, rebuild 1124-1459 -> 436-560 ms. At 1080 atoms (8 threads, before this change)
  the EEQ assembly took 0.6 s and its reverse 1.0 s against 33 ms for the dense LU.

Tried and reverted:
- ATM inner loop with SoA upper-site arrays, per-site accumulators flushed once per anchor and fixed-length
  (zero-padded) C6 dot products: 5% slower (40 atoms, base module: 3207 -> 3387 ms). The per-triangle
  arithmetic (sqrt, cube root ~17 ns, three divisions, three C6 contractions) dominates, not the scatter.

Determinism: the ATM and EEQ-reverse loops scatter into per-thread buffers reduced in thread order; they use
`schedule(static, 1)` (a dynamic schedule made repeated evaluations differ in the last bits). Ideas not yet
tried are in `TODO.md` (SIMD triangle loop with a vector cube root, per-atom-pair C6 cache, host MINRES).
The buffers are sized by `omp_get_max_threads()`; the reductions skip the empty buffers of threads that a
smaller team (OMP_THREAD_LIMIT, OMP_DYNAMIC on a loaded node, nested regions) never ran (the EEQ reverse
segfaulted there before; `test_host_threads_smaller_team_than_max_threads`). The dense EEQ matrix is capped at
half the physical memory (`TM_EEQ_MAX_BYTES`): 50k atoms would need 20 GB and hours of unblocked LU.

### CUDA (A100-40GB, SrTiO3, MACE-OMAT-0 medium, energy + forces + stress)
Atom-steps/s, with the multiplier over `symmetrix bench` serial at the same precision (symmetrix-xl 0.1.1, used as a black box); "TM engine" is the bare engine call, "torch-sim" the Verlet-skin MD path, "batched x8" eight systems per call:

| atoms | prec | symmetrix | TM engine | TM serial torch-sim | TM batched x8 torch-sim |
|---|---|---|---|---|---|
| 320 | fp64 | 39.6k | 108.7k (2.74x) | 97.0k (2.45x) | 167.1k (4.22x) |
| 320 | fp32 | 54.9k | 130.3k (2.37x) | 115.2k (2.10x) | 240.4k (4.38x) |
| 1080 | fp64 | 59.1k | 159.3k (2.70x) | 148.3k (2.51x) | 178.3k (3.02x) |
| 1080 | fp32 | 107.3k | 223.6k (2.08x) | 202.7k (1.89x) | 280.4k (2.61x) |

Both precisions are NVRTC-specialised (conv and symmetric contraction), CUDA graphs are automatic below 256 atoms, and the torch-sim path does one device sync per step. The conv kernels are instruction-bound, not table- or launch-bound. Remaining ideas (each a few percent): batching the ~70 small cuBLAS GEMMs (~0.9 ms at 1080 atoms), a per-edge gH buffer so the sender pass becomes a plain sum, two channels per thread, device neighbour list, making libnvrtc an optional dependency.

### Batched MD, `turbomace.md` (A100-80GB, MACE-OMAT-0 medium, 2026-10-30, job 59752850)
Rattled MgO rocksalt supercells, about 8192 atoms per size (one structure above that), Langevin NVT at 300 K, 1 fs, 200 steps. Seconds per structure per 1000 steps, with how many times slower each tool is than `turbomace.md` in brackets. torch-sim (0.6.1, `ts.integrate`, autobatcher on), ASE and mace-torch are used through their public APIs; the ASE rows run the first 4 structures one at a time.

| atoms × count | prec | `turbomace.md` | torch-sim + TurboMACE | torch-sim + mace-torch | ASE + TurboMACE | ASE + mace-torch |
|---|---|---|---|---|---|---|
| 8 × 1024 | fp64 | 0.052 (155k atom-steps/s) | 0.224 (4.4×) | 1.65 (32×) | 7.55 (147×) | 61.4 (1192×) |
| 64 × 128 | fp64 | 0.407 (157k) | 1.18 (2.9×) | 12.2 (30×) | 8.17 (20×) | 61.5 (151×) |
| 512 × 16 | fp64 | 3.36 (152k) | 8.16 (2.4×) | 98.5 (29×) | 11.6 (3.5×) | 143 (43×) |
| 1728 × 4 | fp64 | 11.2 (154k) | 33.9 (3.0×) | 361 (32×) | 20.1 (1.8×) | 498 (44×) |
| 13824 × 1 | fp64 | 91.3 (151k) | 169 (1.9×) | fails | 129 (1.4×) | fails |
| 8 × 1024 | fp32 | 0.033 (243k) | 0.323 (9.8×) | 1.10 (33×) | 7.39 (224×) | 59.7 (1811×) |
| 64 × 128 | fp32 | 0.262 (245k) | 1.25 (4.8×) | 8.22 (31×) | 8.01 (31×) | 61.9 (237×) |
| 512 × 16 | fp32 | 2.13 (240k) | 10.5 (4.9×) | 69.1 (32×) | 11.0 (5.2×) | 110 (52×) |
| 1728 × 4 | fp32 | 7.09 (244k) | 35.5 (5.0×) | 246 (35×) | 16.2 (2.3×) | 405 (57×) |
| 13824 × 1 | fp32 | 57.0 (243k) | 185 (3.2×) | fails | 94.3 (1.7×) | fails |

- **Throughput is flat in size:** about 152k atom-steps/s at fp64 and 243k at fp32 from 8 to 13824 atoms per structure. Small structures fill the GPU by batching (1024 cells of 8 atoms in one call), and a single large structure reaches the same rate. The full table (216, 1000, 4096, 8000 atoms) is in `bench/results/md-sweep-tools-*-59752850.json`.
- **Against torch-sim with the same TurboMACE model:** 1.9–4.4× faster at fp64 and 3.2–9.8× at fp32. torch-sim's per-step state handling costs more than the engine at small sizes and fp32.
- **Against ASE with the TurboMACE calculator:** the same engine, one structure at a time. The gap is from batching at small sizes (147× at 8 atoms) and still 1.4–1.7× for one 13.8k-atom structure (one host sync per step and no per-step Python/ASE overhead).
- **mace-torch** through torch-sim is about 30× slower than `turbomace.md` at every size. torch-sim's autobatcher fails for it at 4096 atoms and above ("Max metric of system ... exceeds"), and mace-torch through ASE fails at 13824 atoms (and at 8000 at fp64).
- **Strained set** (`bench/compare_md.py`, job 59798317): 243 rattled, strained cells of 2–24 atoms (NaCl, Si, Cu, MgO, TiO2; single-atom cells skipped), 1000 steps of 1 fs at 300 K, wall time for the whole set:

  | ensemble | prec | `turbomace.md` | torch-sim + TurboMACE | ASE + TurboMACE (per structure) |
  |---|---|---|---|---|
  | NVE | fp64 | 12.0 s (155k atom-steps/s) | 78.8 s (6.6×) | 132× |
  | Langevin | fp64 | 11.7 s (160k) | 78.7 s (6.7×) | 134× |
  | Bussi | fp64 | 11.9 s (157k) | 79.3 s (6.7×) | 131× |
  | NVE | fp32 | 8.85 s (212k) | 110 s (12.4×) | 174× |
  | Langevin | fp32 | 8.56 s (219k) | 109 s (12.7×) | 181× |
  | Bussi | fp32 | 8.75 s (214k) | 110 s (12.6×) | 175× |

  - **NVE:** after 100 steps from the same start, the trajectory equals ASE's `VelocityVerlet` with the TurboMACE calculator to 2e-15 Å at fp64 (5e-8 Å and 8e-7 eV/atom at fp32, where the two paths sum in different orders). Over 1 ps the largest energy drift is 7e-4 eV/atom/ps and the largest RMS fluctuation 2.5e-4 eV/atom (tiny cells at 300 K).
  - **NVT:** the final potential energy per atom, averaged over the structures, agrees with torch-sim and with ASE to within 0.02 combined standard errors, in all three ensembles.
  - **Temperature:** Langevin averages 301.0 K (target 300). Bussi averages 318.6 K over the second half of the 1 ps run. `bench/diagnose_md_thermostat.py` (job 59818331, fp64) shows that this is the structures still releasing energy, not a thermostat error:
    - Over the second half of a 4 ps run Bussi averages 300.7 ± 2.8 K (pooled over degrees of freedom: 299.9 K), and with `tau` 20 fs 301.4 ± 2.6 K after 1 ps.
    - At 1 ps with `tau` 100 fs it stays hot with a 0.5 fs step (310 K) and on 2×2×2 supercells (316.3 ± 2.0 K, so not noise), and it is hottest for the cells that relax most (fluorite TiO2 350 K, MgO, Si). The strained, rattled starts keep releasing potential energy for about a picosecond; Bussi's kinetic-energy coupling time is `tau`, so the excess is about the heating rate times `tau`. Langevin with `friction` 0.01/fs couples the kinetic energy twice as fast and absorbs it (298–302 K in every run).
    - Centre-of-mass kinetic energy stays at 1e-22 of the kinetic energy and net forces at 1e-14 eV/Å, so no spurious drift feeds the temperature.
    - Controlled checks agree: Lennard-Jones argon with 9–93 degrees of freedom is within 0.8% for both thermostats.
    - So `compare_md`'s 1 ps temperature column is an equilibration measure for structures far from equilibrium, not an ensemble check; equilibrate first (or use a shorter `tau`) before sampling.
  - Two failures from the first attempt (job 59794391) came from the single-atom cells, now skipped: ASE's `Langevin` divides by zero and ASE's `Bussi` refuses zero kinetic energy, and torch-sim's `nvt_vrescale` produces non-finite positions. torch-sim fp32 was slower than fp64 in both runs (110 s against 79 s).
- **`turbomace.md` options** (fp32, `md-sweep-variants-fp32-59752850.json`):
  - The atom budget saturates at 8192: 2048 is 6–19% slower, 32768 is no faster.
  - Logging every step costs at most 1% against every 100 steps (the copies are asynchronous).
  - A 1.0 Å skin is 2–4% faster than 0.5 Å (fewer rebuilds; MgO at 300 K).
  - One structure at a time is 47× slower at 8 atoms, 7.4× at 64, 1.9× at 512 and 1.2× at 1728.

### Metal (Apple M1 Max, 32-core GPU, 2026-10-28; 128-channel synthetic model, diamond cells, ASE calculator, fp32)
Atom-steps/s, energy + forces + stress. symmetrix-xl 0.1.1 has no Metal backend, so its row is the best CPU configuration (Kokkos-OpenMP, kernels compiled by a Homebrew g++, 8 threads); mace-torch runs on the CPU (it cannot run on the Apple GPU). Measured on a laptop with other software running: single runs vary by up to 2x, so variants were compared alternating with minima over many calls.

| atoms | mace-torch CPU fp64 | symmetrix-xl CPU | TurboMACE CPU fp32 | TurboMACE Metal |
|---|---|---|---|---|
| 512 | 0.36k | 12.9-13.9k | 15.5k | 68k (7.5 ms/step) |
| 1728 | 0.22k | 13.8k | 17.4k | 84k (20.5 ms/step) |

Step time at 1728 atoms: 81-96 ms with the ported generic kernels, 51 ms with the specialised kernels + symmetric-contraction tiling + fast math, 32-36 ms with float4 spline rows and the depth-first symmetric contraction, 20.5 ms once the conv backward went back to separate receiver and sender passes. GPU time is almost the whole step (host work 3-9 ms). What mattered, in order: (1) compiling the pure multiply-add specialised kernels with fast math (FMA contraction), about 10 ms; (2) interleaving the four spline coefficients per column so one float4 load fetches a column (receiver pass 24 ms to 10 ms, forward conv 6.5 to 1.1 ms); (3) the symmetric contraction: tiling 8 atoms x 32 channels with the shared coefficient table in threadgroup memory (it was bound by reloading the same table for every atom: 2.6 GB per pass) and a depth-first walk over the monomial forest (about 150 live values per thread before); (4) dropping the dE/dh accumulators from the receiver pass, which removed 8 ms from the step and made the separate sender pass the better choice.

Tried and not kept: a custom simdgroup-matrix GEMM inside the compute encoder instead of MPS (20% slower at 512-1728 atoms, within noise at 64 atoms); the fused conv backward through a per-edge dE/dh buffer (13% faster with scalar table loads, 25-40% slower with float4 rows; opt-in `TM_FUSE=1`); forces and virial on the GPU for the host-array path (`TM_GPU_FORCES=1`, no gain from 512 to 14k atoms); receiver chunk counts (`TM_RECV_J`, inside the noise); a weight cache for the splines (no traffic saving on paper). Small systems are dispatch bound: a 64-atom step is about 3 ms for 80 dispatches (48 MPS GEMMs); all gradients live in one arena so a backward pass clears them with one dispatch. The remaining hot spots are the layer-2 conv receiver pass (ALU/latency bound: 86 CG entries per thread-edge) and the symmetric-contraction backward. Tools: `TM_TIMING=1` (host/encode/GPU/post per call and a dispatch census), `TM_PROFILE=1` (per-op GPU times), `TM_DEBUG=1` (pipeline limits, sizes); `python -m bench.suite` with `bench/configs/metal.json` and `bench/compare_serial.py` / `compare_batched.py` for the comparisons.

### CPU (Ice Lake Xeon 8360Y, one node, OpenMP threads pinned to cores, MACE-OMAT-0 medium, graph-only)
Median ms per step, measured against symmetrix-xl 0.1.1 (`capacity` profile) on the same node; TurboMACE is the `-march=native` build:

| threads | atoms | symmetrix fp64 | TurboMACE fp64 | symmetrix fp32 | TurboMACE fp32 |
|---|---|---|---|---|---|
| 1 | 40 | 80.9 | 48.9 | 55.4 | 31.5 |
| 1 | 320 | 471.5 | 396.6 | 263.6 | 238.1 |
| 4 | 320 | 155.7 | 112.1 | 92.8 | 65.4 |
| 4 | 1080 | 461.0 | 364.3 | 243.5 | 215.7 |
| 16 | 40 | 32.1 | 23.6 | 30.2 | 14.4 |
| 16 | 320 | 60.5 | 45.4 | 45.1 | 26.9 |
| 16 | 1080 | 141.4 | 111.2 | 84.5 | 66.7 |

TurboMACE is 1.11x-2.5x faster than symmetrix in every case measured, and its fp32 mode is 1.9x faster than its own fp64. The shipped wheel imports one of three modules (baseline x86-64, AVX2+FMA, AVX-512): the baseline is 1.4-1.7x slower than native, the other two are within 2-9% of it (details in the CPU section at the end). The profile is dominated by the conv layers (55-80% of a step): see the CPU section.

The CPU benchmark scripts are outside the repository (`cpu_dev_*.sh`, `cpu_lap.py`, `cpu_prof.py`); the loop is described in `CLAUDE.md` ("CPU optimisation loop").

---

## CUDA device memory by buffer (2026-10-30, A100-80GB, MACE-OMAT-0 medium, #20)

`python -m bench.memory_breakdown omat.tmace --sizes 6 12 20 30` (rattled SrTiO3, 1,080-135,000 atoms,
74 edges/atom, energy + forces + stress, `CudaEngine.memory_report()`). Per atom, identical at every size:

| KB/atom | fp32 | fp64 |
|---|---:|---:|
| node values (data + grad) | 191.6 | 383.2 |
| edge values (Y, r + grads) | 12.3 | 24.6 |
| edge geometry (vec, r, unit, dE/dvec) | 7.2 | 7.2 |
| graph indices | 2.2 | 2.2 |
| engine total | 213.4 | 417.3 |

So an 80 GB A100 holds about 375k atoms (fp32) or 190k (fp64) of this model in one call. Node values
are 90%: every op output keeps a full data and a full gradient buffer for the whole call (largest: the
layer-2 conv output, 50 KB/atom in fp32). Edge-sized buffers are under 10%, so edge tiling alone cannot
move the limit; buffer reuse by lifetime and recomputation between layers come first (#19). The torch
side (neighbour list, inputs/outputs) peaks at about 10 KB/atom. The spline budget was raised to 4 GB for
this run because the default no longer fits these tables (#21).

**Lifetime-planned node buffers (#22).** Node values now share one arena; each data or gradient buffer
gets an offset from its lifetime over the forward and backward schedule (ops declare which forward data
their backward reads), and gradients are zeroed when their lifetime starts. Same kernels and arithmetic:
outputs are bit-identical to `TM_PLAN=0` (tests/test_cuda_memory.py, 8 model variants, fp64 and fp32).

| KB/atom, same runs | fp32 before | fp32 planned | fp64 before | fp64 planned |
|---|---:|---:|---:|---:|
| node values | 191.6 | 61.3 | 383.2 | 122.5 |
| engine total | 213.4 | 83.0 | 417.3 | 156.5 |

That measurement still had the 25% growth headroom on the arena, which is now allocated exactly. Capacity
of an 80 GB A100 goes from about 375k to about 960k atoms (fp32) and from 190k to about 510k (fp64).
Speed, same binary with `TM_PLAN=1` vs `0`, median of 50 event-timed calls, 3 alternating rounds:
fp32 1,080 / 8,640 / 40,000 atoms 5.20 / 28.50 / 127.8 ms vs 5.24 / 28.44 / 127.8 ms; fp64 7.27 / 50.55 /
232.6 ms vs 7.27 / 50.37 / 232.3 ms (-0.8% to +0.4%). Edge-sized buffers (about 22 KB/atom) are now a
quarter of the total.

With the arena allocated exactly: 70.7 KB/atom (fp32) and 132.0 KB/atom (fp64).

**Checkpointing between layers (#24, `model.engine.checkpointing = True`).** The planner splits the ops
at each conv; for every layer but the last it replays, just before that layer's backward, the ops that
produce the values the layer's backward reads, so those values are not kept from the forward pass.
Bit-identical outputs (8 model variants, fp64/fp32). Node arena 49.0 -> 33.0 KB/atom (fp32) and 98.0 ->
66.0 (fp64); engine total 70.7 -> 54.7 and 132.0 -> 100.0 KB/atom, about 1.45M atoms (fp32) on an 80 GB
A100. Cost, same binary on vs off (median of 50 calls, 3 rounds): fp32 1,080 / 8,640 / 40,000 atoms
+1.7% / +8.3% / +7.8%, fp64 +8.9% / +7.7% / +7.4%. Off by default. What remains per layer is mostly the
conv output and its gradient (8 and 20 KB/atom of data in the two layers): the next step is to tile each
layer over receivers so that only layer inputs and outputs stay graph-sized.

## Large systems on CUDA: tiling, GPU graph build, engine-owned graphs (2026-10-30, A100-80GB, #24-#34)

MACE-OMAT-0 medium, rattled SrTiO3 (74 edges/atom), fp32, energy + forces + stress, `bench.memory_breakdown`
and two consecutive `compute()` calls with a neighbour-list rebuild between them.

| Step | Engine KB/atom (fp32, 135k atoms) | Largest run |
|---|---:|---:|
| start | 213 | ~375k |
| lifetime arena #22, exact arena | 71 | ~1.1M |
| receiver tiling #25, readouts moved | 15.6 (4k-row tiles) | 3.07M |
| per-tile geometry, forces, virial #29 | 10.9 | 5.0M |
| compact lists, lean graph #30-#33 | 8.1 (planned tile arena #34) | 12.3M (78 GiB) |

Graph build at 127M edges: host sort 31 s, CUB device build about 0.2 s (identical graph). At 12.3M atoms:
node arena 64.6 GiB (5.5 KB/atom, mostly the layer-2 conv input and its gradient), graph 3.9 GiB (sender,
row_ptr), packed image shifts 0.9 GiB, tile sender lists 5.2 GiB; a call takes 78-89 s.

Profile at 397,535 atoms (`TM_PROFILE=1`, one steady-state call): untiled 1287 ms = conv backward 788
(receiver pass 471, sender pass 317), conv forward 230, linear 110, symcon 55. With 32k-row tiles 1725 ms:
replayed layer forward about 307 (conv 230), sender pass +69 (split per-tile lists), per-tile geometry +34,
row copies and forces +30. Tile size: 32k 1735 ms, 4k 1877 ms, 1k 2351 ms (launches and small GEMMs).

Tried and not kept: a receiver pass with one warp per edge (lanes over channels, butterfly sums, no shared
memory or barriers): correct but 599 vs 472 ms; the block-per-receiver kernel's 128 channel threads per edge
outweigh its per-edge barrier.

Where the conv time goes (400k atoms, fp32, untiled, diagnostic builds): replacing the spline loads by a
constant cut the three conv passes from 1006 to 652 ms (forward 221 -> 114, receiver 462 -> 308, sender
323 -> 230); reading only two of the four coefficient rows cut them to 808 ms, so the cost scales with
coefficient bytes (about 20 KB per edge and pass, L2 traffic: the table size itself does not matter).
Pointing every sender-feature gather at one node saved only about 40 ms, and Morton-sorting the atoms
1.5%, so gather locality is not the limit. Factoring the CG contraction (one FMA per entry) gave 1.5%:
the kernels are not ALU bound. Receiver chunks per node (`J` = 1, 2, 4, 8): 1294, 1310, 1328, 1354 ms.

Tried and not kept: c2/c3 stored as column-scaled binary16 (12 instead of 16 bytes per column): the
OMAT table (5304 intervals per pair) has large c2 at short range, so the sampled error rose to 1.3e-4
against 1.0e-7 for float32 and the builder rejected it; the run-time branch for the two layouts also
cost 25% by itself.

Disorder: with extra Gaussian displacements of 0.1 / 0.2 A on top of the 0.02 A rattle the call goes
1296 -> 1420 -> 1552 ms at the same edge count (conv backward 789 -> 1009 ms at 0.2 A): more distinct
spline rows, so the 871 MB OMAT table is read from DRAM more often. Benchmarks on near-perfect lattices
understate MD-like costs by 10-20%. Tried and not kept: each receiver's edges sorted by r (no change: the
resident blocks are not in step), and a receiver pass over all edges sorted by table row (1.5x
slower: the H and dE/dO gathers lose their receiver locality).

Tiled layers (#34): keeping what each layer's backward reads instead of replaying it, 1705 -> 1428 ms
(400k atoms, 32k-row tiles, +24 KB/atom, chosen per layer when it fits); a per-tile receiver array
instead of a binary search over row_ptr per edge, 1428 -> 1347 ms (sender pass 387 -> 303 ms). Tile
size (32k-128k rows) no longer matters (1427 ms each). Tiled is now about 5% behind untiled (1283 ms).

At the capacity limit (12.3M atoms, fp32) nothing is kept (1.2 GiB free) and tile size dominates: replaying
tiles cost about 1.8 ms each at 400k atoms (1k rows 2312 ms, 2k 1965, 4k 1795, 8k 1695, 32k 1630): small
cuBLAS GEMMs (+250 ms at 1k rows), a part-empty last wave in the receiver pass (+118) and per-tile kernels.
The chooser used to fall back to 1k rows when no size met its 15% margin; at 12.3M atoms 4k rows took 60 s
and 16k rows 56 s per call against 76-82 s, all fitting. It now grows the tiles within half the headroom
above 2 GiB (8k rows, 57 s per call, 1.3 GiB free). Same-node A/B of the earlier #34 changes at 12.3M with
1k rows: 83.7 -> 82.5 s per call (sender pass 11.8 -> 10.2 s).

Against symmetrix-xl 0.1.1 (black box, ASE calculator, `execution_profile="capacity",
allow_fixed_workspace=True`; same A100 node, SrTiO3 `perovskite(n)`, fp32, energy+forces+stress, steady-state
call including each code's neighbour list): 2,026,120 atoms TurboMACE 8.33 s, symmetrix 14.45 s (1.73x, same
energy per atom). symmetrix's tiled path stopped with an illegal memory access at 5.0M and 10.0M atoms here;
its `bench --profile capacity` does not tile and ran out of memory at 10M. TurboMACE: 5.0M atoms 21.0 s,
10.0M atoms 43.6 s (4.36 us/atom, 32k-row tiles, neighbour list 0.65 s) against symmetrix's published
6.868 us/atom at 13.1M atoms (A100, fp32): about 1.57x.

Load instructions, not bytes (31 Oct, 400k atoms fp32 untiled, same node): 1283 ms at the start of the day,
1022 ms after these, all bit-identical or within 1e-10 in forces:
- receiver pass sums 4 edges per barrier (shared-memory ring): 1277 -> 1248 ms (8 per barrier: 1279);
- linear outputs without a memset (beta 0 for the first path into a block): 1246 -> 1238 ms;
- first writers overwrite gradients instead of a zeroing pass (`COp::may_overwrite`: linear, node_div,
  specialised symcon; also tile-local gradients): 1238 -> 1205 ms (bwd symcon 41 -> 25, bwd linear 57 -> 48,
  bwd node_div 22 -> 15);
- receiver dE/dout in registers for all edges of the block (was reloaded per edge and path, L1 hits):
  1206 -> 1097 ms (receiver 425 -> 316);
- float4 loads of an edge's harmonics in the receiver pass: 1095 -> 1073 ms (in the forward and sender
  passes no gain, so not used there);
- spline rows stored [n_out][4] on the device, one float4 (fp32) or two double2 (fp64) loads per column:
  1070 -> 1022 ms (sender 323 -> 286).
Reading 2 of 4 coefficient rows earlier halved the spline cost in proportion to the load count, which
fits: the conv passes are limited by load issue, so fewer, wider loads help even when they hit L1.
With these, 10.0M atoms take 37.8 s per call (3.78 us/atom, was 43.6 s; about 1.8x symmetrix's published
6.868 us/atom) and 12.3M atoms 48.4 s (was 57.1 s, and 76-82 s with 1k-row tiles). Tried and not kept:
float4 harmonics loads in the forward and sender passes (1021 -> 1034 ms) and loading every receiver
gradient component once per edge in the sender pass (1019 -> 1040 ms: register pressure; the compiler
already shares loads between paths).
Two channels per thread (E22: channels u and u + 64 of C = 128, sharing an edge's spline location,
harmonics, c(m1,M) = sum cg y and, in the receiver, the cross-warp reduction): receiver and sender passes
1019 -> 979 ms (receiver 284 -> 273, sender 286 -> 258); the forward pass gained nothing (979 -> 976, twice
the accumulators), so it stays at one channel (`TM_FWD_CPT`/`TM_RECV_CPT`/`TM_SEND_CPT` override). fp32
forces move by about 2e-7 relative (another summation order).

Large-system trade-offs (#35, fp32, A100 80 GB, SrTiO3; first built as speed/capacity profiles, now one
switch each: `lazy_tile_lists`, `keep_narrow`, `recompute_inputs`, `regrow_tiles`). Lazy lists build each tile's sender lists in
the backward pass (CUB sort of the tile's edges, one host sync per tile) instead of keeping them for every
tile (4.8 GiB at 12.6M atoms), and never keeps layer values. Cost at 400k atoms with 32k-row replaying
tiles: 1316 -> 1332 ms. Capacity 12,301,875 -> 13,140,360 atoms (13.43M runs out of memory on the first
call). The chooser's absolute estimate is a few GiB high near the limit, so it fell back to 1k-row tiles
(12.58M atoms: 67 s per call); now the first call records the free memory at its end and the next call
grows the tiles once while the estimated extra stays within half of that above 1 GiB: 12.58M atoms 16k rows
46.7 s, 12.86M 8k rows 49.0 s, 13.14M 4k rows 53.3 s per call (first call 79-82 s).
Node arena at its peak (layer 2's backward, replaying tiles): 5.50 KB/atom = layer-2 input features data and
gradient (4.0), the layer-1 input (0.5, held only for layer 1's backward), the skip connection's data (0.5,
held only to recompute the 16-wide readout input) and gradient (0.5). Keeping values up to 64 columns wide
instead of replaying their producers (72 B/atom) frees the skip data: 5.07 KB/atom; recomputing the
embedding and its projection from species before layer 1's backward frees the layer-1 input: 4.57 KB/atom.
Capacity 13.14M -> 15.56M atoms (2k rows, 69.5 s per call); 15.24M: 16k rows, 56.2 s; 14.62M: 52.9 s;
14.02M: 50.7 s; 13.43M: 48.6 s; 15.88M runs out of memory on the first call.
Untiled conv sender pass in receiver blocks (`sender_chunk_rows`, #36; per-block sender lists, 4 B/edge),
400k atoms fp32: one pass 982 ms, 8k-row blocks 976, 32k 969, 128k 968. About 1.3%, so off by default.
Per-system virial sums per tile instead of a per-atom buffer (`node_virial`, 72 B/atom): 15.88M atoms fit
(1k-row tiles, 84 s per call); 16.21M ran out of memory. Regenerated edges (`regen_edges`): the stored
senders and image shifts (5 B/edge) are dropped and each tile's rebuilt from the neighbour search's cell
list (88 B/atom) in the same order, bit-identical (TM_REGEN_CHECK compares every tile). First version (warp
per receiver counting then writing, CUB segmented sort, gather): 10.0M atoms 36.7 -> 47.8 s per call; with
one shared-memory append pass and a per-warp bitonic sort: 36.7 -> 37.3 s (+1.8%). The edges had to be
dropped inside the planner, before the arena is allocated, or the peak still held both. Capacity with the
defaults: 16,875,000 atoms (94.9 s per call, 1k-row tiles); 16.21M atoms 78.7 s with 16k-row tiles; 17.21M
runs out of memory.
Multi-GPU (two A100-SXM4 80 GB on one node, NVLink, fp32, MACE-OMAT-0 medium). Batches (`MultiGPU`, #37):
24 SrTiO3 cells, 450k atoms, compute 1.26 -> 0.65 s (1.94x), 20 relaxation steps 24.6 -> 12.3 s (1.99x).
One system (`DomainDecomposition`, #38; slabs, per-layer exchange of the layer-2 input over NCCL):
10.0M atoms 37.3 -> 18.95 s per call (1.97x; 286k ghosts per rank, 5.7%); 29.16M atoms fit (60.2 s per
call after the first; 33.2M runs out of memory). Per rank that is about 15.2M local atoms against 16.9M on
one GPU: the local list still holds the ghosts' own edges until they are filtered out.
`turbomace.dd` (#39, 3D grid; on two GPUs the grid is 1x1x2): 10.0M atoms 17.1 s per call (285,702 ghosts
per rank once unsplit axes stay periodic locally instead of carrying ghost images, 592k before), 29.16M
atoms 54.0 s per call; 31.1M ran out of memory in a fresh process until the per-layer exchange ran in
column chunks through two 256 MB buffers (`halo_buffer_mb`, instead of buffers for whole 512-float rows):
31.15M atoms 68.7 s per call (15.57M owned + 609k ghosts per rank; tiles shrink near the limit), 33.2M fails.
dd MD (NVT Langevin, skin 0.5 A) at 10.0M atoms on two A100s: 19.7 s per step including the initial build and
one rebuild with migration in 10 steps (0.51M atom-steps/s); a plain force call is 17.1 s.
Halo exchange share (TM_PROFILE, 10M atoms, NVLink): 32 ms per call on one rank, 175 ms on the other (mostly
waiting for the slower rank) of 17.1 s, 0.2-1%. Across nodes with full 3D domains (about 1M ghost rows at
15M atoms per GPU, 2 GB per exchange, four exchanges per call over ~25 GB/s InfiniBand) about 0.3 s of 70 s.
Overlapping the exchange with interior receivers would gain under 1%, so it was not built.

Three channels per thread for 96-channel models (MACE-OFF23 small, C = 96, which the multiple-of-64 rule
left on one channel per thread): one warp covers all 96 channels in the receiver (C/3 = 32 threads), the
sender and forward kernels use one 96-channel slab. One A100, fp32, forces + stress, water, steady state:
0.53M atoms 381 -> 328 ms (receiver + sender) -> 323 ms (forward too), 1.38 -> 1.63M atom-steps/s (+18%);
5.18M atoms (tiled) 4810 -> 4257 -> 4195 ms, 1.08 -> 1.24M (+15%). Models with C a multiple of 64 keep
exactly the old kernels. Racecheck and memcheck clean on 96-channel models.

OFF-small throughput against atoms per A100 (fp32, water): untiled up to 2.04M atoms 1.63M atom-steps/s;
tiled with every layer's backward reads kept 2.65-4.21M 1.385M (-15%); 5.18M replays layer 1 (both kept
values, 6 KB per atom each, do not fit) 1.24M (-24%). Profile at 4.21M against untiled 2.04M scaled: the
conv, linear and symcon kernels cost the same per atom; the extra is edge geometry and harmonics recomputed
per tile and layer in both passes (+191 ms of 4.3 s) and tile copies (+239 ms). `tile_geometry` (auto):
graph-sized geometry when the plan fits: OFF-small 2.65M 1.387 -> 1.535M atom-steps/s (+10.7%), OFF-medium
2.04M 0.493 -> 0.515M (+4.5%); where it does not fit (OMAT 1.6-10M, OFF-medium 3.4-5.2M, OFF-small 4.2-5.2M)
the automatic choice keeps per-tile geometry and times are unchanged (within 0.2%). Untiled runs are not
affected. Forced graph-sized at OFF-small 4.21M needs 85 GiB and runs out of memory, as the estimate says.

Kept tile values in place (#39): the values a tiled layer's backward reads (keep_tiles) were written to a
tile buffer, copied out to a graph-sized buffer after each tile's forward and copied back before its
backward (two 1536-wide values for OFF-small, about 52 GB each way at 4.2M atoms). The keep buffers are now
laid out tile by tile (tile rows at n0 * width, in the tile's block layout) and bound directly, so the ops
write and read them in place; kept values no longer take tile-arena slots. One A100, fp32, same node,
before -> after (ms per call): OFF-small 2.65M 1729 -> 1654 (+4.5%, 1.605M atom-steps/s against 1.63M
untiled), 4.21M 3047 -> 2923 (+4.2%), 5.18M 4195 -> 4118 (+1.9%); OFF-medium 3.37M 7394 -> 7325, 5.18M
11326 -> 11232 (+1%); OMAT 4.0M 10923 -> 10838 (+0.8%), 10M 31633 -> 31638 (unchanged).

Keep margin (#39): `choose_keep` allowed 85% of free memory; at OFF-small 5.18M atoms keeping both layers
needs 68.4 GiB of 76.4 (and leaves 7.9 GiB free when forced: the estimate is within 0.1 GiB), so the 15%
reserve made layer 1 replay. Now the reserve is max(3 GiB, 5%): OFF-small 5.18M 4118 -> 3617 ms per call
(+13.9%, 1.43M atom-steps/s); OFF-medium 5.18M and OMAT 10M unchanged (their keeps do not fit either way);
OMAT still holds 16.875M atoms on one A100 (94 s per call). TM_DEBUG prints the keep estimate.

TF32 dense layers (`engine.tf32`, opt-in): OFF-small 2.04M 1.626 -> 1.868M atom-steps/s (+15%), 5.18M
1.434 -> 1.592M (+11%), OFF-medium 2.04M 0.525 -> 0.586M (+12%). Accuracy against mace-torch fp64 (water
box, organics): float32 6e-8 eV/atom and 2e-6 eV/A; with TF32 8e-6 to 7e-5 eV/atom and 1.3e-3 to 3.3e-3 eV/A.
Off by default. Tried and not kept: a register cap on the receiver kernel (`__launch_bounds__` 20 blocks
per SM: receiver pass 388 -> 375 ms at 2.04M, about 1% of a call; tighter caps spill and are slower), and the
receiver's edges per barrier (2, 4, 8, 16: no difference). The JIT conv kernels are register bound:
OFF-small receiver 128-132 registers (12-16 warps per SM), OFF-medium/OMAT 118-165.

LAMMPS plugin against pair_symmetrix (#40; same LAMMPS stable_30Sep2026_update1 binary, Kokkos CUDA sm80,
MACE-OMAT-0 medium fp32, SrTiO3, one A100, one rank, 1 A skin, s per MD step): 40k atoms symmetrix 0.182, ours
0.213 with the exchange through LAMMPS comm and host memory, 0.116 with it on the GPU (1.57x); 975k atoms
symmetrix 4.47 (capacity) / 4.56 (speed), ours 3.39 -> 2.62 (1.71x); 13.1M atoms ours 52.7 s, symmetrix out of
memory (largest that runs: 975k for symmetrix, 13.1M for us). Bare engine on the same atoms: 2.30 s (975k,
untiled), 92 ms (40k); in LAMMPS the ghosts (23% more rows at 975k) make the plan tiled; a 0.3 A skin instead of
1 A is only 2% faster, so the skin pairs are not the gap. Two A100s (two ranks, 975k atoms) with the halo of
images on the GPU and direct MPI for other ranks' rows: ours 1.41 s per step (1.86x one GPU), symmetrix 2.54 s
(`gpu/aware off`; 1.76x its one GPU): 1.80x.

OFF-small on one A100 after #39's changes (fp32, water, M atom-steps/s): 0.53M 1.63, 2.04M 1.63 (untiled),
2.65M 1.61, 4.21M 1.44, 5.18M 1.43.

Structure files (`turbomace.dd.io.convert`, 10.5M-atom water .gro, 0.47 GB, one process): 30.8 s at first
(0.34M atoms/s: per-line readline/rstrip/ljust/join and a second parse), 12.6 s (0.84M atoms/s) after
reading lines in large blocks split with numpy, parsing fixed-width numbers with integer arithmetic, and
spooling the parsed arrays so the text is parsed once. About 20 minutes per billion atoms; the rest is spread
over vectorised numpy work (about 1.25 us per atom). Loading one rank's share of 64 from 2x2x2 blocks: 3.3 s
(including CUDA start-up).

MACE-OFF23 on water (1 g/cm^3, 64-molecule cell repeated, 10.5M atoms over two A100s, 5.3M per GPU, fp32,
forces only, skin 0.5 A): OFF-medium 14.1 s per step (0.37M atom-steps/s per GPU), OFF-small 5.2 s (1.0M
per GPU); the skin's extra pairs (masked beyond r_max, still run through the conv) cost 2% (medium) and 6%
(small). Rebuild (migration, ghosts, neighbour search, graph, plan) at 5.3M atoms per GPU: OFF-small
1.16 -> 0.44 s, OFF-medium 0.79 -> about 0.4 s: `build()` no longer frees the engine workspace when free
memory covers the new list (64 B per previous edge), so the next plan reuses the arena instead of
reallocating it (plan 676 ms -> 1 ms), and a re-plan that needs a little more (migration) grows the arena
with 2% headroom when memory allows. What is left: neighbour search 0.28 s (count pass 71 ms, write pass
127 ms for 288M pairs: candidate tests, not bandwidth), graph build 0.07 s, exchanges. Per rank about 15.2M local atoms
against 16.9M on one GPU: the two halo buffers (rows x 512 floats, about 1.2 GB each at 583k ghost rows)
and about 110 B/atom of driver state (ids, wrapped positions, image counters, the local position copy).
The neighbour search takes a receiver limit, so ghosts get no edges (no filtered copy of the list).
The largest untiled system (auto_tile off): 1,191,640 atoms (4.76 s per compute() call); 1.25M runs out of
memory. Per atom, compute() at 1.08M untiled (3.9 us) is no faster than tiled 10M (3.8 us).

## Batched relaxation, `turbomace.relax` (2026-10-29/30, A100 80 GB and Xeon 8480CL)

MACE-OMAT-0 medium; MgO rocksalt supercells, rattled 0.05 A and strained 2%; FIRE, fmax 0.02, variable cell, 500 steps; jobs 59721212 (sizes, tools), 59765898 (mixed queue), 59773073 (policies after the cost model), 59765899 (CPU). JSON in `bench/results/relax-sweep-*`.

- **Against other tools** (seconds per structure; `turbomace.relax` is this many times faster): see the README table. 2.7-48x over torch-sim driving TurboMACE (largest for small structures, where torch-sim's per-step host work dominates), about 27-30x over torch-sim with mace-torch, 40-535x over ASE with mace-torch.
- **Step time** fits `t(n) = a + b n`: on the A100 fp32 `a` about 3 ms and `b` about 3.75 us per atom (4096 atoms: 18.5 ms, 13824: 55 ms). Throughput 200-245k atom-steps/s fp32 and 140-150k fp64 once batches hold more than about 4k atoms.
- **Batched vs serial:** batching was never slower. A100: 69-85x at 8 atoms, 1.16-1.26x at 1728, 1.11x at 4096, equal from 8000 (one structure fills the 13.5k-atom budget). CPU (16 threads): 16x at 8 atoms, 4.1-4.5x at 64, 1.45-1.71x at 216, 1.05-1.11x at 512. Mixed queue of 8-4096 atoms on the A100: the cost-model `auto` matches the best setting; a 1000-atom serial threshold is 1.17x slower and serial 6.6x.
- **Refill policy** (seconds per structure relative to the best of eager / auto / 0.5 at each size, after commit 453ec85): auto 1.000-1.011 everywhere (one batch and a queued 4096-atom budget, fp32 and fp64). Eager loses up to 1.48x for 8-atom structures (hundreds of refills), the 0.5 threshold up to 1.35x for 216-1000 atoms (frozen large structures stay too long).
- **What did not work first:** a refill-cost estimate that counted the first fill (1.3 s with the spline tables) and a per-atom step rate without the fixed part: auto was then 5-12% behind. Then the timing-window estimate of a refill was often 0, so auto refilled like eager for small structures (up to 9% behind); the refill's host time is now a floor.
- **A random synthetic model is no oracle for minima:** on `make_model(zs=(6, 14))` turbomace, torch-sim and ASE ended up to 0.7 eV/atom apart, but every final structure was stationary when re-evaluated and the tools agreed whenever their paths stayed close; the model's E(V) keeps falling under compression, so different optimiser paths reach different stationary points. On MACE-MP-0 medium the relaxer matches ASE + mace-torch within 1e-4 eV/atom (`test_foundation_model_matches_ase_with_mace_torch`).
- **Strained set against torch-sim** (256 structures, 2-24 atoms, 7 elements): 125-660x after the fix that keeps spline tables when the element set is unchanged (before it, every `relax()` call rebuilt the pair-radial tables, about 27 s).

## `TurboMACE.compute` on many structures (2026-10-30, A100-80GB, MACE-OMAT-0 medium, job 59843898)

Question: `compute(list)` already evaluates all structures in one engine call. Would it gain from automatic
chunking or from the GPU neighbour list that `relax` and `md` use? Measured with `bench/diagnose_compute.py`
(rattled MgO cells, energy + forces + stress, best of 3). Milliseconds per structure, fp32:

| Atoms × count | A: loop of `compute(a)` | B: `compute(list)` | of which host neighbour list | C: chunks of 8192 atoms | D: GPU path |
|---|---|---|---|---|---|
| 8 × 4096 | 1.63 | 0.155 | 0.106 (68%) | 0.153 | 0.056 |
| 64 × 1024 | 2.48 | 1.02 | 0.615 (60%) | 1.00 | 0.385 |
| 216 × 256 | 4.39 | 3.30 | 1.91 (58%) | 3.19 | 1.30 |
| 512 × 64 | 7.39 | 6.35 | 3.03 (48%) | 6.69 | 3.22 |
| 1728 × 16 | 30.4 | 32.7 | 20.0 (61%) | 34.3 | 11.6 |

fp64: B 0.176 / 1.18 / 3.82 / 7.81 / 38.8 ms, host neighbour list 40–61% of it, D 0.075 / 0.536 / 1.80 / 4.47 / 15.8 ms.
D is the GPU path written by hand: positions to the device, `neighbors.batched_neighbor_list` (GPU cell list),
`compute_torch` (as `relax`/`md` do).

- **Batching in one call already pays:** 10× over the loop at 8 atoms, 2.2–2.4× at 64, about 1.2× at 512, none at 1728.
- **The host neighbour list is the bottleneck:** `build_graph` builds it on the CPU, one structure at a time, and
  takes 48–68% (fp32) and 40–61% (fp64) of the call. The engine is the smaller part.
- **The GPU path is 2.0–2.8× faster (fp32) and 1.75–2.45× (fp64) at every size**, almost all of it from the GPU
  neighbour list; its total is about B's engine time.
- **Very large inputs fail:** `compute(list)` of 8 × 65536 (524k atoms) and 64 × 16384 (1M atoms) ran out of GPU
  memory (clean `torch.cuda.OutOfMemoryError`). The same structures in chunks of 8192 atoms finished in 10.0 and 16.4 s
  (fp32; 11.6 and 18.7 s fp64).
- **Chunking is free:** chunks of 8192 atoms run at 0.95–1.03× the speed of one call.

**Done (2026-10-30, jobs 59871598, 59875882, 59877045):** on a CUDA model `compute()` now builds the neighbour
list on the GPU and splits the input into consecutive chunks under the automatic atom budget
(`relax.driver._auto_max_atoms`, or `max_atoms=`), halving the chunk on out-of-memory; it accepts any iterable of
`ase.Atoms`. Calls under 128 atoms keep the host list (`_CUDA_NL_MIN_ATOMS` in `model.py`). Same outputs as the
host-graph path within 1e-9 relative (`tests/test_cuda.py::test_cuda_compute_matches_host_graph`, with
`node_energy`, non-periodic and slab stress, embedding features). Rerun with `bench/diagnose_compute.py`
(H is the old host path), ms per structure:

| Atoms × count | H fp32 | B fp32 | H/B | H fp64 | B fp64 | H/B |
|---|---|---|---|---|---|---|
| 8 × 4096 | 0.159 | 0.065 | 2.43 | 0.177 | 0.084 | 2.12 |
| 64 × 1024 | 1.04 | 0.399 | 2.60 | 1.18 | 0.547 | 2.15 |
| 216 × 256 | 3.35 | 1.30 | 2.58 | 3.76 | 1.81 | 2.08 |
| 512 × 64 | 6.65 | 3.16 | 2.10 | 7.70 | 4.33 | 1.78 |
| 1728 × 16 | 32.7 | 11.3 | 2.90 | 40.5 | 15.3 | 2.65 |

- `compute(list)` is within 0.95-1.15 of the hand-written GPU path D; the remaining gap at 8 atoms is host-side
  packing of 4096 `Atoms` objects.
- 8 × 65536 (524k atoms) and 64 × 16384 (1M) in one call: 4.2 and 6.5 s (fp32), 5.5 and 8.9 s (fp64); before, out
  of memory, and 10.0 / 16.4 s when chunked by hand through the host list.
- **The GPU path has a fixed cost of about 0.9 ms per call** (small uploads, the free-memory query, host syncs in
  the `cuda_neighbor_list` wrapper), so a single small structure was slower on it: 8 atoms 2.62 ms against 1.63 ms
  on the host path, 64 atoms 3.05 against 2.51. Crossover: single structures at 140 atoms (144: H/G 1.03 fp32,
  1.02 fp64), batches of 8-atom cells between 8 and 16 cells (64 and 128 atoms), the same in fp32 and fp64. Hence
  the 128-atom threshold; a loop of `compute(a)` on small cells is unchanged (1.63 ms at 8 atoms).
- A native entry point taking host arrays (one upload, no wrapper syncs) could cut the fixed cost and lower the
  threshold; not tried.

## History: CUDA performance work, first session (2026-10-27)

Hardware used: BlueBEAR A100 (sm_80), MACE-MP-0 medium, fp64. Build with `scripts/cluster/build.sh`
(modules in `scripts/cluster/env.sh`: CUDA 12.6, GCC 13.3, OpenBLAS, BEAR PyTorch 2.7.1).

## Verified (first session; later sections supersede these numbers)
- CUDA backend compiles with nvcc 12.6 and passes `tests/test_cuda.py` (26/26) after the changes below.
- Linux CPU build (OpenBLAS + gcc) passes the CPU tests. torch-sim on GPU: validator + parity vs mace-torch pass.
- Direct CUDA call: 24.8x (216 atoms) / 12.1x (1000 atoms) faster than eager mace-torch.
- torch-sim batching (Binning + InFlight autobatchers, 30 systems, 6432 atoms): 5.1-5.8x vs mace-torch's torch-sim model.

## Changes made this session
- `tests/test_cuda.py`: CPU-vs-GPU tolerance scales with output magnitude; energy-only variants (chebyshev) use the FD-checked reference executor, like `test_engine_cpu.py`.
- `TM_PROFILE=1` now also times every CUDA op (events) and prints a per-call table to stderr (`0`/empty = off; the CPU engine follows the same rule since 2026-10-28, via `env_flag` in `turbomace/env.hpp`).
- `k_conv_bwd_recv`: shared-memory accumulation + warp-shuffle channel reduction, 1 sync/edge. 1.7x faster (34 -> 20 ms at 4096 atoms; step 75 -> 61 ms). Also sets the shared-memory opt-in attribute.
- `k_conv_fwd` / `k_conv_bwd_send`: per-edge T[M,m1] = sum_m2 cg*Y staged in shared memory (tables built in `CConv::build_T_tables`). Correct, but fwd time unchanged and send only ~12% faster.

## Findings (step profile at 4096 atoms, ~60 ms total)
conv bwd_recv 20 ms, conv fwd 13 ms, symcon bwd 12 ms, conv bwd_send 7 ms, symcon fwd 4 ms; everything else < 1 ms each.
- Wall time ~= device time (216 atoms: 8.9 vs 9.2 ms), so the engine is GPU-bound, not launch-bound: CUDA graphs will NOT help at these sizes.
- Spline-table bandwidth is NOT the bottleneck: shrinking the table 53 MB -> 7.7 MB (spline_tol 1e-7 -> 1e-3) changed no kernel time.
- Reducing per-q instruction count (T factorisation) did not speed up fwd either. Cause of the conv fwd/bwd cost is still unknown; ncu counters are blocked (ERR_NVGPUCTRPERM), so only timing experiments are possible. Ideas: occupancy/shared-memory limits (block per node, `out_dim` doubles of smem), low parallelism per SM, fp64 throughput, uncoalesced H gathers.
- symcon kernels use 9-18 KB of per-thread stack (kMaxStore=1024 arrays); untouched so far.
- Memory: TurboMACE's CUDA workspace is allocated with cudaMalloc, outside torch's allocator, so `torch.cuda.max_memory_allocated` under-reports it.

## Not done yet (the first-session list; since then done: CUDA graphs, fp32 feature mode, batched gradient memsets, multi-block virial, NVRTC kernels)
Still open: device neighbour list (CUB), torch-allocator workspace callback, kernel fusion, threads-per-block autotune, CPU ideas (symcon non-leaf monomials, skin reuse in the ASE path), parallel native neighbour list; also replace the host `ones` copy + stream sync in the backward init with a fill kernel.
Large-system runs (4096+ atoms) need the mace-torch reference made skippable on OOM in `bench/bench_gpu.py`.

## Dev loop used (scripts live outside the repo in ../ and need a GPU reservation)
`sbatch --wrap "sleep 14400"` on bbgpu (with your `--account`), then `srun --jobid=<id> --overlap` to run `dev_build.sh` (incremental sm_80 build), `dev_test.sh` (CUDA tests + per-kernel times via torch.profiler), `profile_gpu.py`, `kernel_times.py`.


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
Used for spline weights and, since #23, materialised weights too (Att block, exact radial MLP: a `_wm` variant of each kernel reads Wm[e*K+col], see "Materialised-weight conv kernels" below); falls back to the generic kernels if NVRTC fails; TM_JIT=0 disables.
Costs: link-time dependency on libnvrtc/libcuda (CUDA::nvrtc, CUDA::cuda_driver), ~1-3 s extra at first call per model.

Steady-state device time per call (SrTiO3, MACE-OMAT-0 medium, A100-40GB, E+F+stress):
| atoms | symmetrix fp64 | TurboMACE fp64 | symmetrix fp32 | TurboMACE fp32 |
| 320   | 8.09 ms | 4.44 ms (1.82x) | 5.82 ms | 3.49 ms (1.67x) |
| 1080  | 18.27 ms | 11.55 ms (1.58x) | 10.06 ms | 7.59 ms (1.33x) |
End-to-end harness (bench_vs_symmetrix.py; system-steps/s, torch-sim path with Verlet skin; includes some warm-up noise):
serial fp64 171 / 80.5 (1.38x / 1.47x vs symmetrix fp64 123.6 / 54.7); serial fp32 183 / 118 (1.07x / 1.19x vs symmetrix fp32 171.7 / 99.4);
batched x8 fp64 306 / 95.4 (2.47x / 1.74x); batched x8 fp32 479 / 162 (2.79x / 1.63x).
CPU launch is still below device time (e.g. 3.4 ms vs 4.4 ms fp64 at 320 atoms), so CUDA graphs (auto below 256 atoms) would save only 2-4% here.
Not covered by the JIT: symcon (still generic, ~1.7 ms fp32 at 1080), the edge-MLP itself (GEMMs), node ops. Next candidates: JIT symcon, fuse bwd_send into bwd_recv,
(done in #23: the Att block's conv) ship NVRTC as an optional dependency (dlopen) so wheels without libnvrtc still import.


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


## CPU performance work (2026-10-28)
Setup: BlueBEAR Ice Lake node (2x Xeon Platinum 8360Y, exclusive), MACE-OMAT-0 medium on SrTiO3 supercells (40 / 320 / 1080 atoms), engine call on a prepared graph (symmetrix `bench` reuses its neighbour list with a 0.5 A skin, so graph-only is the like-for-like scope). Dev loop: reserved node on `icelake-shared`, `srun --jobid=<id> --overlap -n 1 -c 16 <script>` (without `-n 1` srun launches several copies and the timings are garbage), `TM_PROFILE=1` per-op times aggregated over calls, native builds with `-march=native`.

Starting point (native build, graph-only): fp64 496 ms (1 thread, 320 atoms) / 158 ms (16 threads, 1080), fp32 288 / 90 ms. Profile (1 thread, fp64): bwd conv 58%, fwd conv 23%, bwd symcon 7%, linear ~5%, rest small.

Measured and ruled out:
- Spline-table traffic: replacing the table reads and the spline evaluation by a constant fill saved only 12% (fp64) / 5% (fp32) at that point, so the table was not the limit. Once the conv loops were faster, spline evaluation became ~20% of the step (fp32, 1 thread: ~50 of 247 ms over the forward, receiver and sender passes). It is bound by L2 bandwidth (~20 KB of coefficients per edge and call); caching the weights does not pay at one thread (as many bytes as recomputing).
- `T[M,m1]` staging (the CUDA trick): conv0 has 16 triples = 16 pairs per edge and conv1 86 triples vs 76 pairs, so it removes at most ~12% of the vector work on the CPU. It is used only to form the pair coefficients, not as the speed-up.
- 512-bit vectors: `-mprefer-vector-width=512` made the auto-vectorised build 1.4-1.8x slower, and explicit 64-byte vectors in the SIMD kernels were slower too (fp32 250 -> 301 ms). 256-bit vectors everywhere.

What worked (all numbers native, graph-only, medians):
1. Conv restructure: CG entries grouped by (M, m1) pair, channel count as a template constant (C = 128/64/32) so the inner loops have no alias checks or epilogues, fused per-output-component kernels (np = 1..3 and a generic path). Forward conv 117 -> 84 ms (fp64, 1 thread, 320 atoms).
2. The compiler's `-fopt-info-vec-missed` report showed the fused receiver-pass loops with `d0[8]` accumulator arrays were not vectorised at all ("complicated access pattern"; scalar): the conv1 receiver loop alone was 95 of 190 ms. Rewritten with explicit portable SIMD (GCC/Clang vector extensions, `cpu/simd.hpp`), two accumulator chains per dot product, fixed-order reductions: bwd conv 190 -> 139 ms (fp32). fp64 496 -> 413 ms, fp32 288 -> 250 ms.
3. GEMMs split by rows over the OpenMP threads (`blas::gemm_rows`, OpenBLAS forced single-threaded) and gradient buffers zeroed with all threads (they are tens of MB): 16 threads, 1080 atoms: fp64 132 -> 111 ms, fp32 75 -> 67 ms.
4. Runtime ISA modules (below).

Current profile (fp32, 1 thread, 320 atoms, 246 ms in ops): bwd conv 135 (55%), fwd conv 54 (22%), bwd symcon 19.5 (8%), fwd symcon 7.4, linear ~13, zbl ~7.5, everything else < 2 each. Inside the conv (1 thread, fp32): spline evaluation ~50 ms in total (fwd 14 + receiver 19 + sender ~17), conv loops ~137 ms (forward 36, receiver 56, sender ~45), `add_grad` ~5. At 16 threads and 1080 atoms (67 ms): bwd conv 33, fwd conv 12.6, bwd symcon 4.8, linear ~6, ~4 ms outside the ops.

Instruction-set modules: the same sources are built as `_core` (baseline x86-64), `_core_v3` (x86-64-v3) and `_core_v4` (x86-64-v4, 256-bit vectors) and `turbomace/_isa.py` imports the best the CPU supports (`TM_ISA` overrides). Separate modules, because inline functions compiled with different `-march` flags would be merged by the linker. Slowdown relative to a native build, graph-only:

| module | 1 thread, 320 atoms fp64 / fp32 | 16 threads, 1080 atoms fp64 / fp32 |
|---|---|---|
| base (SSE2) | 1.70x / 1.47x | 1.57x / 1.38x |
| v3 (AVX2+FMA) | 1.08x / 1.08x | 1.02x / 1.06x |
| v4 (AVX-512) | 1.03x / 1.09x | 1.02x / 1.02x |

v4 is at most ~4% faster than v3 on Ice Lake (v3 is ahead in the fp32 one-thread case); drop `_core_v4` if the wheel size matters. fp32 is 1.9x faster than fp64 at every size and thread count; the fp32 engine differs from fp64 by ~1e-7 eV/atom in energy and ~4e-6 eV/A in forces on OMAT-medium.

Next ideas (each estimated at a few percent): block several edges per node so the accumulator rows are loaded and stored once per block (the forward and sender loops are load/store bound, ~1 cycle per vector op); a cheaper spline evaluation (fewer bytes per column); a threaded native neighbour list; tune `schedule(dynamic, 16)` for small node counts.


## Neighbour list and the ASE path (2026-10-28, issue #12)
- The native neighbour list took ~17.5 ms for 896 atoms (Li bcc supercell, cutoff 6.5 A, one Ice Lake core; vesin 5.0 ms) and did not speed up with threads. A split of the call showed ~14 ms were converting the three result vectors (~260k ints) to Python lists and back to arrays; the search itself was a few ms. The binding now returns int32 NumPy arrays that own the vectors, the search uses half-cutoff bins (a cutoff-wide bin scanned ~6.5x more candidates than needed) and runs over fixed chunks of atoms in parallel (concatenated in order, so the edge order does not depend on the thread count): 3.5 ms (1 thread), 3.2 ms (4), 2.1 ms (16). vesin: 5.0-5.5 ms.
- `TurboMACECalculator` now computes the stress with the forces (one engine call per step under a barostat instead of two) and reuses the neighbour list under a changing cell (`SkinGraphBuilder`, `skin=0.5`).
- ASE NPT-like MD step (`ase.md.nptberendsen.NPTBerendsen`, SrTiO3 6x6x6 = 1080 atoms, MACE-OMAT-0 medium, A100, fp32, 600 K, 30 steps after 3 warm-up steps, median of one run; the "before" variant reproduces the old calculator: stress only when requested, a fresh list per call, but with the faster native list of this branch, so the true baseline was slower still):

| variant | ms per step | engine evaluations per step | neighbour-list builds |
|---|---|---|---|
| before #12: stress as a separate evaluation, fresh list | 36.3 | 3 | one per evaluation |
| stress with the forces, fresh list (`skin=0`) | 23.9 | 2 | 67 |
| stress with the forces, `skin=0.5`, native list | 14.2 | 2 | 3 |
| stress with the forces, `skin=0.5`, vesin | 13.9 | 2 | 3 |

  NPTBerendsen evaluates at two geometries per step (before and after the cell and position scaling); the stress at the first one used to be a third evaluation. Together with the list reuse this is 2.6x faster per step. Not measured: the Li-N-S MACE fine-tune and the LangevinBAOAB integrator of the issue (no model or script on hand), and 1000 K Li, where the list rebuilds every few steps.


## GPU neighbour list (A100-40GB, cutoff 6.5 A, wall clock with sync)

`turbomace.neighbors.cuda_neighbor_list` against `torch_sim.neighbors.alchemiops_nl_cell_list` (used as a black box). Edge sets are identical in every case (`bench/bench_neighbors.py`).

| system | edges | ours ms | alchemiops ms | speedup | CPU native ms |
|---|---:|---:|---:|---:|---:|
| Li bcc 128 | 7424 | 0.759 | 2.453 | 3.23x | 0.59 |
| Li bcc 1024 | 59390 | 0.769 | 2.461 | 3.20x | 3.97 |
| Li bcc 3456 | 200422 | 0.819 | 2.402 | 2.93x | 12.47 |
| Li bcc 16000 | 927868 | 1.310 | 2.587 | 1.97x | 69.53 |
| Cu fcc 1000, triclinic | 81954 | 0.764 | 2.694 | 3.53x | 5.24 |
| 8 x Li bcc 128, batched | 59384 | 0.856 | 2.471 | 2.89x | - |

End to end (1080 atoms SrTiO3, MACE-OMAT-0 medium, fp32): torch-sim step rebuilding every call 10.67 ms (default list), 10.29 ms (alchemiops), 8.27 ms (ours); list reused 5.51 ms. ASE evaluation with a fresh list: 13.38 ms native, 19.03 ms vesin, 9.51 ms cuda.

The first version (thread per atom) was only 1.04-1.2x alchemiops because ~1000 threads left the GPU idle; warp per atom fixed it. GPU time is about 0.4 ms per call (pair kernels 115 us, sort 49 us); the rest of the 0.75 ms is small torch launches and one sync. Compute-sanitizer (memcheck, racecheck, synccheck, initcheck): 0 errors.

## Materialised-weight conv kernels and the exact radial MLP on CUDA (#23, 2 November 2026)

A100 (bear-pg0102u10a, shared with other jobs on the second GPU), SrTiO3 1080 atoms (`bench/memory_breakdown.perovskite(6)`),
energy + forces + stress through `TurboMACE.compute`, median of 15 calls after 5 warm-up calls, three alternating runs
(`build/par_bench.py` in the worktree; not part of the suite).

- **Exact radial MLP on CUDA** (`radial="exact"`, and the over-budget fallback): `CRadial::forward` evaluates the radial
  MLP per edge in forward mode in r (a `[2E, w]` activation, values in the first E rows and d/dr in the last E, so one
  cuBLAS GEMM per layer carries both; bias, LayerNorm and activation in one warp-per-edge kernel; post tanh(x^2) and the
  output cutoff in the last kernel) and materialises `Wm`/`dWm` `[E, n_out]`. The conv reads them through `WSrc`
  (`dWm` adds dE/dr in the receiver pass, so no chain rule back through the MLP), `edge_sum` likewise. The plan keeps
  edge geometry graph-sized (`radial_exact` in the geometry check). Memory: 2 x E x n_out values per radial op (Wm,
  dWm) plus two activations, which are now evaluated in chunks of edges through one scratch shared by all radial ops
  (see "Exact radial memory" below; first version: two `[2E, max_width]` activations per op).
  OMAT-0 medium: fp64 spline 10.2 ms, exact 30.4 ms with the generic conv kernels, 19.9 ms with the `_wm` NVRTC kernels
  (2.0x the tables); fp32 7.2 / 23.0 / 13.5 ms (1.9x). The CPU's exact mode is about 20x its spline mode.
- **NVRTC conv kernels for materialised weights** (O1): `gen_recv_src`/`gen_fwd_kernel`/`gen_send_kernel` emit a `_wm`
  variant (no spline location; `w = Wm[e * ws + col]`; receiver pass adds `gWm` for edge_mlp weights or `gw * dWm`
  into dE/dr for the exact MLP). Built in its own module when a conv first needs it. `TM_JIT_WM=0` keeps the generic
  kernels for these convs (A/B). Synthetic attention models (`RealAgnosticAttResidualInteractionBlock` in both layers,
  max_ell 3, r_max 5, elements O/Ti/Sr), TM_JIT_WM=0 -> 1:

  | model | fp64 ms | fp32 ms |
  |---|---|---|
  | att 64x0e+64x1o | 24.1 -> 19.4 (1.24x) | 19.4 -> 15.5 (1.25x) |
  | att 128x0e+128x1o | 36.1 -> 29.0 (1.25x) | 29.5 -> 22.8 (1.30x) |
  | att 128x0e+128x1o, apply_cutoff=False | 36.2 -> 29.0 (1.25x) | 29.6 -> 23.0 (1.29x) |
  | OMAT-0 medium, radial="exact" | 30.5 -> 19.9 (1.53x) | 23.1 -> 13.5 (1.71x) |

  Smaller than the 1.9-2.3x of the spline JIT: the rest of an attention step (the edge MLP's GEMMs over E x K, its
  backward, the materialised E x K weights and gradients) is not touched. The spline path is unchanged (one unused
  kernel argument): see the before/after rows in the commit message.


  Before/after of the whole change (engine-parity build vs par-cuda build, same node, alternating, three runs each,
  median of the run medians; MACE-OFF23 on a 1536-atom water box `build/make_water.py`, the rest on SrTiO3 1080 atoms):

  | model | fp64 before -> after (ms) | fp32 before -> after (ms) |
  |---|---|---|
  | MACE-OMAT-0 medium (spline) | 10.25 -> 10.23 | 7.21 -> 7.25 |
  | MACE-OFF23 small (spline) | 5.52 -> 5.48 | 4.76 -> 4.77 |
  | MACE-OFF23 medium (spline) | 11.05 -> 10.68 | 7.46 -> 7.41 |
  | synthetic residual 128x0e+128x1o | 7.62 -> 7.62 | 5.62 -> 5.58 |
  | synthetic attention 128x0e+128x1o | 37.01 -> 28.96 | 29.06 -> 22.83 |

  The spline path is within noise (-3% to +0.6%); attention models gain 1.27x.

## Exact radial memory on CUDA (#23 review, 2 November 2026)

The first CUDA exact radial MLP kept two `[2E, max_width]` forward activations per radial op on top of Wm/dWm, none of
it in the tile planner: MACE-OMAT-0 medium on 1080 atoms of SrTiO3 (79,920 edges) had 5.74 GB of op workspaces in fp64
(71.8 KB per edge), so the over-budget fallback failed with out-of-memory inside `CRadial::forward` above about 10k atoms
per 80 GB. Now:

- The activations are evaluated in chunks of edges (offset views of sender/receiver/r and Wm/dWm, no kernel change)
  through one engine-level `rex_scratch` shared by all radial ops, capped at 1 GiB (`TM_REX_CHUNK` forces a chunk).
- Wm/dWm (graph-sized whatever the tiles) are in the tile planner (`rex_need`/`rex_held`), and compute throws
  `OutOfMemory` up front, naming spline_tol/spline_mem_budget, when they cannot fit.
- The CUDA fallback notice gives the per-edge memory of the radial function and says tiling cannot reduce it.

A100, OMAT-0 medium, SrTiO3 1080 atoms, energy + forces + stress, median of 15 calls after 3 warm-up calls, three
alternating runs each (`build/rexbench/` in the worktree):

| | fp32 ms | fp32 op workspaces + scratch | fp32 device used | fp64 ms | fp64 op workspaces + scratch | fp64 device used |
|---|---|---|---|---|---|---|
| before (per-op `[2E, mw]` x 2) | 14.13, 14.07, 14.11 | 2.87 GB | 3.62 GB | 20.00, 19.98, 19.96 | 5.74 GB | 6.59 GB |
| chunks, 1 GiB scratch (kept) | 13.64, 14.28, 14.30 | 1.18 + 1.07 GB | 3.00 GB | 20.42, 20.47, 20.45 | 2.37 + 1.07 GB | 4.28 GB |
| chunks, 256 MiB scratch | 15.04, 15.09, 15.07 | 1.18 + 0.28 GB | 2.20 GB | 21.85, 22.04, 22.32 | 2.37 + 0.28 GB | 3.49 GB |

The 1 GiB cap costs 1% (fp32) and 2% (fp64) at this size for a 2.4x smaller per-edge cost (fp64 71.8 -> 29.6 KB per
edge, fp32 35.9 -> 14.8 KB). Larger chunks were measured at 20,000/40,000/80,000 edges (fp64 21.0/20.2/20.0 ms): only
the scratch size matters. Per-edge cost now limits OMAT-0 medium on SrTiO3 (about 74 edges per atom) to roughly 60,000
atoms in fp32 and 30,000 in fp64 per 80 GB GPU. Only the exact radial path changes; spline models get `rex_need = 0`
(MACE-OFF23 cannot run on SrTiO3, so the A/B is OMAT only).

## CPU engine parity with CUDA (#23, 2026-11-02, A100 node bear-pg0102u10a, Ice Lake 8360Y, `_core_v4`)
Setup: MACE-OMAT-0 medium, SrTiO3 (`bench.memory_breakdown.perovskite`), graph cached, energy + forces + stress,
16 OpenMP threads pinned (`OMP_PROC_BIND=close OMP_PLACES=cores`, `taskset -c 16-31`: cores 0-15 of the shared job
were busy with other agents' tests), variants alternated in rounds, one process per run (`build/ab/abr.sh`,
`bench_cpu_ab.py`, git-ignored). The node was shared, so single runs swing by 10-30%; compare medians and minima.

**F8, lifetime-planned arena** (`Engine::plan`, `TM_PLAN=0` A/B, bit-identical on all 24 variants):
values (data + gradients) 172 -> 57 MB at 1080 atoms fp32, 344 -> 114 MB fp64, 797 -> 265 MB at 5000 atoms fp32
(3.0x); peak RSS 1797 -> 1683 MB (1080, fp32), 2885 -> 2680 MB (fp64), 2466 -> 1936 MB (5000, fp32).

Whole call, OMAT, 1080 atoms, 16 threads, median of 5 alternating runs (min of the per-run minima):
| variant | fp32 ms | fp64 ms |
|---|---|---|
| before #23 (A) | 79.0 (68.0) | 139.4 (122.3) |
| all on (arena, first-writer overwrite, leaves-inline symcon O6, since reverted) | 79.7 (68.1) | 131.6 (123.2) |
| `TM_PLAN=0` (no arena, no overwrite) | 80.1 (68.2) | 145.6 (126.2) |
| `TM_OVERWRITE=0` | 81.1 (69.1) | 132.8 (124.8) |
| `TM_SYMCON=0` (every monomial stored) | 79.1 (67.6) | 136.1 (122.6) |

**O6, symmetric contraction walk: tried, not kept.** Two variants, both bit-identical to the old walk on all 24
variants: (1) store only the monomials with children (leaves formed from their parent and used at once), pairs in
CSR per monomial, compile-time C = 128/64/32; (2) the same with blocks of 4 consecutive same-element nodes sharing
each coefficient-row load. `TM_PROFILE` symcon fwd + bwd ms per call (OMAT, two alternating runs each):
| | old (all monomials stored) | (1) leaves inline | (2) + 4-node blocks |
|---|---|---|---|
| fp32, 16 threads, 1080 atoms | 7.4 / 7.4 | 8.3 / 8.5 | 12.4 / 11.5 |
| fp64, 16 threads, 1080 atoms | 16.2 / 16.1 | 16.0 / 15.6 | 21.3 / 20.6 |
| fp32, 1 thread, 320 atoms | 25.7 / 24.6 | 28.0 / 28.9 | 29.8 / 30.1 |
| fp64, 1 thread, 320 atoms | 50.3 / 48.6 | 55.4 / 53.9 | 57.4 / 53.7 |
The stored monomial rows of one node already stay in L1/L2 on the CPU, so skipping the leaf stores saves little,
and the extra loop structure (per-monomial pair ranges, leaf temporaries) costs more; the per-element coefficient
table is reused from cache by consecutive species-sorted nodes, so node blocking only adds scratch traffic.

**O7, first-writer gradient overwrite: kept** (`Op::may_overwrite`, set by the planner for a gradient's first
writer: linear/elem_linear with every input block a path source (BLAS beta 0 on a block's first path), conv's
sender pass (dE/dH), symcon, act, add, node_div, energy; that gradient is then not zeroed; never with a halo;
`TM_OVERWRITE=0` A/B). Small but consistent: 1080 atoms 81.1 -> 79.7 ms fp32, 132.8 -> 131.6 ms fp64 (table
above); 5000 atoms, median of 3 (min): fp32 339.5 (298.0) -> 334.9 (285.1) ms, fp64 608.2 (536.4) -> 603.3 (535.6) ms.

Before/after #23 (final: arena + overwrite) on MACE-OFF23, periodic water box of 512 molecules (1536 atoms), 16
threads, median of 3 alternating runs (min): small fp32 27.4 (27.1) -> 26.3 (25.9) ms, small fp64 50.8 (49.6) ->
48.5 (48.3) ms, medium fp32 84.6 (84.1) -> 84.1 (83.3) ms, medium fp64 151.0 (150.0) -> 152.5 (152.2) ms (+1%,
inside the 3% gate). Peak RSS 603 -> 567, 782 -> 620, 761 -> 649, 1085 -> 827 MB; value memory 2.5x lower
(e.g. medium fp64 386 -> 159 MB).

## Kernel optimisation: residual (#23 follow-up, November 2026)

Standard MACE (RealAgnosticResidualInteractionBlock after a RealAgnosticInteractionBlock, Bessel basis, linear
readouts): MACE-OMAT-0 medium, MACE-MP-0 medium, MACE-OFF23 small/medium. A100 node bear-pg0102u30a, Ice Lake
8360Y; timings through `opt_bench.sh` (GPU 1, cores 16-31, 16 OpenMP threads), complete call (energy + forces +
stress), each case in a fresh process per round, rounds alternating with the frozen `opt-base` build, 15 (CPU) or
30 (CUDA, event-timed) steady-state calls per round. CPU timings taken before the `opt_bench.sh` pinning fix (one
core) were redone.

**Profile.** CPU (OMAT-0 medium, SrTiO3 1080 atoms, 79920 edges, `TM_PROFILE=1`): the conv is ~78% of the call
(backward 58%: receiver pass with dE/dY, dE/dr and dE/dweights, then the sender pass for dE/dH; forward 20%),
symcon 10%, linear 6%, elem_linear 2%, ZBL 3%; the same split on MACE-OFF23 medium (water, 1536 atoms). CUDA
(same system, fp32, 4.1 ms per call; shares of the profiled op sum): conv backward 41% (receiver pass 22%, sender
pass 18%), conv forward 17%, linear + elem_linear 26% (about 70 small cuBLAS calls), symcon 4%, the final
force/virial reduction 3%; fp64 and the larger MACE-OFF23 / MP-0 cases have the same order.

**C1, fused conv sender pass on the CPU (`TM_CONV_FUSE`, kept).** When every edge e = s->n has a reverse edge
n->s with exactly the negated vector (full neighbour list; checked per graph, the map `rev` is rebuilt only when
it no longer validates) and the radial weights do not depend on the direction (radial functions; checked on one
edge per ordered species pair, so ordered element-pair tables fall back), the receiver pass of node n also forms
dE/dH[n] through the reverse edges of its incoming edges, reusing the weights it has just evaluated. The separate
sender pass and its second spline evaluation per edge go. Only the summation order changes (fp64 agrees to 1e-11
relative, fp32 to 2e-5; an asymmetric list runs the old sender pass, bit identical). Medians of 3 rounds:
| ms per call (16 threads) | opt-base | fused | not fused (`TM_CONV_FUSE=0`) |
|---|---|---|---|
| OMAT-0 medium SrTiO3 1080 fp32 | 80.2 / 79.8 / 80.8 | 78.3 / 78.0 / 72.2 | 82.1 / 81.2 / 82.2 |
| OMAT-0 medium SrTiO3 1080 fp64 | 125.6 / 134.5 / 127.3 | 121.0 / 123.0 / 121.3 | 129.5 / 125.9 / 126.3 |
| MACE-OFF23 medium water 1536 fp32 | 84.5 / 84.4 / 85.8 | 82.8 / 82.8 / 83.2 | |
| MACE-MP-0 medium SrTiO3 1080 fp64 | 171.5 (min 146.8) | 157.4 (min 144.0) | |
(the OMAT fp32 rows are bimodal run to run: per-call minima 69-72 ms in every column.) Final HEAD vs opt-base: see "Complete call" below.

**C2, edge-blocked CPU conv forward (`TM_FWD_EB`, reverted).** The forward loop over a node's incoming edges ran
over blocks of 2-4 edges, accumulating each output row once per block with explicit SIMD multiply-adds over
pointer arrays. It looked faster when measured on one core (the pinning bug: OMAT fp32 896 -> 867 ms), but with 16
threads it is slower: OMAT-0 fp32 EB=2 80.8 vs EB=1 78.3 / 78.0 ms (fused), 83.9-85.1 vs 81.2-82.2 ms (not
fused); MACE-OFF23 medium fp32 84.6-84.7 vs 82.8-83.2 ms. With 16 threads the per-node accumulator rows stay in L1
anyway and the gather of several edges' rows adds pressure; the code was removed.

**G1, grouped small-GEMM kernel on CUDA (`TM_GLINEAR`, reverted).** One hand-written kernel per linear/elem_linear
for all its irreps paths (64x64 to 128x64 tiles, fp32 and fp64) instead of a cuBLAS call per path. Micro-benchmark
(4 paths of a 128-channel l<=3 linear): cuBLAS 72 / 70 us (fp32 / fp64) at 1080 atoms vs 69-81 / 116-145 us; 301 /
400 us vs 448-538 / 716-958 us at 8640 atoms. In the engine, OMAT-0 1080 fp32 4.14 -> 4.38 ms. The launch overhead
it removes is already hidden by CUDA graphs / stream queueing at these sizes; cuBLAS tiles are much better.

**G2, fused conv sender pass on CUDA (`TM_CONV_FUSE=1`, kept as opt-in only).** The NVRTC receiver kernel also
accumulates dE/dH[n] through the reverse edges (same weights, harmonics of the reverse edge), and the sender
kernel is skipped; the symmetry of the list is checked on the device once per graph epoch (`symf`) and an
asymmetric graph runs the sender kernel (bit identical). Untiled plans only. With two channels per receiver
thread (C = 128: OMAT-0, MP-0, OFF23 medium) the extra accumulators and registers make the receiver pass slower
than the two passes together: OMAT-0 1080 fp32 4.14 -> 4.52 ms, fp64 7.19 -> 7.30-7.88 ms, 8640 atoms fp32 21.8
-> 27.3 ms. With three channels per thread (C = 96, MACE-OFF23 small) a first run looked faster (8.97 -> 8.64 ms
fp32, 12288 atoms of water), so it was briefly the default there; the final alternating runs against opt-base
(build/res/ab8_cuda.txt, ab3_cuda.txt; rounds are bimodal by about 0.35 ms between processes) do not support it:
fp32 opt-base 8.28 / 8.28 / 9.01 ms, fused 8.63 / 9.33 / 8.63, not fused 8.97 / 8.97 / 9.00; fp64 (5184 atoms)
opt-base 7.16-7.20, fused 7.67 / 8.27 / 8.30. It is now off by default (the fused receiver code is not compiled; the generated sender kernel still carries an unused `skip` parameter and a one-line early-out check, and the receiver launch passes 19 arguments, so the kernel source is NOT identical to opt-base; no timing effect was measurable: OMAT-0 fp32 4.167 vs 4.160 ms, fp64 7.192 vs 7.184 ms);
`TM_CONV_FUSE=1` turns it on. Final CUDA defaults vs opt-base (same code paths; medians of 3 rounds of 30
event-timed calls): OMAT-0 1080 fp32 4.148 / 4.156 ms, fp64 7.194 / 7.184; OFF23 medium water 5184 fp32 10.771 /
10.767; MP-0 medium SrTiO3 5000 fp32 11.893 / 11.866: unchanged.

**C3, conv node-loop chunk size (`TM_CONV_CHUNK`, kept, default 4).** The three CPU conv node loops used
`schedule(dynamic, 16)`; at 1080 atoms and 16 threads that is about 4 chunks per thread, so the threads finish
unevenly. `TM_CONV_CHUNK=<n>` sets the chunk; the default is now 4. A/B (build/res/ab9_pf.txt, 3 rounds, all with
the C4 prefetch on, so chunk 16 vs 4 isolates the chunk): OMAT-0 1080 fp32 83.8 -> 78.1 ms, fp64 128.1 -> 120.6 ms,
MACE-OFF23 medium water 1536 fp32 89.6 -> 87.5 ms; chunk 2 (fp32 OMAT) 77.0 ms, within noise of 4. More nodes per
thread (larger systems) make the chunk matter less; 4 nodes still amortise the scheduling cost (a node is ~74
edges of several microseconds each).

**C4, software prefetch of the next edge's operands (`TM_CONV_PF`, reverted).** In the three conv edge loops,
prefetch hints for edge e+1's spline table row (4 x ncol coefficients) and the gathered node rows (H[s] in the
forward and receiver pass, dE/dout rows in the sender / fused pass), issued while edge e computes. With both
(TM_CONV_PF=3) it is clearly slower: OMAT-0 1080 fp32 78.1 vs 72.1 ms without, fp64 120.6 vs 115.4 ms, MACE-OFF23
medium 87.5 vs 80.6 ms, MP-0 fp64 162.0 vs 153.5 ms (the hardware prefetchers already stream each contiguous
row once its first lines miss; ~300 extra hint instructions per edge and the earlier evictions cost more).
The split variants (spline row only, node rows only) were built but could not be measured before the deadline
(the shared timing lock was queued for over an hour); the code was removed. If retried: prefetch only the spline
row, and two or more edges ahead.

**Complete call vs opt-base (CPU, 16 threads, fused sender pass + chunk 4, no prefetch; ab9).** OMAT-0 medium
SrTiO3 1080 atoms fp32 80.0 -> 72.1 ms (-10%), fp64 130.2 -> 115.4 ms (-11%); MACE-OFF23 medium water 1536 fp32
84.8 -> 80.6 ms (-5%); MP-0 medium SrTiO3 1080 fp64 171.5 (earlier run) -> 153.5 ms.

**Correctness.** `tests/test_conv_fuse.py` (CPU fp64/fp32 fused vs not fused on residual, plain_first, agnostic,
three_layers, agnesi_zbl, density; asymmetric fallback bit identical; CUDA forced on, with graph replay, with
three channels per thread, asymmetric fallback). Full CPU suite; CUDA test_cuda, test_cuda_memory,
test_cuda_tiling, test_q1_parity, also with `TM_JIT=0 TM_GRAPH=0` and with `TM_CONV_FUSE=1`; compute-sanitizer
racecheck (fp32 corr4, fp64 corr4, fp64 att, fp64 residual, `TM_JIT=0` fp64 corr4) and memcheck with the fused
kernel forced on: no hazards. Final code (CPU chunk 4, CUDA fusion opt-in): full CPU suite 1497 passed; CUDA test_conv_fuse,
test_cuda, test_cuda_memory, test_cuda_tiling 41 passed, the same with `TM_JIT=0 TM_GRAPH=0` (test_cuda,
test_conv_fuse) 15 passed, test_q1_parity CUDA 30 passed; racecheck with `TM_CONV_FUSE=1` on att (JIT and
`TM_JIT=0`), residual and corr4 (each test covers fp64 against the CPU and fp32 against mace-torch): no hazards.

**Not done / for others.** The CUDA conv backward receiver pass (22%) is the largest single item; the fused
variant shows that registers, not memory traffic, limit it at C = 128, so a per-edge dE/dH buffer (written by the
receiver pass, summed per sender) remains the better route for two channels per thread. CPU spline evaluation
(~20% of the conv) is shared with the radial owner's table layout; ZBL (3% of the CPU call on OMAT) belongs to
pairrep; symcon (10%) to corr.

**Review fixes (#23, 3 November).** (1) CPU fused conv pass: the symmetry of the weights is now decided from the radial structure (`RadialFn::direction_symmetric()`, false for pair-dependent groups), not from sampled edges (skin edges gave zero weights both ways and passed wrongly; forces off by up to 12.9 eV/A); test `test_cpu_fused_sender_skin_pair_dependent` fails on the old code. (2) A failed reverse map (asymmetric list, e.g. LAMMPS ghost domains) is now cached via the first edge without a unique reverse (`bad_e`), re-checked in O(degree) per call, instead of an O(E*degree) rebuild per call (reviewer: +1.6% on an asymmetric list). (3) Executable bit of the LAMMPS scripts restored. (4) The "kernel source unchanged" claim above corrected. The reviewer's re-measurement confirms both kept CPU optimisations (OMAT fp32 -9.3%, fp64 -12.5%, OFF23 medium -5.8%; CUDA unchanged), so nothing is reverted.
## Kernel optimisation: density (#23 follow-up, November 2026)

Density-normalised MACE (MPA-0 style: `RealAgnosticDensityInteractionBlock` first, then
`RealAgnosticDensityResidualInteractionBlock`). The block adds two ops per layer to the residual program:
`edge_sum` (rho[n] = sum over the node's edges of the radial table's density column, tanh(MLP(r)^2)) and
`node_div` (the message after the `msg` linear divided by a rho + b, per node); the first, non-residual block also
has a per-element skip `elem_linear` on the full message. A100 node (job 60537418, GPU 1 and cores 16-31 held
by the bench lock), SrTiO3 `bench.memory_breakdown.perovskite`, energy + forces + stress through the engine-owned
graph (`prepare_graph` + `compute_torch` on CUDA, `compute` on CPU), CUDA 1080 atoms (event timed), CPU 625 atoms
with 16 pinned threads. Real model: MACE-MPA-0 medium (`mace_mp(model="medium-mpa-0")`, exported here; Agnesi
transform and ZBL, 89 elements, 128x0e+128x1o, max_ell 3, message 16 x 128 = 2048 values per node).

**MPA-0 accuracy** (new `tests/test_mace_mpa.py`, slow, `TM_MPA0_MODEL`; 135 atoms): CPU and CUDA fp64 1.3e-10
eV/atom and 1.4e-7 eV/A against mace-torch; CPU fp32 2.8e-7 eV/atom and 3.0e-6 eV/A, CUDA fp32 4.2e-8 and 2.4e-6.

**Profile before** (`TM_PROFILE`, ms per call, median of 10 calls):

| | CUDA fp64 | CUDA fp32 | CPU fp64 | CPU fp32 |
|---|---|---|---|---|
| whole call (profiled) | 7.87 | 4.76 | 101 | 55.3 |
| conv fwd + bwd | 5.48 | 2.51 | 67.4 | 37.0 |
| linear + elem_linear | 1.03 | 1.12 | 16.1 | 6.7 |
| symcon | 0.30 | 0.19 | 9.9 | 5.0 |
| node_div fwd / bwd | 0.053 / 0.096 | 0.038 / 0.067 | 0.375 / 0.441 | 0.141 / 0.324 |
| edge_sum fwd / bwd | 0.029 / 0.031 | 0.029 / 0.031 | 0.146 / 0.166 | 0.133 / 0.158 |
| zbl fwd / bwd | 0.024 / 0.026 | 0.024 / 0.026 | 0.689 / 0.733 | 0.695 / 0.738 |

The density ops are 2.7% (fp64) and 3.5% (fp32) of the CUDA call and about 1.1-1.4% on the CPU. Against a
residual model of the same size (synthetic 128x0e+128x1o, max_ell 3, r_max 6, O/Ti/Sr), the density model costs
CUDA fp64 7.55 vs 7.06 ms: +0.21 ms node_div/edge_sum and +0.22 ms the first plain block's skip `elem_linear`
(0.30 ms fwd + bwd vs 0.08 for the residual model's, 12 per-element GEMMs over the 2048-wide message; owned by the
linear agent, see the proposals). On CUDA node_div was already close to the A100's bandwidth in fp64 (forward 35 MB
per layer in 26 us, 1.35 TB/s; backward 53 MB in 48 us), less so in fp32 (0.8-0.9 TB/s).

**Kept, `TM_NODE_DIV` (0: previous kernels, 1: CUDA vector kernels only, unset/2: the default):**
- CUDA: `k_node_div_v` / `k_node_div_bwd_v`: the irreps-block table as a kernel argument (no int64 loads per block),
  16-byte vectors (float4 / double2) when every block offset and width is a multiple of the vector width and the
  buffers are aligned (the arena aligns to 64 elements); otherwise the old kernels.
- CUDA: rho's `edge_sum` fused into `node_div` when rho has no other reader and the plan is untiled: the backward
  (dE/dr[e] += dE/drho[n] d(col)/dr, the same value and arithmetic as `k_edge_sum`'s backward, so bit-identical to
  `TM_NODE_DIV=1`) always, the forward also without checkpointing (warp 0 of the node's block sums its edges with
  `k_edge_sum`'s lane stride and shuffle tree, writes rho and broadcasts 1/(a rho + b)); `edge_sum` then launches
  nothing (`bwd_done` flag per call; the decision is re-made each call, so tiling or checkpointing switch it off).
- CPU: one parallel region over the nodes doing every irreps block (was one per block plus a serial dE/drho pass and
  a g.N scratch vector per call), and the dE/drho dot product with 8 interleaved partial sums (was a sequential,
  latency-bound sum; the order changes, so forces agree with `TM_NODE_DIV=0` to rounding, energies bit for bit).
- CPU: `edge_sum` keeps d(column)/dr per edge from its forward (the table row is located once; `R->eval` returns
  value and derivative together) and the backward is a streaming pass over the edges (only when the backward sees
  the same rows; `TM_NODE_DIV=0` evaluates the table again). Bit-identical. MPA-0 625 atoms, 16 threads (median of
  2 alternating runs x 15 calls): edge_sum fwd + bwd 0.308 -> 0.200 ms fp64, 0.296 -> 0.180 ms fp32 (forward
  +0.035 ms for the extra store, backward 0.16 -> 0.02 ms).

Per-op (`TM_PROFILE`, MPA-0, median of 2 alternating runs x 15 calls, ms per call):

| | base | TM_NODE_DIV=0 | default |
|---|---|---|---|
| CUDA fp64 node_div fwd / bwd / edge_sum bwd | 0.053 / 0.096 / 0.031 | 0.053 / 0.096 / 0.031 | 0.046 / 0.086 / 0.006 (empty) |
| CUDA fp32 | 0.039 / 0.067 / 0.031 | 0.039 / 0.067 / 0.031 | 0.030 / 0.050 / 0.006 (empty) |
| CPU fp64 node_div fwd / bwd | 0.297 / 0.354 | 0.323 / 0.370 | 0.263 / 0.294 |
| CPU fp32 | 0.129 / 0.322 | 0.127 / 0.335 | 0.101 / 0.144 |

Whole call (MPA-0, median of 3 alternating rounds of 20 calls each after 5 warm-up calls; per-round medians in
brackets; base = the frozen `opt-base` build):

| | base | TM_NODE_DIV=0 | =1 | default (bwd fusion only) |
|---|---|---|---|---|
| CUDA fp64 | 7.256 [7.28 7.26 7.25] | 7.258 | 7.218 [7.24 7.21 7.22] | 7.214 [6.96 7.24 7.21] |
| CUDA fp32 | 4.193 [4.19 4.19 4.19] | 4.188 | 4.160 [4.17 4.16 4.16] | 4.134 [4.15 4.13 4.13] |
| CPU fp64 (625 atoms) | 98.84 [98.84 93.07 99.08] | 98.05 | - | 97.19 [97.62 96.66 97.19] |
| CPU fp32 | 54.06 [53.95 54.06 54.09] | 54.18 | - | 54.00 [54.00 53.79 54.30] |

CUDA: -0.6% fp64, -1.4% fp32 on the whole call, consistent in every round; CPU fp64 -0.9%, fp32 within noise
(op level 0.2 ms faster). Synthetic models on the CPU (625 atoms, 16 threads, 5 alternating rounds of 20 calls,
3 November 09:00, base vs default): density (128x0e+128x1o, max_ell 3) fp32 51.28 vs 51.40 ms, fp64 89.45 vs 89.37
(no change beyond noise); NonLinear block (`node_div` without the density `edge_sum` cache path) fp32 57.22 vs 56.33
ms (-1.6%), fp64 99.60 vs 97.58 (-2.0%, base noisier). CUDA synthetic (3 rounds): density fp64 6.98 -> 6.94, fp32
4.04 -> 3.98 ms; no_apply_cutoff fp32 3.80 -> 3.74; NonLinear fp64 7.68 -> 7.63, fp32 4.56 -> 4.50. Only density and NonLinear blocks have `node_div`/`edge_sum`, so OMAT-0, MACE-OFF23 and
every other architecture run unchanged code.

**Not done, proposals for ops other agents own** (MPA-0 CUDA fp64 at 1080 atoms unless noted):
- First plain density block's skip `elem_linear` (residual/linear owner): 12 per-element GEMMs over the 2048-wide
  message, 0.30 ms fwd + bwd against 0.08 ms for the residual model's skip of the same size, i.e. +0.22 ms, about
  3% of the call and as much as all the density ops together. A grouped (batched) GEMM over the elements, or
  one GEMM over a species-sorted concatenation with per-element weight offsets, would remove most of the launch
  and small-M overhead.
- Fold `node_div`'s scale 1/(a rho + b) into its consumer: a per-node row scale applied when the symmetric
  contraction (corr owner) loads A, and its dE/drho dot product into the symmetric contraction's backward,
  removing one read + write of the 2048-wide message per layer (node_div fwd + bwd now 0.13 ms fp64, 0.08 fp32).
- `edge_sum`'s forward inside the conv's receiver pass (residual owner): the conv already locates every edge's
  spline row; adding the density column to the per-receiver sum would drop `edge_sum` entirely (now fused into
  `node_div` on CUDA, so the remaining cost is the second table lookup, about 0.02 ms per layer).
- ZBL (pairrep owner) is 1.4 ms fwd + bwd on the CPU (fp64 and fp32 alike, 1.4% of fp64 and 2.6% of fp32 at 625
  atoms), 20x its CUDA time relative to the call: worth a look at its CPU loop (vectorisation, float path in fp32).

**Metal ideas (not built here):** port `k_node_div_v` (float4 loads, the irreps block table as a constant
argument) and the fused `edge_sum` backward/forward into `node_div` to the MSL kernels; on Metal the separate
`edge_sum` dispatches cost a launch each, so the fusion should matter more there than on CUDA.
## Kernel optimisation: pairrep (#23 follow-up, November 2026)

Scope: element-pair-dependent radials (Agnesi and Soft distance transforms, NonLinear blocks with pair inputs; MACE-OMAT-0
and MPA-0 use Agnesi + ZBL) and the ZBL pair repulsion. A100 node bear-pg0102u30a, 16 pinned OpenMP threads (affinity
checked in every timed process), GPU 1 reserved for timings. "Before" is `opt-base` (kernel-opt). Synthetic models
(`build/pr/mkmodels.py`, not committed): 8 elements (H C N O F P S Cl), 128x0e+128x1o, l_max 3, r_max 5.5, 2 layers,
correlation 3, radial MLP [64,64,64], `pair_repulsion=True`: `agnesi8` (Agnesi), `soft8` (Soft), `nlsoft8` (Soft +
`RealAgnosticResidualNonLinearInteractionBlock`, ordered pair tables). Structures: SrTiO3 n^3 supercells, `mix8`
((Sr,Ba,Ca)(Ti,Zr,Hf,Nb)O3, 8 elements), `org8` (random fcc packing of the 8 elements, nearest neighbour 2.4 A).

**Profile (TM_PROFILE=1, per call, energy + forces + stress).** The pair-specific ops are small; the pair tables
matter through the conv's spline lookups. OMAT-0 medium SrTiO3 1080 atoms (79920 edges): CUDA fp64 11.0 ms (conv
fwd/bwd/recv/send 86%, zbl fwd+bwd 0.05 ms = 0.4%, radial 0.006 ms); CUDA fp32 6.1 ms (conv 70%, linear 13%, zbl 0.8%);
CPU fp32 76 ms (bwd conv 56%, fwd conv 20%, symcon 11%, zbl 0.2 ms = 0.3%). `agnesi8` org8: CUDA fp32 864 atoms
5.8 ms (conv 75%, zbl 0.4%), CPU fp32 256 atoms 21 ms (conv 74%, zbl 0.1%).

**P1, per-pair spline grids: kept** (`TM_PAIR_GRID=0` A/B; CPU and CUDA; Metal keeps the shared grid). Before, all
pair tables shared one grid of 32 segments whose interval count per segment was the maximum over all pairs: the
Agnesi/Soft transforms move the steep short-range part of each pair to that pair's own r0, so every table carried
every pair's fine region. Now each table has its own grid of 128 segments (`TM_PAIR_SEGS`), each segment the
smallest of {power of two, 5/8, 3/4, 7/8 of it} (`TM_GRID_STEPS=0`: powers of two only) that meets `spline_tol` at the
same sampled points. `RadialOp::pseg_*` hold the layout; CUDA's `DSpline::locate` reads one 16-byte record
{inv_h, start, n} per (ordered element pair, segment) (`pseg_rec`), which also removes the dependent `pair_table`
load. Table memory and load + first call (CPU fp64, `TM_DEBUG=1`, MiB, shared -> per-pair):

| model / structure | tables | rows per table (mean) | memory | load + first call |
|---|---|---|---|---|
| OMAT-0 medium / SrTiO3 | 6 | 5304 -> 1413 | 1742 -> 464 | 8.9 -> 3.5 s |
| OMAT-0 medium / mix8, 7 elements (2x2x2 cell) | 28 | 5304 -> 1334 | 8131 -> 2045 | 33.7 -> 8.1 s |
| agnesi8 / org8 | 36 | 936 -> 594 | 1843 -> 1169 | 17.7 -> 4.3 s |
| soft8 / org8 | 36 | 2616 -> 838 | 5150 -> 1649 | 39.0 -> 6.2 s |
| nlsoft8 / org8 | 64 | 2808 -> 918 | 9839 -> 3217 | 110 -> 17.8 s |
| MACE-MPA-0 medium / SrTiO3 | 6 | 2248 -> 1143 | 738 -> 376 | 13.3 -> 14.2 s* |
| MACE-MPA-0 medium / mix8 | 36 | 2248 -> 1070 | 4431 -> 2109 | 77 -> 81 s* |

(*) MPA-0 (`mace_mp(model="medium-mpa-0")`, Agnesi + ZBL, exported to `build/pr/models/mpa0.tmace`) load times were taken on the shared development cores (opt_run.sh) while other agents ran and are dominated by the 89-element model load, not the tables; the memory figures are exact. MPA-0 with 8 elements fits the CPU budget in fp32 (1054 MiB; before 2215 MiB fell back to the exact MLP); in fp64 it needs P3 below. fp32 halves each. The OMAT mix8 row has only 7 distinct elements (the 2x2x2 cell); with all 8 (4x4x4 cell) per-pair grids need 2621 MiB in fp64 (36 tables), still over the CPU budget until P3, and fit the CUDA budget in both precisions. Segment count (OMAT SrTiO3 / soft8, MiB):
32 segments 617 / 1752, 64: 520 / 1661, 128: 464 / 1649, 256: 478 / 1847 (128 kept). The sampled error stays at
the 1e-7 target; energies move by the interpolation error (OMAT SrTiO3 1080 atoms CPU fp32 2.4e-5 eV total).

**Correction after an independent re-measurement (alternating rounds, pooled medians, n=30-90): the speed claims in the table below do not hold.** CPU fp64 OMAT 320: base 51.5, new 51.1, off 52.1 ms (-0.9%; the 57.0 base below was an outlier, off = 49.4 there already). CPU fp32 OMAT 1080: 73.3 / 70.8 / 73.1 (-3.4%, small real gain). CPU fp32 agnesi8 256: 20.51 -> 20.15 (-1.8%). CUDA: OMAT fp64 9.33/8.80/8.76, OMAT fp32 6.19/6.19/6.28, agnesi8 fp32 5.61/5.69/5.66: no gain. OFF23 medium unchanged (CPU +0.7%, CUDA +0.3%). P1 is kept for memory (tables 1.7-3.8x smaller) and load time (40 s -> 5.7 s on mix8, no exact-MLP fallback), not for speed; the ZBL early return is not visible in a full call.

Timings below (superseded where they conflict with the above), median of 3 alternating rounds, each a process median of 3x10-15 calls (ms; base = opt-base, "off" =
this branch with `TM_PAIR_GRID=0 TM_ZBL_SKIP=0`, "on" = default):

| case | base | off | on |
|---|---|---|---|
| OMAT SrTiO3 320, CPU fp64 | 57.03 | 49.44 | 48.43 (-15.1%) |
| OMAT SrTiO3 1080, CPU fp32 | 69.83 | 69.41 | 67.23 (-3.7%) |
| OMAT SrTiO3 1080, CUDA fp64 | 8.61 | 8.68 | 8.69 (+0.8%) |
| OMAT SrTiO3 1080, CUDA fp32 | 6.15 | 5.84 | 5.85 (-4.9%, noise: off equals base code) |
| soft8 org8 864, CUDA fp32 (09:50 build, off adds `TM_PAIR_DEDUP=0`) | 5.88 | 5.67 | 5.59 (-1.4% vs off; load 53 -> 12 s) |
| agnesi8 org8 256, CPU fp32 | 22.04 | 21.94 | 21.46 (-2.2% vs off; load 16.4 -> 4.4 s) |
| agnesi8 org8 864, CUDA fp64 | 8.74 | 8.33 | 8.41 (+1.0% vs off, inside the 8.33-8.74 spread) |
| OFF23 medium org8 864, CUDA fp64 (no pair tables) | 6.19 | 5.82 | 5.82 (on = off) |
| OFF23 medium org8 256, CPU fp32 (no pair tables) | 24.12 | 17.69 | 17.48 (on = off) |

The OFF23 rows use no pair table and no ZBL, so on = off as expected; their base column differs by run-to-run noise
between processes (base rounds 5.79-6.30 ms on CUDA, 18.2-24.5 ms on CPU), the same spread that makes the OMAT CUDA
base column 5% slower than off although the code is the same. Read the on/off columns for the effect of the switches.

**P2, ZBL early return beyond the covalent radii: kept** (`TM_ZBL_SKIP=0` A/B, CPU and CUDA, bit-identical, tested
in `tests/test_pair_grid.py`): the polynomial envelope is exactly zero beyond radii[s] + radii[r], so the four
exponentials are skipped there. On the CPU the per-pair screening length is precomputed and the node loops use a
dynamic schedule (nodes are species-sorted, so short-range pairs cluster). zbl is 0.1-0.8% of a call, so the gain is
inside the noise of a full call; the per-op TM_PROFILE comparison could not run before the job deadline (the timing lock was shared by nine agents).

**P3, shared tables for pairs with equal covalent-radius sums: kept** (`TM_PAIR_DEDUP=0` A/B; host-side in
`RadialOp::prepare_tables`, so CPU, CUDA and (untested here) Metal all use it). Without pair inputs the radial MLP sees an
element pair only through the Agnesi/Soft transform, which depends on radii[s] + radii[t]; pairs with the same sum get
bit-identical tables, now built once. ASE's covalent radii are rounded to 0.01 A, so coincidences are common: Zr and
Hf (1.75 A) collapse 9 of 36 tables, and among H C N O F P S Cl four pairs coincide in floating point
(H-Cl = C-F, C-O = N-N, C-Cl = N-P, N-Cl = O-P). Table memory (CPU fp64,
per-pair grids, MiB, DEDUP=0 -> 1): OMAT-0 medium mix8 with all 8 elements (4x4x4 cell) 36 -> 27 tables, 2621 -> 1979
(now inside the 2 GiB CPU budget); MPA-0 medium mix8 36 -> 27, 2109 -> 1593 (inside the budget); agnesi8 / soft8 org8
36 -> 32, 1169 -> 1038 / 1649 -> 1470; OMAT and MPA-0 SrTiO3 unchanged (6, no equal sums); nlsoft8 unchanged (pair
inputs: never shared). Results bit-identical (`tests/test_pair_grid.py::test_pairs_with_equal_radii_share_a_table`,
O/Zr/Hf, Agnesi and Soft, CPU and CUDA, fp64 and fp32). Timings: see the A/B table below (OMAT mix8 rows).

Tests: 04:29 build (P1, P2): full CPU suite 1506 passed / 95 skipped; CUDA suite 80 passed; compute-sanitizer racecheck
0 hazards on corr4, att, agnesi_zbl, soft_transform and nonlinear_mixed with TM_JIT=1 and 0. 08:50 build (P3, host-only):
full CPU suite 1510 passed / 95 skipped; `tests/test_pair_grid.py` 32 passed (CPU + CUDA); `test_cuda.py`,
`test_cuda_memory.py`, `test_cuda_tiling.py` 38 passed; `TM_JIT=0 TM_GRAPH=0` pair grid + q1 parity for
agnesi/soft/nonlinear/zbl 20 passed.


Not measured before the deadline (queued behind the shared timing lock, stopped at 10:56): OMAT-0 mix8 CUDA fp32 and
CPU fp32 with all 8 elements (where P3 moves fp64 inside the CPU budget), MPA-0 timings, nlsoft8, soft8 CPU fp64, the
per-op zbl profile. Scripts: `build/pr/queue9.sh` (not committed, `build/` is ignored).
## Kernel optimisation: nonlinear (#23 follow-up, November 2026)

Architecture: `RealAgnosticResidualNonLinearInteractionBlock` (test variants `nonlinear`, `nonlinear_mixed`).
Benchmark models (`build/nl/gen.py` in the `opt-nonlinear` worktree, not committed to the main tree): hidden
128x0e+128x1o, max_ell 3, r_max 5.5, correlation 3, 3 elements, 2 interactions; `nl` = NonLinear blocks in both
layers, `nlm` = NonLinear first layer + Residual second (Soft transform, NonLinearBias readout), `res` = the
same with Residual blocks (reference). SrTiO3 perovskite, 5000 atoms on CUDA (A100, GPU 1), 1080 atoms on the CPU
(16 threads, cores 16-31), energy + forces + stress.

**What the block adds.** Relative to the Residual block the NonLinear block evaluates
`gate(linear_1(conv) / (beta rho + alpha) + linear_res(up))` with `rho = edge_sum(R)`: ops `edge_sum`,
`node_div`, `add`, `gate`, and a `linear_res` from the hidden features to the gate's input irreps. The gate input
is wide: 512x0e (128 scalars + 384 gates) + 128x1o + 128x2e + 128x3o = 2432 numbers per node, so `linear_1` and
`linear_res` write ~4x more than the Residual block's `linear_1`, and the chain node_div -> add -> gate wrote and
read three full 2432-wide node values in the forward pass and three gradients in the backward pass.

Profile before (`TM_PROFILE=1`, per call, both layers summed; wall medians nl / res):
| | CUDA fp64 | CUDA fp32 | CPU fp64 | CPU fp32 |
|---|---|---|---|---|
| wall nl / nlm / res (ms) | 25.3 / 23.3 / 20.2 | 15.4 / 13.2 / 12.0 | 134.8 / 125.2 / 110.1 | 72.2 / 67.2 / 59.6 |
| node_div + add + gate fwd (ms) | 0.90 | 0.56 | | 2.35 |
| node_div + add + gate bwd (ms) | 1.74 (add incl. other adds) | 1.09 | | 2.31 |
| edge_sum fwd + bwd (ms) | 0.06 | 0.07 | | 0.33 |
| after N1: nl_gate fwd / bwd (ms) | 0.29 / 0.43 | 0.22 / 0.30 | 1.32 / 2.72 | 0.48 / 1.08 |
The rest of the extra time over `res` is in GEMMs (`linear_res` and the 4x wider `linear_1`, owned by the
residual agent) and the slightly wider layer-0 conv output.

**N1, `nl_gate` fusion: kept** (`TM_NL_FUSE=0` A/B, read at load). The native `tmace::fuse_nl_gate` in
`tmace_reader.cpp` (also used by `model.fuse_nl_gate`) rewrites `gate(node_div(m1, rho) + res)` into one `nl_gate(m1, rho, res)` op that forms
`x = m1 / (a rho + b) + res` per node inside the gate kernel (forward and backward; the backward recomputes x
and reduces dE/drho per node in a fixed order, deterministic). When `res` comes from a linear whose only consumer is
the add and which leaves gate input blocks without a path (layer 0: `linear_res` from 128x0e reaches only the
512 scalars; layer 1 only 0e and 1o), that linear is narrowed to the blocks it writes (`res_blocks`), so the
zero blocks are neither computed nor stored. CPU `NlGateOp` (also: the CPU `GateOp` now evaluates each gate
activation once per node instead of once per gated component), CUDA `k_nl_gate`/`k_nl_gate_bwd` (one block per
node, row-local for tiling). Only the NonLinear block's chain matches (checked: no fusion in the other 22 test
variants, OMAT-0, OFF23 small/medium). Metal never fuses (`lower` skips it for the Metal engine).

Complete call, median of round medians (4 rounds x 15 calls per process, 2 alternating outer rounds; "base" is
the frozen opt-base build, off/on are `TM_NL_FUSE` in the worktree):
| model | engine | base | off | on |
|---|---|---|---|---|
| nl | CPU fp32 | 61.97 | 60.51 | 57.83 |
| nlm | CPU fp32 | 58.09 | 57.61 | 56.41 |
| nl | CPU fp64 | 114.0 | 119.5 (noisy round) | 109.3 |
| nlm | CPU fp64 | 107.0 | 106.2 | 102.7 |
| nl | CUDA fp64 | 22.56 | 22.54 | 20.68 |
| nl | CUDA fp32 | 12.31 | 12.31 | 11.26 |
| nlm | CUDA fp64 | 21.25 | 21.26 | 20.23 |
| nlm | CUDA fp32 | 11.21 | 11.21 | 10.64 |
CUDA: 8% (nl) and 5% (nlm) faster; CPU: 4-7% (nl) and 2-3% (nlm). Other models do not fuse and run the same code: MACE-OMAT-0
medium on SrTiO3, base vs worktree, CUDA fp32 5000 atoms 13.27 vs 13.27 ms, CPU fp32 1080 atoms 68.75 vs 68.74 ms. After fusion (CUDA fp32, nl) `nl_gate` takes
0.22 ms forward and 0.30 ms backward for both layers, against 0.56 + 1.09 ms for the three ops before. That is
within ~1.5x of the DRAM roofline for its traffic (forward ~100 MB, backward ~160 MB per layer in fp32 at 5000
atoms), so a faster `nl_gate` kernel was not attempted. The CPU `nl_gate` (fp32 0.24 ms forward, 0.54 ms backward
per layer at 1080 atoms, ~35 MB of traffic in the backward) is likewise close to the 16-core memory bandwidth.

Not tried / proposals: the remaining extra cost of the block over `res` is GEMM work (`linear_res`, the 4x wider
`linear_1` and `linear_2` on the 2048-wide gate output: CUDA fp32 fwd + bwd linear 3.4 ms of 13.7 ms). A gate
applied in the A-operand load of `linear_2` (no stored gate output) belongs to the linear owner. Dropping
`edge_sum` when `beta == 0` is exact but only untrained models have `beta == 0`. Metal: port `nl_gate` (one
threadgroup per node, same layout as the CUDA kernels; Metal currently keeps the three ops).
## Kernel optimisation: att (#23 follow-up, November 2026)

Attention MACE (`RealAgnosticAttResidualInteractionBlock` in both layers). A100-80GB (BlueBEAR job 60537418,
bear-pg0102u30a; timings on the reserved GPU 1 and cores 16-31, 16 OpenMP threads, exclusive lock), energy + forces
+ stress through `TurboMACE.compute`, median of 15-20 steady-state calls per process after warm-up, variants and the
frozen `opt-base` build alternated in three rounds, median of the round medians (scripts in `build/att/`, not part of
the suite). Model: production-sized synthetic attention model, hidden 128x0e+128x1o, max_ell 3, correlation 3,
r_max 5, 8 Bessel functions, radial_MLP [64, 64, 64] (mace widens the attention MLP to 256 hidden units), elements
O/Ti/Sr, randomised weights; SrTiO3 `perovskite(6)` (1080 atoms, 54,000 edges) on CUDA and `perovskite(5)` (625
atoms, 31,250 edges) on the CPU. Edge MLP widths: layer 1 8 -> 256 -> 256 -> 256 -> K = 512, layer 2 K = 1280.

**Profile before** (TM_PROFILE, CUDA fp64 / fp32 ms per call): edge_mlp backward 13.2 / 11.0, edge_mlp forward
7.9 / 6.1, conv backward 3.1 / 1.5 (receiver 2.1 / 1.2, sender 0.9 / 0.4), conv forward 0.7 / 0.3, everything else
about 2 ms: the edge MLP was 71-78% of the step. CUPTI (fp32): `k_mlp_gout` alone 5.7 ms (one thread per edge looping
over K = 1280 columns: uncoalesced), the cuBLAS GEMMs about 9 ms, `k_mlp_out`/`k_act`/device copies of [E, K] about
1.5 ms. Memory (fp64, 128,000 edges): op workspaces 85 KB per edge (Z and Hs of every layer including the [E, K]
output layer, its copy, G and Gp sized [E, K] in the backward) plus 30 KB per edge of edge values (R and dE/dR).

**1. Lean edge MLP (kept, `TM_ATT_MLP=0` for the original).** When the output layer is linear (always in mace) the
output GEMM writes R directly, and the output mask m_e (0 past r_max; cut(r) without `apply_cutoff`) scales the last
hidden activation's rows instead of the [E, K] output (R = (m h) W = m (h W)). The backward starts from
P = dE/dR W_out^T ([E, 256]); one warp-per-edge kernel forms G = m P act'(z) and, without `apply_cutoff`, adds
dcut <P, act(z)> = dcut <dE/dR, h W> to dE/dr. The bias-free add of the node terms is fused into the first
activation kernel; hidden activations share one buffer, which then holds dE/dz in the backward. So no [E, K]
pre-activation, copy or gradient buffers remain and `k_mlp_gout`/`k_mlp_out`/the copies are gone. With
`apply_cutoff=True` the arithmetic is the same (the A/B test checks 1e-12); otherwise it differs at rounding level.

| att128, before -> lean (ms) | base | `TM_ATT_MLP=0` | lean |
|---|---|---|---|
| CUDA fp64 | 29.70 | 28.52 | 19.58 (1.52x) |
| CUDA fp32 | 23.29 | 23.22 | 16.82 (1.38x) |
| CUDA fp64, `apply_cutoff=False` | 29.48 | 29.04 | 19.64 (1.50x) |
| CPU fp64 (625 atoms) | 460.9 | 454.8 | 265.8 (1.73x) |
| CPU fp32 (625 atoms) | 230.6 | 219.2 | 131.1 (1.76x) |

Memory: CUDA op workspaces fp64 85.0 -> 21.6 KB per edge (first lean version 25.9; sharing Hb with dE/dz), device
used at 1080 atoms 6.98 -> 3.55 GB (fp64), 3.95 -> 2.21 GB (fp32); CPU workspaces 1673 -> 653 MB, peak RSS 3.09 ->
1.78 GB (fp64, 625 atoms). The CPU gains more than the memory traffic alone suggests: the original backward allocated
and value-initialised two [E, K] vectors per call.

**2. First attention block as an element-pair spline radial (kept, exporter; `TM_ATT_PAIR=0` keeps edge_mlp).** The
first block reads the bare species embedding, so `down[node]` is a row of a [n_el, 256] table and the block's MLP
input [basis(r), down[s], down[t]] is a function of (r, Z_s, Z_t) only: exactly the NonLinear block's pair radial.
The exporter emits it as a radial group with `src = tgt = linear_down(embedding rows)` (columns of the shared radial
op), so layer 1 runs the spline-weight NVRTC conv and no edge MLP at all. Only when the block reads the bare
embedding (layer 0, no joint embedding). Accuracy is now that of the spline tables: fp64 at the default
spline_tol=1e-7 relative errors E 5.3e-9, F 3.1e-7, S 3.6e-7 on the randomised test model (whose cancellations
amplify the spline error; `docs/workflow/accuracy.md`), `radial="exact"` unchanged at rounding level.

| att128 (lean engine) | per-edge MLP in both layers | layer 1 splined |
|---|---|---|
| CUDA fp64 | 19.99 | 15.91 |
| CUDA fp32 | 16.57 | 12.58 |
| CPU fp64 (625 atoms) | 263.5 | 175.7 |
| CPU fp32 (625 atoms) | 131.5 | 90.0 |

Memory (CUDA fp64, 1080 atoms): op workspaces 1169 -> 584 MB, edge values 1615 -> 1159 MB, device used 3.55 ->
2.58 GB; CPU fp64 RSS 1.75 -> 1.40 GB. Spline table memory: 9 ordered pairs x 512 columns, built for the present
elements only; with many elements the budget fallback (exact radial MLP, with its notice) applies as for NonLinear.

Before -> after (both kept, the model as exported now): CUDA fp64 29.7 -> 15.9 ms (1.87x), fp32 23.3 -> 12.6 ms
(1.85x); CPU fp64 461 -> 176 ms (2.6x), fp32 231 -> 90 ms (2.6x).

**Profile after (restart, 3 November 08:25; dev GPU 0, shared, so per-op shares only; att128p, 1080 atoms CUDA,
625 atoms CPU).** CUDA fp32 13.2 ms: edge_mlp backward 3.5 + forward 3.5 (layer 2 only now, 61%), conv backward 1.4
(receiver 1.0, sender 0.4), conv forward 0.4, linear 0.9 (fwd + bwd), symcon 0.2. CUDA fp64 16.1 ms: edge_mlp 4.0 +
4.0 (50%), conv backward 2.9 (receiver 1.9, sender 1.0), conv forward 0.8, linear 0.85. CPU fp32 (16 threads, but
the dev cores are shared, so the absolute time is not representative): linear fwd 275 + bwd 238 ms (52%), edge_mlp
bwd 138 + fwd 114 (26%), conv 71, add 72, symcon 41. The remaining edge-MLP time is its cuBLAS/BLAS GEMMs over
[E, 256] x [256, 256] and [E, 256] x [256, 1280]; on the CPU the linears (owned by residual) are now the largest
item. **Re-run on the reserved GPU (3 November 08:45-08:58, three alternating rounds, 20 calls each; `build/att/ab8g.log`).**

| CUDA, 1080 atoms (ms; device used) | base, old export | base, new export | new | new, `TM_ATT_OVW=0` |
|---|---|---|---|---|
| att128 fp64 | 29.74 (6.98 GB) | 22.40 (4.98 GB) | 15.66 (2.58 GB) | 16.89 |
| att128 fp32 | 23.51 (3.95 GB) | 17.53 (2.88 GB) | 13.10 (1.67 GB) | 13.20 |
| att128_mixed fp64 (new export) | | 22.36 | 15.08 | |
| OMAT-0 medium SrTiO3 fp32 | 7.33 | | 7.26 | |
| OFF23-medium water fp32 | 7.58 | | 7.68 | |

Before -> after on CUDA: fp64 1.90x, fp32 1.79x, device memory 2.7x / 2.4x less. "base, new export" isolates the
engine changes (lean MLP + overwrite: 1.43x fp64, 1.34x fp32) from the exporter's first-block spline radial.
OMAT-0 and OFF23 do not run any attention op and are unchanged within noise (run-to-run spread about 0.2 ms).

**CPU re-run on the reserved cores (10:00-10:08, 16 threads, affinity checked, three rounds; `build/att/ab8c.log`;
625 atoms).** These replace the CPU numbers above, which were taken before the opt_bench binding fix.

| CPU, 625 atoms (ms; peak RSS) | base, old export | base, new export | new | new, `TM_ATT_OVW=0` |
|---|---|---|---|---|
| att128 fp32 | 225.8 (1.66 GB) | 151.7 (1.31 GB) | 90.5 (0.82 GB) | 91.5 |
| att128 fp64 | | 298.1 (2.46 GB) | 175.3 (1.40 GB) | |
| OMAT-0 medium SrTiO3 fp32 (1080 atoms) | 85.3 | | 85.4 | |

CPU before -> after: fp32 2.5x (op workspaces 837 -> 163 MB, edge values 452 -> 324 MB); the engine changes alone
1.68x fp32 and 1.70x fp64. OMAT-0 is unchanged.

**3. dE/dR written, not zeroed and added (kept, `TM_ATT_OVW=0` for A/B).** The Att conv's receiver pass is the
only reader of R and its paths cover every column, so it stores dE/dR instead of `+=` into a zeroed buffer:
fp64 16.89 -> 15.66 ms (7%, one 553 MB memset and a read-modify-write less), fp32 13.20 -> 13.10 (within noise);
CPU fp32 91.5 -> 90.5 ms (1%).
Bit-identical (tests/test_att.py).

**Not tried / left over.** (a) The remaining CUDA edge-MLP time is its four cuBLAS GEMMs per direction (layer 2:
[E, 256] x [256, 256] twice and [E, 256] x [256, 1280], about 50 GFLOP per direction at 1080 atoms), already at
about 60% of the A100's fp64 tensor-core peak and near the fp32 SIMT peak; `engine.tf32` (opt-in) also applies to
them. (b) Aliasing dE/dR with R (sender pass first, then the receiver pass overwrites the weights it has read) would
save one [E, K] buffer (10 KB/edge fp64, 553 MB at 1080 atoms); not done (TODO). (c) CPU: the edge MLP's
activations call scalar `std::exp` through a per-element switch (`act_f`); a vectorisable SiLU (polynomial exp) was
1.3x faster on the activation loop alone in a micro-benchmark on the shared dev cores, too small and too noisy to
justify a change in the time left. (e) Not measured (the benchmark lock queue ran out of time): `engine.tf32` on
the attention model and memory at 5000 atoms (`build/att/spec8m.json` is ready to run). (d) Chunking the last GEMM into the conv (R never materialised) would remove
both [E, K] edge values; a larger change to the materialised-weight conv path.

**Proposals for ops owned by others.** residual: on the CPU the dense `linear` ops are the largest item of the
attention step after these changes (profile above, 52% on the shared cores); they are the same linears every
residual model runs, so any gain there carries over. radial: none (the first block's pair radial reuses the
existing spline-table path; its tables are 9 ordered pairs x 512 columns here).

**Metal ideas (not built here).** Port the lean edge MLP to `MEdgeMlp`: MPS GEMM straight into R, mask on the
last hidden layer's rows, the backward from P = dE/dR W_out^T with one fused kernel for G and the dcut term, hidden
activations in one buffer reused for dE/dz. The exporter change (first block as a pair radial) already applies to
Metal through the existing spline path. The dE/dR overwrite maps to the receiver kernel storing instead of adding
when the conv is R's only reader.
## Kernel optimisation: corr (#23 follow-up, November 2026)

Symmetric contraction across correlation orders (corr4, corr2_lmax2, per-layer correlation, L=2 hidden, correlation 3 with 128-256 channels). Branch `opt-corr`. Timings: full call (energy + forces + stress), `build/corr/ab.py` alternating variants in rounds inside one locked `opt_bench.sh` call (GPU 1 / cores 16-31, 16 OpenMP threads, affinity checked = 16), median of the per-round medians, 15-20 calls after warm-up; base = `opt-base` (kernel-opt). Synthetic models from `build/corr/mkmodels.py` (elements O/Ti/Sr, r_max 5, max_ell 3), SrTiO3 rattled supercells (cells^3 x 5 atoms: 5 -> 625, 6 -> 1080, 8 -> 2560 atoms). Logs in `build/corr/*.log`.

**Profile (before).** CUDA corr4 (128x0e+128x1o, 2560 atoms): the symmetric contraction dominated (fp64 52 ms call), because the per-block NVRTC kernels keep every stored monomial value and gradient live per thread (up to 160 -> local memory spills) and a 16-component correlation-4 model was beyond the NVRTC limits (generic kernels, a notice). CUDA corr3 (OMAT-0, c3_128): symcon is a small share; conv dominates. CPU: symcon is 10-20% of an OMAT-0 call, more for corr4.

**1. Depth-first walk of the union monomial forest (CUDA, KEPT, `TM_SYMCON_DFS=0` for A/B).** The union of every output block's monomials is one forest (parent = prefix, preorder). One thread per (node, channel) walks it; a monomial's value and gradient live only during its subtree, so state is the walk depth (<= correlation). NVRTC code is generated in parts (`TM_SYMCON_JIT_PART`, default 2000 lines, compiled in parallel threads; later parts reopen ancestors and accumulate); beyond `TM_SYMCON_JIT_MAX` (20000) generic walk kernels run (a notice). Measured (ms, base -> walk):

| model | atoms | fp64 | fp32 |
|---|---|---|---|
| c4_128 (corr 4) | 2560 | 52.4 -> 11.5 (-78%) | 31.4 -> 6.7 (-79%) |
| c4_32l3 (corr 4, L<=3 hidden 32ch) | 2560 | | 25.5 -> 6.4 (-75%) |
| OMAT-0 medium (corr 3) | 1080 | 6.47 -> 6.40 (-1%) | 4.12 -> 4.12 (0%) |
| c3_128 | 2560 | | 5.61 -> 5.63 (+0.4%, noise) |

`TM_SYMCON_DFS=0` reproduces base timings and energies bit for bit (52.38/31.35 ms). Correctness: q1 parity (JIT and `TM_JIT=0`), `tests/test_cuda_symcon.py` (fp64 1e-10, fp32 2e-5 vs CPU).

**2. Several rows per thread sharing coefficient loads (CUDA, `TM_SYMCON_NB`, REVERTED).** NB=2/4 nodes per thread: c4_128 fp64 11.57 -> 12.02/14.16 ms, fp32 6.73 -> 9.10/9.87, c4_32l3 fp32 6.35 -> 10.88/10.76. Register pressure outweighs the shared coefficient loads. Commits ff1505f/e97a2ea reverted.

**3. CPU depth-first walk in channel chunks (KEPT, default 32 channels, `TM_SYMCON_CHUNK`).** Same walk on the CPU, W channels per node at a time (values and gradients for the walk depth stay in L1). 16 threads (ms, base -> walk): c4_128 fp32 625 atoms 58.5 -> 50.7 (-13%); OMAT-0 1080 fp32 74.9 -> 71.5 (-4.5%), fp64 121.2 -> 114.4 (-5.6%); c3_128 fp32 625 atoms 34.0 -> 31.7 (-6.9%). Width 16 and 8 were slower than 32 at one core (OMAT-0, corr4). When 32 does not divide C the widest of 16/8/4 is used (MACE-OFF small, 96 channels: 32 does divide; 24 channels: 8).

**More models (restart 3, `build/corr/ab_r4_*.log`, 3 alternating rounds, median ms, base -> branch).** CPU, 16 threads, 625 atoms: hl2_128 (L=2 hidden) fp32 63.5 -> 59.4 (-6.4%), c2_128 (corr 2, max_ell 2) fp32 17.5 -> 17.4 (-0.7%), plc_128 (corr [3, 2]) fp32 34.1 -> 32.0 (-6.3%), MACE-OFF23 medium fp32 36.2 -> 33.3 (-8.1%), c4_128 fp64 130.7 -> 82.4 (-37%). CUDA, 2560 atoms: hl2_128 fp32 8.51 -> 8.43 (-1.0%), c2_128 fp32 3.72 -> 3.74 (+0.6%), plc_128 fp32 5.58 -> 5.55 (-0.5%), c3_256 fp32 10.93 -> 10.87 (-0.5%), MACE-OFF23 small fp32 2.57 -> 2.61 (+1.3%, all three rounds), MACE-OFF23 medium fp64 10.16 -> 9.58 (-5.7%). The CUDA walk is neutral for correlation 2-3 (the symmetric contraction is a few percent of those calls) and a large gain for correlation 4.

**4. Chunked per-block CPU kernels (no walk) (NOT KEPT as a default).** c4_128 fp32 +9.7%, OMAT-0 fp32 -0.2%, fp64 +0.3%, c3_128 +0.2% against base: no gain. Now only with `TM_SYMCON_DFS=0 TM_SYMCON_CHUNK=n>0`; `TM_SYMCON_DFS=0` alone gives the previous whole-row kernels (bit-identical to base).

**5. Two same-element rows per CPU walk sharing each coefficient load (`TM_SYMCON_NODES=2`, REVERTED).** Bit-identical to one row (each row's arithmetic in the same order); 3 alternating rounds, 16 threads, fp32: c4_128 625 atoms 42.9 -> 44.9 ms (+4.6%), OMAT-0 1080 atoms 71.5 -> 71.6 (+0.2%) (`build/corr/ab_r7_nodes.log`). As with O6's 4-node blocks and CUDA's `TM_SYMCON_NB`, the doubled live vectors cost more than the halved coefficient loads (the per-element table slice of a 32-channel chunk stays in L1/L2 across consecutive species-sorted rows anyway). Commit 3b54f8e reverted.

**Profile after (branch, `TM_PROFILE=1`, `build/corr/prof_r7*.log`).** CUDA c4_128 fp32, 2560 atoms: symcon fwd + bwd 0.67 + 0.87 ms of 8.5 ms op sum (18%; before 7.2 + 19.4 of 33.0, 80%); the conv (receiver + sender + forward) is now 50%. CPU OMAT-0 fp32, 1080 atoms: symcon 1.8 + 2.5 ms of 70.9 (6%), conv 77%. CPU c4_128 fp32, 625 atoms: symcon 6.0 + 7.7 ms of 42.5 (32%), conv 55%. MACE-OFF23 small CUDA fp32 (96 channels, L=0 output only), 2560 atoms, two alternating runs each: symcon fwd + bwd 0.085 + 0.081 ms with the walk, 0.048 + 0.073 ms with `TM_SYMCON_DFS=0` (the +0.045 ms is the +1.3% of the full call above). Not finished: choosing the stored-monomial NVRTC kernels on CUDA when the model has only an L=0 output and they fit their limits (a one-line selection in `CSymcon::build_jit`, needs an A/B on OFF small/medium, OMAT-0 and MP-0).

**NVRTC fallback (CLAUDE.md NEEDS TESTING 6) exercised:** `tests/test_cuda_symcon.py` runs a 16-component correlation-4 model (2652 walk nodes, 2091 coefficient entries; formerly over the NVRTC limits) through NVRTC (now silent), many parts, the forced generic walk fallback (tiled and untiled, overwrite and accumulate), and the old per-block generic fallback; all match the CPU engine.

Not finished: the O6 leaves-inline / node-blocked ideas were not repeated. Metal ideas (for a Mac session): Metal already walks depth-first per block; a single union walk across output blocks (one dispatch, shared prefix monomials between L=0 and L=1 outputs) as on CUDA should cut the walk work by the shared prefixes; splitting very large generated walks into parts as on CUDA would let corr4 models with many components stay specialised.
## Kernel optimisation: readout (#23 follow-up, November 2026)

Scope: readout blocks (NonLinearReadoutBlock, NonLinearBiasReadoutBlock, LinearReadoutBlock), multihead head
selection (done at export: only the chosen head's columns are kept), scale/shift (already folded into the energy op).

Profile (MACE-OMAT-0 medium, SrTiO3, energy + forces + stress):
- CPU fp32, 1080 atoms, 16 threads: 82 ms per call; the readout ops (two readouts: linear, linear+act+linear,
  forward and backward) are 0.04 ms forward + 0.05 ms backward, about 0.1% of the call. Nothing to gain on CPU.
- CUDA fp32, 1080 atoms (TM_PROFILE): separate readout ops ~46 us forward + ~42 us backward (2-3 cuBLAS GEMMs and
  1-2 activation kernels per readout and pass), about 1.4% of a 6.2 ms call.

Tried and reverted (commits 01c630e..f90d1e7 on opt-readout, reverted in 122f951): fused CUDA readout op `CReadout`
(`fuse_readouts` in cuda_engine.cu, `TM_FUSE_READOUT=0` disabled it), one
forward and one backward kernel per readout chain linear(C->H) -> act -> [linear(H->H) -> act]{0,2} -> linear(H->1)
whose output only the energy op reads; two kernel families: T lanes per row (`TM_READOUT_WARP=0`) and warp per row
with a warp reduce-scatter (default, HP <= 32). Its tests became tests/test_cuda_readout.py (kept after the revert: CUDA fp64/fp32 against the CPU engine
for NonLinear/NonLinearBias readouts, MLP widths 8/24/40/64, every head of a multihead model, one/three
layers, no scale/shift, the embedding readout, receiver tiles and graph replay).
TM_PROFILE at 1080: fused 33 us forward + 54 us backward vs ~46 + ~42 us separate: the backward recomputes the
hidden layer and is slower than the GEMM pair it replaces.

A/B (opt_bench, 5 alternating rounds x median of 20 calls, compute_graph E+F+S, ms; base = opt-base):

| OMAT CUDA fp32 | fused (warp) | TM_FUSE_READOUT=0 | opt-base | TM_READOUT_WARP=0 |
|---|---|---|---|---|
| 40 atoms (CUDA graph) | 1.811 | 1.811 | 1.808 | 1.830 |
| 1080 atoms | 6.211 | 6.232 | 6.177 | 6.261 |
| 5000 atoms | 16.789 | 16.713 | 16.858 | 16.846 |

All differences are within run-to-run noise (ranges overlap). Result: no measurable gain on the complete call;
readouts are below 2% of the CUDA call and under CUDA graphs (small systems) launch counts do not matter.

CUDA graph coverage (is the automatic `N < 256` limit for graph replay still right?). A/B on the current head, steady state
(same graph version every call), 3 alternating rounds x median of 20 E+F+S calls, ms, auto (no graphs at these sizes) vs
`TM_GRAPH=1`:

| case | auto | TM_GRAPH=1 |
|---|---|---|
| OMAT fp32 320 atoms | 2.921 | 2.920 |
| OMAT fp32 625 atoms | 4.266 | 4.243 |
| OMAT fp32 1080 atoms | 6.207 | 6.202 |
| OFF23 small fp32, 64 waters (192 atoms: graphs on in both, a noise check) | 1.408 | 1.420 |
| OMAT fp64 320 atoms | 3.727 | 3.752 |

Replay gains nothing from 320 atoms up (the launches are hidden behind the GPU work), so the limit stays.

Kept: in-place update of the captured CUDA graph (`TM_GRAPH_UPDATE=0` disables). Under graph replay (N < 256) every
neighbour-list rebuild used to destroy the executable graph (`drop_graph` on the new graph, plan or buffers) and
instantiate the next capture afresh. Now those in-compute invalidations only reset the key (`stale_graph`), keeping the
executable, and the next capture is applied with `cudaGraphExecUpdate` (instantiation only when the update is refused);
the executable is never launched before the update succeeds. Option changes, halos and errors still destroy it. The
pipeline's topology does not change with the edge count, so in tests 5 of 6 rebuilds update in place
(tests/test_cuda_graph_update.py: results equal to `TM_GRAPH=0` and to re-instantiation). Tests on the final head:
CPU suite 1494 passed; CUDA test_cuda, test_cuda_resources, test_cuda_memory, test_cuda_tiling, test_torchsim,
test_cuda_exact_radial, test_cuda_readout, test_cuda_graph_update, test_md/test_relax (cuda) and the q1 readout cases pass.
A/B (build/rd/graphmd.py: a new graph version every 10 calls as in MD with a skin list, 300 calls, 4 alternating
rounds, medians in ms; "capture" is the second call of each version, which captures and instantiates or updates):

| case | capture: update | capture: re-instantiate | mean per call: update | mean: re-instantiate |
|---|---|---|---|---|
| OMAT fp32 40 atoms | 1.728 | 1.922 | 1.462 | 1.499 |
| OMAT fp32 135 atoms | 1.969 | 2.121 | 1.751 | 1.763 |
| OMAT fp64 40 atoms | 1.943 | 2.104 | 1.682 | 1.692 |
| OFF23 small fp32 72 atoms | 1.121 | 1.247 | 0.909 | 0.934 |

The capture call is 0.13-0.19 ms faster in every case; per call with a rebuild every 10 steps that is 0.6-2.7%
(steady replay is unchanged; the steady medians of separate processes differ by up to 4% either way, so the mean column
alone is within process-to-process noise, the capture column is not). No effect without graph replay (N >= 256).

Review re-measurement (build/review/rv2_drive.py, log build/review/rv2_a.log; fresh process per variant, re-rattled
structure and new neighbour list every 10 calls so edge counts change, 300 calls, 4 alternating rounds, CUDA timing slot
GPU 1; "base" is opt-base, i.e. kernel-opt before this branch; medians over rounds in ms):

| case | capture: update / re-instantiate / base | first call of a version | steady replay | mean per call |
|---|---|---|---|---|
| OMAT fp32 40 atoms | 1.887 / 2.075 / 2.108 | 1.951 / 2.024 / 2.052 | 1.426 / 1.431 / 1.427 | 1.568 / 1.609 / 1.583 |
| OMAT fp32 135 atoms | 2.131 / 2.342 / 2.366 | 2.312 / 2.419 / 2.465 | 1.712 / 1.713 / 1.714 | 1.855 / 1.886 / 1.894 |
| OFF23 small fp32 81 atoms | 1.284 / 1.330 / 1.436 | 1.390 / 1.347 / 1.497 | 0.937 / 0.916 / 0.956 | 1.037 / 1.024 / 1.076 |

The capture call with the update is faster than re-instantiation in 10 of 12 rounds (all 8 OMAT rounds, 0.05-0.37 ms)
and faster than opt-base in 12 of 12; steady replay is unchanged (no regression). The mean per call moves by -2.6% to
+1.2% against re-instantiation, i.e. within noise, as before. Kept on that basis: a consistent per-rebuild saving of
about 0.1-0.2 ms (5-10% of that call) with no cost on any other call; the gain in a whole MD run is small (well under
3% at a rebuild every 10 steps, less with longer skin intervals) and limited to graph replay sizes (N < 256). Tests after the re-measurement: CPU suite 1494 passed / 95 skipped;
test_cuda_graph_update, test_cuda_readout, test_cuda, test_cuda_memory, test_cuda_tiling 52 passed.

CPU: readouts are about 0.1% of the call (OMAT fp32 1080 atoms, 16 threads: 0.04 ms forward + 0.05 ms backward of
82 ms), so their small GEMMs were not worth re-threading. Proposals for other owners and Metal ideas: the remaining
launch cost on CUDA at 320-1080 atoms is the ~70 small cuBLAS GEMMs of linear/elem_linear (residual owner: linear alone is
0.39 ms forward in 9 launches + 0.39 ms backward in 8 at 1080 atoms, fp32); on Metal, where there is no graph replay and
small systems are dispatch bound (about 80 dispatches at 64 atoms), a fused readout kernel (one dispatch per readout
and pass instead of 3-5) is more likely to pay than it did on CUDA.
## Kernel optimisation: embedding (#23 follow-up, November 2026)

Joint-embedding models (OMOL style `embedding_specs`: charge/spin; variants `embedding`, `embedding_density`).
Model for timings: the `embedding` variant scaled to 128x0e+128x1o, lmax 3, r_max 5, 2 interactions, H/C/N/O on
a rattled diamond lattice (E/N ~ 89), energy + forces + stress; A100 (GPU 1) and 16 pinned Ice Lake cores,
alternating rounds of subprocesses against the frozen `opt-base` build (`build/emb/ab.py`, not committed).

**Profile (before).** The embedding adds no engine op of note (`node_input` is one gather kernel); its cost was
all in the front end. `_set_features` evaluated the embedding MLP per atom in numpy (the per-system features
broadcast to N rows, two small GEMMs, a SiLU over N x 128, then an `[N, 128]` float64 upload), and on CUDA it
read the system array back to the host first (a device sync). Per call: CPU 0.45 ms of 78 ms (fp64) / 45 ms
(fp32) at 512 atoms (under 1%); CUDA 2.5-2.6 ms of 12.6 ms (fp32) / 22.6 ms (fp64) `compute_torch` at 3136 atoms
(11-20%); 0.22 ms of 1.9 ms at 64 atoms. Worse, the CUDA engine never replayed a CUDA graph while a node input
was set (`!E.inputs.empty()` in `compute`), so small embedding models paid the full launch cost of ~200 kernels.

**Kept 1: per-system rows gathered by the engine, cached (`TM_EMB_SYSTEM=0` to disable).** When every feature is
per system, `embedding.graph_embedding` evaluates one row per system; `TurboMACE._set_system_features` keeps
the rows (numpy on CPU, a device tensor on CUDA) keyed by the feature values' bytes and only re-evaluates and
uploads when they change. The engines take them with `set_input(..., per_system=True)` /
`set_input_ptr(..., per_system=True)` and `node_input` gathers row `system[j]` of each internal node
(`k_node_input_sys`; the CPU op reads `g.system`). The host no longer reads the system array (no sync);
invalid system indices are rejected by the engines' graph checks. `joint_embedding` (per-atom rows, Metal and
per-atom features) now also embeds per system and gathers. Results are bit-identical to the per-atom rows
(`tests/test_embedding_engine.py`).

**Kept 2: CUDA graph replay with node inputs (`TM_INPUT_GRAPH=0` to disable).** In the graph path `compute`
copies each node input into an engine-owned staging buffer (`st_in`, like the positions), points the op at it
for the call and restores the caller's pointer afterwards; the captured graph is replayed only while every
staged input has the same buffer, size and layout as at capture (`st_in_cap`), otherwise it is captured again.
Models without node inputs take the same path as before (an empty map compare).

**Numbers (median ms per call, 3 alternating rounds x 20 calls; `new-noemb` = TM_EMB_SYSTEM=0,
`new-nograph` = TM_INPUT_GRAPH=0):**

| case | opt-base | new | new-noemb | new-nograph |
|---|---|---|---|---|
| CUDA fp64, 64 atoms, `compute_torch` | 1.923 | 1.534 (-20%) | 1.731 | 1.677 |
| CUDA fp64, 64 atoms, ASE step | 2.860 | 2.461 (-14%) | 2.666 | 2.609 |
| CUDA fp32, 64 atoms, `compute_torch` | 1.549 | 1.165 (-25%) | 1.359 | 1.306 |
| CUDA fp32, 64 atoms, ASE step | 2.503 | 2.094 (-16%) | 2.315 | 2.239 |
| CUDA fp32, 3136 atoms, `compute_torch` | 12.741 | 10.323 (-19%) | | |
| CUDA fp64, 3136 atoms, `compute_torch` | 21.837 | 19.452 (-11%) | | |
| CPU fp32, 512 atoms, `compute_graph` | 42.39 | 41.04 (-3%) | | |
| CPU fp64, 512 atoms, `compute_graph` | 79.01 | 77.35 (-2%) | | |
| CPU fp32, 512 atoms, ASE step | 53.47 | 52.09 (-3%) | | |
| `embedding_density`, CUDA fp32, 64 atoms, `compute_torch` | 1.643 | 1.244 (-24%) | | |
| `embedding_density`, CUDA fp32, 64 atoms, ASE step | 2.606 | 2.179 (-16%) | | |

The large-system rows (second run, 3 rounds x 15 calls, `build/emb/multi.sh`, 16 threads checked) and the
64-atom rows above are taken with the same driver. On CPU the embedding front end was only ~0.45 ms, and the
`opt-base` and worktree builds differ by a few percent even on models without an embedding (OMAT-0 1080 fp32
CPU 80.8 vs 76.6 ms with no code difference on that path), so the CPU gains are within the tree-to-tree spread;
the CPU fp64 ASE step (93.4 -> 80.3 ms, all three rounds) is larger than the removed work explains and is not
claimed.

**No slowdown on models without an embedding** (median ms, base vs new): OMAT-0 medium SrTiO3 CUDA fp32 135 atoms
`compute_torch` 1.508 / 1.509, ASE 2.506 / 2.499; 1080 atoms 4.174 / 4.167; MACE-OFF23 small water CUDA fp32 192
atoms 0.857 / 0.856, ASE 1.789 / 1.802; CPU fp32 648 atoms 13.79 / 13.82.

**Not done (small):** the ASE calculator reads the features from `atoms.info` four times per step (two
`check_state`, `calculate`'s state copy and `_compute_built`), ~0.065 ms per step together (cProfile,
`build/emb/aseprof.py`, ~2.5% of a 64-atom CUDA step); `calculate` could read them once and pass them on.
The engine side of the embedding (`node_input` 0.01 ms, the `add` 0.03 ms on CUDA at 3136 atoms) has nothing left.

**Tests:** full CPU suite (1497 passed, 95 skipped), CUDA `test_cuda.py`, `test_cuda_memory.py`,
`test_cuda_tiling.py`, `test_embedding*.py`, `test_ase.py` (41 passed), the embedding CUDA tests also with
`TM_JIT=0 TM_GRAPH=0`. No conv kernel changed (no racecheck needed).

### Embedding: review re-measurement on CUDA and merge with opt-readout (#23, 3 November)

Independent A/B (build/review/rv.py, A100, 3 alternating rounds x 20 calls, median; synthetic embedding model, compute_torch):

| case | base | new | TM_EMB_SYSTEM=0 | TM_INPUT_GRAPH=0 |
|---|---|---|---|---|
| fp32 64 atoms | 1.543 ms | 1.172 (-24%) | 1.367 (-11%) | 1.313 (-15%) |
| fp64 64 atoms | 1.931 | 1.538 (-20%) | 1.735 (-10%) | 1.684 (-13%) |
| fp32 ASE 64 atoms | 2.527 | 2.132 (-16%) | 2.342 | 2.269 |
| fp32 3136 atoms | 47.0 (noisy, one round 12.9) | 10.3 | 10.6 | 10.3 |
| fp64 3136 atoms | 57.4 | 19.3 (-66%) | 20.6 | 21.0 |

The 3136-atom base is far above the new numbers because the base expands the per-atom feature rows on the host every call; the
per-system gather removes that. Within the new tree, per-system rows (new vs TM_EMB_SYSTEM=0) save 0-7% at 3136 atoms, so the earlier
-19%/-11% claim is mostly the base-vs-worktree gap. Both switches help at 64 atoms; both kept.
OMAT-0 medium on SrTiO3 (control): fp32 135 atoms 1.544 -> 1.411 ms, fp64 135 1.897 -> 1.895, fp32 1080 atoms 4.180 -> 4.196 (+0.4%): no slowdown.
Merge with opt-readout (scratch worktree): two conflicts. cuda_engine.cu: keep both blocks, drop readout's `inputs` declaration (embedding's
`std::map<int, Input> inputs`); the capture block auto-merges, st_in_cap is set after the update-or-instantiate branch. PERF_NOTES.md: keep both sections.
Merged tree builds (CUDA and CPU) and test_embedding_engine, test_cuda_memory, test_cuda_tiling, graph/readout CUDA tests: 235 passed.
## Kernel optimisation: radial (#23 follow-up, November 2026)

Scope: exact radial MLP (`radial="exact"`, CPU and CUDA), radial bases, spline table build (first-call setup).

Combination with per-pair grids (merge of opt-pairrep and opt-radial, #23): the batched exact evaluation (`exact_rows`), the level-synchronous
parallel search (tasks per (grid, segment, pair), `TM_TABLE_LEVEL`) and the parallel block fill (`TM_TABLE_PAR`, `TM_TABLE_SIMD`) run over
the per-pair grid structure (per-pair segment counts, the `TM_GRID_STEPS` 5/8-3/4-7/8 refinement as a parallel post-pass, `TM_PAIR_DEDUP`
shared tables). Tables equal kernel-opt's within fp64 round-off (OMAT-0, SrTiO3 and the 8-element mix, CPU and CUDA: energy <= 2.3e-13,
forces <= 6.4e-13, stress <= 7e-15); table memory unchanged (464 MiB / 1979 MiB fp64); CPU fp64 load + first call on OMAT-0 135 atoms
(16 cores): 0.61 s merged, 0.60-0.67 s radial alone, 2.3 s kernel-opt before.
Timings through `opt_bench.sh` (A100 GPU 1, 16 cores, affinity 16 checked in every process), alternating rounds,
median of per-run medians, MACE-OMAT-0 medium on SrTiO3 unless stated; base = opt-base (kernel-opt).

Kept:
- CPU exact radial materialised (`TM_REX`, default on): the weights and dW/dr of every edge are computed once per
  call with batched forward-mode GEMMs per layer, and the consumers read them (as CUDA does). 320 atoms (4^3 cells),
  E+F+S: fp64 1581 -> 96.6 ms, fp32 1530 -> 55.8 ms (16x / 27x; per-edge path `TM_REX=0` 1639 / 1643 ms). The
  exact path is now about 1.6x the tables (fp32 34.4 ms, fp64 59.4 ms) instead of 25x. Memory: 2 x K values per edge
  and radial op; above `TM_REX_MB` (default a quarter of physical memory) the per-edge path is used.
- CUDA exact radial: the last layer's GEMM writes straight into Wm/dWm with the cutoff folded in, an elementwise
  activation kernel, one basis input shared by the groups without pair inputs (`TM_REX_DIRECT=0` = old path). 1080
  atoms (6^3 cells): fp64 20.65 -> 14.71 ms, fp32 14.39 -> 11.01 ms (old path 20.79 / 14.43 ms); spline path
  unchanged (7.26 -> 7.24 ms).
- Spline table build: MLP evaluated in batched GEMMs (`TM_TABLE_BATCH=0` = per distance), column maxima over pairs in
  parallel, the fill split in (pair, segment, 128-interval block) tasks, interval search one task per segment.
  First call (load + table build + one E+F+S call), fp64 CPU: OMAT 4^3 7988 -> 996 ms (8.0x), MACE-OFF23 small
  water 64 molecules 633 -> 112 ms, OFF23 medium 1362 -> 208 ms, MACE-MP-0 medium 1630 -> 340 ms; CUDA fp32 OMAT
  13042 -> 4905 ms, OFF23 medium 4601 -> 3539 ms (the CUDA remainder is NVRTC/module setup, not the tables).
  OMAT phase times now: colmax 25 ms, search 380 ms, fill 515 ms (6 pairs, 5304 intervals, 1794 columns).
  Steady-state spline calls unchanged (fp64 59.2 vs 59.4 ms, fp32 34.3 vs 34.4 ms, within noise). The CPU
  spline call path: the exact branch was moved out of line after an A/B showed fp32 spline +6% with it inline.
- Table build, second pass (3 November, after the restart): (a) `TM_TABLE_PAR`: the host table is no longer
  zeroed on one thread before the fill (a no-init allocator; the fill tasks write and first-touch every entry), and
  the CUDA upload interleaves the device layout in parallel straight into a device-typed buffer (before: a serial
  interleave into a zeroed double vector, then a converting copy); (b) `TM_TABLE_LEVEL`: the interval search runs
  level-synchronously, one task per (active segment, element pair) at each power of two, instead of one task per
  segment walking all its powers and pairs (the segments needing 1024-4096 intervals finished last on a few
  threads); (c) `TM_TABLE_SIMD`: the stored-table error of the fill is measured in one `omp simd` pass per sample
  point (same quotients and maximum; per-column `scaled_error` with `TM_TABLE_SIMD=0`). All three give the same
  tables (bit-identical results, `test_table_search_and_alloc_switches_bit_identical`).
  First call (load + tables + one E+F+S call), 3 alternating rounds, median: OMAT 4^3 CPU fp64 base 7409 ->
  534 ms (996 ms before this pass; `TM_TABLE_SIMD=0` 561 ms), OFF23 small water 667 -> 101 ms, OFF23 medium 1391
  -> 158 ms, MACE-MP-0 medium 1753 -> 262 ms, CUDA fp32 OMAT 13376 -> 3782 ms (4905 before this pass), OFF23
  medium 4558 -> 3320 ms. OMAT CPU phases now: colmax 24 ms, search 277 ms (380 before), fill 162 ms (515 before;
  183 ms with `TM_TABLE_SIMD=0`; the batched MLP is 1470 thread-ms of it); CUDA device layout + upload 125 ms for
  871 MB. The CUDA first call is now dominated by NVRTC/module setup (the exact path's first call is about 3.1 s).
  Split between (a) and (b), from the TM_PROFILE phase times of the earlier rounds (setup_ab3, same bench): the
  search phase is changed only by (b), 380 -> 277 ms on OMAT; the fill only by (a) and (c), 515 -> 183 ms with
  `TM_TABLE_SIMD=0` (so about 330 ms from (a): one thread zeroed 1.8 GB before) and 162 ms with all three.
  Steady-state spline calls: the second call of each setup run is within noise of the base (OMAT CPU fp64 60.8 vs
  60.0 ms, OFF23 medium 32.7 vs 33.5 ms, CUDA fp32 OMAT 10.6 vs 10.5 ms).
  Not run (the shared bench queue did not reach them before the job's end): a separate A/B of `TM_TABLE_PAR=0`
  and `TM_TABLE_LEVEL=0` on first-call time, and a 15-call steady-state spline A/B with `TM_TABLE_PAR=0` (the
  parallel first touch spreads the table over the NUMA nodes of the filling threads; on the one-socket bench
  cores this cannot show; worth checking on a full two-socket node).

Reverted:
- Predicted interval search (`TM_TABLE_SEARCH`: jump to the power of two the h^4 error predicts, then step down).
  Same tables, but no gain: OMAT 996.0 vs 995.2 ms (every power), OFF23 small 112.0 vs 111.6, OFF23 medium 208.1 vs
  201.2, MACE-MP-0 medium 340.1 vs 326.4 ms; search phase 379 vs 385 ms on OMAT. Most segments need few
  intervals, so the doubling steps are cheap; reverted.

Not finished / ideas: the search phase (277 ms on OMAT) evaluates up to 65 sampled intervals x 5 rows per power;
reusing the knots of n for 2n (the left knot and the midpoint of the old interval are shared) would cut about 40%
of its MLP rows, but needs the previous level's rows per (segment, pair) kept (up to 1.8 GB on OMAT) or a
segment-serial walk again. On CUDA the table MLP could run on the GPU with the exact-path kernels (knots as edges)
and write the interleaved coefficients on the device: the host fill MLP is about 1.5 thread-s on OMAT. Fill is
bound by the batched MLP GEMMs: fp32 table evaluation would halve it but changes the tables. CUDA exact radial:
near its roofline as materialised (last-layer GEMM E x 64 x n_out for values and d/dr, then Wm/dWm written,
2 GB per call in fp64 on OMAT 6^3); the next step is fusing the last layer into the conv's _wm kernels so Wm never
reaches memory (owned by att / residual, proposal). Metal (not built here): the table
build is shared host code, so Metal gets the setup gain for free; the materialised exact path does not apply
(Metal has no exact radial).
