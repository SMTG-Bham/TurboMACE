# AMD engine development plan

TurboMACE has one optional HIP/ROCm backend for AMD GPUs. It reuses CUDA's mathematical
structure, memory planning and portable fusions, and keeps the repository's accuracy targets.
Generic eager single-device execution came first. Runtime compilation, graph replay, tiling
and tuning follow as opt-ins, each with its own numerical and performance acceptance.
Instinct and Radeon share the engine, with capability checks and separately measured tuning.

User-facing scope is in the [HIP guide](https://turbomace.readthedocs.io/en/latest/guide/hip.html)
and the [experimental execution modes](https://turbomace.readthedocs.io/en/latest/guide/hip-runtime-preparation.html).
Build recipes are in [build_tools/README.md](README.md#amd-hip-development). The open work is
tracked in [#198](https://github.com/SMTG-Bham/TurboMACE/issues/198).

## Status on 9 December 2026

This section reflects main at `63c4fbec` and the GitHub issue states on that date.

### Qualified on an MI210

All hardware results are from ARCHER2's Instinct MI210 (`gfx90a`, wave64, ROCm 6.3.4).
No Radeon or wave32 device has executed TurboMACE (#199), and no other Instinct
architecture has been qualified (#206).

- **Generic inference** (#125, 11 November). All 30 native HIP acceptance tests passed:
  the 24 synthetic model variants with all heads, fp64 and fp32, exact and spline radials,
  optional outputs and ASE, force and stress finite differences, deterministic repeats,
  workspace release, and empty or invalid graphs. Environment: HIP compile/runtime 60342134,
  direct GCC 14 `g++`, Python 3.11.7, PyTorch 2.9.1+rocm6.3, mace-torch 0.3.16.
- **Host workflows.** The controlled host-workflow comparison passes the 3% gate for its
  124 graph, end-to-end, ASE and batch cases. Host-array transfer overhead (#218),
  memory-budgeted batches with OOM backoff (#219), host D2/D3/D4 corrections after
  synchronous readback (#215), batched vibrations (#235), batched supercell phonons (#236)
  and independent batches across GPUs (#246) are closed.
- **Spline preparation** (#210). Parallel table preparation passed the 124-case warm 3% gate.
  All 18 cold first-call medians improved, for example NonLinear fp64 at 16 threads from
  13.31 to 0.77 s. The largest host-RSS cost is +286 MiB (11.7%) for OMAT fp32 at 16 threads.
- **Memory scaling.** Interaction-layer checkpointing (#213) is opt-in: replay costs 10.9–13.1%
  and saves 3.5% of owned memory in exact mode or 27.6–28.2% in spline mode. Explicit receiver
  tiling (#214), kept or replayed tile intermediates (#228) and lazy tile sender lists (#230)
  are closed. Automatic rows, narrow retention, input recomputation, regrowth, offload and
  tiled geometry or virials stay disabled.
- **Resident tensors.** ROCm tensor dispatch (#207), resident inference with reusable outputs
  (#217), prepared graphs with integer image shifts (#233), caller streams (#234) and
  first-order autograd (#251) are closed. Native device graph construction (#250) and GPU
  neighbour search (#253) are not implemented, so graphs are still built on the host.
- **Runtime preparation** (#208, #220, PR #279). HIPRTC compilation with a persistent cache and
  generated node add are implemented and correct, but not faster; see the results below.

### Known defects and open hardware work

- #456: the spline-fp64 stress check fails on the MI210 (1.104e-9 against 1e-9) since the
  packed fp64 spline table (#294). It passes with `TM_SPLINE_PACK=0`; whether the CPU reference
  or the HIP model moved was not isolated.
- #209: graph capture, replay and update recovery pass on hardware but gain at most 1%.
- #202: trained checkpoints. The selected OFF23-small cases pass; MP-0 and OMAT spline and
  fp32 cases fail. Exceptions are listed in the [accuracy page](https://turbomace.readthedocs.io/en/latest/accuracy.html).
- #366: the MI210 speed figures still need a controlled rerun and archive.
- #201: race, lifetime and memory-pressure qualification. A near-zero-free-memory HSA abort
  is outside Python recovery.

## Runtime preparation on the MI210, 20 November 2026

PR #279 merged experimental HIPRTC compilation and module ownership, identity-keyed disk and
bounded in-memory caches, generated node add (`TM_HIP_RTC_ADD=1`, vetoed by `TM_JIT=0`) and
staged graph capture and replay (`TM_HIP_EXPERIMENTAL_GRAPH=1`, vetoed by `TM_GRAPH=0`).
Defaults remain generic and eager. Recoverable preparation or generated-add failures fall back
to the generic path; a failed graph launch is never retried as eager work. Provider snapshots
hash the HIPRTC, COMGR and runtime `DT_NEEDED` closure once per process, which is not proof of
every lazily loaded compiler dependency, so use immutable, fully pinned providers.

Hardware run: branch merged with main `3a92aa0`; ROCm 6.3.4, PrgEnv-gnu, LibSci,
`pytorch/2.9.1-gpu`, `gfx90a`. The HIP replay key carries nine canonical fields, seven staging
addresses and the polar long-range epoch; per-atom virial requests stay eager.

- HIP suite and native tests: 173 passed and 8 skipped. The only failure is #456.
- Graph replay passes in fp64 and fp32 with exact and spline radials, with positive captures
  and replays; with `TM_GRAPH=0` as well, captures and replays stay at zero.
- Generated add passes in fp64 and fp32 with positive launches and no fallbacks. A missing
  provider falls back once, and `TM_JIT=0` gives zero launches. With it enabled the whole HIP
  suite passes apart from #456.
- The real ROCm 6.3.4 HIPRTC provider passes offline compilation, cross-process disk-cache hits,
  shared prewarm, and the GPU smoke test (logical-32 AOT/RTC parity, release, target, truncation
  and missing-function rejection).

Paired timing on one MI210, separate processes in ABBA order, 22 atoms and 1,290 edges, exact
radial, median of 400 calls:

| Model | Generic | Graph replay | Generated add |
| --- | ---: | ---: | ---: |
| residual fp64 | 7.159 ms | 7.114 ms (-0.6%) | 7.362 ms (+2.8%) |
| residual fp32 | 6.852 ms | 6.798 ms (-0.8%) | 7.053 ms (+2.9%) |
| embedding fp64 | 7.157 ms | 7.172 ms (+0.2%, not captured) | 7.388 ms (+3.2%) |
| embedding fp32 | 6.896 ms | 6.876 ms (-0.3%, not captured) | 7.107 ms (+3.1%) |

Replay used 14.7 MB more device memory for staging; node inputs keep the embedding model eager,
as intended. Larger batches (copies of the same 22-atom batch, median of 300 calls):

| Atoms / edges | Model | Generic | Graph replay | Extra device memory |
| --- | --- | ---: | ---: | ---: |
| 220 / 12,900 | residual fp64 | 9.151 ms | 9.119 ms (-0.3%) | 14 MB |
| 220 / 12,900 | residual fp32 | 8.032 ms | 7.955 ms (-1.0%) | 15 MB |
| 1,100 / 64,500 | residual fp64 | 18.248 ms | 18.204 ms (-0.2%) | 17 MB |
| 1,100 / 64,500 | residual fp32 | 14.244 ms | 14.221 ms (-0.2%) | 16 MB |
| 4,400 / 258,000 | residual fp32 | 39.965 ms | 39.963 ms (0.0%) | 23 MB |

Python accounts for under 0.1 ms of a call. With `TM_PROFILE=1` the device time of a small call
is backward conv 3.17 ms (its sender pass 2.47 ms), backward symcon 1.31 ms, forward conv
1.28 ms and forward symcon 0.96 ms. The generic conv and symmetric-contraction kernels are
latency-bound at small sizes, so launch overhead, which replay removes, is a small fraction of
the call. Generated add costs a fixed ~0.2 ms per call and is never faster.

Hashing every loaded ELF under ROCm PyTorch made the first generated-add call take 34.4 s;
hashing only the `DT_NEEDED` provider closure brought it to 2.71 s cold, 0.94 s warm and
0.024 s for a second engine in the same process.

Remaining work from this run:

1. Decide whether to keep generated add. The measured cost is in the generic conv (especially
   the backward sender pass) and symcon kernels, so specialising those (#224, #225, #226) is the
   likely AMD gain.
2. Test caller streams and unsupported schedules with replay enabled, and host and Torch memory
   alongside device memory.
3. Measure memory on controlled hardware before any acceptance claim; the 3% criterion is
   unchanged.

## Open work

[#198](https://github.com/SMTG-Bham/TurboMACE/issues/198) tracks the roadmap. The open issues
group as follows.

| Area | Issues |
| --- | --- |
| Qualification and packaging | Radeon #199, other Instinct GPUs #206, trained checkpoints #202, races and memory pressure #201, performance baselines #203 and #366, like-for-like CUDA comparison #216, ROCm builds #204, capability matrix #205 |
| Kernel specialisation | conv forward #224 and receiver backward #225, symcon #226, small-row linear #223, matrix-core fp32 linear #222, GEMM tuning #212, wave-aware sender #211, receiver-chunked senders #221, per-edge input gradients #237, spline locations #238, shared symcon coefficients #239, split path groups #240, launch and subgroup tuning #241, small-graph reductions #227, reverse-edge backward #247 |
| Replay | graph capture and recovery #209, direct static IO #249, MD-step replay #262 |
| Memory scaling | geometry tiling #232, tiled virials #231, pinned-host offload #229, host-kept tiles #242, narrow retention #243, automatic budgets and regrowth #244, input recomputation #245, exact-radial fusion #248, counts-only graphs and edge regeneration #258, fp16/bf16 storage #267 |
| Resident workflows | device graph construction #250, GPU neighbour search #253, neighbour overlap #268, MD driver #256, relaxation driver #257, fused MD kernels #263, torch-sim #255, PIMD #269 |
| Models and physics | polar models #555, resident D3(BJ) and ATM #259, resident D4 #264 |
| Distributed and LAMMPS | halo exchange #252, DomainSystem #260, domain-decomposed MD #265 and relaxation #266, native LAMMPS backend #254, Kokkos HIP #261 |

Any temporary slower path gets a `TODO(perf)` naming its tracking issue. Every implemented
option or fallback updates the user docs, `bench/README.md`, `CHANGELOG.md` and the tracking
issue in the same change, and stays experimental until its hardware acceptance passes.

## Runtime target and Windows support

Linux/ROCm is the execution target. Native Windows support is separate work, not a
prerequisite for the AMD backend; WSL uses the Linux route. CPU and HIP compilation and
host checks have run in WSL, and native MI210 execution was qualified on ARCHER2.

At the `980578b` audit the TurboMACE engines were not Windows-ready as packaged (line
anchors refer to that revision):

| Engine | Source evidence | Consequence |
| --- | --- | --- |
| CPU | `cpp/src/cpu/radial_host.hpp:15` includes `unistd.h`; `simd.hpp:17` uses GNU vector extensions; `blas.cpp:12` uses a GNU weak symbol. `CMakeLists.txt:29,87` supplies GNU compiler flags. | Native Windows needs portability and packaging work. This audit does not establish that a Clang/MinGW build is impossible. |
| CUDA | `CMakeLists.txt:123` builds `turbomace_cuda` and links it into the CPU-containing `_core`; `cuda_engine_impl.cuh:44` includes the same radial host header. | NVIDIA's Windows toolkit support does not make this package Windows compatible. |
| Metal | `CMakeLists.txt:197` rejects non-Apple systems. | Requires macOS. |
| CI and wheels | `.github/workflows/ci.yml:11,66` and `wheels.yml:9` target Linux/macOS, with CUDA compilation in a Linux container. | No native Windows build/test coverage is defined. |

AMD documents HIP support on Linux and Windows, with API-specific limitations on
Windows. Choose and pin the SDK, compiler, OS and `gfx` targets when establishing
the build environment; do not infer a supported GPU/OS combination from a product
family name. The current compatibility matrix is the source for that choice.
[HIP platform FAQ](https://rocm.docs.amd.com/projects/HIP/en/latest/faq.html),
[ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html).

## Engine boundary

Line anchors in this section refer to the `980578b` audit.

1. **Keep the program and lowering shared.** `python/turbomace/lowering.py:44,89`
   already accepts `engine_cls` and builds through `set_options`/`add_op` using
   primitive maps and arrays. Reuse `.tmace`, the exporter, canonical lowering,
   spherical harmonics, host spline preparation, convolution schedules and
   symmetric-contraction forests. No AMD-specific model format is needed.
2. **Add an isolated, opt-in build.** The build uses `TURBOMACE_HIP=OFF`, a
   `turbomace_hip` native target under `cpp/src/hip/`, and a lazily imported `_hip`
   binding with `HipEngine`/`HipEngineF32`. Discover ROCm only inside the enabled
   CMake branch. Specify `CMAKE_HIP_ARCHITECTURES` for builds without hardware;
   fail clearly if requested components are missing. Keep current CUDA/Metal
   defaults and dependency sets unchanged. Ordinary CPU/CUDA installations must
   neither install ROCm nor load its libraries.
3. **Keep the native interface small.** Follow the plain C++ pimpl and
   pointer/stream boundary in `cpp/include/turbomace/cuda_engine.hpp:1` and the
   existing binding conventions in `cpp/bindings/module.cpp:35`. Provide explicit
   capabilities, error translation, notices, workspace release and memory
   reporting. Implement unsupported methods only when they work; reject requests
   for unavailable tiling, graphs, halo, TF32 or dispersion rather than accepting
   ignored options.
4. **Resolve host symbols explicitly.** `Irreps`, `Params` and
   `build_graph_host` currently live in `cpp/src/common/engine.cpp:20,31,78`.
   Extract only the needed type-independent support into a small internal target
   linked into both modules, with hidden visibility and deliberate ownership.
   This extraction now lives in `cpp/src/common/graph.cpp`, moved unchanged out of
   `engine.cpp` and linked privately into both modules. No CPU inference code is
   linked into the HIP target. The HIP module also compiles the existing host BLAS
   wrapper and the non-inline `RadialOp::prepare_tables` definition from
   `cpp/src/cpu/radial_prepare.cpp`. That object uses the C++ host compiler's
   OpenMP runtime, including libgomp on GNU builds. A table-only OpenMP macro
   leaves shared inline HIP host definitions unchanged on GNU; do not compile
   separate serial/parallel inline definitions into the same module.
   Include the existing host BLAS wrapper and BLAS/OpenMP linkage: radial setup
   calls out-of-line `blas::gemm_rows`/`gemm` (`radial_host.hpp:433,498`).
   Do not rely on `_core` exporting C++ symbols to `_hip`. Preserve the separate
   CPU ISA modules and verify the extraction on existing CPU/CUDA builds before
   integrating it. Avoid a wholesale runtime abstraction of the CUDA engine.
5. **Separate the backend from the tensor device.** The public
   selection is `device="hip"` / `"hip:<index>"`; existing `"cuda"` continues
   to select the NVIDIA engine. Store native `backend`, normalized index and a
   separate tensor-device mapping; expose `is_hip` and use GPU capabilities where
   code currently really means either GPU. HIP tensors use PyTorch's `cuda:<i>`
   namespace. Require a ROCm PyTorch build before accepting resident HIP tensors,
   and reject mismatched runtime/pointers before native access. Native HIP
   staging/upload/readback should let host-array execution work without ROCm
   PyTorch; capability discovery must also be native.
   [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html).
6. **Audit the whole dispatch path.** Update `model.py:174,218,626`,
   `neighbors.py:83,432`, `ase.py:92`, `torchsim.py:116`, `_batching.py:41`,
   `md/driver.py:432` and `relax/driver.py:407`. Gate each
   feature until it is implemented: independent batches across GPUs (#246) and host
   D2/D3/D4 corrections (#215) now run with HIP, while native MD, relaxation and PIMD,
   torch-sim, LAMMPS, domain decomposition and resident dispersion remain gated.
   A tensor's `is_cuda` flag must never select NVIDIA native helpers for AMD
   memory. Add tests for missing extensions and incompatible PyTorch builds.

Retain fp64 geometry, shifts, energies, forces and virials in both feature
precisions. Retain float spline coefficients for fp32 and double for fp64.
Start with strict fp32/fp64 GEMMs and no reduced-precision math policy.

## CUDA optimisation audit, 11 November 2026

This table records the original `980578b` audit. Line anchors refer to that
revision; the current-base refresh below overrides changed mechanisms and
thresholds. Paths are relative to `cpp/src/` unless prefixed otherwise.
"Early" means part of the generic first milestone; "later" means a deliberate
follow-up with its own numerical and performance acceptance.

| Existing mechanism and source | Reuse or replacement | Stage and AMD-specific work |
| --- | --- | --- |
| Species-sorted nodes, receiver CSR and sender transpose; deterministic gather (`cuda/cuda_engine.cu:772`, `cuda/cuda_conv.cu:207,258`) | Preserve layouts and ownership of writes; upload cached host-built graphs initially. | Early. Keep fixed accumulation order; do not replace gather with floating-point atomic scatter. |
| CG grouping and schedules (`conv_schedule.hpp:14`, `cuda/cuda_conv.cu:75,657`) | Reuse contraction algebra and packed schedules. | Early. Port generic staged kernels and retain the consumption barrier at `cuda_conv.cu:126`. |
| Lifetime arena, first-writer overwrite and shared scratch (`cuda/cuda_plan.cu:27,269,393,524`) | Reuse interval planning, `bwd_reads`, overwrite eligibility and zero-at-first-use. | Early. New backward reads must be declared; compare against unplanned buffers. |
| Grow-only buffers and resource ownership (`cuda/cuda_buffer.hpp:52`, `cuda/cuda_resources.hpp`) | Replace runtime allocation/copy/event calls with HIP; retain persistent capacity and failure cleanup. | Early. Account for native device memory; avoid steady-state allocation. Current code uses `cudaMalloc`, not an async allocator. |
| Linear/elementwise GEMMs (`cuda/cuda_engine_impl.cuh:98`) | `cublasSgemm`/`Dgemm` to hipBLAS with rocBLAS underneath. | Early. Preserve transposes, leading dimensions, beta/overwrite semantics and stream binding. No cuBLASLt port is required. |
| Per-pair spline grids, deduplication and batched/parallel table preparation (`cpu/radial_prepare.cpp`) | Reuse host algorithms and table error checks. Interleaved vector loads remain in the GPU evaluator (`cuda/cuda_math.cuh:7`). | Early. Check `float4`/`double2` alignment and double-precision interval selection. |
| Exact radial MLP (`cuda/cuda_radial.cu:488,594,747`) | Preserve batched values/derivatives, direct GEMM output and bounded scratch; port GEMMs. | Early. Preserve warning on spline-budget fallback and account for graph-sized `Wm/dWm` even when tiling is added. |
| Lean attention MLP and weight-gradient overwrite (`cuda/cuda_radial.cu:393,1061`, `cuda/cuda_conv.cu:857`) | Reuse fused cutoff/mask, direct output and sole-reader overwrite predicates. First-block element-pair export already applies. | Early. Adapt reductions; retain all eligibility restrictions. |
| Density fusion, NonLinear fusion and ZBL skip (`cuda/cuda_radial.cu:50,86,147,224,962`, `cuda/cuda_node_ops.cu:80`, `common/tmace_reader.cpp:398`) | Reuse mathematical fusions and guards. | Early. Implement `nl_gate` because shared lowering already emits it. |
| Generic DFS symmetric contraction (`cuda/cuda_symcon.cu:96`, `cpu/symcon_host.hpp:61,138`) | Reuse forest and bounded live state; generic kernel uses one thread per node/channel. | Early. Preserve the generic per-block fallback beyond DFS limits (64 output components, depth 8), with its different overwrite eligibility (`cuda_symcon.cu:693,727,736`). |
| Cached per-system embeddings (`cuda/cuda_node_ops.cu`, `python/turbomace/model.py:239`) | Retain per-system rows, gather and cache invalidation. | Early. Test changing feature data without a topology change. |
| Runtime-specialised conv and symcon, including materialised weights (`cuda/cuda_conv.cu:438,691,825`, `cuda/cuda_symcon.cu:552,603`) | Reuse generator algebra through a HIPRTC/compiler-module adapter. | Later. Change target names/options/code-object retrieval; adapt generated subgroup operations; preserve fallback diagnostics and cleanup. |
| JIT register accumulation, receiver software ring, channels/thread (`cuda/cuda_conv.cu:440,503,876,991`) | Preserve candidate algorithms, not their NVIDIA launch policy. | Later. Tune registers, LDS, 128-thread blocks, four-edge batches and splitting per AMD target. |
| Device graph construction, scans and stable sorts (`cuda/cuda_graph.cu:210,441,842,892`) | CUB to hipCUB/rocPRIM. | After host graphs. Verify stable key order, temporary storage and index widths against the host builder. |
| GPU neighbour search and regenerated tile edges (`cuda/cuda_neighbors.cu:75,170`, `cuda/cuda_graph.cu:483,534,638`) | Reuse cell-list geometry, packed shifts and sort keys after subgroup audit. | GPU neighbour search follows the first slice; regeneration follows tiling. Construction and regeneration must agree on edge ordering and cutoff arithmetic. |
| Checkpoint replay, receiver tiling, keep/replay, narrow retention and recomputed inputs (`cuda/cuda_plan.cu:115,377,596,743`) | Reuse schedules, `GView`, lifetimes and pure replay. | Later. Validate each mode separately; retain graph-sized exact-radial accounting. |
| Lazy sender lists, geometry tiling, regrowth, memory-based tile selection (`cuda/cuda_plan.cu:646`) | Reuse accounting and policy structure. | Later. Retune thresholds/margins and include library scratch; preserve fixed-order tile accumulation. |
| Graph capture, staged inputs, events, update/reinstantiate (`cuda/cuda_engine.cu:1271`) | HIP graphs offer the corresponding mechanism. | Later. Test BLAS capture, pointer lifetime, changed keys and failure recovery. Measure the replay threshold; do not inherit CUDA's 256-atom default. |
| Reverse-edge fused conv backward (`cuda/cuda_conv.cu:964`) | Algebra is reusable with symmetry/direction-independent-weight checks. | Optional experiment. Already opt-in and not faster on measured CUDA cases. |
| Halo exchange and owned-row skipping (`cuda/cuda_engine.cu:1017`, `cpp/include/turbomace/cuda_engine.hpp:101`) | Reuse schedule and row ownership, then add appropriate communication integration. | Deferred distributed milestone; explicitly reject in the first backend. |

hipBLAS exposes a BLAS interface over rocBLAS; hipCUB wraps rocPRIM. These are
appropriate initial library boundaries for the actual calls in this engine.
[hipBLAS](https://rocm.docs.amd.com/projects/hipBLAS/en/latest/index.html),
[hipCUB](https://rocm.docs.amd.com/projects/hipCUB/en/latest/index.html).

HIPRTC supports source compilation and code-object retrieval, including offline
compilation without a GPU driver when the architecture is supplied. It does not
validate kernel execution. Keep the generic path available if runtime compilation
fails, with the existing once-only notice contract.
[HIPRTC](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_rtc.html).

HIP has stream capture and graph launch, and `hipGraphExecUpdate` can fail when an
update is incompatible. Preserve an explicit re-instantiation/eager recovery path;
API availability alone does not establish equivalent capture behaviour.
[HIP graphs](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html),
[graph API](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/hip_runtime_api/modules/graph_management.html).

### Subgroups and arithmetic need explicit porting

The CUDA implementation assumes logical groups of 32 in generic kernels and
generated source: `& 31`, `>> 5`, reduction offsets starting at 16,
`0xffffffffu`, shuffles and `__syncwarp`. Neighbour regeneration even encodes the
lane assignment in `(sender << 21) | ((offset & 31) << 16) | (offset >> 5)`.
Replacing constants independently with `warpSize` would change that contract.

Start with an explicit logical-32 subgroup layer over the physical wave. Specify
lane/group IDs, shuffle width, ballots and masks, and use block barriers wherever
shared memory crosses subgroup boundaries. On wave64, both half-wave groups need
correct mask bits and active-lane handling; retain barriers in the generic conv.
Block barriers require uniform participation. Sender subgroups traverse different
edge counts (`cuda_conv.cu:284`), so replacing a subgroup barrier inside that loop
with a block barrier can deadlock; restructure the loop if block sharing is needed.
Host tests can check index/mask formulas, but wave32 and wave64 execution remains
a hardware gate. If a kernel cannot safely retain logical-32 semantics, redesign
its producer, consumer and ordering tests together.

HIP documents different physical wave sizes, 64-bit mask arguments even on wave32,
and explicit shuffle subgroup widths. Query capabilities and use those semantics;
do not equate "AMD" with wave64 or assume that changing a mask's type is enough.
Launch-bound and register policies also differ from CUDA.
[HIP language extensions](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html),
[porting guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html).

Preserve the explicitly ordered double arithmetic in
`cpp/include/turbomace/cuda_neighbors.hpp:46` when porting cutoff tests. Check
HIP intrinsic/compiler equivalents and disable contraction where the algorithm
requires separate operations. Test both sides of the cutoff with adversarial
coordinates; compare stored and regenerated edges exactly.

The original `980578b` sources had no inline PTX or asynchronous-copy pipeline.
That finding no longer applies: current main has both, as detailed next.
Integrated CUDA dispersion remains outside the first core-engine port milestone.

## Refresh against `7c91f93`

The following findings are against `7c91f93` and take precedence over the initial
inventory. Most host algorithms and the optional-module boundary remain useful.

| Current CUDA mechanism | HIP treatment |
| --- | --- |
| FP64 small-row GEMM uses inline PTX DMMA (`cuda_node_ops.cu:244,288`). Large fp32 GEMMs automatically select compensated three-product TF32 MMA, separate from opt-in `engine.tf32` (`:460,638,885`). | First port the existing conventional S/Dgemm+bias branch (`:1010`). An equivalent CUDA reference disables both `TM_LIN_SMALL` and `TM_LIN_TC`. `TM_JIT=0` does not disable AOT tensor-core code; exclude those definitions from HIP sources. AMD matrix-core arithmetic/layouts need later redesign and qualification. |
| Linear kernels use real `cp.async` commit/wait pipelines and PTX conversions (`cuda_node_ops.cu:474,544,720`). | These are AMD-specific redesigns, not runtime API substitutions. The initial HIP BLAS path does not need them. |
| Per-edge input-gradient buffers and receiver chunking (`cuda_conv.cu:82,1381`, `cuda_plan.cu:1063`) plus split JIT path groups (`cuda_conv.cu:978`). | Keep conventional generic conv initially. Later reuse the deterministic gather and compute/memory trade-off, including buffer/list accounting; retune register/splitting policy. |
| Shared precomputed spline locations and fp64 coefficient planes (`cuda_conv.cu:34,1165`, `cuda_math.cuh:21,61`). | Preserve uploader/evaluator `cstride`/`cdoff` agreement. The current fp64 layout is not the original all-interleaved layout; fp32 retains float4 interleaving. |
| Multi-node JIT DFS (`cuda_symcon.cu:218,690`). | Generic DFS/per-block remains the first path. Later reuse coefficient sharing with AMD register measurements. |
| Persistent NVRTC cache, checksum/atomic writes, one refresh after stale module load and concurrent preparation (`cuda_kernel_cache.hpp`, `cuda_compile.hpp`). | Reuse the cache policy for HIPRTC later with distinct backend/code-object identity and target/compiler/source/header/option keys. Never load CUDA cubins as AMD code. |
| Host offload of graph inputs and pinned host-kept tile intermediates (`cuda_offload.cu`, `cuda_plan.cu:1035`). | Defer both, including asynchronous prefetch, host registration and allocation policy. Reject unsupported capabilities; these introduce further POSIX dependencies for any future native Windows port. |
| Small-graph energy/ZBL/force/virial/neighbor fusions (`cuda_node_ops.cu:187`, `cuda_radial.cu:276`, `cuda_engine.cu:1596`). | Reuse algebra after generic correctness, then retune launch thresholds. |
| Fused native MD halves and graph/residency integration (`cuda_md.cu`, `python/turbomace/md/_stepgraph.py`, `_cuda_io.py`, `_driver_graph.py`, `_graphed.py`). | Extend the later backend-routing audit to these modules. Never dispatch ROCm pointers into NVIDIA MD or I/O helpers; preserve explicit rounding/NaN rules when porting fused MD. |

Current device graph construction defaults from 4096 edges and graph replay below
1280 atoms (`cuda_engine.cu:883,1628`), replacing the original thresholds.
Neither is an AMD tuning default. There is still no cuBLASLt path or blanket
fast-math flag, but the automatic compensated TF32 arithmetic needs its own
qualification. Preserve the separately rounded neighbour cutoff operations.

## Validation

### Checks that do not execute an AMD GPU

- Reuse `tests/native/test_native_schedules.py` (arena, convolution schedules and
  graph metadata) and `test_native_halo_schedule.py`. They need pytest and a C++
  compiler, not a GPU or `_core`. Adapt the mocked allocation/resource/compiler
  tests in `tests/native/` for HIP failure cleanup and code-generation contracts.
- Test backend routing with fake runtime identities, tensor metadata and absent
  modules. Test the lowering protocol and fusion inventory; do not duplicate the
  exporter. Check error handling for unsupported features before raw pointer use.
- Add an optional HIP host/device semantic check analogous to
  `scripts/check_cuda_syntax.sh`. Stubs can detect syntax/type mistakes only.
  Separately compile/link against real HIP/hipBLAS/hipCUB headers and libraries,
  in both precisions, for pinned representative wave32/wave64 targets.
- Export generated HIPRTC source for offline compilation, including spline and
  materialised-weight conv and split DFS kernels. Record compiler diagnostics
  and source/architecture keys. Test cache invalidation by source, precision,
  target/features and compiler version. Compilation is not numerical validation.
- Rebuild/test CPU and compile CUDA after shared-support changes. Run the CUDA
  runtime regression suite on available NVIDIA hardware before merging changes
  affecting that backend. Preserve generic-path race checks in that gate.

### First AMD hardware acceptance

Parameterize shared helpers and fixtures rather than copying the CUDA suite.
Use all 24 variants in `tests/support/model_cases.py`, all heads, both precisions,
and exact/spline modes. Explicitly instantiate HIP in qualification: running the
current `tests/qualification/` unchanged mostly tests CPU fixtures.
Add a `hip` pytest marker and a fixture that checks both native HIP availability
and the tensor runtime identity. Keep NVIDIA tests guarded as NVIDIA tests even
though ROCm PyTorch also exposes `torch.cuda`.

| Check | Initial criterion |
| --- | --- |
| Exact fp64 against the independent oracle | Start from repository targets: 1e-10 eV/atom energy, 1e-9 eV/A forces, 1e-10 eV/A^3 stress; retain the existing qualification scaling for extreme synthetic outputs. |
| fp64 against CPU | Existing magnitude-scaled 1e-9 relative gate; cross-backend bit identity is not required. |
| fp32 against oracle | Existing scaled 2e-5 eV/atom, 2e-4 eV/A, 2e-5 eV/A^3 gates. |
| Splines | Stored-coefficient error checks; qualification targets 1e-6 eV/atom, 1e-5 eV/A, 1e-6 eV/A^3 with the current strict test setup. Also record achieved error at default spline settings. |
| Independent derivatives and physics | Q2 finite differences for forces/stress, Q3 smoothness/cutoffs, Q4 invariances, Q5 rejected inputs, Q6 dynamics. Chebyshev uses the FD-checked reference because its mace-torch derivative is incomplete. |
| Repeatability and execution | Same-backend repeat determinism; batches versus singles; periodic/triclinic cells; isolated atoms/zero edges; empty-batch contract; optional outputs; stream ordering; changing topology/species/features; rejected rebuild recovery; OOM/resource cleanup. |
| Each later optimisation | Planner on/off, JIT/generic in fresh processes, graphs/eager, tiled/untiled and checkpoint/keep/replay. Require bit identity where the existing algorithm promises it, otherwise the established numerical tolerance; no speculative tolerance widening. |

Run the initial matrix on one identified supported GPU/OS/SDK combination, then a
second wave/architecture family before claiming both Instinct and Radeon support.
Use applicable AMD memory/error tooling and stress tests; host mocks do not prove
absence of device races. Add real checkpoints after synthetic coverage, preserving
the clean-room rule for oracle and competitor use.

### Performance acceptance

`bench/suite.py` refuses a HIP record unless it carries the recorded HIP build (compiler,
`CMAKE_HIP_ARCHITECTURES`, HIP libraries), the compiled and runtime HIP versions, the GPU
architecture, the `_hip` extension hash and the owned-device and host-RSS peaks.

Measure warm steady-state graph and end-to-end paths separately, with 30 or more
event-timed calls plus synchronized wall times, repeats and spread. Report wall
time, atom-steps/s and peak host/device memory. Torch allocator peaks do not cover
native engine allocations, so records carry the engine's owned-device peak; distinguish
process- and device-wide measurements and library scratch. Profile separately with
`TM_PROFILE=1`.

Compare changes with `python -m bench.suite compare baseline.json candidate.json` on
the same otherwise-idle hardware, program, precision, outputs, scope and build
configuration. Justify regressions above 3%. A CUDA-versus-AMD comparison on
different hardware is not the regression gate. Shared code also needs controlled
CPU/CUDA regression evidence; no AMD speed claim is possible from compile checks.
