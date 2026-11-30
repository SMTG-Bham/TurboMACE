# AMD engine development plan

#218 candidate is a narrow synchronous HostEngine upload cache keyed by mapped owned host generation and dimensions. Publish readiness only after successful completion; geometry always uploads, and errors/release/path changes invalidate it. No resident implementation or kernel changes. Host contracts, four MI210 lifecycle cases, direct-copy tracing and strict124 pass. Minimal reversed-order warmed graph/ASE confirmation also passes; whole-call timing claims stay limited to the measured small synthetic fixture.
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


Local receiver-tiling candidate (#214/#228/#230): retain generic GView receiver/sender-subset operations and uniform-barrier block sender; expose explicit rows, keep/replay and eager/lazy lists only. Disable automatic rows, narrow keep, input recomputation, grow/regrow, regeneration/offload and tiled geometry/virials. Exact radial allocations remain full-graph; HIP-only upload publication is exception safe. Host mocks and offline SDK compilation are readiness checks, not MI210 acceptance; ARCHER ROCm 6.3 must rebuild the candidate compiled locally with SDK 7.16.

Isolated #215 candidate removes the host-array dispersion prohibition and reuses existing CPU _DispersionState contexts after synchronous HIP result readback. No native kernel/build changes: the selected CPU extension must provide host dispersion. Local compiled-host and dispatch checks do not establish combined MI210 acceptance. Later resident integration must reject configured dispersion before any resident compute/prepare work; never return uncorrected MACE silently.

Start with one optional HIP/ROCm backend for AMD GPUs, with a complete generic
single-device execution path before JIT compilation, graph replay and hardware
tuning. Preserve the existing accuracy targets and reuse CUDA's mathematical
structure, memory planning and portable fusions. Instinct and Radeon can share
this engine, with capability checks and separately measured tuning choices.
The first numerical qualification passed on ARCHER2's Instinct MI210 (`gfx90a`,
wave64, ROCm 6.3.4) on 11 November 2026. This covers the synthetic-model host-array
suite; Radeon/wave32 execution remains unqualified. The later
[MI210 host-workflow comparison](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes the 3% gate for its 124 graph/e2e/ASE and batch cases.

The initial audit, dated 11 November 2026, used commit
`980578b4800b752ef34a59fdb49df23fe32f2802`. Development now uses
`7c91f9331afb17127d6d5f2dff08a5e85982205b`, after an isolated fast-forward of this
worktree to current main. The refresh below supersedes the initial audit where
CUDA has changed. Generic host-array HIP inference is now implemented, with
compiler, numerical and performance qualification recorded as separate gates.
The current qualification branch is `codex/amd-qualification` in
`D:\TurboMACE\wt\amd-engine-plan`; its Git metadata is in
`D:\TurboMACE\.git`. The main checkout and the original network checkout retain
their existing source changes. Continue development in this worktree.

## Runtime target and Windows support

Use Windows for authoring and propose Linux/ROCm as the first execution target.
Native Windows support is separate work, not a prerequisite for writing the AMD
backend. WSL uses the Linux route. CPU and HIP compilation and host checks have
run in WSL; native MI210 execution was numerically qualified separately on ARCHER2.

The current TurboMACE engines are not Windows-ready as packaged:

| Engine | Source evidence | Consequence |
| --- | --- | --- |
| CPU | `cpp/src/cpu/radial_host.hpp:15` includes `unistd.h`; `simd.hpp:17` uses GNU vector extensions; `blas.cpp:12` uses a GNU weak symbol. `CMakeLists.txt:29,87` supplies GNU compiler flags. | Native Windows needs portability and packaging work. This audit does not establish that a Clang/MinGW build is impossible. |
| CUDA | `CMakeLists.txt:123` builds `turbomace_cuda` and links it into the CPU-containing `_core`; `cuda_engine_impl.cuh:44` includes the same radial host header. | NVIDIA's Windows toolkit support does not make this package Windows compatible. |
| Metal | `CMakeLists.txt:197` rejects non-Apple systems. | Requires macOS. |
| CI and wheels | `.github/workflows/ci.yml:11,66` and `wheels.yml:9` target Linux/macOS, with CUDA compilation in a Linux container. | No native Windows build/test coverage is defined. Existing CI jobs still have the execution caveats recorded in #481. |

AMD documents HIP support on Linux and Windows, with API-specific limitations on
Windows. Choose and pin the SDK, compiler, OS and `gfx` targets when establishing
the build environment; do not infer a supported GPU/OS combination from a product
family name. The current compatibility matrix is the source for that choice.
[HIP platform FAQ](https://rocm.docs.amd.com/projects/HIP/en/latest/faq.html),
[ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html).

## Proposed engine boundary

1. **Keep the program and lowering shared.** `python/turbomace/lowering.py:44,89`
   already accepts `engine_cls` and builds through `set_options`/`add_op` using
   primitive maps and arrays. Reuse `.tmace`, the exporter, canonical lowering,
   spherical harmonics, host spline preparation, convolution schedules and
   symmetric-contraction forests. No AMD-specific model format is needed.
2. **Add an isolated, opt-in build.** The implementation uses `TURBOMACE_HIP=OFF`, a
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
5. **Separate the backend from the tensor device.** The explicit public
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
   `md/driver.py:432` and `relax/driver.py:407`. Gate `multi_gpu.py`,
   `domain_decomposition/`, `dispersion.py` and LAMMPS until implemented.
   A tensor's `is_cuda` flag must never select NVIDIA native helpers for AMD
   memory. Add tests for missing extensions and incompatible PyTorch builds.

Retain fp64 geometry, shifts, energies, forces and virials in both feature
precisions. Retain float spline coefficients for fp32 and double for fp64.
Start with strict fp32/fp64 GEMMs and no reduced-precision math policy.

## Initial CUDA optimisation audit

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

## Current base refresh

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

## Implementation order and exit conditions

1. **Build and interface foundation.** Add the optional target/module,
   explicit backend routing and capability errors. Add
   host tests for routing, absent HIP libraries, resource cleanup, mask/index
   arithmetic and layouts. Establish a pinned Linux ROCm compiler environment
   usable without GPU execution. Exit: CPU-only import/build has no new ROCm
   dependency; real HIP compilation/linking succeeds for explicit targets in
   both precisions; existing shared-code checks pass. The initial source slice
   now implements opt-in runtime discovery, resource ownership, BLAS wrappers,
   logical-32 shuffles and native host-array bindings. A checked build-time
   adaptation of this repository's generic CUDA sources supplies both HIP
   precisions, excluding NVIDIA-only linear kernels and JIT/replay. Build logs
   under `build/hip-foundation` distinguish local SDK checks from the native
   ARCHER2 ROCm 6.3.4 build, which passed using direct GCC and explicit CPU LibSci
   paths. The CPU `_core` has no HIP/MPI dependency in the corrected build.
2. **First usable correctness milestone.** Implement all core op kinds in
   eager, untiled execution: geometry/harmonics, embeddings, linear and element
   linear, activation/add/gate/nl_gate, spline and exact radial, edge_sum/node_div,
   ZBL, generic conv, generic DFS/per-block symcon, energy and force/virial assembly. Retain
   arena reuse, cached graphs, portable fusions and first-writer rules. Provide
   host `compute_graph` with native upload/readback staging, with per-atom energies
   and optional outputs. The synthetic-model numerical suite passed on MI210
   (`gfx90a`, wave64); other devices require their own execution qualification.
   CPU tensors with Cartesian-shift graphs use native host staging; resident
   tensors/streams/prepared-image graphs now have an experimental implementation awaiting hardware qualification. Host-built graphs
   are the initial explicit graph-construction policy; host `compute`/ASE may use
   that policy without pretending to provide GPU neighbour search. No silent
   device-to-host fallback in resident calls. Exit: all hardware acceptance
   checks below pass on a recorded AMD target. Without hardware this stage is
   only implementation/compile ready, not validated.
3. **Resident workflows.** Port neighbour construction, graph ownership/packed
   images and device graph sorting. Add stream-safe integration to ASE,
   torch-sim, MD and relax through capabilities. Reuse existing skin rules.
   Exit: host/device graph agreement, geometry/cutoff checks, changing cells,
   trajectory/relaxation tests and measured graph-versus-end-to-end costs.
4. **Runtime specialisation and replay.** Add HIPRTC conv/symcon kernels,
   including attention/exact materialised-weight variants, then HIP graphs.
   Validate generated kernels against generic kernels and graph execution against
   eager execution before enabling defaults. Retain explicit diagnostic switches.
5. **Memory scaling and tuning.** Add checkpointing, receiver tiling, kept or
   replayed values, lazy lists, geometry tiling and edge regeneration in that
   order. Profile each change. Tune subgroup strategy, block size, channels per
   thread, register use, LDS use, GEMMs and launch thresholds on actual targets.
   Add multi-GPU/domain exchange, dispersion and LAMMPS as separate extensions.

Any temporary slower path gets a `TODO(perf)` with its cost or an explicit
measurement still needed. Every implemented backend option/fallback must update
`README.md`, relevant `docs/guide/` pages, `docs/reference/configuration.md`,
`docs/accuracy.md`, `docs/performance.md`, `docs/faq.md`, `bench/README.md`,
`CHANGELOG.md`, the tracking GitHub issue and working instructions in the same change. Implemented
options remain experimental until their hardware acceptance gates pass.

## Validation before and after hardware is available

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

Adapt `bench/suite.py` to recognize HIP capabilities and record native backend,
driver, HIP compiler/runtime, rocBLAS, architecture, wave size and extension/build
hashes. Its current GPU-exact rejection at line 395 is stale relative to CUDA's
exact implementation; replace that blanket restriction with capability checks.

Measure warm steady-state graph and end-to-end paths separately, with 30 or more
event-timed calls plus synchronized wall times, repeats and spread. Report wall
time, atom-steps/s and peak host/device memory. Torch allocator peaks do not cover
native engine allocations (`bench/suite.py:514`); instrument native high-water
allocations and distinguish process/device-wide measurements and library scratch.
Profile separately with `TM_PROFILE=1`.

Create the first AMD baseline only after correctness passes. Compare subsequent
changes with `python -m bench.suite compare baseline.json candidate.json` on the
same otherwise-idle hardware, program, precision, outputs, scope and build
configuration. Justify regressions above 3%. A CUDA-versus-AMD comparison on
different hardware is not the regression gate. Shared code also needs controlled
CPU/CUDA regression evidence; no AMD speed claim is possible from compile checks.

## State of this worktree

- Worktree and branch created from the recorded commit; checkout and Git objects
  are local. The main checkout's pre-existing untracked `AGENTS.md` is preserved;
  it matched `CLAUDE.md` at the original base (upstream later stopped tracking
  that file). `/wt/` is ignored only through the local Git exclude file.
- Repository/build/test audits and official HIP/ROCm/PyTorch documentation checks
  completed. Each inventory states its source revision.
- The initial plan's local Markdown links, LF/no-BOM formatting and whitespace checks passed.
  Git metadata paths and the absence of shared-object alternates were checked.
- Development discovered an existing WSL Linux host toolchain. An isolated
  `.venv-hip-host` supports CPU builds and host tests without changing existing
  environments. The CPU-only rebuild and 117 host/Python checks passed; two
  real-extension checks skipped because `_hip` was absent. Host binding syntax
  checks passed and `_core` has no HIP dependencies. Exact commands/results are
  in `build/hip-foundation/`; the development guide records their scope. Follow-up
  inference work adds a real isolated ROCm SDK, generated generic kernels, shared
  host graph definitions, host-array bindings and hardware acceptance tests.
- Existing CPU/CUDA/Metal numerical kernels are unchanged. On 11 November 2026,
  native ARCHER2 MI210 (`gfx90a`, wave64) build and numerical qualification passed
  with ROCm 6.3.4 (HIP compile/runtime 60342134), direct GCC 14 `g++`, Python
  3.11.7, PyTorch 2.9.1+rocm6.3 and mace-torch 0.3.16. All 30 HIP tests passed
  (66 unrelated tests deselected): 24 synthetic variants/all heads in fp64/fp32,
  exact/spline modes, optional outputs/ASE, force/stress derivatives, deterministic
  repeats/workspace release and empty/invalid graphs. Radeon/wave32 execution remains unqualified.
- Initial graph-scope timings on the shared MI210 allocation passed accuracy and
  bitwise-repeat checks for all four precision/radial cases of a 512-atom synthetic
  residual model. [The performance page](../docs/performance.md#initial-mi210-measurements)
  records wall time, throughput and memory scope. The later
  [controlled host-workflow comparison](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md)
  passes the 3% gate for 124 cases, independently of those initial shared-allocation timings.
- ARCHER2 requires direct `g++` and explicit CPU LibSci include/library paths:
  the Cray `CC` wrapper injected HIP/MPI into `_core` and broke import-order
  initialization. The corrected `_core` has only CPU LibSci/libgomp/standard
  dependencies. The isolated validation venv uses pandas 2.3.3 with NumPy 2.4.4.
  See [the build recipe](README.md#archer2-mi210-validation).
- Full local `gfx90a` compile/link/import and `gfx1100` compile/link passed with ROCm SDK package 10.1.0,
  AMD Clang 24 and HIP 71626385. The combined native/host/Python checks passed
  (205 passed, 29 skipped); discovery found zero AMD devices. No GPU inference
  was executed. The local build and test logs are under `build/hip-foundation/`.
- Benchmark dispatch/provenance checks passed separately (118 passed, one optional
  oracle case skipped). Two later HIP output-validation cases skipped without a
  device. CUDA 12.3 compiled both graph precisions for `sm_80`, and the shared CPU
  graph helper passed linkage, ordering and rejected-rebuild checks.

### Host finite-displacement vibrations (#235)

Native HIP Vibrations uses host geometry, batched force submissions and ASE analysis. Synthetic
constrained-water MI210 checks pass Hessians, squared frequencies, modes, constraints, rebatching
and restart in both precisions/radial modes. The shared host-workflow archive records throughput
and memory. Trained-model convergence and Radeon remain open; resident MD/relaxation stay gated.

### Host supercell phonons (#236)

Native HIP Phonons shares the host force workflow and retains the existing periodic-cell, constraint
and embedding restrictions. Synthetic carbon-cell MI210 checks pass force constants, bands, DOS,
acoustic correction, rebatching and restart in all four precision/radial modes. The shared benchmark
records serial/batched throughput and host/device peaks for both displacement workflows. Trained-model
convergence and Radeon remain open; resident MD/relaxation stay gated.

### Host spline preparation qualification (#210)

The [MI210 extraction report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-tables-2026-11/REPORT.md) records a fresh
124-case warm 3% pass, native54, cold108/table36 and profile36 passes. All 18 cold first-call medians
improve; NonLinear fp64 at 16 threads is 13.309124 -> 0.766104 s. The largest pre-validation peak
host-RSS cost is +286.234 MiB / 11.687% for OMAT fp32 at 16 threads, alongside an 11.09x shorter
first call; owned GPU peaks match. The measured host-memory tradeoff and phased cold ordering are
explicit. Actual ARCHER table bytes are identical, without claiming universal cross-compiler identity.
Runtime audits use the actual Torch-bundled GNU libgomp preload and recorded LibSci; Radeon remains open.

### HIP interaction-layer checkpointing (#213)

Two unchanged host-boundary production files and three tests follow accepted #210. Defaults remain
`checkpointing=False`, `auto_checkpoint=0`. The [MI210 report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md)
records native24, default warm124, calibrated pressure4 and profile8 passes. Enabled replay costs
10.881–13.104%; 36.066% arena savings yield 3.518–3.535% total-owned savings in exact mode or
27.554–28.238% in spline mode. The measured opt-in memory/cost tradeoff is explicit. A 512 MiB
runtime reserve and traced post-OOM rebuild bounds qualify typed allocation recovery; the retained
near-zero-free-memory HSA abort remains outside Python recovery. Radeon and #202 findings stay open.

### Experimental resident boundary (#207/#217/#234/#233)

A shared native/Python implementation adds ROCm-aware dispatch, resident feature/geometry/output
buffers, stream/event ordering and prepared topology/current image cells. Its versioned extension
capabilities distinguish implementation from MI210 hardware qualification, recorded in the integrated report. Pointer
allocation ranges and logical tensor extents, aliases, failed embedding lifetimes, cross-thread model
entry and event failure cleanup have focused host tests. Existing host-only and CPU/CUDA/Metal paths
retain their contracts; native device graph build, graph replay and autograd remain separate issues.

Runtime preparation (#208/#220/#209) is experimental and opt-in (#279): generated node add and staged graph replay pass on an MI210 but are not faster than the generic path; see `docs/development/hip-runtime-preparation-wip.md`. Generic HIP defaults and qualification limits are unchanged. See the runtime-preparation WIP handoff in docs/development.

Local implementation update (#208/#220/#209): optional compiler/module ownership, provider-keyed persistent cache, bounded per-engine preparation reuse, generated node add and staged graph replay are implemented for experimental validation. Defaults remain generic. Local compiler and fault tests are distinct from pending GPU numerical, stream-lifetime, cache/replay and performance acceptance; no Radeon execution is established.
