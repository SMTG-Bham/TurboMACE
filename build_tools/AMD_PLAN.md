# AMD engine development plan

This page records the HIP implementation boundary, remaining development work and acceptance
criteria. For supported calls and examples, use the [AMD guide](../docs/guide/hip.md);
for installation and ARCHER2 jobs, use the [build guide](README.md#amd-hip-development).
[GitHub issues](https://github.com/SMTG-Bham/TurboMACE/issues) own the project backlog. Local worktree paths and old branch tips are not
reproduction instructions.

## Current implementation and evidence

HIP is an opt-in Linux backend with separate `_hip` bindings. Both feature precisions retain
float64 geometry/outputs. MI210 (`gfx90a`, wave64, ROCm 6.3.4) has the scoped evidence below;
Radeon/wave32 remains unqualified. Trained-model accuracy findings remain separate from
synthetic correctness, workflow parity and performance.

| Area | Implemented scope and retained evidence |
| --- | --- |
| Host inference and batching | Generic spline/exact `compute`, `compute_graph`, CPU-tensor staging and ASE; [controlled host-workflow gate](../bench/baselines/hip-host-workflows-2026-11/REPORT.md) |
| Host spline preparation | Shared host BLAS/OpenMP preparation and dynamic-LibSci concurrency guard; [table comparison](../bench/baselines/hip-host-tables-2026-11/REPORT.md) and [cold multi-engine checks](../bench/baselines/hip-multigpu-2026-11/REPORT.md) |
| Resident boundary | ROCm tensors, reusable outputs, caller streams and prepared/image graphs; [integrated qualification](../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md) |
| Memory controls | Explicit receiver rows, keep/replay and eager/lazy lists; [integrated qualification](../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md). Checkpointing is opt-in with [measured replay/arena/total-memory tradeoffs](../bench/baselines/hip-checkpoint-2026-11/REPORT.md) |
| Host D3/D4 | CPU correction after synchronous HIP output readback; requires host dispersion in the selected CPU extension; [integrated qualification](../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md) |
| Displacement workflows | Host-batched Vibrations/Phonons with ASE analysis; synthetic parity, restart and batching in the [workflow report](../bench/baselines/hip-host-workflows-2026-11/REPORT.md) |
| Host topology reuse | Stable nonnegative versions reuse topology uploads; geometry stays live and errors/release/path changes invalidate readiness; [upload report](../bench/baselines/hip-host-uploads-2026-11/REPORT.md) |
| Position autograd | First-order resident position VJP; [autograd qualification](../bench/baselines/hip-autograd-2026-11/REPORT.md). No Hessians, cell/charge gradients or weight training |
| Multiple GPUs | Independent host inference batches; [two-MI210 qualification](../bench/baselines/hip-multigpu-2026-11/REPORT.md). No HIP MD, relaxation or domain decomposition |

The default engine uses generic kernels and eager execution. Optional generated node-add
preparation and staged graph replay are experimental; the [runtime-preparation guide](../docs/guide/hip-runtime-preparation.md)
and [development record](../docs/development/hip-runtime-preparation-wip.md) distinguish implemented
resources and MI210 checks from pending accuracy, stream-lifetime and performance acceptance.
Neither has an accepted speedup or Radeon qualification. Receiver tiling and checkpointing are off
by default. Automatic tile selection, geometry/virial tiling, edge regeneration and host offload
remain unavailable; exact radial weights retain full-graph storage. Resident dispersion is
rejected rather than silently omitted. See the configuration reference for the precise exposed
controls and current capability checks.

## Runtime target and Windows support

Linux/ROCm is the implemented execution target; Windows can be used for authoring.
Native Windows support is separate work, not a prerequisite for writing the AMD
backend. WSL uses the Linux route. CPU and HIP compilation and host checks have
run in WSL; native MI210 execution was numerically qualified separately on ARCHER2.

The original portability audit identified the following packaging constraints. Line numbers in
this table refer to the 11 November audit, not the current checkout:

| Engine | Source evidence | Consequence |
| --- | --- | --- |
| CPU | `cpp/src/cpu/radial_host.hpp:15` includes `unistd.h`; `simd.hpp:17` uses GNU vector extensions; `blas.cpp:12` uses a GNU weak symbol. `CMakeLists.txt:29,87` supplies GNU compiler flags. | Native Windows needs portability and packaging work. This audit does not establish that a Clang/MinGW build is impossible. |
| CUDA | `CMakeLists.txt:123` builds `turbomace_cuda` and links it into the CPU-containing `_core`; `cuda_engine_impl.cuh:44` includes the same radial host header. | NVIDIA's Windows toolkit support does not make this package Windows compatible. |
| Metal | `CMakeLists.txt:197` rejects non-Apple systems. | Requires macOS. |
| CI and wheels | `.github/workflows/ci.yml:11,66` and `wheels.yml:9` target Linux/macOS, with CUDA compilation in a Linux container. | No native Windows build/test coverage is defined. See [#481](https://github.com/SMTG-Bham/TurboMACE/issues/481) for CI execution caveats. |

AMD documents HIP support on Linux and Windows, with API-specific limitations on
Windows. Choose and pin the SDK, compiler, OS and `gfx` targets when establishing
the build environment; do not infer a supported GPU/OS combination from a product
family name. The current compatibility matrix is the source for that choice.
[HIP platform FAQ](https://rocm.docs.amd.com/projects/HIP/en/latest/faq.html),
[ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html).

## Engine boundary

1. **Shared program and lowering.** Reuse `.tmace`, the exporter, canonical native lowering,
   spherical harmonics, host spline preparation and mathematical schedules. There is no
   AMD-specific model format.
2. **Isolated build.** `TURBOMACE_HIP=OFF` is the default. The native target and lazy `_hip`
   extension discover/link ROCm only when enabled, require explicit architecture targets, and
   expose versioned capabilities. Ordinary CPU/CUDA imports must not acquire HIP dependencies.
3. **Explicit ownership.** Native buffers, streams, events and BLAS handles belong to their HIP
   device. Validate metadata, allocation bounds, logical tensor storage and runtime identity
   before pointer access. Unsupported controls must fail rather than silently doing nothing.
4. **Shared host symbols with deliberate linkage.** Type-independent graph support lives in
   `cpp/src/common/graph.cpp`; host BLAS and `radial_prepare.cpp` compile into the HIP target.
   Do not depend on `_core` exporting C++ symbols. Preserve CPU ISA-module isolation and avoid
   mismatched inline definitions across host OpenMP and HIP compilation.
5. **Backend and tensor device are distinct.** `hip:N` is the explicit native selection.
   ROCm PyTorch calls its devices `cuda:N`; after ROCm Torch is imported, the Python adapter
   canonicalises those device names to HIP. Never route AMD pointers into NVIDIA `_core`
   helpers. Host-array inference and native discovery must remain usable without ROCm Torch.
6. **Capability checks across front ends.** Model, ASE, batching, displacement and multi-GPU
   dispatch must agree on support. Gate torch-sim, MD, relaxation, domain communication, resident
   dispersion and LAMMPS until their own implementations and acceptance are complete. The
   [AMD guide](../docs/guide/hip.md) owns the public support matrix.

Keep strict fp32/fp64 GEMMs, fixed accumulation order and the existing warning/error contracts.
The generated HIP view of canonical CUDA sources is checked by source anchors and a manifest;
changes to shared source need CPU/CUDA regression checks as well as HIP validation.

## Remaining development and exit conditions

1. **Extend hardware and trained-model coverage.** Resolve the strict findings retained in the
   [foundation-model investigation](../archive/reports/hip-foundation-2026-11.md), qualify
   displacement convergence on trained weights, and execute the full matrix on a wave32 target.
   Successful compilation is not an execution result.
2. **Device graph and neighbour construction.** Preserve host graph order, packed image semantics,
   cutoff rounding, changed-cell checks and cache invalidation. Prepared resident calls currently
   have host-built topology; adding a device builder needs independent host/device edge parity.
3. **Simulation front ends.** Add torch-sim, MD and relaxation through explicit capabilities,
   reusing skin and batching rules. Require trajectory/relaxation correctness, changing-cell
   coverage and whole-workflow timing before enabling them.
4. **Runtime specialisation and replay.** Qualify the experimental generated node add, provider-keyed
   persistent cache, bounded per-engine preparation reuse and staged graph replay. Extend to conv/symcon
   only after generic/JIT and eager/replay comparisons, stream/lifetime/failure tests and target-specific
   timing. Preserve generic recovery and diagnostic switches; local compiler/fault tests do not
   establish GPU acceptance.
5. **Further memory scaling.** Extend the qualified explicit tiling/checkpointing subset with
   automatic policy, geometry tiling, regeneration or host offload only when individually
   validated. Measure total-owned memory, library exclusions and recomputation cost; smaller
   logical arenas alone are insufficient.
6. **Additional integrations.** Domain exchange, resident dispersion and LAMMPS are separate
   milestones. Independent-batch multi-GPU inference does not qualify them.

Any temporary slower path needs a measured cost or an explicit measurement still required.
Update the public backend/options documentation with each behaviour change. No default should
claim hardware support until the corresponding accuracy and performance gates pass.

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
Use every variant in `tests/support/model_cases.py`, all heads, both precisions,
and exact/spline modes. Explicitly instantiate HIP in qualification: running the
current `tests/qualification/` unchanged mostly tests CPU fixtures.
Use the `hip` pytest marker and fixtures that check both native HIP availability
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

`bench/suite.py` and `bench.hip` support HIP host-array graph/e2e/ASE cases in both
radial modes. Preserve native backend, driver, HIP compiler/runtime, BLAS,
architecture, wave size and extension/build provenance. New resident or simulation
benchmark paths need their own completed-work timing and memory contracts.

Measure warm steady-state graph and end-to-end paths separately, with 30 or more
event-timed calls plus synchronized wall times, repeats and spread. Report wall
time, atom-steps/s and peak host/device memory. Torch allocator peaks do not cover
native engine allocations; instrument native high-water
allocations and distinguish process/device-wide measurements and library scratch.
Profile separately with `TM_PROFILE=1`.

Create the first AMD baseline only after correctness passes. Compare subsequent
changes with `python -m bench.suite compare baseline.json candidate.json` on the
same otherwise-idle hardware, program, precision, outputs, scope and build
configuration. Justify regressions above 3%. A CUDA-versus-AMD comparison on
different hardware is not the regression gate. Shared code also needs controlled
CPU/CUDA regression evidence; no AMD speed claim is possible from compile checks.

## Initial CUDA optimisation audit

This table records the original `980578b` audit. Line anchors refer to that
revision; the dated baseline refresh below overrides changed mechanisms and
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
The later `7c91f93` audit found both, as detailed next.
Integrated CUDA dispersion remains outside the first core-engine port milestone.

## 11 November baseline refresh

The following findings are against `7c91f93` and take precedence over the initial
inventory. Most host algorithms and the optional-module boundary remain useful.

| CUDA mechanism at `7c91f93` | HIP treatment planned at that revision |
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

At that revision, CUDA device graph construction defaulted from 4096 edges and graph replay below
1280 atoms (`cuda_engine.cu:883,1628`), replacing the original thresholds.
Neither is an AMD tuning default. There is still no cuBLASLt path or blanket
fast-math flag, but the automatic compensated TF32 arithmetic needs its own
qualification. Preserve the separately rounded neighbour cutoff operations.
