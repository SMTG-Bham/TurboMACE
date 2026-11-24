# HIP runtime preparation: validation record

This record covers the local preparation of the experimental #208/#220/#209 paths
and the subsequent ARCHER2 MI210 checks on 20 November 2026. Revisions and hardware
are recorded with each set of results. The selected GPU checks do not establish
support for every stream or schedule, or a general performance benefit; the remaining
work is listed below. Defaults remain generic and eager. For current controls, see
{doc}`../guide/hip-runtime-preparation`.

## Implemented scope

- HIPRTC compiler/module ownership, checked device/stream cleanup and generic
  fallback for recoverable preparation or generated-add failures. Earlier HIP
  errors propagate; a failed graph launch is never retried as eager work.
- Source/headers/options/precision/target/compiler/runtime/provider identities,
  checksum-verified atomic disk caching, bounded concurrent in-memory preparation,
  stale-object refresh, typed memory-pressure retry and bounded parallel prewarm.
- Model-width generated CAdd forward in the engine, explicitly selected with
  `TM_HIP_RTC_ADD=1`; `TM_JIT=0` vetoes it. A pinned absolute HIPRTC provider is
  required. Other operators and backward execution retain their generic paths.
- Staged graph capture, update/reinstantiate and replay, explicitly selected with
  `TM_HIP_EXPERIMENTAL_GRAPH=1`; `TM_GRAPH=0` vetoes it. Unsupported schedules remain
  eager. Captured-address invalidation, checked drains and deferred callback drops
  protect storage ownership. See [contracts and counters](../guide/hip-runtime-preparation.md).

Provider snapshots cover the HIPRTC/COMGR/runtime/executable `DT_NEEDED` closure
and explicit extra inputs, hashed once per process. They
are not proof of every non-DSO or lazily loaded compiler dependency: use immutable,
fully pinned providers. Owner cancellation suppresses stale publication;
`queue.drop()` is the explicit cancel-and-wake operation.

## Local validation

Measured build source: `7867b004bfbc9264f7aba345cc889b95ea47151c`.
The full Release CPU and HIP extensions configure and link with both
`CMAKE_HIP_ARCHITECTURES=gfx90a;gfx1100`, OpenMP and host dispersion enabled.
All 1,477 tracked file hashes match before/after this build. Its compiler/toolchain
is local GNU 11.4, HIP Clang 24 and Python 3.11; it is not the ARCHER ROCm6.3 build.
Raw commands, CMake cache, logs, source hashes and native hashes are retained in
ignored `build/local-validation/final-build-report.json` and adjacent logs.

- Combined native resource, graph, translation, exact-upload, configuration,
  provider-selection and concurrency checks: **36 passed**. The restored CMake
  installation allowed all configuration checks to run.
- Focused CPU/frontend contracts against the final build: **148 passed, one skip**
  for the unavailable optional `torch_sim` package, in 28.41 seconds. The output is
  retained in `final-host-tests.log`.
- Independent reviews reproduced and fixed prior-error suppression, diagnostic
  allocation leaving abandoned futures, destructor error clearing and unchecked
  graph-drop drains. Their regression tests pass. A suspected sticky-error issue
  was disproven; no redundant workaround was added.
- Actual HIPRTC offline compilation passes twelve architecture/precision/width
  cases. Real-provider concurrent preparation passes for gfx90a/gfx1100: eight
  equal requests share one object, distinct requests prepare concurrently, and
  new-context/disk hits match bytes with stable provider closure. No module was
  loaded and no GPU kernel executed in these offline checks.
- The final linked HIP extension imports successfully without loading HIPRTC;
  default import does not acquire the optional compiler provider.

The local frontend environment uses existing CUDA PyTorch, not ROCm PyTorch.
Host stand-ins and offline AMD code generation do not establish GPU correctness,
async lifetime behavior, Radeon support or a 3% timing/memory gate.

## ARCHER2 MI210 results, 20 November 2026

Branch merged with main `3a92aa0`; ROCm 6.3.4, PrgEnv-gnu, LibSci, `pytorch/2.9.1-gpu`,
`gfx90a`, budget `e05-pool`. The PR head before the merge (`85c2285`) gave the same
generic and graph-replay test results as the merged branch; its generated-add run was
stopped before it finished. Merging needed one adaptation: main's CUDA graph
key has nine fields (the polar long-range epoch), so the HIP replay key now carries
nine canonical fields, seven staging addresses and the epoch, and per-atom virial
requests stay eager.

- HIP suite and native tests (`321abee8`/`b007ecb8`): 173 passed, 8 skipped. The only
  failure is `test_all_variants_against_cpu_and_oracle[spline-fp64]` (stress 1.104e-9
  against 1e-9). It fails identically on main and passes with `TM_SPLINE_PACK=0` (set for the whole
  process), so the packed fp64 spline table (#294) moves the result, not this PR. Which
  side (CPU reference or HIP model) was not isolated. Tracked in #456.
- `TM_HIP_EXPERIMENTAL_GRAPH=1`: `test_hip_experimental_graph.py` (fp64/fp32 x
  exact/spline) passes with positive captures and replays, plus inference and runtime
  tests (25 passed). With `TM_GRAPH=0` set as well, captures and replays stay at zero
  (1 capture and 119 replays without it).
- `TM_HIP_RTC_ADD=1`: generated add passes in fp64 and fp32 with positive launches and no
  fallbacks; a missing provider falls back once; `TM_JIT=0` gives zero launches.
- Real ROCm 6.3.4 HIPRTC provider with the narrowed closure (20 provider files, 0.76 s to
  hash in a small process): offline compilation in fp64/fp32, generated add, cross-process
  disk-cache hits, eight same-key prewarm callers sharing one object with a stable closure
  after compilation, and the GPU smoke test (logical-32 AOT/RTC parity, release, target,
  truncation and missing-function rejection, cold then warm cache).
- Two test defects were fixed: the fallback test called the `notices` property, and three
  native tests hard-coded `c++` (ARCHER2's system GCC rejects `-std=c++20`).

Paired timing, one MI210, separate processes in ABBA order, 22 atoms / 1290 edges,
exact radial, median of 400 calls:

| Model | Generic | Graph replay | Generated add |
| --- | ---: | ---: | ---: |
| residual fp64 | 7.159 ms | 7.114 ms (-0.6%) | 7.362 ms (+2.8%) |
| residual fp32 | 6.852 ms | 6.798 ms (-0.8%) | 7.053 ms (+2.9%) |
| embedding fp64 | 7.157 ms | 7.172 ms (+0.2%, not captured) | 7.388 ms (+3.2%) |
| embedding fp32 | 6.896 ms | 6.876 ms (-0.3%, not captured) | 7.107 ms (+3.1%) |

Replay captured once and replayed 419 times for the residual model and used 14.7 MB more
device memory for staging; node inputs keep the embedding model eager, as intended. At
this size the call is not launch-bound, so replay gains little. Generated add is 2.8-3.2%
slower, over the 3% regression limit in two of four cases, and is not an accepted
optimisation.

Larger batches (K independent copies of the same 22-atom batch, one MI210 each, ABBA,
median of 300 calls; replay captured once and replayed every call):

| Atoms / edges | Model | Generic | Graph replay | Extra device memory |
| --- | --- | ---: | ---: | ---: |
| 220 / 12,900 | residual fp64 | 9.151 ms | 9.119 ms (-0.3%) | 14 MB |
| 220 / 12,900 | residual fp32 | 8.032 ms | 7.955 ms (-1.0%) | 15 MB |
| 1,100 / 64,500 | residual fp64 | 18.248 ms | 18.204 ms (-0.2%) | 17 MB |
| 1,100 / 64,500 | residual fp32 | 14.244 ms | 14.221 ms (-0.2%) | 16 MB |
| 4,400 / 258,000 | residual fp32 | 39.965 ms | 39.963 ms (0.0%) | 23 MB |

A 22-atom call already takes about 7 ms and a 220-atom call about 8 ms. Python accounts
for under 0.1 ms of it: with `TM_PROFILE=1` the device time is backward conv 3.17 ms (its
sender pass 2.47 ms), backward symcon 1.31 ms, forward conv 1.28 ms and forward symcon
0.96 ms. The generic conv and symmetric-contraction kernels are latency-bound at small
sizes; launch overhead, which replay removes, is a small fraction of the call. With `TM_HIP_RTC_ADD=1` the whole
HIP suite also passes (148 passed) apart from the spline-fp64 check above.

Provider snapshot cost: hashing every loaded ELF read 8.49 GB under ROCm PyTorch
(rocSOLVER, rocSPARSE, MAGMA, RCCL, MIOpen, Triton) and the first generated-add call took
34.4 s cold and 32.5 s with a warm disk cache. With the `DT_NEEDED` provider closure hashed
once per process (`d63b7b76`): 2.71 s cold (including compilation), 0.94 s warm, 0.024 s
for a second engine in the same process; generic first call 0.08 s.

Also found on main while qualifying #355: running `tests/backends/hip/test_hip_runtime.py`
before PyTorch initialises HIP in the same process leaves PyTorch with "No HIP GPUs are
available" for every later test. Calling `turbomace._hip.device_count()` before `load()`
fails the same way (#457).

## Remaining hardware work

1. Decide whether generated add is worth keeping: it is correct but never faster. Graph replay is correct but gains at most 1% from 22 to 4,400 atoms.
   The measured cost is in the generic conv (especially the backward sender pass) and
   symcon kernels, so runtime specialisation of those (#208) is the likely AMD gain.
   Generated add costs a fixed ~0.2 ms per call: +0.6% (fp64) and +1.0% (fp32) at 220
   atoms, +0.2% and 0.0% at 1,100 atoms (ABBA, 642 launches, no fallbacks), never faster.
2. Still untested on hardware: caller streams and unsupported schedules with replay
   enabled, and host/Torch memory alongside device memory.
3. Measure memory on controlled hardware before any acceptance claim. The 3% regression
   criterion is unchanged.
4. Actual wave32/Radeon execution remains separate; MI210 results cannot supply it.

Earlier immutable resource-r1/r2 and engine-add-r1 archives remain useful component
snapshots; do not relabel them as this combined source. Raw artifacts stay ignored
and local. Only compact documentation and reproducing tests belong in the PR.
