# HIP runtime preparation: local completion and GPU handoff

Draft PR279 implements experimental #208/#220/#209 paths on merged main `87c2308`.
All three issues remain open: local implementation, compiler and failure tests are
complete for the current scope, but actual GPU accuracy, lifetime and performance
qualification is still required. Defaults remain generic and eager.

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

Provider snapshots cover loaded ELF/build files and explicit extra inputs. They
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

## Remaining hardware work

1. Obtain a usable allocation. All four assigned ARCHER accounts were explicitly
   CPU-minute-per-job limited to zero at the last audit; both pending job IDs were
   preserved. Do not compile on ARCHER login nodes. Keep the existing SSH connection
   alive, but verify its current state before reuse.
2. Build the frozen current source with the qualified ARCHER GNU/ROCm6.3/LibSci
   environment and retain exact source, compiler, provider and component provenance.
3. Run resource/compiler/cache/prewarm smoke tests, then the actual engine tests
   under `tests/backends/hip/` for experimental add and graph replay. Require positive
   optional dispatch counters; fallback alone is not acceptance. Test both feature
   precisions and radial modes, output/topology changes, release/reuse, caller
   streams and unsupported schedules.
4. Compare generic and opt-in accuracy against the existing oracle limits, and
   cold/warm cost, full-call wall time, atom-steps/s and native/Torch/host memory on
   the same otherwise idle GPU. Retain the unchanged 3% regression criterion.
5. Actual wave32/Radeon execution remains separate; MI210 results cannot supply it.

Earlier immutable resource-r1/r2 and engine-add-r1 archives remain useful component
snapshots; do not relabel them as this combined source. Raw artifacts stay ignored
and local. Only compact documentation and reproducing tests belong in the PR.
