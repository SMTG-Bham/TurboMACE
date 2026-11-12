# Runtime preparation WIP handoff

Saved for the user restart. Branch `codex/amd-runtime-preparation`, draft PR279. This is **incomplete infrastructure**, not accepted #208/#220/#209 implementation. The generic engine, hip_nojit, build targets and all defaults are unchanged. Do not close issues or enable inference JIT from this checkpoint.

12 November follow-up: provider snapshots now bind the actual HIPRTC compile symbol, COMGR dependency symbol and runtime symbol to their loaded files, and hash the loaded ELF closure, executable/build bytes and explicit extra input files. Synthetic loader/resource tests pass (2 tests, WSL; no GPU). Current GPU smoke additionally exercises persistent cold/warm cache and two-worker preparation followed by actual module execution; that updated smoke is prepared, not GPU-qualified. See [preparation contracts](../guide/hip-runtime-preparation.md).

Later follow-up on qualified main `87c2308`: an explicit `TM_HIP_RTC_ADD=1` candidate wires generated model-width CAdd forward into the engine, with per-engine provider/cache resources and checked generic recovery. `TM_JIT=0` disables it. Defaults remain generic; local host/failure/translation tests pass, and actual-SDK semantic/source checks are recorded locally. Actual-engine GPU accuracy, lifetime, failure and 3% timing/memory gates remain pending; this is not #208/#220 completion. Current r2 packet remains the frozen resource-only `ca2edbd` slice and must not be relabeled as this engine integration.

Local completion follow-up: per-engine in-memory preparation now deduplicates complete request identities and concurrent callers without disk, with bounded code/error retention and pointer-specific stale refresh. Prepared modules share context ownership. A focused regression also propagates earlier generic HIP errors before entering optional recovery. Host/failure/translation checks pass; the persistent local full CPU/HIP build is coordinated by root and its final source revision/provenance must be recorded separately. No GPU or #209 claim follows from these local checks.

Independent pressure review found and fixed a diagnostic-allocation edge: all waiting futures now receive typed allocation pressure and transient entries are removed for retry, even if formatting the original compiler error fails. The host regression covers eight waiters and a successful later retry. The real-provider offline parallel-preparation helper separately checks same-key sharing, distinct-key compilation, persistent warm byte equality and provider-closure stability without module loading or GPU execution; raw results remain ignored.

Current files and exact working-byte SHA256 values: local ignored `build/runtime-preparation/HANDOFF.json` (13 source/test paths). Local raw logs/code objects remain under the same ignored directory. Do not add those artifacts to Git. The user requested preserving the running GPU reservations; Archer owns remote jobs/SSH and its restart handoff.

Completed local checks:

- `tests/native/test_hip_rtc.py`: latest1pass2.75s, injected compiler/module/ELF failures, queued-work unload/device ownership, actual-stream failure draining, once-only fallback, cache key/corruption/process writers/stale refresh/typedOOM, bounded queue/dedupe/cancellation/parallel workers.
- Actual SDK7.16 HIPRTC compiles gfx90a/gfx1100×fp64/fp32 and rejects bad source; actual API version is9.0, separate from ROCm ABI. No GPU execution locally. HIP semantic checks pass for both architectures.
- Real GPU-free cache cold/warm diagnostics: first main-to-prepared9.09188s; next process2.65353s. Fingerprint and loader costs are included separately; these are single startup diagnostics, not engine performance qualification. Logs `cache-offline-r2-first.log` and `cache-offline-r2-nextprocess.log`.

Resource packet already delivered to Archer: ignored `resource-smoke-r1.tar.gz`,8901bytes, SHA256 `d13d04fe83f6ce3f6132b4984f6d0c6361627a2750f2862add438814a4dccb47`. It contains the **older frozen resource slice**, not the latest cache/queue code or later API-const/ambient-option/partial-cleanup refinements. Preserve r1 results as component evidence; do not silently substitute current files. Primary matching remote SDK/provider is `/opt/rocm-6.3.4`, `lib/libhiprtc.so.6.3.60304`, `lib/libamd_comgr.so.2.8.60304`.

Next actions, with PR277 priority:

1. Read current files and independent-review feedback before extending them. Review especially module cleanup errors, ELF bounds, queue cancellation/budget/drain, cache provider/dependency fingerprint completeness and platform test limits.
2. Check Archer's durable remote handoff for actual r1 build/GPU results; do not repeat blindly. No actual GPU result for279 is recorded here.
3. Freeze a new exact packet from current code and test it only on spare correctness capacity without controlled timing interference. No generic/default change.
4. Qualify #220 provider/runtime snapshots and actual cache/async preparation. `provider_snapshot` discovers loaded ELF inputs; callers must still pin every non-DSO compiler input and use immutable provider installations. Lazy-loaded compiler dependencies require discovery before cache lookup; this is not a claim that the loader snapshot proves a complete filesystem dependency closure. Do not treat API9.0 alone as compiler identity.
5. #208 still needs qualified generated-model integration and real wave32 execution; MI210 cannot establish Radeon support. #209 graph capture/replay has not been modified.

PR277 is already pushed at `4ef809638255e49736ad3076ca3b1c4d08faf67c`: #218 reverse confirmation complete, #251 integrated; #246 work is independently owned by root/reviewer/Archer. Do not overwrite its source or jobs.

Primary API reference: https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.0/how-to/hip_rtc.html . Compiler-option override handling also follows AMD's documented HIPRTC/COMGR environment behavior. No forbidden third-party code was used; SHA256 derives from this repository's existing CUDA cache, whose source is unchanged.
