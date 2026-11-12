# Runtime preparation WIP handoff

Saved for the user restart. Branch `codex/amd-runtime-preparation`, draft PR279. This is **incomplete infrastructure**, not accepted #208/#220/#209 implementation. The generic engine, hip_nojit, build targets and all defaults are unchanged. Do not close issues or enable inference JIT from this checkpoint.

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
4. Finish #220 provider/runtime identity wiring and actual cache/async preparation qualification. `Fingerprints` currently requires externally pinned complete dependency identity; do not treat API9.0 alone as compiler identity.
5. #208 still needs qualified generated-model integration and real wave32 execution; MI210 cannot establish Radeon support. #209 graph capture/replay has not been modified.

PR277 is already pushed at `4ef809638255e49736ad3076ca3b1c4d08faf67c`: #218 reverse confirmation complete, #251 integrated; #246 work is independently owned by root/reviewer/Archer. Do not overwrite its source or jobs.

Primary API reference: https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.0/how-to/hip_rtc.html . Compiler-option override handling also follows AMD's documented HIPRTC/COMGR environment behavior. No forbidden third-party code was used; SHA256 derives from this repository's existing CUDA cache, whose source is unchanged.
