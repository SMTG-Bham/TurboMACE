# Optional HIP runtime preparation contracts

Draft PR279 contains private Linux preparation helpers for #208/#220. No engine
includes these helpers or enables runtime compilation by default. Graph replay
(#209), generated-model integration and Radeon/wave32 execution remain unqualified.

`provider_snapshot` verifies the HIPRTC compile symbol belongs to the explicitly
opened provider, resolves COMGR through that provider's loader scope, and identifies
the actual runtime symbol's provider. Its dependency digest includes canonical
paths and SHA256 bytes for every file-backed loaded ELF, including the executable
and loader, plus explicitly supplied extra input files. This conservatively binds
the build and loaded dependency versions rather than relying on HIPRTC API version.
The request key separately includes source, headers, target/features, precision,
runtime ABI and every selected compiler option.

These snapshots require immutable provider installations for the lifetime of the
process. They identify loaded files, not an arbitrary compiler's filesystem reads.
Every non-DSO input (separate device libraries, external headers or build provenance)
must be supplied explicitly as an absolute file path. Compiler dependencies loaded
lazily must be initialized before snapshot/cache lookup. Do not qualify an unknown
provider using a snapshot alone. Missing symbols, inaccessible files or a provider
mismatch reject optional preparation; callers retain the checked generic fallback.

`PreparationOwner.cancel()` and owner destruction suppress publication of stale
results. They do not interrupt a compiler or promise to wake blocked queue waiters.
Use `queue.drop(owner)` to cancel, remove queued work and notify waiters; use
`queue.drain(owner)` when the caller needs running work to finish. Queue destruction
joins its workers. Its budget covers retained source/code bytes, not the compiler's
temporary allocations.

Host tests use synthetic providers and injected faults; they do not establish GPU
correctness. The current standalone GPU smoke tests fp64/fp32 logical32 output,
persistent cache reuse, parallel preparation, module ownership and fallback. Run it
twice with the same executable/cache root, retaining full provider-file reports.
PR277 has correctness/timing priority; run PR279 only on spare correctness capacity.
No engine performance or issue-closure claim follows from this resource smoke.

References: [AMD HIPRTC programming guide](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.0/how-to/hip_rtc.html),
[Linux loader information](https://www.man7.org/linux/man-pages/man3/dlinfo.3.html).
