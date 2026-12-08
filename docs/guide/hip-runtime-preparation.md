# Optional HIP runtime preparation contracts

PR #279 (merged 20 November 2026, closing #208 and #220) added Linux preparation helpers and an
experimental generated node-add forward kernel. The engine uses its existing generic kernels
by default. Graph replay
(#209), generated-model integration and Radeon/wave32 execution remain unqualified.

The representative engine path requires `TM_HIP_RTC_ADD=1` and an absolute
`TM_HIP_RTC_LIBRARY` path. `TM_JIT=0` vetoes it. Optional `TM_HIP_RTC_CACHE` must be
an absolute cache root; unset/empty disables persistent storage. These deliberately
narrow experimental controls apply only to CAdd forward, specialized by model
feature width. Backward, all other operations and all default execution stay on
the generic implementation. A per-engine provider snapshot avoids hashing files
for every operation; each prepared operation owns its module. This is an integration
candidate, not an accepted optimization or completed #208 implementation.

Each engine also shares prepared code objects in memory, including when disk
storage is disabled. Concurrent requests with the same complete cache identity
share one producer and result. Retention is bounded to 32 MiB of code bytes and
1024 identities; oversized results remain owned by current callers without being
retained. Compiler working memory and loaded driver modules are separate from this
budget. Failed preparation is memoized with at most 4096 diagnostic characters per
identity; allocation pressure remains typed and retriable. Stale-driver rejection
invalidates only the exact disk-origin object observed, so concurrent refreshes
cannot discard another caller's replacement. Each module holds shared context
ownership through its final drain; the cache holds no module or raw engine pointer.
This synchronous deduplication creates no worker threads and does not introduce a
new compiler cancellation mechanism.
Allocation pressure while constructing the bounded failure diagnostic also
completes every waiting promise with the typed error and removes the transient
entry, so a later request can retry instead of inheriting a broken future.

Preparation failure records one fallback notice per engine. Failed launches may
select generic output overwrite only after checked module cleanup and caller-stream
draining; a failed drain propagates. The optional kernel refuses overlapping
input/output ranges so a partial write cannot damage the inputs needed for recovery.
`engine.memory_report()` exposes `rtc_add_preparations`, `rtc_add_cache_hits`,
`rtc_add_memory_hits`, `rtc_add_launches` and `rtc_add_fallbacks` (the latter counts
recovered launch failures). `cache_hits` counts module preparations using a
disk-origin object; `memory_hits` counts requests reusing an existing in-flight or
ready in-memory entry. An earlier generic HIP error is checked outside optional
recovery before preparation/launch; optional lookup failure cannot hide it.
Actual GPU tests must observe positive launch counts as well as numerical parity;
silently falling back cannot qualify this path. Default/opt-in timing and peak-memory
gates remain pending on controlled hardware.

`provider_snapshot` verifies the HIPRTC compile symbol belongs to the explicitly
opened provider, resolves COMGR through that provider's loader scope, and identifies
the actual runtime symbol's provider. Its dependency digest includes canonical
paths and SHA256 bytes for the provider closure: the HIPRTC provider, its COMGR,
the HIP runtime and the executable, with every loaded library they need
(`DT_NEEDED`, transitively, including the loader), plus explicitly supplied extra
input files. Libraries the host application loaded for other reasons (PyTorch's
ROCm math libraries, for example) are not compiler inputs and are excluded; if a
needed name cannot be matched to a loaded object, every loaded ELF is hashed
instead. Loaded files are hashed once per process while their device, inode, size
and modification/change times are unchanged; extra inputs are rehashed on every
snapshot. On ARCHER2 with ROCm PyTorch, hashing every loaded ELF read 8.49 GB and
made the first generated-add call take 33-40 s even with a warm disk cache. This
binds the build and compiler dependency versions rather than relying on HIPRTC API
version.
The request key separately includes source, headers, target/features, precision,
runtime ABI and every selected compiler option.

These snapshots require immutable provider installations for the lifetime of the
process. They identify loaded files, not an arbitrary compiler's filesystem reads.
Every non-DSO input (separate device libraries, external headers or build provenance)
must be supplied explicitly as an absolute file path. Compiler dependencies loaded
lazily with `dlopen` (outside the `DT_NEEDED` closure, other than COMGR) must be
passed as extra inputs. Do not qualify an unknown
provider using a snapshot alone. Missing symbols, inaccessible files or a provider
mismatch reject optional preparation; callers retain the checked generic fallback.
The current engine-add integration supplies self-contained source and builtin types
only, and has no interface for external compiler input files. Qualify it only with
a pinned provider whose required inputs are embedded in the discovered libraries;
the standalone resource helpers can additionally accept explicit input files.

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
MI210 results (20 November 2026) are in the development notes.
No engine performance or issue-closure claim follows from this resource smoke.

## Experimental graph replay

`TM_HIP_EXPERIMENTAL_GRAPH=1` opts into the unqualified replay candidate;
`TM_GRAPH=0` vetoes it. Defaults remain eager. Eligibility requires untiled
inference without halos, node inputs, profiling or enabled/prepared HIPRTC add.
Other schedules execute eagerly, retaining their existing memory plan.

Eligible calls stage geometry and requested outputs. The replay key includes the
canonical shape/schedule key, staging addresses and graph epoch. A new key first
runs eagerly to warm resources, then attempts capture. Update failure may create
a fresh executable; recoverable preparation failure uses eager execution only
after capture cleanup. A graph-launch failure propagates rather than retrying
potentially executed work. Invalidation drains captured work before storage is
released; callback-triggered drops are deferred until the active helper returns.

`memory_report()` exposes `experimental_graph_warmups`, `experimental_graph_captures`,
`experimental_graph_updates`, `experimental_graph_reinstantiates`, `experimental_graph_replays`,
`experimental_graph_fallbacks` and `experimental_graph_unsupported` as dispatch diagnostics. Require
positive captures/replays in hardware tests: setting the switch alone does not
prove graph execution. Counter names do not imply timing or memory acceptance.

Local fault and compiler checks cover preparation/update/cleanup failures, prior
error preservation and call ordering. Actual GPU accuracy, cross-stream lifetime,
capture compatibility and steady-state performance remain unqualified. Test
changing geometry, topology, output requests and graph capacities, workspace
release and caller streams, plus unsupported schedules and switch vetoes, before
accepting #209.

`tests/native/hip_rtc_add_prewarm_offline.cpp` additionally exercises the real
HIPRTC provider without querying a device or loading any module. Its eight
same-key callers must share one prepared object; two distinct requests prepare
concurrently; all three objects must match a new context's persistent cache hits.
It rechecks the loaded-provider closure after compilation to reject unaccounted
lazy dependencies. This is actual compiler/cache evidence, not GPU numerical or
performance qualification.

References: [AMD HIPRTC programming guide](https://rocm.docs.amd.com/projects/HIP/en/docs-6.3.0/how-to/hip_rtc.html),
[Linux loader information](https://www.man7.org/linux/man-pages/man3/dlinfo.3.html).

## PIMD bead-force qualification

Run the host-batch check on an AMD GPU with a local H/O model and a new output directory.

```sh
python scripts/hip/qualify_pimd.py --model MACE-OFF23_small.tmace --device hip:0 --output hip-pimd
```

CPU PIMD samples two short four-bead trajectories, one isolated and one periodic.
It repeats the run from a midpoint checkpoint and requires identical bead paths,
momenta, logs and per-atom kinetic energies. Use `--device cpu` to run this
reference check on a machine without an AMD GPU.
The runner checks each native HIP energy and force against the same bead evaluated
alone in CPU fp64. It also compares mean potential, centroid force and per-atom
centroid-virial kinetic energy with the CPU trajectory. It reverses bead and walker
order under a one-structure batch limit and checks identical repeated full batches
in fp64 and fp32. The JSON records errors, wall time, completed bead-atom force
evaluations per second and peak engine-owned device memory. Timing includes the
host neighbor build and transfers in both directions.

Resident HIP PIMD dynamics, restart, normal modes, thermostats, bias and socket
execution still require separate qualification. The public HIP PIMD guard remains
in place pending GPU neighbor lists and the molecular-dynamics driver.
[#269](https://github.com/SMTG-Bham/TurboMACE/issues/269)
