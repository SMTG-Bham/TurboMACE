# HIP host spline preparation: ARCHER2 qualification (#210)

Raw logs, dumps, historical runner copies and full indices are preserved in the verified ignored local archive, not in this source tree. See [checksums, restoration and reproduction](../AMD_EVIDENCE_2026-11.md). Paths labelled local evidence archive are relative to the restored archive root; the results and limitations below are unchanged.

**The scoped MI210 numerical and 3% warm performance gates pass.** All 124 fresh matched warm
cases, 108 cold workers, 36 table probes and 36 separate profile workers pass their recorded gates.
Cold first-call medians improve in all 18 configurations. The largest measured host-memory increase
is 11.687% (+286.234 MiB) for OMAT fp32 at 16 host threads, alongside an 11.09x shorter first call;
owned GPU peaks are unchanged. This host-memory tradeoff is explicit, not hidden by the timing pass.
The [CPU preservation report](../cpu-host-tables-2026-11/REPORT.md) is separate evidence.
Radeon, Metal execution and broader unresolved trained-model findings in #202 remain unqualified.

## Change and source identity

`RadialOp::prepare_tables` moves from its inline header definition into an ordinary C++ translation
unit. GNU HIP builds use the selected C++ host OpenMP runtime for table preparation without adding
libomp or GNU OpenMP flags to HIP translation units. CPU fp32 retains its namespace and float table
storage; both HIP feature precisions retain the double host object with float-rounded coefficients
where required. HIP kernels and device layout/upload are outside this change.

The local integration follows qualified commit `610f829d9e89c97d76a903d606796b2f47363601`, including
#219's v3 removal of the 4096-atom automatic batch cap and #235/#236 displacement support.
The five production and three test files were copied unchanged from the isolated #210 worktree;
their hashes (`bench/baselines/hip-host-tables-2026-11/source/integrated-production-manifest.json`, local evidence archive) identify that delta. Hardware workers used
frozen applied source snapshots rather than a clean candidate commit. Exact per-file manifests,
CMake caches, compile commands and native provenance are under raw/ (`bench/baselines/hip-host-tables-2026-11/raw`, local evidence archive).

| Identity | Baseline | Candidate |
|---|---|---|
| Aggregate source SHA256 | `8bfefa245c4f7ed50805b2910a890796235f17eb611308f3c0c1e2ea63137b99` | `e033ddc02c414f15ec75ab500a534d2747f0b18829d07b09fc7b0deba27ace99` |
| HIP extension SHA256 | `e2dffec5e3b469dd593dd35f4de501c462a3deb54604f62ed0414eee4b954b68` | `ea2282c38a9655d87de995a4dcb1bdbfbf9c7e56be8584311f2fae4f7bdb8c79` |
| CPU extension SHA256 | `fc2934b9003c4cd72d56d14e963a9196a17a55d78d09f9e095d0cd0156d18ac7` | `1367fad3524fa86b81b92f84529deb7afe2a6aa56998ac5eb295dfff50993b39` |

## Hardware, runtime and ordering

Timing used ARCHER2 node `nid200004`, an Instinct MI210 (`gfx90a`, wave64), physical GPU unique ID
`0x6f2327d18f86aa35`, and ROCm 6.3.4. The host is EPYC 7543P; GNU C++ 14.3 and ROCm AMDClang 18
compile the relevant objects. Python 3.11.7, Torch 2.9.1+rocm6.3, mace-torch 0.3.16, e3nn 0.4.4,
NumPy 2.4.4 and ASE 3.29.0 are recorded in the workers. CPU ISA is portable base; dispersion is disabled.

Both builds use a process-scoped preload of the **actual Torch-bundled GNU libgomp**:
`.../pytorch/2.9.1-gpu/python/3.11.7/lib/python3.11/site-packages/torch/lib/libgomp.so`, SHA256
`9a8c0ecaf06ef87455807c668ec9a7aedc624a90ecfb339059a2d392a8c59322`.
Each accepted worker audits one mapped OpenMP runtime, matching requested/native/Torch thread counts,
source/native hashes and host BLAS. Host BLAS is Cray LibSci 25.09 GNU,
`libsci_gnu_mp.so.6.0`, SHA256 `4436a0c7289a5c9e51635a04a672e3a828ad0ef0e070c4e9caa4edb97d9e071d`.
Affinity permits CPUs 0–63; cold/profile teams request 1/4/16 threads and warm-suite workers one.
This records the actual worker import sequence; it is not an exhaustive import-order permutation claim.
Installed runtime files were not altered. Earlier system/alias-preload probes mapped both system
and Torch libgomp and are retained as rejected runtime configurations.

The runtime policy differs from the previous host-workflow archive, so this report uses a **fresh
124-case old warm baseline**, not the earlier timing numbers. Both warm and cold sides ran in
reservation 15888420 on the same node/GPU. Task-owned numerical work was sequenced rather than
run concurrently. Idle/identity snapshots establish state at recorded endpoints, not continuous monitoring.

| Phase | Recorded UTC interval |
|---|---|
| Old cold, 54 workers | 11 November 22:47:05–22:57:44 |
| Fresh old warm, 124 cases | 11 November 22:57:51–23:23:13 |
| Candidate build/native/spline checks | Between old and new warm phases |
| New warm, 124 cases | 11 November 23:28:57–23:54:06 |
| New cold/table completion | Summary written 12 November 00:04:56; runner completed 00:05:21 |
| Residual profiles, 12 workers | 12 November 00:05:00–00:06:15, reservation 15888420 |
| NonLinear/OMAT profiles, 24 workers | 12 November 00:10:21–00:15:29, reservation 15889323 |

Cold timing uses **all old workers before all new workers**, not AB/BA. The 54 cached old workers
are SHA-verified before reuse; temporal drift remains a limitation. Profiles use old then new per pair
and a second reservation for NonLinear/OMAT. That follow-on retained `nid200004`, the same GPU unique
ID, source/native hashes and runtime environment; no cross-node performance comparison is claimed.
All profiled workers are separate from the unprofiled performance gate.

## Native and cold numerical qualification

The integrated native suite records 54 passed (`bench/baselines/hip-host-tables-2026-11/raw/host-tables-210/native.log`, local evidence archive), 145 deselected.
The standalone spline suite records 9 passed / 3 skipped (`bench/baselines/hip-host-tables-2026-11/raw/host-tables-210/spline-tests-r2.log`, local evidence archive).
Its first attempt selected a system `c++` too old for C++20 and produced 2 failures / 7 passes / 3 skips;
that log (`bench/baselines/hip-host-tables-2026-11/raw/host-tables-210/spline-tests.log`, local evidence archive) is retained. A test-only `c++` shim selected GNU 14 for
the successful retry. The shim was absent from timing workers; this was a compiler-selection failure,
not an accuracy-limit change.

The cold summary (`bench/baselines/hip-host-tables-2026-11/raw/host-tables-210/cold-comparison/summary.json`, local evidence archive) reports `passed=true` and
`acceptance_eligible=true`: three models × two precisions × 1/4/16 threads × three fresh processes
per build = **108 workers**, plus **36 standalone table probes** and 18 old/new comparisons.
Synthetic residual and NonLinear use a seeded periodic H/C/O diamond with 64 atoms, energy/forces/stress,
fp64 spline tolerance 1e-10 and fp32 1e-7. Recorded OMAT `cluster_40` is a 40-atom nonperiodic SrTiO3
fixture, **energy and forces only**, spline tolerance 1e-7 in both precisions. The explicit table budget
is 1536 MiB; exact fallback is a failure. Exported programs, geometries, saved public float64 MACE
oracles, worker jobs and their hashes are retained. This OMAT diagnostic does not close #202.

Every cold worker passes the helper's recorded oracle and same-radial CPU path gates and exact repeats.
All 18 old/new comparisons have bit-identical HIP outputs and CPU exact outputs on this hardware.
All 36 table probes have identical metadata/coefficient bytes across old/new builds and 1/4/16 threads:
**zero differing coefficients and maximum coefficient delta zero** on the tested ARCHER configuration.
These are standalone reader/RadialOp probes, not live device-buffer readback.

This does not imply universal cross-compiler identity. The local richer residual fixture compiled with
AMD Clang 24 versus GNU 11 differs in 17,847 of 7,576,576 fp64 coefficients, maximum absolute difference
1.832193251283254e-15, with identical grid metadata and sampled error. That coefficient observation is
not an output tolerance or universal bound. Existing numerical limits are unchanged; each raw worker
retains its exact tolerance and achieved errors. The local rounding evidence (`bench/baselines/hip-host-tables-2026-11/local/streaming-table-difference.json`, local evidence archive) is archived separately from
the completed CPU preservation archive.

## Cold first call, steady-state throughput and memory

Each cold worker performs one synchronous first call, three warmups and 30 measured graph calls.
Table entries are medians of three fresh workers per side/configuration. `first_call_seconds` includes
lazy table preparation, allocation, inference and completion; it is not an isolated table timer.
Setup separately includes program load, model construction and graph setup. No file-cache flushing
is performed. The derived summary (`bench/baselines/hip-host-tables-2026-11/quantitative-summary.json`, local evidence archive) retains all wall times, throughput,
process RSS and owned GPU peaks; the unmodified workers remain the numerical source of truth.

| Model / precision | Threads | Old first call s | New first call s | Change | New warm atom-steps/s | GPU owned peak bytes (both) |
|---|---:|---:|---:|---:|---:|---:|
| residual / fp64 | 1 | 0.313740 | 0.300702 | -4.156% | 15066 | 77838436 |
| residual / fp64 | 4 | 0.334915 | 0.211706 | -36.788% | 15074 | 77838436 |
| residual / fp64 | 16 | 0.386695 | 0.191911 | -50.371% | 15087 | 77838436 |
| residual / fp32 | 1 | 0.242205 | 0.239975 | -0.921% | 15358 | 5169452 |
| residual / fp32 | 4 | 0.253690 | 0.222302 | -12.373% | 15358 | 5169452 |
| residual / fp32 | 16 | 0.276116 | 0.220524 | -20.133% | 15363 | 5169452 |
| nonlinear / fp64 | 1 | 8.680112 | 7.853272 | -9.526% | 13398 | 570245268 |
| nonlinear / fp64 | 4 | 10.316428 | 2.202689 | -78.649% | 13298 | 570245268 |
| nonlinear / fp64 | 16 | 13.309124 | 0.766104 | -94.244% | 13277 | 570245268 |
| nonlinear / fp32 | 1 | 1.321454 | 1.214568 | -8.089% | 14702 | 37439212 |
| nonlinear / fp32 | 4 | 2.177124 | 0.478306 | -78.030% | 14700 | 37439212 |
| nonlinear / fp32 | 16 | 4.011816 | 0.291623 | -92.731% | 14689 | 37439212 |
| omat / fp64 | 1 | 5.173045 | 5.045722 | -2.461% | 6750 | 606982836 |
| omat / fp64 | 4 | 4.984491 | 1.455346 | -70.803% | 6752 | 606982836 |
| omat / fp64 | 16 | 6.685649 | 0.578071 | -91.354% | 6752 | 606982836 |
| omat / fp32 | 1 | 5.268528 | 4.998415 | -5.127% | 7420 | 313744456 |
| omat / fp32 | 4 | 5.021594 | 1.493005 | -70.268% | 7422 | 313744456 |
| omat / fp32 | 16 | 6.701963 | 0.604263 | -90.984% | 7420 | 313744456 |

All first-call medians improve, from 0.921% to 94.244%. At 16 threads NonLinear fp64 changes from
13.309124 to 0.766104 s (17.37x), NonLinear fp32 from 4.011816 to 0.291623 s (13.76x), OMAT fp64
from 6.685649 to 0.578071 s (11.57x), and OMAT fp32 from 6.701963 to 0.604263 s (11.09x).
No cold-helper warmed median regresses above 3%; the largest increase is 0.939%.
Owned GPU peaks are identical in every old/new cold comparison.

**Host-memory tradeoff:** OMAT fp32 at 16 threads increases pre-validation peak process RSS from
2,568,167,424 to 2,868,305,920 bytes: 2449.195 to 2735.430 MiB, **+286.234 MiB / +11.687%**.
The same first call improves 90.984%, while owned GPU peak remains 313,744,456 bytes. This measured
host-memory cost is accepted for the measured setup improvement. RSS includes imported libraries,
host workspace and allocator retention across the worker lifetime; it is not a table-only counter,
and the increase is not attributed solely to table storage. Across all 18 comparisons RSS median
ratios range 0.999800–1.116869. This memory increase remains visible despite the passing warm timing gate.

Owned GPU peaks count TurboMACE DeviceBuffer capacity including setup/cold/warm phases. They exclude
hipBLAS workspace, driver/runtime, pinned-host and external allocations. Native memory categories
overlap and must not be summed as a complete peak.

## Fresh matched 124-case warm gate

The unmodified standard comparison (`bench/baselines/hip-host-tables-2026-11/raw/host-tables-210/standard-compare.json`, local evidence archive) passes all 116 cases;
the mixed comparison (`bench/baselines/hip-host-tables-2026-11/raw/host-tables-210/mixed-compare.json`, local evidence archive) passes all eight. Both raw reports retain
independent public MACE oracle and exact-repeat gates. The same source fixtures, configuration,
visibility/runtime policy and physical GPU are used by each pair. No regression above 3% is waived.

| Scope | Cases | Old wall range ms | New wall range ms | Per-case change range | New atom-steps/s range | Owned GPU peak bytes, both builds |
|---|---:|---:|---:|---:|---:|---:|
| Standard graph/e2e/ASE and batches | 116 | 3.964–71.754 | 3.981–71.478 | -2.282% to +1.042% | 1,519–157,733 | 887,200–959,413,836 |
| Mixed batches | 8 | 7.603–51.309 | 7.600–51.166 | -0.356% to +1.493% | 70,374–172,012 | 13,292,600–750,185,852 |

Ranges span different cases; they are not aggregate before/after ratios. **All 124 per-case owned GPU
peaks match exactly.** Candidate pre-validation process RSS spans 1,991,032,832–2,725,384,192 bytes for
standard cases and 2,084,950,016–2,092,335,104 for mixed batches. Baseline/candidate RSS and every
case's wall time and atom-steps/s remain in the raw and derived reports. Graph scope excludes neighbour
construction; e2e/ASE include their respective front ends. HIP host calls include transfers and device completion.

Reproduce the comparator using `python -m bench.suite compare` on each archived old/new standard or
mixed JSON pair. The result is scoped to this runtime-matched MI210 matrix, not Radeon or all models.

## Separate profiles

The aggregate (`bench/baselines/hip-host-tables-2026-11/profiles/profiles-aggregate.json`, local evidence archive) passes **36 workers / 18 matched pairs**. Each
profile worker records a cold call and 30 steady-state calls, runtime/native/source guards and raw
`TM_PROFILE=1` output. Instrumented times explain phases but do not replace the unprofiled timing gate.
For NonLinear fp64 at 16 threads, grid search changes from 10,575.2 to 400.9 ms and fill from 2,479.3
to 87.3 ms; unchanged-scope device layout/upload is 102.4 / 104.3 ms. OMAT fp64 at 16 threads records
search 4,836.9 / 263.0 ms, fill 1,542.6 / 60.9 ms and layout/upload 75.5 / 74.0 ms. These are individual
profile samples, not replicated cold medians. Their scope supports host preparation as the source
of the cold benefit; device kernels/layout remain outside the implementation change.

## CPU preservation and remaining limits

The [CPU report](../cpu-host-tables-2026-11/REPORT.md) records 2,086 passed / 561 skipped /
896 deselected in 26m46s, with all 500 source hashes and the native extension hash unchanged.
All four fresh matched portable-base NonLinear cases pass the 3% warmed gate, independent oracle
and exact repeats; the largest slowdown is +2.706%. The initial exact-fp64 startup result of +4.65%
and interleaved recheck of +1.31% are both retained. This covers base ISA with dispersion disabled,
not Metal, extra ISA variants, slow foundation models or AMD execution. Prior focused tests (388 passes),
offline HIP/CPU/LAMMPS builds, CUDA radial compilation and serial builds remain separate build evidence.

The raw archive preserves failed fixture preparation, rejected duplicate-runtime configurations and
the wrong-compiler spline attempt alongside successful reruns. The main index (`bench/baselines/hip-host-tables-2026-11/evidence-index.json`, local evidence archive)
records 891 raw artifacts, the profile index (`bench/baselines/hip-host-tables-2026-11/profile-evidence-index.json`, local evidence archive) records 128 more and
the local index (`bench/baselines/hip-host-tables-2026-11/local-evidence-index.json`, local evidence archive) records 14 earlier build/host/compiler artifacts;
each was copied and SHA256-verified. A private compiler-path symlink was excluded from Windows
extraction; raw coefficient dumps, model weights and compiled binaries are not committed. The local archive preserves original raw bytes; each member was verified against its committed Git blob and SHA256 before cleanup.

#210 acceptance is limited to this extraction and its measured CPU/MI210 scope. No trained-model
accuracy tolerance was relaxed, no broader #202 failure is closed, and Radeon/Metal execution remain open.
