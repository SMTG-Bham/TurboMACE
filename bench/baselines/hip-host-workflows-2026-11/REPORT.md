# HIP host workflows: ARCHER2 validation, 11 November 2026

Raw logs, dumps, historical runner copies and full indices are preserved in the verified ignored local archive, not in this source tree. See [checksums, restoration and reproduction](../AMD_EVIDENCE_2026-11.md). Paths labelled local evidence archive are relative to the restored archive root; the results and limitations below are unchanged.

**The scoped v3 validation passes on the tested MI210.** The archived v3
17-case scoped recheck passes the 3% gate, both tiny-case paired rechecks pass,
and all sixteen displacement workers and eight batch-invariance comparisons pass.
The complete earlier v2 matrix has four timing regressions and its mixed
comparison is rejected for an environment mismatch; both are preserved. The
final four-mode pressure runner passes after correcting its external-allocation
harness. The source and coverage boundaries below remain part of this result.

This archive covers host batching and memory recovery (#219), host finite
displacements through `Vibrations` (#235), and host finite displacements through
`Phonons` (#236). It uses an AMD Instinct MI210 on ARCHER2; it does not qualify
Radeon, resident HIP tensors, or all trained foundation models. The independent
trained-checkpoint qualification and its unresolved failures remain in
`archive/reports/hip-foundation-2026-11.md`.

## Source and hardware scope

The controlled benchmark ran in the exclusive ARCHER2 reservation 15888420 on
`nid200004`, using one MI210 (`gfx90a`, wave64, 68,702,699,520 bytes reported device
memory) and one host thread. The host is an AMD EPYC 7543P. Some HIP API name fields
say `AMD Radeon Graphics`; the ROCm health records identify the physical device as
an Instinct MI210. Those API strings are not evidence of Radeon testing.

The environment is ROCm 6.3.4, GNU C++ 14.3, AMDClang 18.0 from ROCm 6.3.4, Cray
LibSci 25.09, Python 3.11.7, torch 2.9.1+rocm6.3, mace-torch 0.3.16, e3nn 0.4.4,
NumPy 2.4.4 and ASE 3.29.0. Builds use Release `-O3`, `gfx90a`, OpenMP, and portable
CPU code; native CPU flags, ISA variants and dispersion are disabled. Full flags,
compiler/library hashes, affinity, runtime settings and package versions are
embedded in each benchmark report and the provenance directories.

| Artifact | Identity |
|---|---|
| Clean baseline commit | `2cf975bc18d08abb5593fbf14f6d00afba090704` |
| Clean baseline tree | `b2770271cd52f321abe222afcd639d896bb2413a` |
| Baseline HIP extension SHA256 | `18ea56ccb79bb9ff535a6721d0330b7a8f65e9dd886a976e489e3f7b5b1bf4c1` |
| v2 and v3 HIP extension SHA256 | `e2dffec5e3b469dd593dd35f4de501c462a3deb54604f62ed0414eee4b954b68` |
| Baseline, v2 and v3 CPU extension SHA256 | `fc2934b9003c4cd72d56d14e963a9196a17a55d78d09f9e095d0cd0156d18ac7` |
| v2 local source manifest SHA256 | `76d76b2ea61ec2e3c9dfbee863752bb4b6f6c25d3f5076bd8dfeb55571a25a6a` |
| v3 budget delta manifest SHA256 | `465fd47a36fde02dbb89961a4a154d5799f2929752a422ac041c4558b2511b03` |

The candidate is an applied source snapshot, not a clean remote commit: its
local manifest names head `0678b21c400b3dba7252ad4a8178347abdc151a2`, while remote
Git metadata retains the baseline plus changes. Use the per-file source hashes
in the v2 manifest (`bench/baselines/hip-host-workflows-2026-11/source/candidate-v2-manifest.json`, local evidence archive) and
the applied v3 manifest (`bench/baselines/hip-host-workflows-2026-11/v3/applied-source-manifest.json`, local evidence archive) to identify it. The
v3 delta (`bench/baselines/hip-host-workflows-2026-11/source/budget-v3-manifest.json`, local evidence archive) changes the Python automatic HIP atom
budget and its qualification coverage; it does not rebuild either native binary.

ROCm endpoint snapshots and launch logs are archived with the runs. Timing jobs
were sequenced on the reserved node without concurrent qualification workloads.
The idle snapshots establish device state at those endpoints, not continuous
sampling throughout each run.

## Functional checks

The host validation summary (`bench/baselines/hip-host-workflows-2026-11/host/validation-summary.json`, local evidence archive) records **2,708 unique
passed tests, 62 skipped and zero failures** across three overlapping runs. The
full selection alone is 2,675 passed / 62 skipped; the later focused selection is
227 passed / 3 skipped, and the final pressure-helper selection is 22 passed.
These counts must not be added together. The full selection predates the final
species grouping, displacement benchmark tests and automatic-budget adjustment;
the focused rerun covers those final host changes. The earlier 13-test pressure
selection and its summary remain in `host/before-final-pressure/`.

The v2 native acceptance log (`bench/baselines/hip-host-workflows-2026-11/native/candidate-v2-native-15888420.log`, local evidence archive) records
**54 passed, 131 deselected** in 142.86 seconds. It validates the v2 snapshot;
unchanged native hashes alone do not turn this into a fresh run of all v3 Python
paths. The affected v3 paths are checked by the scoped benchmarks, displacement
workers and final pressure qualification below.

The baseline and v2 standard benchmark reports each contain 116 successful
execution/oracle/repeat checks. The timing comparison is a separate result.

## Standard benchmark and the rejected v2 performance result

The 116-case matrix uses seeded residual and attention fixtures and a stored
seeded NonLinear checkpoint. The latter has SHA256
`077b47b9b112f1cf7f4349f4b85b94afd438c9ba7752f95d30c7ac7bbaffc06a`,
created through TurboMACE's public synthetic fixture factory at seed 0. Each
model covers fp64/fp32, exact/spline radial evaluation, and graph/e2e/ASE scopes
at 8, 64 and 512 atoms (108 cases). Eight residual e2e cases additionally cover
batches of 8 and 128 64-atom structures. All request energy, forces and stress.
Exact configuration, spline tolerances, fixture and exported-program hashes are
recorded per case; one global spline tolerance is not assumed.

Each fresh worker performs three warmups and seven samples of five calls, giving
35 timed calls. HIP host calls wait for device completion. Graph scope uses a
prebuilt cached graph and includes output allocation and host/device transfers;
e2e and ASE include their respective public front ends. Accuracy against the
public fp64 MACE oracle and repeat checks run after timing. Both baseline and v2
also have 12 separate 30-call profiles, with raw logs and profile indices.

The v2 comparison (`bench/baselines/hip-host-workflows-2026-11/v2/standard/compare.json`, local evidence archive) is **failed: 112 cases pass and four
exceed 3%**. These failures are not waived:

| Residual e2e case | Total atoms | Baseline ms | v2 ms | Change | Baseline atom-steps/s | v2 atom-steps/s | Baseline owned peak bytes | v2 owned peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 exact, batch 128 | 8192 | 54.903870 | 58.789404 | +7.08% | 149206 | 139345 | 504130048 | 252148172 |
| fp32 spline, batch 128 | 8192 | 51.271595 | 55.212997 | +7.69% | 159777 | 148371 | 111612688 | 58212452 |
| fp64 spline, one 8-atom structure | 8 | 4.514886 | 4.668891 | +3.41% | 1772 | 1713 | 9808344 | 9808344 |
| fp64 spline, batch 128 | 8192 | 65.571870 | 68.287850 | +4.14% | 124932 | 119963 | 198078608 | 103836156 |

The 12-worker AB/BA budget diagnostic (`bench/baselines/hip-host-workflows-2026-11/v2/standard/paired-max-atoms.json`, local evidence archive)
isolates the automatic 4096-atom cap as the cause of the three large-batch
regressions: explicit `max_atoms=8192` restores both the original batch size and
its larger owned memory allocation. For fp32 exact, paired automatic times are
58.41/58.77 ms versus 54.64/54.54 ms with 8192; fp32 spline is 55.11/55.08 versus
51.90/51.70 ms; fp64 spline is 68.61/68.36 versus 65.63/65.60 ms. This diagnosis
does not explain the separate tiny-structure outlier. The final v3 budget removes
that automatic cap while retaining explicit user limits and OOM back-off.

## Environment-mismatched mixed comparison

The original mixed baseline and v2 candidate contain eight raw cases, but the
comparison (`bench/baselines/hip-host-workflows-2026-11/v2/standard/mixed-compare.json`, local evidence archive) rejects all eight as incomparable.
`CUDA_VISIBLE_DEVICES` is `0,1,2,3` in the baseline and unset in v2; both select
`ROCR_VISIBLE_DEVICES=0`. The comparator's rejection is retained even though the
physical HIP device was intended to be the same. No timing pass is claimed from
this comparison. The fresh v3 comparison below uses matching recorded visibility
settings.

## Final v3 timing rechecks

The nine-case uniform recheck (`bench/baselines/hip-host-workflows-2026-11/v3/compare-selected.json`, local evidence archive) passes the 3% gate and
all nine oracle/repeat checks. This retests all eight residual batches affected
by the automatic budget and the tiny fp64 spline outlier. It is a scoped recheck,
not a fresh 116-case v3 matrix.

| Residual e2e case | Baseline ms | v3 ms | Change | Baseline / v3 atom-steps/s | Owned peak bytes, both builds |
|---|---:|---:|---:|---:|---:|
| fp32 exact, batch 128 | 54.903870 | 54.929069 | +0.046% | 149206 / 149138 | 504130048 |
| fp32 exact, batch 8 | 7.409807 | 7.406760 | -0.041% | 69098 / 69126 | 36115148 |
| fp32 spline, batch 128 | 51.271595 | 51.584353 | +0.610% | 159777 / 158808 | 111612688 |
| fp32 spline, batch 8 | 6.943385 | 7.003360 | +0.864% | 73739 / 73108 | 11501364 |
| fp64 exact, batch 128 | 71.387038 | 72.288728 | +1.263% | 114755 / 113323 | 959413836 |
| fp64 exact, batch 8 | 8.318669 | 8.339273 | +0.248% | 61548 / 61396 | 70621992 |
| fp64 spline, one 8-atom structure | 4.514886 | 4.533011 | +0.401% | 1772 / 1765 | 9808344 |
| fp64 spline, batch 128 | 65.571870 | 65.563154 | -0.013% | 124932 / 124948 | 198078608 |
| fp64 spline, batch 8 | 7.892871 | 7.821782 | -0.901% | 64869 / 65458 | 21394380 |

The corrected mixed recheck (`bench/baselines/hip-host-workflows-2026-11/v3/mixed-compare.json`, local evidence archive) passes all eight numerical,
repeat and timing gates. Both runs now record `CUDA_VISIBLE_DEVICES=0,1,2,3` and
`ROCR_VISIBLE_DEVICES=0`. Its changes range from -0.334% to +1.656%. Together the
nine uniform and eight mixed cases give **17 scoped v3 timing passes**, spanning
-0.901% to +1.656%. This combines the complete prior v2 coverage with reruns of
the paths affected by the Python budget change; it does not claim a fresh full
124-case v3 run.

All seventeen baseline/v3 pairs have identical owned device peaks. Uniform peaks
are listed above; mixed peaks span 13,292,600-750,185,852 bytes. Mixed atom-step
rates span 70,936-172,135/s for baseline and 70,749-172,037/s for v3. The raw reports
retain each pair's exact values, memory categories and RSS; pre-validation process
RSS for these isolated workers is approximately 1.94-1.95 GiB and includes the
imported Python/torch environment. RSS and the listed device buffers are distinct
memory measurements.

The independent tiny fp64 spline paired recheck (`bench/baselines/hip-host-workflows-2026-11/v3/tiny-paired-summary.json`, local evidence archive)
uses two fresh workers per build, in AB/BA order. Both round comparisons pass:
-0.261% and +0.208%. Each worker has seven five-call samples after three warmups.
Pooling all fourteen per-call samples per build gives medians 4.532053 ms for
baseline and 4.526931 ms for v3 (-0.113%). Both original failed and later passing
tiny-case samples remain archived.

### Displacement results

The sixteen-worker displacement report (`bench/baselines/hip-host-workflows-2026-11/v3/displacements/displacements.json`, local evidence archive)
compares serial `max_batch=1` versus batched `max_batch=8` on
the same final candidate. The earlier HIP public displacement workflow did not
exist, so this is not a timing comparison against the old release. The sixteen
workers cover `Vibrations` on constrained H2O and `Phonons` on a C2 supercell,
both precisions and radial modes, and both batch settings. The model is the own
one-interaction `16x0e` synthetic fixture, seed 0, exported through the public API;
its program SHA256 is
`9540a9d34f9f14039bee30fea9b3382b7250072079da80762675863d95b983c8`.
`max_atoms=128` and one host thread are fixed across these comparisons.

Each fresh worker performs three warmup workflows and fifteen measured workflows.
Each serial vibrations worker submits 195 force calls; its batched counterpart
submits 30, for the same 195 geometries / 585 atom-geometries. Each serial phonons
worker submits 210 calls versus 30 batched calls, for the same 210 geometries /
3150 atom-geometries. No result cache avoids those submissions. The native call
count therefore exceeds the 30-call floor in every worker.

All sixteen workers pass the existing CPU finite-displacement output gates after
timing. All eight serial/batched result comparisons also pass, covering vibration
energy/matrix and phonon energy/force constants/band and DOS squared frequencies
and DOS weights. These are CPU parity and batch-invariance checks, not a new
trained-model oracle qualification. Every quantity's tolerance and observed error
is retained in the reports.

The following pairs are **serial / batch 8**. Wall columns are median milliseconds
per full workflow; force wall comes from `DisplacementStats.wall` and includes
synchronous compute submissions, neighbors and transfers. Atom-steps/s divides
total submitted atom-geometries by total force wall; full workflow wall also
includes displacement generation and assembly. RSS is peak MiB before the CPU
reference, not an incremental allocation attributed to batching.

| Workflow, precision, radial | Force wall ms | Full workflow ms | Force atom-steps/s | Warm owned peak bytes | Process peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| vibrations fp64 exact | 21.404 / 3.801 | 24.387 / 6.283 | 1822 / 10238 | 141412 / 381532 | 1879.8 / 1879.2 |
| vibrations fp64 spline | 21.298 / 3.739 | 24.264 / 6.247 | 1831 / 10379 | 3064520 / 3218960 | 1878.7 / 1879.2 |
| vibrations fp32 exact | 21.597 / 3.826 | 24.581 / 6.224 | 1804 / 10178 | 75816 / 200160 | 1908.1 / 1907.9 |
| vibrations fp32 spline | 21.143 / 3.739 | 24.124 / 6.142 | 1845 / 10439 | 1537392 / 1618896 | 1907.2 / 1906.8 |
| phonons fp64 exact | 25.172 / 4.513 | 28.050 / 6.871 | 8343 / 46574 | 744700 / 4820624 | 1878.8 / 1879.6 |
| phonons fp64 spline | 24.620 / 4.423 | 27.540 / 6.782 | 8528 / 47466 | 3223088 / 4500132 | 1878.9 / 1878.3 |
| phonons fp32 exact | 24.776 / 4.474 | 27.653 / 6.797 | 8475 / 46862 | 393016 / 2529804 | 1905.0 / 1908.8 |
| phonons fp32 spline | 24.377 / 4.458 | 27.266 / 6.833 | 8614 / 47122 | 1632232 / 2369580 | 1909.2 / 1906.9 |

Batching improves measured force-call throughput by 5.47-5.67x and full workflow
throughput by 3.86-4.08x for these small fixtures. It increases native owned device
memory as shown. These ratios are fixture-specific; no large-model or Radeon
speedup is inferred.

### Pressure history and acceptance boundary

The initial pressure run (`bench/baselines/hip-host-workflows-2026-11/rejected-pressure/initial/qualification.json`, local evidence archive) failed.
The retry (`bench/baselines/hip-host-workflows-2026-11/rejected-pressure/retry/qualification.json`, local evidence archive) is incomplete and its log
ends with an HSA out-of-resources abort (exit 134) after free device memory reached
zero. These attempted near-exhaustion runs are not proof of recoverable OOM.
The subsequent device health query and two passing HIP tests demonstrate that a
new process could use GPU3 again; they do not establish recovery in the aborted
process. Those health logs are retained in `v2/standard/`.

The v3 harness attempt (`bench/baselines/hip-host-workflows-2026-11/rejected-pressure/v3-harness/qualification.json`, local evidence archive), using a
64 MiB free-memory floor, has two complete passing spline modes and two failed
exact-mode harness attempts. All four modes do record the intended real native
OOM for an eight-system, 64,000-atom batch, followed by successful four-system
species-grouped retries with correct original output ordering and passing
energy/force/stress/node-energy path gates. Both exact modes then fail while the
external allocator prepares the separate single-structure pressure step:
`external pressure hipMalloc: HIP 2: out of memory` for fp64 and
`external allocation did not reduce reported free device memory` for fp32.
These are recorded harness failures, not four-mode acceptance. All four report
zero external allocations after cleanup.

The final pressure-helper delta (`bench/baselines/hip-host-workflows-2026-11/source/pressure-final-manifest.json`, local evidence archive) is frozen
with runner SHA256
`cd98bdc8dd004117cc1a44a0726f5d92527ba585571ef0ebfdea8a7d99732887`
and test SHA256
`2118a850b3c9fd18e1789a1ae21801266a1d8d0d0100ef2e2a60e587a80b7dbe`.
Its separate single-model phase avoids reusing oversized exact-radial scratch;
the numerical gates are unchanged. The updated host harness selection passes 22
tests. This is a qualification-helper delta, not a native engine change.

The final hardware result (`bench/baselines/hip-host-workflows-2026-11/v3/pressure-final/qualification.json`, local evidence archive) passes all four
fp64/fp32 x exact/spline modes with step exit 0 (`bench/baselines/hip-host-workflows-2026-11/v3/pressure-final/step.exit`, local evidence archive).
It ran from 22:32:35 to 22:33:23 UTC, with the 64 MiB free-memory floor. The exact
runner and test copies in that directory match the frozen hashes above; the
native core and HIP hashes still match v3.

Each mode records an actual native `OutOfMemoryError` on eight systems / 64,000
atoms, followed by two successful four-system / 32,000-atom retries grouped by
species and restored to original output order. Energy, forces, stress and
per-atom energy pass the existing same-path tolerances (`rtol=atol=1e-10` for
fp64; `2e-6` for fp32). Each mode also records an actual typed native OOM for the
separate single-model phase. After pressure is released, both the full-batch and
single-model results are bitwise identical to their respective unpressured
references for all four output quantities. All four modes report zero external
allocator bytes after batch cleanup and final cleanup.

Native model buffers remain live at the final snapshot; this result claims
successful external-pressure cleanup, workspace release and computation after
recovery, not zero persistent engine allocation. The fp32 spline record retains
its expected coefficient-rounding notice (sampled stored-table error about
6.33e-8 against requested 1e-10); it remains on the spline path and passes the
unchanged output gates. The pressure checks establish runtime recovery on this
fixture, not new trained-model accuracy limits or a timing result.

## Memory accounting and archive integrity

Every native peak is **process-wide TurboMACE `DeviceBuffer` allocated capacity
on the selected device**. Standard benchmark peaks cover setup, cold call and
timing before the oracle. Displacement peaks reset after warmup to the current
live allocation, then cover measured workflows including their persistent buffers;
they do not claim the earlier cold-allocation high-water mark. These peaks exclude
hipBLAS workspaces, runtime/driver allocations, pinned host memory,
external buffers and allocation padding. It is not a whole-device VRAM peak.
The raw reports also retain engine-category accounting and process peak RSS.
`process_peak_rss_before_validation_bytes` includes imports and setup but excludes
the later accuracy oracle; final RSS includes that oracle. These scopes must be
preserved when quoting memory values.

The initial index (`bench/baselines/hip-host-workflows-2026-11/initial-evidence-index.json`, local evidence archive) and
the received-v3 index (`bench/baselines/hip-host-workflows-2026-11/v3-evidence-index.json`, local evidence archive), together with
the functional index (`bench/baselines/hip-host-workflows-2026-11/functional-evidence-index.json`, local evidence archive), record paths, byte lengths
and SHA256 values for copied evidence. Existing differing archive files are never
silently overwritten. Raw baseline/v2 reports, samples, failed comparisons,
profiles, source/build manifests and health logs remain available alongside the
later rechecks.
