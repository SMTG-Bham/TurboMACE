# CPU validation of host radial preparation extraction (#210)

Raw logs, dumps, historical runner copies and full indices are preserved in the verified ignored local archive, not in this source tree. See [checksums, restoration and reproduction](../AMD_EVIDENCE_2026-11.md). Paths labelled local evidence archive are relative to the restored archive root; the results and limitations below are unchanged.

The four matched CPU graph benchmarks pass the standard 3% warmed-call gate, independent float64 MACE accuracy checks and bitwise repeated-call checks. The broader CPU selection passes **2086 tests, 561 skipped, 896 deselected**, with no failures. This is CPU evidence for moving shared radial-table preparation out of the header; it makes no AMD runtime or GPU performance claim.

## Matched builds and timing conditions

Fresh CPU-only extensions were built from original commit `0678b21` and that source with the #210 extraction applied. No unrelated installed extension or historical timing was reused. Both builds used GNU 11.4, Release `-O3`, portable base ISA, OpenMP, the same OpenBLAS library and one preloaded system GNU OpenMP runtime. CUDA, HIP, Metal, dispersion and extra ISA variants were disabled for these matched builds. All comparison settings/compiler/library hashes agree; the expected CMake source hash differs.

- Original `_core`: `b7caac849eb6c4c76953b28a0153846e19f7e978bcf416efeaaa3f0f56cc2665`.
- Extraction `_core`: `f34ceb52dc53064c9db63fdd504e2f2bb0c7acb30e274c2389b70c3ddc4ec7a4`. This is bit-identical to the core used in the broad test run.
- Intel i7-12700, WSL2, Python 3.11.5, Torch 2.8.0+cpu, NumPy 1.26.4, mace-torch 0.3.16, ASE 3.29.0. Exact resolved BLAS/OpenMP hashes and compiler flags are under provenance/ (`bench/baselines/cpu-host-tables-2026-11/provenance`, local evidence archive).
- Each fresh worker was pinned to CPU0; native, Torch and BLAS threads were one. All task-owned local numerical tests, builds and probes had stopped before timing. Background desktop activity was not continuously sampled, so this is not an exclusive cluster allocation.
- The unchanged four-case configuration comes from [the earlier NonLinear fixture](../cpu-nl-gate-2026-11/config.json): 64 atoms, both precisions/radials, graph scope, `spline_tol=1e-10`, ten warmups and 21 samples of 30 calls (630 measured calls per case). These are new base-ISA results, not comparisons with the older v3 timing numbers.
- One seeded synthetic NonLinear checkpoint was generated once and shared across both builds. Checkpoint SHA256 `86a0d5b5b4deb06b03581d5a47c392e888a43a747868137441c380a7ec1cf24d`; program SHA256 `1b871f1be65ce4073cd4c3de7790e42ebc56d4c23a47d9600a0f6d1f16e0972a`. Neither checkpoint nor compiled binaries are committed here.

## Warmed graph results

| Precision / radial | Original ms | Extraction ms | Change | Extraction atom-steps/s | Original / extraction peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp64 / spline | 6.1767 | 6.3438 | +2.706% | 10089 | 889.99 / 895.06 |
| fp32 / spline | 4.3379 | 4.1395 | -4.573% | 15461 | 712.24 / 712.19 |
| fp64 / exact | 9.8993 | 9.7648 | -1.358% | 6554 | 711.36 / 710.75 |
| fp32 / exact | 6.6814 | 6.6529 | -0.426% | 9620 | 711.48 / 713.61 |

The largest slowdown is within the gate. MAD is 1.86%/1.74% for original/extraction fp64 spline, and 4.72%/0.96% for fp32 spline. These measurements establish the comparator result, not a precise speedup or zero change. RSS is the fresh worker's peak before numerical validation, including imports, checkpoint/export and setup; the raw reports also retain peak RSS including validation. All reported native workspace/arena breakdowns match between builds. Those categories overlap and exclude persistent model/spline tables, so they are not a complete native-memory peak.

Graph timing includes output allocation and native inference; it excludes neighbour construction. The standard baseline (`bench/baselines/cpu-host-tables-2026-11/baseline.json`, local evidence archive), candidate (`bench/baselines/cpu-host-tables-2026-11/candidate.json`, local evidence archive) and comparison (`bench/baselines/cpu-host-tables-2026-11/compare.json`, local evidence archive) are unmodified `bench.suite` outputs with exact model/program/geometry/build provenance. All four cases have an independent public MACE float64 oracle and exact repeat checks.

## Loading and first execution

Five fresh unprofiled processes per case/build separately record checkpoint-plus-export time, native `load(program)` and the first graph call. Native load medians below exclude checkpoint loading/export. The first call includes lazy table generation for spline modes, workspace allocation and one inference; **it is not an isolated `prepare_tables` timer**. Every sample and its scope are retained in cold/ (`bench/baselines/cpu-host-tables-2026-11/cold`, local evidence archive) and summary.json (`bench/baselines/cpu-host-tables-2026-11/summary.json`, local evidence archive).

| Precision / radial | Original / extraction native load ms | Original / extraction first call ms |
| --- | ---: | ---: |
| fp64 / spline | 1.661 / 1.666 | 4737.208 / 4852.568 |
| fp32 / spline | 1.723 / 1.682 | 4550.083 / 4626.259 |
| fp64 / exact | 1.745 / 1.718 | 11.234 / 11.756 |
| fp32 / exact | 1.754 / 1.742 | 7.382 / 7.308 |

The initial phase-separated exact-fp64 first-call result was +4.65% (+0.522 ms), larger than its within-group MAD (0.090/0.076 ms), and was not discarded or explained away by the passing warmed gate. A subsequent five-pair fresh-process check alternated order `AB BA AB BA AB`, using the identical worker and median aggregation. It measured 11.383/11.532 ms (+1.310%); individual paired changes ranged from -6.04% to +7.29% (median +0.78%). Thus the initial +4.65% estimate did not reproduce with interleaving, and startup measurements show process/run-order variability. This is not a claim of exactly unchanged startup cost. All original and recheck samples remain under cold-recheck/ (`bench/baselines/cpu-host-tables-2026-11/cold-recheck`, local evidence archive).

The larger spline first-call medians changed by +2.44% in fp64 and +1.67% in fp32. fp32 table-rounding notices remain recorded; there was no exact-radial fallback. Cross-build and fresh-process output hashes are bit-identical for all four cases, including the recheck.

Eight separate per-operation profiles (`bench/baselines/cpu-host-tables-2026-11/profiles`, local evidence archive) cover the same four cases on both builds, each with ten warmups and 30 marked measured calls. Their instrumentation changes timing; profile totals must not replace the unprofiled warmed gate. The profiles also preserve native memory breakdowns.

## Broad CPU test scope

The full test selection was `tests/ -m "not cuda and not hip and not metal and not slow"`, with one-thread OMP/BLAS defaults, the isolated interpreter, system `libgomp` preload and venv tools on `PATH`. Tests intentionally changing thread/ISA settings retain those individual settings. The run completed in 1606.63 s (26m46s). All 500 recorded source files and the loaded native extension hash stayed unchanged from start to finish. Imports resolved to the isolated worktree, with no editable-import finder; installed shared environments were not altered.

The 561 skips comprise 552 disabled-dispersion cases, two unavailable ISA-module cases, six missing TorchSim cases and one ASE option absent from the installed version. Therefore this evidence covers the portable base CPU engine and does not claim dispersion, extra ISA, slow foundation-model or GPU qualification. Full log (`bench/baselines/cpu-host-tables-2026-11/validation/full-cpu.log`, local evidence archive), JUnit XML (`bench/baselines/cpu-host-tables-2026-11/validation/full-cpu.xml`, local evidence archive) and source/import/environment scope (`bench/baselines/cpu-host-tables-2026-11/validation/full-cpu.json`, local evidence archive) are retained.

## Reproduction

helpers/ (`bench/baselines/cpu-host-tables-2026-11/helpers`, local evidence archive) retains the exact build, test, timing, cold-recheck and summary scripts. Their absolute paths describe this machine; adapt them explicitly for another checkout. The original build uses commit `0678b21`; apply the recorded source overlay hashes (`bench/baselines/cpu-host-tables-2026-11/provenance/cpu-ab-builds.json`, local evidence archive) for the extraction. Preserve separate import roots and record each actual completed CMake build; do not replace an already imported library or modify a shared environment.

Generate the single checkpoint with `support.helpers.make_model(**support.model_cases.VARIANTS['nonlinear'])`, `torch.save` and float64 default dtype, as the preparation helper does. Use the same generated checkpoint/config for both builds. After all other local numerical work stops, run the two standard four-case reports under their respective frozen imports, then `python -m bench.suite compare baseline.json candidate.json`. The extra fresh-process diagnostics and profiles are separate from that standard gate. No earlier timing, looser accuracy limit or silent fallback is used to produce these results.
