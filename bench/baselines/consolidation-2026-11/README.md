# Consolidation validation — November 2026

Every case in both the **23-case CPU** and **17-case CUDA** matrices passed its accuracy check. The timing conclusion is **inconclusive for CPU216**, not an unconditional performance pass: its controlled median is +3.07%, with opposite pair results −0.33% and +5.30%. The other 11 controlled cases are within the 3% threshold. No repetitions were added to move CPU216 across that threshold.

The measured original is `ece629b3713adbe29ee2b95816539a484f2adc5a`; the final candidate is `7ee3dae1f56e832777a1d4ffff3ced1149eebe48`. All 128 matrix/repeat workers passed the frozen-package import audit. The independent wide-model load check passed all ten process audits: construction +0.49%, total load +0.06%, peak RSS −0.03%, retained RSS +0.05%.

The permanent comparator remains unchanged and reports **incomparable** because the CMake source hash changed. The separate reviewed comparison permits only the inspected CMake change that embeds shared CUDA math; numerical compile flags and every other model, fixture, dependency, hardware and runtime/build provenance field match. Raw reports and their provenance were not edited.

## Controlled wall time, throughput and memory

The first block covered the ten previously flagged cases. A separately declared follow-up covered the two new final-primary CPU flags (forces and molecule). Each block used original/candidate/candidate/original order on P cores `0,2,4,6`, with all samples retained. Warmups and sample counts stayed unchanged; CPU used 30 iterations per sample and CUDA 100. CPU pooled medians use 14 samples per side; CUDA uses 18.

Values below are original → candidate. Throughput is atoms per completed call divided by pooled median wall time; one evaluation call is one benchmark step. RSS is the **maximum worker peak before the oracle** across the paired runs; it includes imports/setup and is not incremental engine workspace.

| Case | Wall ms | Change | Atom-steps/s | Peak RSS MiB | Pair changes |
|---|---:|---:|---:|---:|---|
| graph-1000-spline | 39.5042 → 40.0242 | +1.32% | 25,314 → 24,985 | 562.9 → 562.9 | -1.34% / +3.26% |
| graph-216-spline † | 8.2814 → 8.5354 | +3.07% | 26,082 → 25,307 | 562.8 → 562.8 | -0.33% / +5.30% |
| graph-512-spline | 20.1261 → 20.4335 | +1.53% | 25,440 → 25,057 | 563.2 → 563.4 | +4.86% / -1.81% |
| graph-64-4threads | 0.7908 → 0.7932 | +0.30% | 80,929 → 80,686 | 567.0 → 567.6 | -0.34% / +1.02% |
| graph-64-energy | 0.7722 → 0.7510 | -2.75% | 82,879 → 85,218 | 563.3 → 562.8 | -0.04% / -5.48% |
| graph-64-rebuild | 2.5688 → 2.4900 | -3.07% | 24,914 → 25,703 | 563.2 → 563.2 | -4.30% / -1.39% |
| graph-64-spline | 2.5471 → 2.5767 | +1.16% | 25,127 → 24,838 | 563.1 → 563.1 | +3.17% / -0.22% |
| cuda-512-fp32 | 0.5479 → 0.5475 | -0.07% | 934,546 → 935,192 | 1111.8 → 1110.2 | +0.45% / -2.17% |
| cuda-64-fp64 | 0.8292 → 0.8274 | -0.22% | 77,183 → 77,350 | 1098.9 → 1097.7 | +0.26% / -0.02% |
| cuda-64-rebuild | 0.9482 → 0.9585 | +1.09% | 67,499 → 66,774 | 1098.7 → 1097.9 | +4.31% / -0.04% |
| graph-64-forces | 2.4895 → 2.4906 | +0.04% | 25,708 → 25,697 | 563.2 → 562.9 | +0.37% / -0.36% |
| graph-molecule | 0.0482 → 0.0476 | -1.23% | 82,999 → 84,034 | 562.8 → 562.6 | -2.18% / -0.01% |

† CPU216 is borderline and inconsistent between the two pairs; the 3% threshold was not relaxed. The earlier persistent CPU1000/512 and GPU512 signals are now +1.32%, +1.53% and −0.07% after the simpler construction route. Both the earlier signals and the changes made in response remain in [`archive/consolidation-2026-11-history/`](../../../archive/consolidation-2026-11-history/).

| CUDA case | Torch allocator peak MiB, original → candidate |
|---|---:|
| cuda-512-fp32 | 0.383 → 0.383 |
| cuda-64-fp64 | 0.052 → 0.052 |
| cuda-64-rebuild | 0.052 → 0.052 |

Torch allocator peaks exclude native `cudaMalloc`. The raw reports also retain device-wide used-memory snapshots, which include other processes and are not process peaks. Final process peaks including the oracle are retained in JSON.

## Profiles and correctness evidence

- CPU `perf` recording was denied by `perf_event_paranoid=4`. Matched native operation profiles used an ignored profiling copy with only the `TM_PROFILE` rejection removed; the permanent benchmark guard and full call/sample protocol stayed unchanged. Profiled timings are excluded from the timing gate.
- CPU residual64, attention64 and residual512 operation counts match. In the final 512 profile, forward symmetric contraction is 0.991→0.858ms and backward 1.525→1.381ms; the earlier concentrated slowdown is absent in this observation. Four residual scientific operator object files remain byte-identical. These observations do not establish an exact cache/allocation mechanism.
- Nsight Systems profiles of CUDA residual64, attention64 and512-fp32 have identical kernel names and launch counts. The dominant 512 SGEMM median kernel times are unchanged. Full diagnostic measurements and trace hashes are in `profiles/summary.json`; large binary traces remain ignored.
- `golden-comparison.json` retains the investigation comparison of 28 trajectory cases and 1,035 bitwise-identical arrays, including the same pre-existing stored-golden failures. Final repository regression-test results and runtime limitations are recorded in [the consolidation report](../../../archive/reports/consolidation.md).

## Reproduction and retained history

`manifest.json`, `packages/`, `build-settings/`, `executions.json` and `import-audit.json` record exact source/native hashes and provenance. CPU used `.conda/dev/bin/python`; CUDA used the `.conda/cuda13` system-site-packages venv with Torch 2.9.1+cu130 and direct device access. Environment snapshots contain public Conda/PyTorch URLs and pinned packages, with no environment-variable dump or credentials.

The original was rebuilt from `git archive ece629b` into isolated wheels with matching compilers, OpenBLAS, OpenMP and CUDA 89 settings. Final bundles were populated with `cmake --install --prefix <isolated bundle> --strip`, applying each build’s generated install/RPATH policy. Source and native bundles were never mixed.

The exact original `bench/suite.py` bytes ran temporarily under `bench/` to retain its root and child-spawn protocol. A guard removes only the TurboMACE editable finder, rejects TurboMACE modules outside the selected frozen bundle, and records module origins/native hashes after measurements. The runner, guard, configurations and package manifests were snapshotted before each final run. `reproduction/*.txt` are immutable source snapshots for replay, not a second maintained benchmark implementation; copy them to `build/consolidation/` as recorded by the commands.

Primary reports are the top-level original/candidate JSONs. `controlled/` and `followup/` retain every repeated sample and strict/reviewed comparison. `load/` contains the final five paired load measurements and fixture recipe. [`archive/consolidation-2026-11-history/6f03825/`](../../../archive/consolidation-2026-11-history/6f03825/) retains the earlier full investigation, regressions, load fixes, profiles and causal construction-path diagnostic; [`1e1f8bd/`](../../../archive/consolidation-2026-11-history/1e1f8bd/) retains its load measurements and the original-only run stopped before candidate timing for the final readonly fix.

This is one host with observable timing variation. CPU216 remains inconclusive; the strict comparator remains incompatible on the documented CMake hash. No result is silently converted into a passing gate. Large binaries, profiler traces and trajectory NPZ files remain local ignored artifacts; their relevant hashes and summaries are retained.
