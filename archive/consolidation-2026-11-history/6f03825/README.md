# Consolidation measurements at 6f03825

This is retained investigation evidence, not a passing performance baseline. The measured candidate is `6f038250d421d2b06360b39749cf48c849273033`; the rebuilt original is `ece629b3713adbe29ee2b95816539a484f2adc5a`. Later construction-path work must be measured separately.

Both primary matrices completed all 23 CPU and 17 CUDA workloads on both revisions, with all accuracy checks passing. The first unpinned pass at `9f96b8c` is preserved under `first-pass/`. Every measured matrix/repeat worker (216 processes) passed the import-path/native-hash audit.

The permanent comparator remains unchanged and reports **incomparable** because the CMake source hash changed. The separate reviewed comparison permits only that explicitly inspected difference: shared CUDA math is embedded into a generated include, with identical numerical compile flags, dependencies, hardware, model/fixture hashes and remaining runtime/build settings. CPU compile commands are identical after path normalization; CUDA has only the generated include directory added to three commands. Raw reports and provenance were never edited.

## Controlled timing results

Flagged cases were repeated in original/candidate/candidate/original order on P cores `0,2,4,6`, retaining the original warmups and sample counts while increasing CPU iterations from 3 to 30 and CUDA from 10 to 100. One further balanced block covered the four remaining flags. Every sample from both blocks is included; no fastest-run selection was used.

| Case | Original median ms | Candidate median ms | Change | Samples per side | Pair changes |
|---|---:|---:|---:|---:|---|
| graph-1000-spline | 39.3822 | 41.2385 | +4.71% | 28 | +6.31%, -0.47%, +8.26%, +2.22% |
| graph-216-spline | 8.5304 | 8.5283 | -0.02% | 14 | -1.57%, +1.28% |
| graph-512-spline | 19.8625 | 20.8144 | +4.79% | 28 | +3.32%, +5.76%, +4.61%, +0.33% |
| graph-64-4threads | 0.7997 | 0.7993 | -0.06% | 14 | -0.78%, +1.06% |
| graph-64-energy | 0.7659 | 0.7717 | +0.76% | 28 | +5.84%, +1.03%, +1.35%, -6.06% |
| graph-64-rebuild | 2.5346 | 2.5393 | +0.18% | 14 | +2.81%, -2.76% |
| graph-64-spline | 2.5796 | 2.5691 | -0.41% | 14 | -1.69%, +0.69% |
| cuda-512-fp32 | 0.5467 | 0.5648 | +3.32% | 36 | +2.39%, +3.65%, +0.02%, +9.23% |
| cuda-64-fp64 | 0.8343 | 0.8439 | +1.16% | 18 | +0.37%, +0.11% |
| cuda-64-rebuild | 0.9501 | 0.9722 | +2.33% | 18 | +2.20%, +2.60% |

**Three combined flags remain:** CPU 1000 atoms +4.71%, CPU 512 atoms +4.79%, and CUDA 512 atoms fp32 +3.32%. These results do not establish a performance pass. Run-to-run variation is visible in the individual pairs and preserved raw samples.

## Primary workload timings, throughput and memory

These are the final unpinned primary pairs for this revision, not the longer controlled aggregates. Throughput counts all atoms in a completed call, including batched systems. Neighbor-only rows describe neighbor construction. Peak RSS is the isolated process peak before the validation oracle; it includes imports and setup and is not incremental engine workspace. Raw reports also retain final process peaks, device-wide CUDA snapshots and Torch allocator peaks. CUDA snapshots include other processes, and Torch peaks exclude native `cudaMalloc`, so neither is presented as a native-engine GPU peak.

| Backend / case | Original → candidate ms | Change | Original → candidate atoms/s | Pre-oracle peak RSS MiB |
|---|---:|---:|---:|---:|
| cpu / ase-64 | 2.745 → 2.623 | -4.45% | 23,312 → 24,399 | 562.9 → 564.0 |
| cpu / att-64 | 21.186 → 21.148 | -0.18% | 3,021 → 3,026 | 563.1 → 564.4 |
| cpu / density-64 | 2.760 → 2.743 | -0.58% | 23,193 → 23,329 | 632.1 → 632.6 |
| cpu / e2e-64 | 2.636 → 2.662 | +1.01% | 24,281 → 24,039 | 561.6 → 561.1 |
| cpu / graph-1000-spline | 39.976 → 40.007 | +0.08% | 25,015 → 24,995 | 561.5 → 562.3 |
| cpu / graph-216-spline | 8.466 → 8.750 | +3.36% | 25,514 → 24,685 | 562.4 → 562.2 |
| cpu / graph-512-spline | 20.437 → 21.111 | +3.30% | 25,052 → 24,252 | 561.5 → 561.9 |
| cpu / graph-64-4threads | 0.785 → 0.803 | +2.29% | 81,508 → 79,682 | 566.8 → 566.1 |
| cpu / graph-64-batch4 | 9.942 → 9.681 | -2.63% | 25,748 → 26,443 | 562.5 → 562.1 |
| cpu / graph-64-energy | 0.760 → 0.794 | +4.56% | 84,229 → 80,557 | 561.8 → 561.9 |
| cpu / graph-64-forces | 2.604 → 2.473 | -5.03% | 24,574 → 25,875 | 561.3 → 561.5 |
| cpu / graph-64-rebuild | 2.444 → 2.534 | +3.70% | 26,190 → 25,254 | 560.8 → 561.7 |
| cpu / graph-64-spline | 2.432 → 2.526 | +3.85% | 26,312 → 25,337 | 562.0 → 561.4 |
| cpu / graph-8-batch8 | 2.475 → 2.496 | +0.86% | 25,858 → 25,638 | 562.0 → 561.5 |
| cpu / graph-8-exact | 0.425 → 0.432 | +1.62% | 18,834 → 18,533 | 562.2 → 561.4 |
| cpu / graph-8-spline | 0.309 → 0.308 | -0.23% | 25,911 → 25,970 | 562.1 → 562.0 |
| cpu / graph-molecule | 0.048 → 0.046 | -2.52% | 83,905 → 86,078 | 561.1 → 562.0 |
| cpu / graph-triclinic | 0.158 → 0.155 | -1.74% | 12,698 → 12,923 | 561.9 → 562.0 |
| cpu / native-neighbors-512 | 0.686 → 0.677 | -1.25% | 746,666 → 756,133 | 561.9 → 561.0 |
| cpu / three-layers-64 | 4.401 → 4.521 | +2.72% | 14,541 → 14,156 | 572.3 → 572.3 |
| cpu / vesin-neighbors-512 | 0.701 → 0.715 | +1.90% | 729,967 → 716,338 | 562.0 → 562.2 |
| cpu / wide-64 | 3.608 → 3.668 | +1.64% | 17,737 → 17,450 | 562.9 → 562.5 |
| cpu / zbl-64 | 2.613 → 2.559 | -2.05% | 24,493 → 25,007 | 561.8 → 561.6 |
| cuda / cuda-1000-fp32 | 0.706 → 0.717 | +1.48% | 1,416,279 → 1,395,576 | 1109.7 → 1109.2 |
| cuda / cuda-1000-fp64 | 2.921 → 2.987 | +2.26% | 342,404 → 334,825 | 1098.1 → 1097.1 |
| cuda / cuda-216-fp32 | 0.469 → 0.465 | -0.84% | 460,841 → 464,744 | 1145.7 → 1145.8 |
| cuda / cuda-216-fp64 | 1.006 → 1.003 | -0.26% | 214,740 → 215,309 | 1098.7 → 1097.4 |
| cuda / cuda-512-fp32 | 0.551 → 0.554 | +0.54% | 929,468 → 924,498 | 1116.6 → 1108.7 |
| cuda / cuda-512-fp64 | 1.729 → 1.745 | +0.88% | 296,041 → 293,450 | 1098.5 → 1097.0 |
| cuda / cuda-64-batch8 | 1.737 → 1.679 | -3.36% | 294,696 → 304,940 | 1098.5 → 1096.9 |
| cuda / cuda-64-batch8-fp32 | 0.548 → 0.552 | +0.63% | 933,515 → 927,636 | 1110.4 → 1109.4 |
| cuda / cuda-64-energy | 0.401 → 0.401 | -0.01% | 159,421 → 159,442 | 1097.7 → 1096.5 |
| cuda / cuda-64-forces | 0.831 → 0.832 | +0.08% | 77,026 → 76,967 | 1097.5 → 1097.1 |
| cuda / cuda-64-fp32 | 0.395 → 0.395 | +0.16% | 162,114 → 161,861 | 1151.4 → 1145.2 |
| cuda / cuda-64-fp64 | 0.841 → 0.885 | +5.22% | 76,072 → 72,295 | 1097.0 → 1096.8 |
| cuda / cuda-64-rebuild | 1.018 → 1.016 | -0.18% | 62,895 → 63,008 | 1097.0 → 1096.4 |
| cuda / cuda-ase-64 | 1.060 → 1.063 | +0.26% | 60,368 → 60,210 | 1250.7 → 1248.3 |
| cuda / cuda-att-64 | 3.158 → 3.040 | -3.75% | 20,265 → 21,055 | 1099.4 → 1098.3 |
| cuda / cuda-density-64 | 0.967 → 0.966 | -0.12% | 66,196 → 66,275 | 1201.6 → 1200.9 |
| cuda / cuda-e2e-64 | 1.228 → 1.229 | +0.11% | 52,137 → 52,082 | 1097.0 → 1096.8 |

## Investigation and correctness evidence

- `profiles/summary.json` retains matched residual, attention and 512-atom profiles. CPU `perf` was denied by `perf_event_paranoid=4`; native operation timers were used in an ignored profiling copy with only the `TM_PROFILE` rejection removed. Warmups, calls, samples and validation were unchanged. Profiled timings are excluded from performance comparisons. GPU profiles use Nsight Systems with the unchanged original worker. Kernel names and launch counts match.
- CPU 512-atom profiling shows forward symmetric contraction increasing from 0.859 to 1.103 ms per timed call, with backward symmetric contraction improving from 1.473 to 1.389 ms. `native-code-comparison.json` proves the residual scientific operator object files and hot OpenMP sections are byte-identical. This does not rule out heap/cache placement or linked-address effects.
- The causal block in `lowering-diagnostic/` keeps final native code while restoring only the original Python construction path. Its pooled CPU 512 result is 20.1674 ms versus 20.7740 ms for canonical construction, and 20.3236 ms for the original implementation. This supports a construction-path contribution without establishing an exact cache cause. It is diagnostic evidence, not a replacement candidate or benchmark pass.
- `load/initial.json` preserves the construction/RSS regression that prompted the borrowed-weight fix. `load/results.json` and `load/summary.json` retain all five corrected pairs: construction −0.13%, total load +0.11%, peak RSS +0.07%, and retained RSS +0.05%. The fixture recipe and hashes are included. The initial run lacked an immutable full manifest snapshot; it remains unchanged rather than reconstructed deceptively.
- `golden-comparison.json` records all 1,035 arrays from 28 original/candidate trajectory cases as bitwise equal, including the identical pre-existing stored-golden failure list.

## Reproduction

`manifest.json` records source references, exact native/package/source hashes, build settings, environment and commands. CPU uses `.conda/dev/bin/python`; CUDA uses the `.conda/cuda13` system-site-packages venv with Torch 2.9.1+cu130. CUDA execution requires direct device access. `environments/` contains public Conda URLs and pinned pip/venv data; no environment-variable dump or credentials were captured.

Rebuild the original from `git archive ece629b` in an isolated directory using the recorded compiler, OpenBLAS, OpenMP and CUDA89 settings. Build wheels without installing over the active environment. Install/strip candidate CMake outputs into separate bundle prefixes and copy the committed Python package. The original runner bytes can be recovered with `git show ece629b:bench/suite.py`; their SHA256 is recorded.

The immutable source snapshots under `reproduction/` are text evidence, not a second maintained benchmark implementation. Copy them to `build/consolidation/` (with the import guard in `import-bootstrap/sitecustomize.py`) to replay the recorded commands. The launcher temporarily places the exact original runner under `bench/` to preserve `ROOT` and child execution. It removes only the TurboMACE editable finder, rejects imports outside the selected frozen bundle, verifies bundle hashes and records every worker after measurements. `executions.json` records each final/repeat invocation and snapshot digest.

Large wheels, native binaries, Nsight/perf traces and golden NPZ arrays remain ignored local artifacts. Compact summaries, exact hashes, raw matrix/repeat reports and failed strict comparisons are retained here. No timed workload ran concurrently with another benchmark, build or correctness suite.
