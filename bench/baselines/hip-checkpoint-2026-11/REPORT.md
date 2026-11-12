# HIP interaction-layer checkpointing: MI210 qualification (#213)

Raw logs, dumps, historical runner copies and full indices are preserved in the verified ignored local archive, not in this source tree. See [checksums, restoration and reproduction](../AMD_EVIDENCE_2026-11.md). Paths labelled local evidence archive are relative to the restored archive root; the results and limitations below are unchanged.

**Native replay, the default-off 124-case 3% gate, all four calibrated pressure cases and eight
separate profiles pass.** Replay is opt-in: defaults remain `checkpointing=False`, `auto_checkpoint=0`.
For the measured synthetic three-layer workloads, replay costs **10.881–13.104%** and reduces the
node arena **36.066%**, but total TurboMACE-owned peak falls only **3.518–3.535% in exact mode** or
**27.554–28.238% in spline mode**. Arena savings are not whole-device-memory savings.
The opt-in cost above 3% is explicit and justified by the measured memory reduction and successful
calibrated automatic execution where the uncheckpointed path raises typed OOM. The default path
passes its independent matched timing gate. No accuracy tolerances change.

Recovery is qualified for typed allocation failures within the measured pressure envelope. An earlier
near-zero-free-memory run aborted the HSA process and remains archived; universal exhaustion recovery,
Radeon, arbitrary import-order permutations and broader trained-model findings in #202 are not qualified.

## Change and source identity

Two HIP host-boundary files expose `checkpointing`, `auto_checkpoint` and read-only
`checkpoint_active`, restoring the caller's HIP device. The canonical interaction-layer replay
scheduler and backward-read declarations are reused. `release_workspace()` refreshes automatic
selection after external memory changes. Explicit checkpointing takes precedence; automatic `1`
forces replay for gradient calls and `-1` selects by the untiled estimate. Energy-only calls require
no backward replay; `TM_PLAN=0` disables replay. HIP receiver tiling, HIPRTC and graph replay remain
outside scope. CPU/CUDA production sources are unchanged by this issue.

The local integration follows accepted #210 commit `3e5eb2fb59a69a8f7da5ca3dd9d2cfd036130bc5`.
The integration plan (`bench/baselines/hip-checkpoint-2026-11/source/integration-plan.json`, local evidence archive) identifies the unchanged two production/three test
files. Hardware uses an applied frozen snapshot rather than a clean candidate commit:

| Identity | Value |
|---|---|
| Snapshot/profile source SHA256 | `7b634c504c533d30a8a9c2d486c4899ad0f55136e1d22fcd0b86359942655f1c` |
| Pressure-helper source SHA256 | `bd326240e075fc0202c85b424b48c58ac77a5d39465be34964434a43181c8f71` |
| HIP extension SHA256 | `42733e42aad11e9bc86cb37aa4034374fae0e7ff4aebdb88f109c95074aaac2b` |
| CPU extension SHA256 | `1367fad3524fa86b81b92f84529deb7afe2a6aa56998ac5eb295dfff50993b39` |
| Final qualification helper SHA256 | `aef777dd5a4534d5f1c777c6585987f6db3caa8e97f7d2efb6e6c3f31d6809b2` |
| Shared pressure helper SHA256 | `cd98bdc8dd004117cc1a44a0726f5d92527ba585571ef0ebfdea8a7d99732887` |
| Profile helper SHA256 | `b3f101c64437d776cfe7ac351c1520839da218e6e437be1a6ed1fbc062cccea6` |

The two source aggregate hashes have different scopes: the pressure helper adds
`cpp/dispersion/CMakeLists.txt`, `pyproject.toml` and four `scripts/hip` files. **Every shared per-file
hash matches the snapshot**; this is not an intervening production change. Native extension hashes
match throughout. Exact manifests, CMake cache/compile commands, compiler/BLAS provenance and both
original/final helper sources remain in the initial raw archive (`bench/baselines/hip-checkpoint-2026-11/raw/initial`, local evidence archive).

## Hardware, runtime and order

ARCHER2 reservation 15889323 uses node `nid200004`, MI210/gfx90a wave64, GPU unique ID
`0x6f2327d18f86aa35`, ROCm 6.3.4 (runtime 60342134), GNU C++ 14.3 and ROCm AMDClang 18.
The accepted #210 candidate supplies the default-off baseline on the same physical device.
Python 3.11.7, Torch 2.9.1+rocm6.3, mace-torch 0.3.16, e3nn 0.4.4, NumPy 2.4.4 and ASE 3.29.0
are recorded. Portable base ISA and disabled dispersion match the preceding qualification.

Accepted workers preload the actual Torch-bundled GNU `libgomp.so` process-locally, SHA256
`9a8c0ecaf06ef87455807c668ec9a7aedc624a90ecfb339059a2d392a8c59322`, with one mapped OpenMP runtime.
Host BLAS is Cray LibSci 25.09 GNU `libsci_gnu_mp.so.6.0`, SHA256
`4436a0c7289a5c9e51635a04a672e3a828ad0ef0e070c4e9caa4edb97d9e071d`.
Requested/native/Torch threads are one, affinity CPUs 0–63. Source/native/runtime guards cover the
actual workers' import sequence, not arbitrary permutations or resident Torch support.

The default baseline is the fresh #210 candidate warm run (11 November 23:28:57–23:54:06 UTC).
#213 build/native checks finish 12 November 00:29:49; candidate default warm runs 00:43:42–01:08:53.
Final calibrated pressure/cost cases run 01:32:46–01:49:14, followed by separate profiles, with the
allocation released at 01:59:43. Phases are blocked baseline-before-candidate and off-before-on,
not AB/BA; temporal drift is a limitation. Profiles and allocation tracing are outside timed blocks.
Idle/identity endpoints are retained; endpoint snapshots are not continuous whole-node monitoring.

## Native replay and unchanged default-path performance

The native log (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/native24.log`, local evidence archive) records **24 passed in 332.84 s**.
Its parameter cases loop across all synthetic variants/heads, both precisions and radial modes,
optional outputs, repeated calls, release/recompute, explicit and forced/automatic selection, and
live/allocated arena checks. Replay/uncheckpointed outputs use bit-identical comparisons. Local host
contracts and an offline gfx90a compile are separate evidence (`bench/baselines/hip-checkpoint-2026-11/local`, local evidence archive), not substitutes for AMD execution.

The fresh standard comparison (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/standard-compare.json`, local evidence archive) passes 116 cases;
the mixed comparison (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/mixed-compare.json`, local evidence archive) passes eight. Both retain
independent MACE oracle and exact-repeat gates. All **124 per-case owned GPU peaks match**:

| Default-off cases | Count | Wall change range | Candidate wall range ms | Candidate atom-steps/s range | Owned peak bytes, both builds |
|---|---:|---:|---:|---:|---:|
| Standard graph/e2e/ASE and batches | 116 | -1.205% to +1.234% | 3.971–71.546 | 1,516–157,840 | 887,200–959,413,836 |
| Mixed batches | 8 | -0.658% to +0.703% | 7.592–51.288 | 70,149–172,101 | 13,292,600–750,185,852 |

Ranges span cases and are not aggregate ratios. Per-case baseline/candidate wall time, atom-steps/s,
owned peaks and host RSS are retained in the derived summary (`bench/baselines/hip-checkpoint-2026-11/quantitative-summary.json`, local evidence archive) and unmodified
raw reports. Reproduce with `python -m bench.suite compare` on each archived pair. This passing
**default-off** gate does not claim that enabled replay has no cost.

## Enabled replay cost and memory

The final synthetic model is exported from public fixture APIs at seed 53, hidden
`64x0e+64x1o`, three interactions; program SHA256
`5bad88d3525a66d4e487117c8c299f2bd82c55a2c65307fc581d2a5051a0f2bf`.
H/C/O periodic geometries use seed 71. Actual sizes are 54,872 atoms in fp64 and 110,592 in fp32;
the wrapper verifies the calibrated atom count and same program. Geometry payloads/hashes remain
in each final report. This is a synthetic capacity/replay test, not a trained-model oracle qualification.

Each of four fresh case processes measures off, explicit on, forced `auto_checkpoint=1` and roomy
`auto_checkpoint=-1` in that order. Each mode starts with `release_workspace()` and reset owned peaks,
performs a cold call and three warmups, then **seven samples of five consecutive synchronous calls**
(35 measured calls). Journals are written before/after each timed block, never inside it. No allocation
tracer or profiling is present in these actual timings. The table uses median off/explicit-on samples:

| Precision / radial | Actual atoms | Off ms | On ms | Cost | Off / on atom-steps/s |
|---|---:|---:|---:|---:|---:|
| fp64 / exact | 54872 | 1027.769 | 1139.603 | +10.881% | 53389 / 48150 |
| fp64 / spline | 54872 | 986.014 | 1100.054 | +11.566% | 55650 / 49881 |
| fp32 / exact | 110592 | 1082.424 | 1224.266 | +13.104% | 102171 / 90333 |
| fp32 / spline | 110592 | 1027.237 | 1160.166 | +12.940% | 107660 / 95324 |

| Precision / radial | Off / on arena MiB | Arena saving | Off / on total owned peak MiB | Total owned saving | Process RSS MiB |
|---|---:|---:|---:|---:|---:|
| fp64 / exact | 3268.742 / 2089.852 | 36.066% | 33345.579 / 32166.688 | 3.535% | 2071.168 |
| fp64 / spline | 3268.742 / 2089.852 | 36.066% | 4278.510 / 3099.619 | 27.554% | 3066.863 |
| fp32 / exact | 3294.000 / 2106.000 | 36.066% | 33769.724 / 32581.724 | 3.518% | 2250.316 |
| fp32 / spline | 3294.000 / 2106.000 | 36.066% | 4207.117 / 3019.117 | 28.238% | 2984.324 |

`node_values` capacity equals the listed arena bytes in these cases. All category-level native reports,
current/peak owned bytes, off/on/forced/automatic timings and post-release snapshots remain in the
raw reports and `all_mode_measurements` in the derived summary. The same case process records equal
lifetime peak RSS for off/on; these are not independent fresh-process host-memory measurements and
do not establish zero incremental host cost.

Exact radial buffers dominate the full footprint, so the 36.066% arena reduction yields only
3.518–3.535% total-owned savings there. Spline total-owned savings are 27.554–28.238%. Neither number
is whole-device VRAM: owned accounting excludes hipBLAS workspace, runtime/driver, pinned-host,
external pressure blocks and padding. Arena/other native categories overlap and must not be summed.
The earlier smaller fixture's 26.23% arena / 2.566% total-owned result is retained with its original
attempt; it is not substituted for the final measured cases.

Enabled replay costs 10.881–13.104%, exceeding 3% in all four cases. This is an explicit opt-in
memory/performance tradeoff: fresh released arena capacity falls by 1.15–1.16 GiB and the automatic
path completes bit-identically under the same external allocation where uncheckpointed execution
raises typed OOM. Defaults remain off; the separate default gate has no >3% regression. The report
retains the full cost rather than treating the default-off pass as an enabled-speed acceptance claim.

## Final pressure bounds and recovery

All four final reports (`bench/baselines/hip-checkpoint-2026-11/raw/final/checkpoint-213/final-pressure`, local evidence archive) pass, controller exit 0.
The calibrations (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/final-calibration`, local evidence archive) use actual off/checkpoint allocation
traces, including the **true checkpoint rebuild peak after an off-OOM-equivalent state**, not only an
arena estimate. Each final case verifies its calibration-file SHA and helper hash. Prefixes and the
post-OOM peak are rounded up to MiB plus 4 MiB conservative padding. A 512 MiB runtime reserve,
32 MiB slack and bounded target tolerance are explicit in each verified-bounds JSON.

The off/automatic target is above the larger traced prefix/rebuild peak plus reserve and below the
off arena allocation. The forced-checkpoint target is above its traced prefix plus reserve and below
its arena allocation. The helper checks actual free memory lies inside these windows; infeasible
bounds fail before pressure. This allows typed allocation failure without intentionally exhausting
all runtime/queue headroom. Verified post-OOM checkpoint peaks are 2,249,195,520 bytes for fp64 and
2,320,498,688 for fp32; full per-case bounds and measured snapshots are retained.

All four cases establish:

- Real typed `OutOfMemoryError` with checkpointing disabled.
- Automatic replay succeeds with the **same external pressure blocks** still allocated, with exact outputs.
- Repeated pressured replay after workspace release remains exact.
- External pressure removal plus `release_workspace()` alone refreshes the decision on the **same model**,
  keeping `auto_checkpoint=-1` unchanged; roomy execution returns to uncheckpointed mode bit-identically.
- A tighter calibrated forced-checkpoint window produces typed OOM; cleanup and same-model recomputation
  recover bit-identically. External pressure ownership returns to zero in every phase.

These results use native typed errors and exact outputs for energy, forces, strain derivatives and
node energies. They qualify the measured safe allocation windows, not arbitrary pressure patterns.

## Preserved abort, helper changes and runtime limit

The initial helper `2b9360524b44af8ed0df0d8f94a1a6dfd16ff6f5f88ca68209881b64478e3639`
passes its first fp64/exact case, then fp64/spline aborts (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/pressure.log`, local evidence archive) with
`HSA_STATUS_ERROR_OUT_OF_RESOURCES`, available free memory 0 MB, process exit 134. That is not a
Python typed OOM and cannot be caught/recovered by Python retry logic. The failed JSON/log, tracing
iterations, roomy and post-OOM calibration attempts, journals and original helper remain archived.
Later safe calibrated passes do not erase this failure or establish universal exhaustion recovery.

A wrong-import-order health probe (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/health.log`, local evidence archive) reports no HIP GPUs through
Torch. A separate Torch-first health probe (`bench/baselines/hip-checkpoint-2026-11/raw/initial/checkpoint-213/health2.log`, local evidence archive) performs native
inference successfully. The former is distinct from the HSA abort and is not generalized into a
qualified import-order matrix. Production/native sources are unchanged across helper revisions;
only the pressure/calibration/journaling protocol changes. The accepted final reserve is 512 MiB,
even though the generic helper's parser permits a smaller floor; these records do not qualify lower reserves.

## Separate profiles and archive integrity

The final aggregate (`bench/baselines/hip-checkpoint-2026-11/raw/final/checkpoint-213/acceptance-aggregate.json`, local evidence archive) reports **8 profile workers,
240 measured calls**, four matched off/on pairs. Every worker performs three warmups and 30 measured
profile calls with source/runtime guards, exact repeats and a saved output hash. Every off/on pair
has the same output hash. Raw `TM_PROFILE=1` logs retain replay operations and per-op costs; instrumented
times do not replace the seven-by-five unprofiled cost measurements above.

The initial index (`bench/baselines/hip-checkpoint-2026-11/initial-evidence-index.json`, local evidence archive) records 128 original raw artifacts and
the final index (`bench/baselines/hip-checkpoint-2026-11/final-evidence-index.json`, local evidence archive) 40 (including the separately hashed closure record); the source/local index (`bench/baselines/hip-checkpoint-2026-11/source-local-evidence-index.json`, local evidence archive)
records integration/host/offline evidence separately. All copied bytes are SHA256-verified, with
transport hashes recorded in the indices. Source/native manifests are exact; model weights and
compiled binaries are not committed. The local archive preserves the original raw bytes, including whitespace. Every archived file was verified against its committed Git blob and SHA256 before cleanup.

#213 acceptance is scoped to this opt-in host inference path on MI210. No receiver tiling, HIPRTC,
HIP graph replay, resident tensors, MD/relaxation, Radeon execution or broader #202 accuracy finding
is enabled or closed by checkpointing. Extreme-exhaustion HSA abort remains a documented limitation.
