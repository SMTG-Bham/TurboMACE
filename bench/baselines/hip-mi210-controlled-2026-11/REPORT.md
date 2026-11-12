# Controlled MI210 baseline, 11 November 2026 (#203)

Raw logs, dumps, historical runner copies and full indices are preserved in the verified ignored local archive, not in this source tree. See [checksums, restoration and reproduction](../AMD_EVIDENCE_2026-11.md). Paths labelled local evidence archive are relative to the restored archive root; the results and limitations below are unchanged.

All 124 benchmark cases passed independent float64 MACE accuracy checks and bitwise repeated-call checks. This completes the MI210 baseline portion of #203; Radeon profiling remains open. There is no candidate comparison or speedup claim in this archive. The standard report self-comparisons pass provenance/memory eligibility checks, which are not a before/after 3% result.

## Source and allocation

- Clean source: `2cf975bc18d08abb5593fbf14f6d00afba090704`, tree `b2770271cd52f321abe222afcd639d896bb2413a`.
- ARCHER2 job `15888420`, account `e05-pool`, exclusive node `nid200004`; GPU0 only during timing, the other three GPUs and node otherwise idle. UUID `0x6f2327d18f86aa35`, MI210/gfx90a/wave64, 64 GiB. The runtime's generic name is `AMD Radeon Graphics`; this is not a Radeon hardware result.
- ROCm 6.3.4 (HIP 60342134), GNU 14 host compiler, explicit LibSci GNU linkage, Python 3.11.7, Torch 2.9.1+rocm6.3, mace-torch 0.3.16, NumPy 2.4.4, ASE 3.29.0. Exact flags and resolved library hashes are in `provenance/`.
- `_core` SHA256: `fc2934b9003c4cd72d56d14e963a9196a17a55d78d09f9e095d0cd0156d18ac7`.
- `_hip` SHA256: `18ea56ccb79bb9ff535a6721d0330b7a8f65e9dd886a976e489e3f7b5b1bf4c1`.
- The original source and binaries were preserved separately on ARCHER2 for exact A/B replay. `main/baseline-isolation.log` verifies that frozen Python and native paths are used together, without editable-import redirection.

## Coverage and timing

The standard 116 cases cover residual, attention and NonLinear models; fp64/fp32; exact/spline; graph, e2e and ASE scopes; 8/64/512-atom structures; and homogeneous 512/8192-atom batches. Eight additional e2e cases cover ordered mixed-size batches of 648 atoms/8 systems and 6400 atoms/32 systems. The mixed harness adds only the fixture distribution to the unchanged standard benchmark worker; both harness hashes are recorded.

Every timing case uses a fresh worker, one host thread, three warmup calls and seven samples of five calls (35 measured calls). Host transfers, output allocation and device completion are included. Graph scope excludes neighbour construction; e2e and ASE include host neighbour work. Setup and first-call times are recorded separately. Timing ran with `TM_PROFILE` unset. Twelve separate 512-atom graph profiles used three warmup and 30 measured calls each; instrumentation changes timing, so profile totals must not replace unprofiled wall time.

Energies, forces and stresses are requested. The seeded NonLinear fixture uses `spline_tol=1e-10` in both baseline and any matched candidate; its ordinary `1e-7` tables do not meet this strict synthetic benchmark's output gate. Eighteen spline preflight cases reject exact-radial fallback. fp32 coefficient-rounding notices are retained; independent output tolerances are unchanged. These are synthetic models, not trained-foundation-model qualification.

Representative 512-atom graph calls:

| Model | Precision / radial | Wall ms | Atom-steps/s | Owned GPU peak MiB | Host RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| residual | fp64 / spline | 5.613 | 91212 | 20.43 | 1992.58 |
| residual | fp64 / exact | 6.152 | 83227 | 67.66 | 1992.56 |
| residual | fp32 / spline | 4.804 | 106584 | 10.98 | 1997.58 |
| residual | fp32 / exact | 5.231 | 97880 | 34.60 | 1998.38 |
| att | fp64 / spline | 7.141 | 71703 | 192.80 | 1994.77 |
| att | fp64 / exact | 8.678 | 58999 | 292.67 | 1994.58 |
| att | fp32 / spline | 5.734 | 89288 | 97.18 | 2000.77 |
| att | fp32 / exact | 6.838 | 74880 | 156.76 | 1999.21 |
| nonlinear | fp64 / spline | 6.437 | 79545 | 389.97 | 2597.93 |
| nonlinear | fp64 / exact | 7.810 | 65560 | 132.23 | 1900.27 |
| nonlinear | fp32 / spline | 5.165 | 99126 | 195.77 | 2417.78 |
| nonlinear | fp32 / exact | 5.987 | 85521 | 66.89 | 1927.17 |
Owned GPU peak is native `DeviceBuffer` allocated capacity, including setup and the cold call. It excludes hipBLAS workspace, runtime/driver allocations, pinned memory, external buffers and allocation padding. Engine breakdown categories overlap and must not be summed. RSS is fresh-worker peak before numerical validation and includes imports/setup. Device snapshots before/after timing show 0% use on all cards; these snapshots supplement the exclusive allocation, not continuous sampling of utilization. Raw samples, MAD, first-call time, all model/program hashes and per-case memory are retained.

## Evidence and reproduction

- `main/baseline.json`, `mixed/mixed-baseline.json`: complete standard comparison inputs.
- `main/baseline-config.json`, `helpers/`: original fixture/build/run/profile recipes. Paths and allocation names describe this run; adapt them explicitly for a new checkout/allocation. Keep model hashes and all compared settings matched.
- `main/acceptance-summary.json`, `main/final-baseline-verification.log`: 124 accuracy/repeat passes and comparison eligibility.
- `main/profile.log`, `main/profile-index.json`: 12 per-op profiles with measured-call markers.
- `main/rocm-smi-*.json`: device identity and idle snapshots.
- `native/`: 30 existing native HIP tests passed. `main/cpu-targets.log`/XML: 60 CPU planner/trajectory regressions passed on this build.
- `provenance/`: both native build manifests, generated HIP source hashes and the saved Slurm allocation record (`allocation.log`).

After recording a matched candidate build, compare standard and mixed reports separately using `python -m bench.suite compare baseline.json candidate.json` (the mixed reports use the same comparator). Preserve the baseline source/binary pair when rechecking noisy cases. No Radeon, cross-hardware speed comparison or complete device-memory peak is established here.
