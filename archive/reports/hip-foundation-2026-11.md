# HIP foundation-model investigation, 11 November 2026 (#202)

Raw logs, dumps, historical runner copies and full indices are preserved in the verified ignored local archive, not in this source tree. See [checksums, restoration and reproduction](../../bench/baselines/AMD_EVIDENCE_2026-11.md). Paths labelled local evidence archive are relative to the restored archive root; the results and limitations below are unchanged.

**#202 remains open.** MACE-OFF23 small passes the selected strict qualification cases. MACE-MP-0 medium and MACE-OMAT-0 medium fail existing accuracy limits in spline and/or fp32 modes. Their fp64 exact runs pass. No numerical implementation or acceptance tolerance was changed for this investigation, and this is not a full foundation-model qualification or a performance result.

## Scope and provenance

Three native HIP runs on ARCHER2 MI210 (gfx90a, wave64, ROCm 6.3.4), allocation 15888420, evaluated one checkpoint/head each, both feature precisions and both radial modes. Each mode covers five geometries with energy, forces and per-atom energies; stress is required on fully periodic cells. MP-0/OMAT use strained SrTiO3 (135 atoms), rutile (72), a nonperiodic cluster (40), a short triclinic cell (5), and isolated oxygen. OFF23 uses water (192), periodic/nonperiodic organics, short triclinic water, and isolated oxygen. This covers only the recorded elements/geometries, not every supported species or checkpoint.

The source was the recorded candidate-v2 working tree based on main `2cf975bc18d08abb5593fbf14f6d00afba090704`; it was not a clean commit. All three reports identify source-manifest SHA256 `308d5e85b86d091e03e950e434da299321dac6450cc13d936ea65ea33dab3ae8` and HIP extension SHA256 `e2dffec5e3b469dd593dd35f4de501c462a3deb54604f62ed0414eee4b954b68`. Their per-file source hashes, package/environment records, geometry/program hashes, checkpoint provenance, notices and command lines are retained verbatim. The CPU extension remained `fc2934b9003c4cd72d56d14e963a9196a17a55d78d09f9e095d0cd0156d18ac7`.

| Checkpoint | SHA256 | Passing geometry/mode cases |
| --- | --- | ---: |
| MACE-MP-0 medium | `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` | 13/20 |
| MACE-OMAT-0 medium | `d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a` | 13/20 |
| MACE-OFF23 small | `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` | 20/20 |

All 60 geometry/mode cases retain bitwise repeated-call and workspace-release equality. All six fp64 finite-difference sweeps pass their existing force/stress gates. fp32 finite differences are recorded diagnostics only; their independent float64-oracle gates remain mandatory. These correctness runs were concurrent across separate GPUs; they do not establish the otherwise-idle 3% timing gate.

## Unchanged strict failures

The runner uses absolute errors against the independent CPU float64 public MACE model API. Energy is divided by atom count; force, stress and per-atom energy are maximum component errors. Spline runs request `spline_tol=1e-7` and reject exact-radial fallback. The fp64 spline and fp32 limits exactly match `REAL_TOL` in [the trained-model parity tests](../../tests/parity/test_parity_mace_torch.py) and [the accuracy contract](../../docs/accuracy.md):

| Mode | E (eV/atom) | F (eV/angstrom) | S (eV/angstrom^3) | NE (eV) |
| --- | ---: | ---: | ---: | ---: |
| fp64 exact | 1e-10 | 1e-9 | 1e-10 | 5e-9 |
| fp64 spline | 5e-10 | 1e-6 | 1e-8 | 5e-9 |
| fp32 exact/spline | 5e-7 | 1e-5 | 5e-8 | 1e-5 |

Only quantities exceeding their limit are listed below; full errors remain in the raw reports. Every failure is retained, including the added short-cell/isolated-atom coverage.

| Model | Mode | Geometry | Error > limit |
| --- | --- | --- | --- |
| mp0 | fp64/spline | strained_SrTiO3_135 | NE 5.132005E-009 > 5.0E-009 |
| mp0 | fp64/spline | short_triclinic | S 1.757086E-008 > 1.0E-008 |
| mp0 | fp32/exact | rutile_72 | S 7.865338E-008 > 5.0E-008 |
| mp0 | fp32/exact | isolated_oxygen | E 8.194413E-007 > 5.0E-007 |
| mp0 | fp32/spline | rutile_72 | S 7.158721E-008 > 5.0E-008 |
| mp0 | fp32/spline | short_triclinic | S 7.097040E-008 > 5.0E-008 |
| mp0 | fp32/spline | isolated_oxygen | E 8.194413E-007 > 5.0E-007 |
| omat | fp64/spline | strained_SrTiO3_135 | E 7.762049E-010 > 5.0E-010 |
| omat | fp64/spline | rutile_72 | E 1.144140E-009 > 5.0E-010 |
| omat | fp64/spline | short_triclinic | E 7.355325E-010 > 5.0E-010 |
| omat | fp32/exact | strained_SrTiO3_135 | S 6.715177E-008 > 5.0E-008 |
| omat | fp32/exact | rutile_72 | S 9.292346E-008 > 5.0E-008 |
| omat | fp32/exact | short_triclinic | E 5.110283E-007 > 5.0E-007; S 1.747475E-007 > 5.0E-008 |
| omat | fp32/spline | rutile_72 | S 8.783704E-008 > 5.0E-008 |

The OMAT three larger structures reproduce the existing trained-model test fixtures exactly. The older test evaluates them together, whereas this runner checks each structure separately, exposing a different fp32 GEMM/summation shape. Short-cell and isolated-oxygen checks extend the old trained-model coverage. Neither distinction justifies changing the accuracy limits or deleting failing cases.

## Frozen-main and CPU diagnosis

Five representative failures were repeated with the preserved main source and native binaries from `2cf975b`. The baseline HIP extension was `18ea56ccb79bb9ff535a6721d0330b7a8f65e9dd886a976e489e3f7b5b1bf4c1`; its source/import paths are recorded in the diagnostic JSON. **Every recorded E/F/S/NE error scalar is exactly identical to candidate v2 for these five cases.** The candidate reports store error maxima, not full output arrays, so this establishes matching recorded errors rather than cross-build bit identity of all outputs. It is evidence that these selected discrepancies predate the current batching/displacement work; it does not prove this for every untested failure or qualify the whole change.

| Selected case/quantity | Main HIP and candidate v2 | CPU | Limit |
| --- | ---: | ---: | ---: |
| MP-0 fp32 exact, isolated O, E | 8.194413e-7 | 4.359908e-7 | 5e-7 |
| MP-0 fp32 exact, rutile, S | 7.865338e-8 | 1.089004e-7 | 5e-8 |
| MP-0 fp64 spline, short cell, S | 1.757086e-8 | 1.757086e-8 | 1e-8 |
| OMAT fp64 spline, rutile, E | 1.144140e-9 | 1.144141e-9 | 5e-10 |
| OMAT fp32 exact, short cell, S | 1.747475e-7 | 5.661925e-8 | 5e-8 |

CPU reproduces four of these five selected failures; isolated-O energy passes on CPU. CPU diagnosis used the same native CPU extension as the baseline, but the candidate Python checkout, and covered only these five cases. It is not a full CPU test-suite or CPU foundation-model pass. OMAT short-cell fp32 energy also fails on HIP (5.110283e-7) while passing on CPU (3.634798e-7). Sharing some errors with CPU does not excuse the larger HIP fp32 errors.

## Next checks without weakening acceptance

1. Repeat the failing fp64 spline cases at `spline_tol=1e-8` and `1e-10`, with enough explicit spline memory budget to keep tables active. Record table size, stored error, notices, E/F/S/NE and CPU/HIP results against the same oracle and unchanged limits. Exact fp64 is the rounding-floor control. Improvement would identify interpolation error and qualify only the explicitly tighter setting; it would not turn the recorded default-setting failures into passes.
2. For fp32 exact, preserve fixed model/geometry/graph hashes and compare individual versus original three-structure batching, canonical versus permuted edge order, CPU versus native HIP, and frozen main versus candidate. Record complete output arrays/hashes alongside oracle errors so equal maxima cannot mask changed components. Use repeated calls to distinguish deterministic accumulation differences from instability.
3. Run the public MACE model in float32 as an additional diagnostic, retaining float64 MACE as the acceptance oracle. Compare the isolated-O forward/readout path first; it has no edges, so radial interpolation, neighbour ordering and virial reduction cannot explain its energy discrepancy. For stress, the native virial products/reduction already use double; investigate upstream fp32 feature/gradient accumulation and hipBLAS shape effects before changing final reductions.

No production numerical fix is proposed until these checks locate the cause. #202 stays open. Other features may be evaluated independently with their strict oracle/path checks and controlled before/after performance gate; these investigation results must not be cited as a general accuracy pass.

## Evidence and reproduction

Raw files are byte-for-byte copies, with no checkpoint/model binaries included:

- MP-0 qualification (`bench/baselines/hip-foundation-2026-11/mp0.json`, local evidence archive), OMAT qualification (`bench/baselines/hip-foundation-2026-11/omat.json`, local evidence archive), OFF23-small qualification (`bench/baselines/hip-foundation-2026-11/off23-small.json`, local evidence archive).
- Five frozen-main HIP diagnostics (`bench/baselines/hip-foundation-2026-11/targeted-main-hip.json`, local evidence archive), five CPU diagnostics (`bench/baselines/hip-foundation-2026-11/targeted-cpu.json`, local evidence archive).
- [Qualification runner](../../scripts/hip/qualify_foundation.py), [host contract tests](../../tests/backends/hip/test_foundation_runner.py), [controlled baseline source/build provenance](../../bench/baselines/hip-mi210-controlled-2026-11/REPORT.md).

Reproduce each full model run on a native HIP device with `python scripts/hip/qualify_foundation.py --checkpoint /path/to/checkpoint --checkpoint-sha256 <hash-above> --device hip:0 --output <new-directory>`. The output directory must not exist. A failing accuracy case produces a failing report and nonzero exit; missing native hardware/dependencies cannot become a passing skip. Downloading model weights is separate from the offline qualification run.
