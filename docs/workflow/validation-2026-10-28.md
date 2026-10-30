# Follow-up validation, 28 October 2026

This run addresses the remaining numerical and input-validation audit items against
`e50c10b`, with engine changes in `c5893d9` and `19cf3cc`. Test and documentation
follow-ups through `9722ef6` clarify the achieved guarantees. It does not qualify
every material, checkpoint or backend for production simulation.

## Changes

- FP64 CPU/CUDA spline coefficients remain double. FP32/Metal retain float
  storage. Refinement checks quarter, midpoint and three-quarter samples, and the
  reported error includes stored-coefficient rounding. Exceeding the 4096-interval
  cap or the sampled target produces a once-per-distinct-message accuracy notice.
- CPU/CUDA final energy assembly preserves double atomic offsets even with FP32
  network features. Metal host outputs also preserve double offsets; resident MPS
  outputs remain float32 with its representability limits.
- CPU/Metal engines check finite geometry and representable edge distances on
  every evaluation. CUDA `compute_graph` checks after its output transfer;
  `compute_torch(..., check_geometry=True)` requests synchronized rejection.
  The default resident CUDA path remains asynchronous and requires valid inputs.
- CUDA allocation/runtime failures invalidate the engine and require reload.
  RAII cleanup covers NVRTC programs/modules and engine construction/unwinding;
  capture cleanup prevents reuse of partially updated state. Ordinary geometric
  rejection remains recoverable.
- Qualification now includes a checkpoint bond scan, configurable longer NPT
  runs and independent paired Langevin replicas. Documentation describes current
  support and distinguishes historical results from this revision.

## Environment and provenance

Intel Core i7-14700KF; NVIDIA RTX 4080 SUPER (16 GB), driver 615.71.09; Linux x86-64.
CPU-only validation used GCC 15.3 and the `.conda/dev` environment. CUDA validation
and both benchmark matrices used `.conda/cuda`, a virtual environment layered on
the CPU Conda environment, with GCC 13.4, nvcc 12.4, architecture 89, OpenBLAS
0.3.34 and CPU ISA variants enabled. Python 3.12.16, PyTorch 2.8.0+cu126,
mace-torch 0.3.16, e3nn 0.4.4, ASE 3.29.0 and torch-sim-atomistic 0.5.0.

The baseline and candidate benchmarks use the same runtime and build settings.
Baseline `_core` SHA256:
`d420c23f75c2c4f4259680867ff3f800cbb65f0bd91b481288b9a023d52b909e`.
Candidate CUDA `_core` SHA256:
`3237da57e607c3f656fe0cf07da25f979316a1e4419272c56275b7c1b149de42`.
CPU-only `_core` SHA256:
`4aeafa569b1e28a654e0ad4feab3afbd63474934afd0479da57f63a29ac4846e`.
Full build manifests, environment snapshots and runtime hashes are retained in
`build/followup-validation/` and `build/provenance/`.

The local CUDA toolkit and PyTorch wheel bundle different CUDA runtime versions.
The reported runs imported PyTorch before the native extension.
Importing TurboMACE first and then PyTorch in this mixed environment can instead
load the older system runtime and fail with an unresolved
`cudaGetDriverEntryPointByVersion` symbol. This environment does not qualify
arbitrary import order; use matching toolkit/wheel runtimes for deployment.

## Test results

| Run | Passed | Skipped |
|---|---:|---:|
| Full CPU suite, automatic ISA (v4) | 651 | 322 |
| Full CPU suite, `TM_ISA=base` | 651 | 322 |
| Full CPU suite, `TM_ISA=v3` | 651 | 322 |
| Full CUDA-environment suite | 885 | 88 |
| CUDA tests, `TM_JIT=0 TM_GRAPH=0`, fresh process | 39 | 0 |
| Extended dynamics | 2 | 0 |
| Checkpoint spline qualification with fallback rejection | 2 | 0 |
| Warning-contract and stored-error regressions | 14 | 4 |

These runs overlap and must not be summed as unique tests. Full suites include
the slow qualification tests and a cached real checkpoint. CPU skips are
unavailable CUDA/Metal/MPS paths. GPU skips are 87 Metal/MPS cases and one
optional `alchemiops` comparison. No Metal build or runtime test was possible on
this Linux host.

CUDA `compute-sanitizer` racecheck passed generic FP32/FP64 correlation-4 and
FP64 attention cases (3 tests, zero hazards/errors/warnings). Memcheck passed 8
geometry/offset cases with JIT and graph capture enabled (zero errors). These
are small workloads, not exhaustive sanitizer coverage. Both FP32/FP64 injected
allocation-failure tests passed in the full suite.

The initial GPU suite had one obsolete blanket-silence expectation: an ordinary
FP32 model reported sampled stored error 1.07e-7 against target 1e-7. The silence
test now chooses an achievable target and verifies the achieved error, while the
separate rounding-floor tests require an accuracy notice. Production tolerance
and physical-output acceptance thresholds are unchanged.

Three strict synthetic spline cases initially exceeded the production 512 MiB
per-radial-operation coefficient-table budget after adopting double coefficients.
This budget excludes other operations, host/device copies and workspaces; it is
not a whole-engine or peak-memory limit. Strict parity tests now explicitly
allow 1536 MiB and reject exact-radial fallback. Their measured table sizes at
`spline_tol=1e-10` are approximately 803, 1224 and 741 MiB; at default `1e-7`,
they are approximately 79, 137 and 77 MiB. The production budget remains 512 MiB.

## Numerical evidence

The analytic radial fixture uses target 1e-12. Double coefficients give sampled
stored error 9.9892e-13 and normalized adjacent-knot value/derivative differences
2.0145e-16; runtime evaluations at neighboring representable radii differ by
8.0579e-16. Float coefficients give stored error 5.4058e-8 and knot jumps of
1.0380e-7 in value and 9.4438e-8 in derivative. These are fixture-specific radial
measurements, not physical force bounds.

The synthetic finite-difference force sweep reaches 2.8801e-10 eV/Angstrom for
splines at displacement 1e-5 Angstrom, versus 2.8751e-10 for exact radial mode.

Cached MACE-MP-0 medium checkpoint SHA256:
`01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845`.
On rattled silicon, default-tolerance spline errors are 5.3217e-10 eV/atom and
1.0832e-7 eV/Angstrom. On the 67-distance silicon dimer scan, matched baseline to
candidate errors improve from 4.3236e-8 to 9.3026e-10 eV/atom and from 2.9257e-6
to 3.6527e-7 eV/Angstrom. Source and spline cutoff differences are recorded
separately, avoiding an assumption that every source model is smooth.

CPU qualification records 230 acceptance checks and 141 ungated observations.
Default `spline_tol` is not a universal physical error guarantee: the synthetic
Agnesi/ZBL case still has 1.2376e-4 eV/Angstrom force error at the default target.
Model-specific output validation remains necessary.

For the synthetic CPU Berendsen NPT fixture, all 2000 configurational-pressure
samples (excluding kinetic stress), final positions and cell agree exactly with
rebuilding the list each call. The skin list rebuilt 87
times versus 4001 fresh-list builds. Eight independent paired Langevin replicas
for CPU FP64 TurboMACE spline (`spline_tol=1e-10`) and CPU mace-torch ran 1000 steps
each, discarded the first 250, and passed comparisons
of mean, 10th and 90th percentiles of temperature and potential energy. Mean
differences were 3.81e-6 K and 8.67e-10 eV/atom. Uncertainty uses independent
replica summaries, not individual correlated timesteps. These tests establish
backend/list agreement for the fixture, not canonical sampling or material-wide
thermodynamic convergence.

## Performance and memory

All 23 CPU and 17 CUDA cases pass execution and their declared accuracy checks.
The original and candidate reports have matching model, fixture, runner and
build/runtime provenance. Both were recorded from clean source trees.

| Matrix | Accuracy/execution | Cases over the 3% slowdown gate | Median paired wall-time change |
|---|---:|---:|---:|
| CPU (23 FP64 cases) | 23/23 | 8/23 | +0.86% |
| CUDA (12 FP64, 5 FP32 cases) | 17/17 | 4/17 | -6.62% |
| CUDA FP64 subset | 12/12 | 1/12 | -7.59% |
| CUDA FP32 subset | 5/5 | 3/5 | +5.50% |

These aggregate ratios are unweighted medians across different workloads, not
an overall application speedup. Both official 3% comparisons return **fail**.
All per-case measurements and flagged cases are in the companion JSON.

Representative 1000-atom graph workloads (baseline to candidate):

| Workload | Median ms/step | Atom-steps/s | Peak process RSS, MiB |
|---|---:|---:|---:|
| CPU FP64 | 57.135 -> 59.162 | 17,502 -> 16,903 | 1476.74 -> 1460.80 |
| CUDA FP64 | 4.273 -> 3.961 | 234,053 -> 252,466 | 1733.89 -> 1743.61 |
| CUDA FP32 | 0.752 -> 0.793 | 1,330,404 -> 1,261,065 | 1799.06 -> 1806.27 |

Process RSS is the worker lifetime peak, including imports, setup and the MACE
accuracy oracle. It is not just engine workspace. CUDA device-used snapshots
include the desktop and other processes: for those two GPU cases they changed
from 1623.12 to 1719.31 MiB (FP64) and 1607.88 to 1692.38 MiB (FP32). Torch's
allocator peak was 0.74 MiB allocated / 2 MiB reserved in both runs, but excludes
native `cudaMalloc` workspace. **Native GPU peak allocation was not measured.**

The additional stored-table diagnostics cost preparation time. Median paired
CPU first-call time is 2.44 times the baseline; the 1000-atom CPU case changes
from 64.4 to 97.1 ms. First-call observations are single samples, separate from
the repeated warm timings. FP64 coefficient bytes double at a fixed grid size;
other allocations and changed interval counts affect actual process memory.

Warm per-operation profiles, five calls after discarding the first, give totals
of 10.751 -> 10.444 ms (CPU FP64), 7.535 -> 8.021 ms (CPU FP32), 2.428 -> 2.196 ms
(CUDA FP64), and 0.651 -> 0.642 ms (CUDA FP32). CPU FP32's largest observed
increase is backward convolution, +0.381 ms. CUDA profile totals are device-event
sums with graph replay disabled; they are not complete-call benchmark timings.
CPU profile totals also omit geometry, final force/virial assembly and other
unprofiled work.

The changes retain double coefficients, double final energy assembly and input
checks because their correctness benefits take priority over speed. The higher
preparation cost is accepted to report stored-table errors accurately. This
justifies keeping the fixes; it does not establish the cause or acceptability of
every measured slowdown. The unchanged Vesin neighbor workload alone varied by
+59.2%, and unrelated CPU work plus 7-12% desktop GPU utilization were present.
These runs do not establish a controlled performance gate. Repeat alternating
baseline/candidate measurements on an otherwise idle host, especially CPU FP32
and the larger CUDA FP32 and attention workloads, before performance sign-off.


## Remaining qualification

- Build and run the changed Metal host/MPS paths on Apple hardware; they were
  source-reviewed only here. The Linux suite skips Metal/MPS.
- Qualify FP32/Metal knot roundoff and cubic-Hermite non-C2 behavior with phonon
  displacement sweeps, additional real checkpoints and material-specific runs.
- Extend pressure-bias and ensemble tests to longer trajectories and physical
  observables, measuring effective samples per second.
- Obtain controlled performance measurements on an otherwise idle host; qualify
  larger systems, many-element table budgets, extreme-size arithmetic and
  multi-GPU behavior.
- Transactional recovery after allocation failure is not implemented: reload
  the engine. The asynchronous CUDA tensor API still requires valid geometry
  unless the checked option is selected.

Raw JSON/XML/log artifacts remain under `build/followup-validation/` (git-ignored).
`collect_validation.py` preserves separate overlapping suite counts and historical
failed runs; `summarize_bench.py` uses the repository comparator and reports
per-case timing, throughput and measured memory without merging incompatible cases.

## Reproduction

Use the recorded CPU and CUDA environments and build manifests. The full test
command was `python -m pytest -q -W ignore tests/`, with `OMP_NUM_THREADS=2`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `TM_QUAL_DIR` set per run, and
`TM_QUAL_CHECKPOINT` pointing to the cached checkpoint above. CPU ISA reruns set
`TM_ISA=base` or `TM_ISA=v3`. Extended dynamics set `TM_QUAL_NPT_STEPS=2000`,
`TM_QUAL_ENSEMBLE_REPLICAS=8` and `TM_QUAL_ENSEMBLE_STEPS=1000`.

Benchmark both matrices with the CUDA-enabled environment, using
`python -m bench.suite run --config bench/configs/cpu.json --output cpu.json --require-all`
and the corresponding `cuda.json` config. Unset `TM_PROFILE`, `TM_DEBUG`,
`TM_JIT`, `TM_GRAPH` and `TM_ISA`; set the three thread variables above to 1.
Compare matching reports with `python -m bench.suite compare baseline.json candidate.json --threshold .03`.

Download the {download}`committed measurement summary <validation-2026-10-28.json>`.
