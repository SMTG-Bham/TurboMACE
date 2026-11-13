# CPU NonLinear density-gradient determinism

On 11 November 2026, GCC 11.4 generated different contraction paths for the
NonLinear gate's density reduction when gradient overwrite was enabled or
disabled. Separating that reduction from conditional gradient stores restores
the existing bit-exact planner contract. Fusion remains enabled.

The baseline is the CPU extension from `25be9c0` (also the unchanged CPU code in
`654ec32`); the candidate contains the five-line `ops_basic.cpp` fix committed in
`0126f51`. The reports retain extension, BLAS/OpenMP, model, program and geometry
hashes, plus compiler identity and flags. Original and candidate extensions were loaded
through separate import paths, without swapping a live library.

Measurements used one pinned CPU (affinity 0) on an Intel i7-12700 under WSL2,
`TM_ISA=v3`, GCC 11.4, OpenBLAS 0.3.25, Python 3.11.5 and PyTorch 2.8.0+cpu.
Other task-owned numerical jobs were paused during timing. Each graph case used
64 atoms, ten warmups and 21 samples of 30 calls, with `spline_tol=1e-10`.
The scalar-density reduction is exercised by a seeded synthetic NonLinear model.

| Precision / radial | Baseline ms | Candidate ms | Change | Candidate atom-steps/s | Candidate peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp64 / spline | 4.760 | 4.559 | -4.22% | 14,039 | 974.97 |
| fp32 / spline | 3.296 | 3.367 | +2.14% | 19,010 | 793.94 |
| fp64 / exact | 8.327 | 8.161 | -2.00% | 7,843 | 714.42 |
| fp32 / exact | 5.730 | 5.745 | +0.27% | 11,140 | 713.95 |

All four standard comparisons pass the 3% gate. The fp32 spline change is
smaller than that run's 3.29% median absolute deviation; these data establish
the gate result, not a precise speedup or zero timing change. Peak RSS includes
the Python/export/oracle process; `summary.json` also records RSS before the
oracle. Reported workspace/arena memory is identical before and after the fix in
the fp64/fp32 spline profiles; these categories exclude persistent model and
spline-table storage.
Separate `TM_PROFILE=1` captures include per-operation timings and memory;
profiled timings are not substituted for the uninstrumented comparison.

All benchmark oracle and repeated-execution checks pass at the existing gates.
All eight v3 planner groups and NonLinear oracle/fusion cases pass (20 targeted
tests). Focused base-ISA checks pass in both precisions; v4 compiles but this CPU
does not expose AVX-512. Default fp64 outputs and energies are unchanged; saved
fp32 forces differ by at most 1.26e-6 eV/Å and strain derivatives by 1.28e-6 eV
as the reduction now uses consistent rounding. Neither the planner assertion nor oracle tolerances
were relaxed.

The full CPU selection was run against a frozen source/archive and extensions
from `0126f51`: **2629 passed, 46 skipped, no failures**, with 866 deselected.
The first invocation passed 2620 tests in 1527.21 s; nine CMake configuration
checks skipped because the isolated runner omitted the venv's `bin` directory
from `PATH`. All nine passed in a 3.59 s follow-up with the existing CMake on
`PATH`. `validation.json` combines unique cases and maps all 26 former failures
to passing results. The two pytest logs preserve both invocations.

This is Linux x86-64 validation. Python 3.11 cannot run the pinned TorchSim 0.5
dependency, which requires 3.12; no macOS/Metal run was available. GitHub Actions
still cannot start because of the account billing/spending-limit restriction.

To repeat, generate `nonlinear.model` once from
`support.helpers.make_model(**VARIANTS['nonlinear'])` with `PYTHONPATH=tests`,
`VARIANTS` from `support.model_cases`, and `torch.save`, alongside `config.json` in an
ignored working directory. Use the same checkpoint for both builds:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TM_ISA=v3 \
  taskset -c 0 python -m bench.suite run --config <work>/config.json --output baseline.json
# Rebuild and record provenance, then run the identical command as candidate.json.
python -m bench.suite compare baseline.json candidate.json
```

These are CPU-fix measurements. They make no AMD performance claim.
