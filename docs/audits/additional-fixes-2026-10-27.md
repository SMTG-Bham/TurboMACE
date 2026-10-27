**Additional TurboMACE fixes and validation — 27 October 2026**

Seven small correctness fixes are committed separately on `ls_dev`. The complete
suite passes **445 tests with no skips** in the host CUDA environment. The CPU-only
environment passes **370 tests with 75 CUDA-dependent skips**. Both standard
benchmark matrices pass execution and accuracy checks: **22 CPU and 15 CUDA cases**.
The historical timing comparison does not pass the 3% gate; details below separate
that result from numerical correctness.

This follows the [earlier fixes](fixes-2026-10-27.md) and
[literature audit](turbomace-literature-followup-2026-10-27.md). No competitor
implementation source was inspected. MACE was used through its public oracle API.

| Commit | Fix | Regression coverage |
|---|---|---|
| `9afb11e` | Reject invalid model options and tensor metadata before passing raw pointers to native evaluation | Device, dtype, layout, contiguity, shapes and host count limits; valid CPU and real GPU calls |
| `40d0719` | Preserve logical tensor storage and explicit CUDA device semantics | Lazy negative/conjugate views, device canonicalization and tensor-valued system counts rejected without reading GPU scalars |
| `effe65c` | Keep device-buffer capacity consistent after failed growth; check allocation byte overflow | Deterministic fake-CUDA allocator failure followed by a smaller retry, free-before-allocate ordering, growth, moves, cleanup and overflow |
| `8c665fd` | Validate spline options, invalidate prepared CPU tables when options change and reset aggregate error on preparation | Invalid tolerance/budget values, exact/spline transitions, fresh-model parity and refreshed error on CPU and both CUDA precisions |
| `1a3a3f5` | Validate geometry and arithmetic bounds in native neighbor construction | Invalid cutoff/cell/positions, exact collisions including periodic images, tiny positive separations, translated positions, empty inputs and conversion bounds |
| `8f7b494` | Validate native CPU input/output buffer shapes and retain optional output-array owners during evaluation | Malformed buffers rejected before pointer access; optional outputs remain supported |
| `6c7568b` | Validate graph indices before changing graph metadata or permutations | Species, system and edge bounds, cross-system edges; an invalid rebuild followed by reuse of the previous valid graph on CPU and both CUDA precisions |

The spline-option defect was reproduced before the fix: switching a prepared CPU
engine to exact radial evaluation continued using the old spline tables. The
fixture differed from a fresh exact engine by approximately 1.77e-6 eV/Å in force,
and the old reported radial error persisted. Preparation now follows the new
options, and invalid options fail before modifying them.

The allocation fix retains free-before-allocate behavior to avoid requiring both
old and new large allocations simultaneously. If allocation fails, the buffer is
empty with zero capacity; a subsequent smaller request allocates storage instead
of mistaking a null pointer for sufficient capacity. Byte-size overflow is rejected
before releasing a valid existing allocation. This is a buffer invariant, not a
claim of transactional recovery for an entire engine call.

Native neighbor construction rejects exact zero displacement using the original
positions and returned periodic shift. Checking equality only after wrapping can
falsely identify distinct, translated positions as colliding because of rounding;
the regression includes that case. No epsilon-based distance regularization was
introduced. Nonzero periodic self-images and zero nonperiodic cells remain valid.

**Validation and build provenance**

All results below use code revision
`6c7568b96855079cce3b0659d1b323180a06f148`. Both benchmark reports record a clean
working tree. Subsequent edits only record these results in documentation.

| Check | Result | Evidence under `build/additional-fixes-validation/` |
|---|---|---|
| Focused CPU native regressions | 111 passed, 36 deselected; 3.10 s | `focused-cpu.log`, `.xml` |
| Focused CUDA graph/spline regressions | 36 passed, 20 deselected; 18.28 s | `focused-cuda.log`, `.xml` |
| Full CPU environment suite | **370 passed, 75 skipped; 42.82 s** | `full-cpu.log`, `.xml` |
| Full host GPU environment suite | **445 passed, zero skips; 144.10 s** | `full-cuda.log`, `.xml` |
| CPU benchmark matrix | **22/22 passed execution and accuracy** | `bench-cpu.log` |
| CUDA benchmark matrix | **15/15 passed execution and accuracy** | `bench-cuda.log` |

The full suite includes the prior fresh-process generic-kernel regression. No
kernel arithmetic or synchronization changed in this batch; the earlier dedicated
racecheck results are preserved in the previous record and were not rerun here.

The CPU build uses Python 3.12.16, PyTorch 2.8.0+cpu, GCC 15.3.0 and OpenBLAS in
`.conda/dev`. The `.conda/cuda` venv inherits other dependencies and overrides
PyTorch with 2.8.0+cu126 and the native extension with a CUDA build. Host GPU tests
ran outside the sandbox on an RTX 4080 SUPER, compute capability 8.9, driver
615.71.09; compilation used CUDA 12.4.131 and GCC 13.4.0 for architecture 89.
MACE is 0.3.16 and TorchSim is 0.5.0.

The environment snapshot is `build/additional-fixes-validation/environment.json`;
build logs are `build-cpu.log` and `build-cuda.log` in that directory. Extension
SHA-256 values, with corresponding manifests under `build/provenance/`, are:

- CPU: `8e92f99a2d30d1151f60b44d0ac2172fb50a41366854ef986bd80a20ade28354`
- CUDA: `6e4246f7178a5b130d92e3cedfc4966452044da91f7ed3fdbe8b4c07334a799b`

Full test and benchmark commands, from the repository root:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/turbomace-mpl
env -u TM_PROFILE -u TM_GRAPH -u TM_JIT -u TM_DEBUG \
  .conda/dev/bin/python -m pytest -q -W ignore tests/ \
  --junitxml=build/additional-fixes-validation/full-cpu.xml
env -u TM_PROFILE -u TM_GRAPH -u TM_JIT -u TM_DEBUG \
  .conda/cuda/bin/python -m pytest -q -W ignore tests/ \
  --junitxml=build/additional-fixes-validation/full-cuda.xml
env -u TM_PROFILE -u TM_GRAPH -u TM_JIT -u TM_DEBUG OMP_NUM_THREADS=1 \
  .conda/dev/bin/python -m bench.suite run --config bench/configs/cpu.json \
  --output bench/results/additional-fixes-cpu.json --require-all
env -u TM_PROFILE -u TM_GRAPH -u TM_JIT -u TM_DEBUG OMP_NUM_THREADS=1 \
  .conda/cuda/bin/python -m bench.suite run --config bench/configs/cuda.json \
  --output bench/results/additional-fixes-cuda.json --require-all
```

**Timing observations and limitations**

Selected observations below are from the complete JSON reports in `bench/results/`.
Graph cases time fixed-state inference with output allocation and cached graph
metadata; the rebuild row reconstructs metadata each call. End-to-end includes
neighbors and host transfers. Neighbor throughput counts neighbor construction,
not model evaluations. These are synthetic workloads, not MD trajectories.

| Case | Median (ms) | MAD (ms) | Atom evaluations/s | Peak RSS before oracle (MiB) | Peak RSS including oracle (MiB) |
|---|---:|---:|---:|---:|---:|
| graph-64-spline | 3.882 | 0.013 | 16,488 | 576.06 | 595.73 |
| graph-512-spline | 32.170 | 0.235 | 15,916 | 576.99 | 861.93 |
| graph-64-rebuild | 3.950 | 0.011 | 16,203 | 577.23 | 600.87 |
| native-neighbors-512 | 1.494 | 0.003 | 342,716 | 577.39 | 582.42 |
| cuda-64-fp64 | 1.223 | 0.096 | 52,315 | 1128.31 | 1149.41 |
| cuda-512-fp64 | 2.534 | 0.085 | 202,058 | 1131.35 | 1470.68 |
| cuda-64-fp32 | 0.439 | 0.012 | 145,786 | 1174.50 | 1255.25 |
| cuda-512-fp32 | 0.620 | 0.003 | 825,626 | 1139.07 | 1535.23 |
| cuda-e2e-64 | 1.533 | 0.012 | 41,741 | 1128.00 | 1149.14 |

RSS includes imports and model setup, not solely engine workspace. CUDA reports
also retain device-wide snapshots and Torch allocator peaks; snapshots include
other processes and are not peaks, while Torch counters exclude native CUDA
allocations. Neither is a native GPU-workspace peak measurement.

The standard comparison against the historical `cpu.json` and
`audit-fixes-cuda.json` reports flags **2/22 CPU and 9/15 CUDA cases** above 3%.
CPU end-to-end and batch-of-four cases rose approximately 4.9% and 3.1%; flagged
CUDA cases rose approximately 5.4–21.2%. Full comparison outputs are retained as
`additional-fixes-cpu-comparison.json` and `additional-fixes-cuda-comparison.json`.
These are timing-gate failures, not accuracy failures, and are not counted as
passing performance checks.

The runs used a shared, uncontrolled host; part of the CPU benchmark run overlapped
the GPU test suite. Thus these comparisons cannot attribute the changes to this
patch. They also do not establish an absence of regression. Correctness justifies
the input and allocation guards: malformed inputs previously risked invalid memory
access or stale graph/table state. A controlled before/after native build comparison
remains required before claiming the repository's 3% performance bound.

To isolate the Python tensor checks, a separate experiment loaded the old wrapper
from `da4cdbe` and the current wrapper against the **same rebuilt native extension**.
Both used resident tensors for the same 64-atom fixture. Twenty blocks per wrapper,
30 calls per block, used repeated old/new/new/old ordering with synchronization at
each block boundary after warmup. One output dictionary from each wrapper was
compared after warmup; all corresponding tensors were bitwise equal. Timed outputs
were not individually compared.

| Precision | Old wrapper median (ms) | Checked wrapper median (ms) | Change |
|---|---:|---:|---:|
| FP64 | 2.1578 | 2.1530 | −0.22% |
| FP32 | 0.5081 | 0.5086 | +0.10% |

This experiment found no material wrapper cost in that fixture. It does not measure
native changes, prove zero overhead or resolve the historical matrix differences.
The script, raw samples and output are retained as `compare_tensor_checks.py`,
`tensor-check-timings.json` and `tensor-check-timings.log` in the validation
directory. Raw build, test and benchmark artifacts are Git-ignored local evidence.

**Remaining work, in practical order**

1. Measure error and continuity of the actual stored spline coefficients. The
   option fix does not address E16: `spline_error` still estimates sampled radial
   interpolation error before coefficient quantization, not achieved stored-table
   error or an energy/force bound. Interval-cap behavior also needs qualification.
2. Extend geometry rejection to externally supplied graphs and GPU-resident paths
   without introducing per-step host synchronization. The E17 fix covers the native
   neighbor route, including the default ASE route; direct `compute_graph`,
   `compute_torch` and external TorchSim neighbor backends are not fully covered.
   Positive but extremely small distances can still underflow downstream.
3. Make engine-level allocation failure transactional, including partial uploads,
   cached graph state and captured graphs. Audit constructor cleanup and NVRTC
   module lifetime. The device-buffer fix alone does not prove whole-engine OOM
   recovery, and arithmetic can still overflow at callers before `ensure`.
4. Qualify FP32 total energies with large atomic offsets separately from interaction
   energies, forces and virials, then pursue the algebraic performance experiments
   in the literature audit with controlled timing and independent accuracy checks.

Graph indices are validated when metadata is rebuilt. Callers must still advance
the graph version when topology/species/system mappings change. The low-level CUDA
pointer API remains a trusted interface. Partial-PBC native cells retain the
existing full-invertibility requirement, and very large valid image enumerations
still need resource-admission limits.
