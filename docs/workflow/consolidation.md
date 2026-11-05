# Repository consolidation, November 2026

This records the implementation of the repository-wide duplication audit, starting
from `ece629b3713adbe29ee2b95816539a484f2adc5a`. The objective is one maintained
implementation per coherent responsibility, while preserving independent
scientific references and backend-specific algorithms.

The audit covered first-party Python and native sources, LAMMPS integration,
utilities, scripts (including hand-written validation scripts under `build/`),
build glue, hand-written generators, benchmarks and test helpers. No known
first-party source area remains uninspected. Generated source/data, build outputs,
installed environments, unmodified vendored code and external library
implementations were excluded. In particular,
the clean-room restrictions exclude symmetrix, torch-sim, cuEquivariance and
openEquivariance internals. The qualification limits below concern execution on
unavailable hardware or dependencies, separately from source inspection.

## Changes

| Responsibility | Canonical code and changed callers | Preserved distinctions |
|---|---|---|
| Isolated Python/native test execution | `tests/process_helpers.py`; native smoke tests and fresh-process feature-switch tests | Environment inheritance/removal, timeouts, compiler options, failure output and per-process switches |
| Cell geometry, bounds and velocity sampling | `_VariableCell.geometry`, `dd.grid._bounds`, `md.integrators.maxwell_boltzmann` | Domain rank/cut conventions; minima hopping still rescales to its requested kinetic energy |
| Legacy distributed MD integration | `MDStepper` and `_DomainState` in `dd.driver.md` | Legacy initial-only COM removal, 3N logged temperature, absolute-step noise keys, migration and checkpoint cadence |
| Inverse BFGS update | `relax.optimizers._bfgs_update`; BFGS and BFGSLineSearch | Curvature acceptance and initial Hessian scaling remain caller policy |
| MD/relaxation graph ownership | `_driver_graph.py` | Fixed-cell cached vectors versus moving-cell images; native ownership, versioning and OOM retry boundaries |
| Memory estimates and OOM recognition | `_memory.py`; model, neighbors, MD and relaxation | Exception identity/causes and caller-specific messages; no mandatory torch import for the CPU core |
| Scalar conversion | `_validation.as_float`; constraints, MD components, optimizers and search | Boolean, integer, positive/nonnegative and bound rules remain local |
| Distributed cell math | `ExpCell._cell_forces` and `_project_step`, existing deformation methods | NumPy volume, rank-local matrix multiply, original host `math.exp` boundary test and rollback |
| CUDA Python bindings | `bind_cuda_engine<Engine>` | Both precisions, defaults, properties, GIL boundaries and halo callbacks |
| Program lowering and nonlinear-gate fusion | `tmace_reader.cpp::lower_parsed`, shared by `lower`, `lower_borrowed` and `read`, plus `tmace::fuse_nl_gate`; Python, native file reader and all engine bindings | Ordered value IDs, aliases, lazy tensor conversion, tensor integer precision, explicit fusion policy, callable/subclass protocols and exception identity |
| LAMMPS CUDA storage | Existing `DeviceBuffer<char>` | Grow-only allocation and minimum nonzero allocation; pinned storage stays separate |
| EdgeMLP reverse pass | CPU and CUDA shared backward-tail methods | Lean versus legacy inputs/scratch, pair features, cutoff arithmetic and operation order |
| Sparse convolution table packing | `cpp/src/conv_schedule.hpp` consumes the existing host instruction schedule | Backend uploads, offset widths and coefficient precision |
| Arena placement | `cpp/src/arena_plan.hpp` | Inclusive lifetimes, stable logical-size ordering and CPU padding after ordering |
| Halo scheduling | `cpp/src/halo_schedule.hpp` | Backend transport/layout, enablement and reverse exchange remain local |
| Present-element metadata | `cpp/src/graph_metadata.hpp`; CPU and CUDA engines | Requested absent elements, ghost indices, duplicate handling and cache invalidation |
| CUDA runtime compilation | `cuda_compile.hpp`; convolution, readout and Symcon specializations | Compiler options, diagnostic labels, concurrent compilation and transactional module loading |
| CUDA spline/weight ABI and angular contraction | `cuda_math.cuh` for native and embedded NVRTC source; `cuda_engine.cu::add_angular_dvec` | Both precisions, index widths, exact structure layout and arithmetic order; radial accumulation and kernel addressing stay local |
| Dispersion adapters | `bridge_common.hpp` and templated binding helpers | D3 multiplication versus D4 division order, charges, partial-PBC restrictions, host EEQ policy and CUDA streams |
| D3/D4 evaluation lifecycle | CUDA `context_lifecycle.cuh` and host-local `evaluate_host_context` | Scientific pipelines and result types stay separate; host catch-all invalidation remains distinct from CUDA stream ordering and poisoning |
| Metal spline arithmetic source | `spline_msl.inc`; generic and specialized shader sources | Emitted shader strings are byte-identical; kernel bodies stay independent |
| Architecture/dispersion/halo fixtures | Existing `variant_cases`, `dispersion_helpers.py`, `halo_helpers.py` | Independent copies and engine caches; pinned test units remain independent of production |
| MACE oracle setup | `tests.helpers.mace_batch` | Reference evaluation, precision, result extraction and tolerances remain separate |
| LJ test setup and graph reduction | `tests/relax_helpers.py` | Distinct pair potentials, analytic NumPy oracle, COM/temperature policies and failure injection |
| Synthetic model/bulk fixtures | Lazy `turbomace._testing` helpers; tests and benchmark suite | Factory version, seeds, RNG order, optional dependencies and caller dtype policy |
| Benchmark execution | `bench.plan.common`; common ASE calls, event samples, worker lifetime, memory/provenance and append helpers | Adaptive/fixed warmups and sampling, measured outputs versus fidelity outputs, error schemas |
| MD benchmark translation | `bench.md_common` | Velocity initialization, Stationary policy, timing boundaries and result collection stay local |
| Benchmark report ingestion | `bench.plan.records` | Strict/blank-line policies, file filtering, append order and selection keys |
| Cluster checkpoint fetching | `scripts/cluster/fetch_model.sh` | Existing-file reuse and nonfatal fetch failures |
| Dispersion data parsing | `datagen_common.parse_r4r2` and `parse_covalent_radii` | Pinned source checks and exact upstream arithmetic order; binary formats and other D3/D4 rules remain separate |

The production, utility and benchmark changes remove 201 net lines while
replacing independent implementations across these responsibilities. Regression
tests and frozen scientific expectations add code; total repository line count
increases. The maintenance benefit comes from removing parallel implementations,
not from compressing the remaining code or deleting independent validation.

Unused `interval_coefs`, the uncalled standalone COM/kinetic-tensor helpers, and
the redundant fp32 residual test were removed. The live MDState methods retain
their masking and distributed reductions. Simple duplicate Metal test result
conversion now uses the existing helper.

## Numerical safeguards

The refactor retains the torch reference executor, scalar exact radial path,
analytic LJ reference, pinned dispersion fixtures, and independent layout oracles.
New tests exercise hand-written schedules, an independent arena placement oracle,
legacy harmonic trajectories and migration/restart contracts, volume boundaries,
optional-dependency imports, OOM retry, and injected stream/cleanup failures.
Frozen lowering expectations were captured from the former Python implementation
before replacing it. They cover every operation, scalar/array shape conventions,
activation and radial variants, fusion aliasing and sparse IDs. Comparing only the
Python and file entry points would no longer provide an independent lowering oracle.
Python construction reuses each engine's existing `add_op` binding, which copies
one operation's parameters at a time. The lowering capsule owns metadata and
keeps normalized source arrays alive; returned weights retain their NumPy identity,
aliases and writeability. Native file-reader results remain fully owned. Standalone
fusion accepts read-only inputs; public native `add_op` retains its original
read-only rejection policy.

The existing exact BFGS comparison used timing-dependent automatic refill, which
changed batch shapes and occasionally differed by a few ulps even at the starting
revision. That comparison now selects deterministic eager refill; its bitwise
assertion and all scientific tolerances are unchanged.

Synthetic model comparisons cover all eight benchmark variants with two seeds;
metadata, operations and tensor bytes match the former factory. Seventy-two bulk,
triclinic and molecular benchmark structures, twelve SrTiO3 fixtures and twenty-three
LJ fixture/model comparisons match their former definitions. Report table outputs
match for sixteen rows, and plot input records match across 153 archived files.
The five affected pinned dispersion arrays (118 doubles each) are byte-identical.

## Performance verification

Raw reports, reproducibility manifests, environment snapshots and the timing-gate
assessment are in [the benchmark evidence](../../bench/baselines/consolidation-2026-11/README.md).

Comparisons rebuild `ece629b3713adbe29ee2b95816539a484f2adc5a` and the consolidated
source with matching toolchains. Initially installed binaries belonged to older
revisions and are not used to infer performance changes. Isolated original and
candidate packages use the exact original benchmark runner; per-worker import
audits verify the selected package and native binary. Raw reports remain intact.
The strict comparison identifies the intentional CMake-source hash change from
embedding the shared CUDA header. A separate reviewed comparison checks all
other required provenance fields and records that one exception; the permanent
comparison gate is unchanged. CPU compile commands match after path normalization;
CUDA commands add only the generated-header include directory.

A realistic exported MACE model (three interactions, 256 channels, 89 elements,
29 operations and 325,373,768 tensor bytes) exposed excess transient storage in
the first lowering consolidation. Materializing one operation's weights at a
time through the existing `add_op` binding removed it. Five alternating
original/final pairs using public `Program.load` and `load(program)` give these
medians:

| Metric | Original | Consolidated | Change |
|---|---:|---:|---:|
| Construction | 168.17 ms | 168.98 ms | +0.49% |
| Read + construction | 275.33 ms | 275.48 ms | +0.06% |
| Process peak RSS | 737,380 KiB | 737,156 KiB | −0.03% |
| Retained process RSS | 691,864 KiB | 692,188 KiB | +0.05% |

All ten load processes passed import verification. The original regression run,
corrected measurements, fixture and script hashes, and immutable package manifests
are retained with the benchmark evidence. These are construction measurements;
the inference matrix separately checks wall time, atoms·steps/s and memory.

The final original/candidate matrices pass accuracy checks in all 23 CPU and 17
CUDA cases. Short-run timing flags were followed by declared alternating ABBA
comparisons with fixed P-core affinity and longer measurement loops. Eleven of
twelve controlled cases are within the 3% threshold. CPU216 remains inconclusive:
the pooled change is +3.07%, while its two paired changes are −0.33% and +5.30%.
It is not recorded as a passing timing gate, and no further repetitions were
added to obtain a pass. The previously persistent CPU512, CPU1000 and GPU512 fp32
regressions are +1.53%, +1.32% and −0.07%, respectively, on the final implementation.
The two new short-run CPU flags also clear in their declared follow-up:
64-atom forces +0.04% and the molecular case −1.23%.

Matched CPU native and CUDA Nsight Systems profiles accompany the reports.
Linux `perf` access is denied by the host's kernel policy, including outside the
sandbox; native per-operation profiling supplies the available CPU evidence.
Profiles are separate from timing-gate runs. Process peak RSS and Torch allocator
peaks are recorded. Device-wide GPU snapshots include native allocations and
other processes; they are not per-process GPU peak measurements, and Torch
allocator peaks alone omit native `cudaMalloc` storage.

## Deliberately separate implementations

- CPU/CUDA/Metal operator kernels and generic versus specialized kernels have
  different memory layouts, launch/reduction requirements and fallback/reference
  roles. Shared setup and arithmetic do not imply one configurable kernel.
- Exact versus spline radial evaluation, direct versus iterative EEQ, and D3 versus
  D4 physical models remain distinct. Their precision, tie rules, units and
  mathematical assumptions must not be normalized accidentally.
- MACE and dispersion neighbor searches have different ownership, cutoffs and
  physical contracts. NumPy/torch skin bounds and stress conversions differ in
  batching, masking and singular-cell policy.
- FIRE variants, L-BFGS history strategies, GJF/BAOAB and other MD schemes,
  SHAKE/RATTLE and the different cell-coordinate algorithms remain independent.
- MD components, optimizers and search configuration objects have different
  registry, serialization and constructor contracts. A common value-object base
  would add policy flags and coupling without removing a coherent algorithm.
- Slab and three-dimensional domain decomposition have different periodicity,
  decomposition and communication requirements. Only truly common grid bounds
  and integration/cell primitives are shared.
- Historical profiling reducers have different call boundaries, denominators,
  occurrence handling and log formats. Benchmark failure schemas, timing metrics,
  warmups and report selection rules stay with their protocols.
- CUDA geometry kernels retain their separate addressing, layouts and scratch
  requirements. Sharing their complete bodies would add hot-path complexity.

## Validation limits

CPU and CUDA extensions are rebuilt locally and the relevant regression suites
are run on the available RTX 4080 SUPER. The full multi-rank comparison tests
require two GPUs and are skipped on this one-GPU host. CPU mathematical and
migration/restart checks supplement these, but do not replace multi-device tests.
Metal shader emission and shared host table construction are checked locally;
Metal compilation and runtime qualification require macOS hardware.
LAMMPS end-to-end MPI/KOKKOS runs require an external plugin and launcher that are
not configured on this host. Native library compilation and file-reader checks
do not replace that integration qualification. The broad pytest selections exclude
the `slow` marker; extended dynamics and foundation-checkpoint qualification are
not claimed here.

The full CPU selection initially reported 2,193 passes, 96 skips and 23 failures.
One was a stale test patch target after moving graph selection into `_driver_graph`;
the updated test and graph-lifecycle checks pass (5 tests), with the original
trajectory comparisons unchanged. The other 22 failures reproduce using the
starting revision's package **and original test/helper sources**:

- Twenty-one historical bitwise golden comparisons fail in this environment.
  A direct replay of all 28 MD/relaxation cases records 1,035 arrays covering
  trajectories, forces, energies, cells, stress, logs and status. Every array is
  bitwise identical before and after consolidation; both runs have the same
  historical-fixture failure list. The golden files and assertions are unchanged.
- One optional torch-sim test cannot run against the installed public API:
  `test_langevin_piston_matches_torch_sim_npt_langevin` imports
  `npt_langevin_isotropic_init`, which is absent. Its assertion was not changed or
  silently skipped.

The broad CUDA selection passes: 544 passed, 50 skipped. These broad runs use
`-m 'not cuda and not slow'` and `-m 'cuda and not slow'`, respectively, with
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`. Subsequent changes were
confined to construction, binding compatibility, host dispersion cleanup and test
helpers. Final-build
lowering, reader and fusion checks pass: 86 CPU tests and 66 CUDA tests, including
read-only inputs, both precisions, ownership and MACE parity. Earlier focused
construction/export/parity checks passed 110 CPU and 61 CUDA tests. Host cleanup,
lowering and dispersion API checks passed 614 tests (6 skipped, 26 deselected),
with all nine importing processes verified against the selected package. Native
compilation/layout/schedule checks passed 5 tests.
Counts overlap and should not be summed as distinct tests.

The historical D1 report also already fails on archived rows
without `variant.ensemble`; ingestion behavior is preserved.

Full dispersion data regeneration needs four uncached upstream inputs. The
changed parsers were checked using the available pinned inputs; no data files,
licenses or provenance manifests were rewritten. The old clang CUDA syntax stub
lacks APIs used by the current engine, so actual nvcc/NVRTC compilation is the
primary CUDA build check.
