# Dispersion migration validation — 2026-10-28

The native D3(BJ), D4/EEQ and ATM implementation is compiled into TurboMACE.
The resident path gathers and converts coordinates on the GPU, runs persistent
per-system contexts, and accumulates energy, forces, strain derivatives and
atomic energies into MACE's output buffers in one native call. It supports both
MACE feature precisions and the ASE, torch-sim and tensor interfaces.

Dispersion retains its own longer-range neighbor graph. A conservative affine
strain/displacement bound now permits reuse when the cell changes; physical
geometry and D4 Ewald data still update. This cache change applies to both host
and resident native entry points. It is the main source of the changing-cell
speedup. See the [native design notes](https://github.com/SMTG-Bham/TurboMACE/blob/main/cpp/dispersion/README.md) and
[user guide](../../docs/guide/dispersion.md).

## Correctness and packaging

The full Python test suite passed: **976 passed, 90 skipped** in 601 seconds.
After exposing explicit neighbor invalidation for the matched-skin benchmark,
the final focused suite passed **89 dispersion tests** (48 API/integration and
41 native CUDA qualification cases), including two new invalidation/reuse checks.
The full-suite skips were 87 Metal/MPS cases, two optional foundation-checkpoint
cases and one unavailable alchemiops comparison.

Validation covers selected independent simple-dftd3 1.6.0 and dftd4 4.2.0
fixtures, pair and ATM contributions, charged molecules, periodic triclinic
systems, D3 partial periodicity, D4 EEQ solvers, changing-cell cache reuse,
forced rebuilding, unit/sign conversion and invalid-input recovery. Combined
MACE results are checked against separate addition, position and strain finite
differences, and the first-order autograd force convention. Batched tests cover
interleaved atom order, charge changes and nondefault CUDA streams.

The standalone native harness checks host/device parity for D3 and D4, both
Ewald conventions, dense and packed MINRES solvers, changing cells and empty
systems. Its checked outputs agree bitwise. NVIDIA compute-sanitizer memcheck,
including leak checking, reported **zero errors and zero bytes leaked**.

A CPU-only wheel was built and imported in isolation. It contains the Python
configuration and parameter tables, source notices and all six third-party
licence texts. CPU fp64/fp32 MACE calculations work; at the time dispersion
requests failed explicitly without CUDA support (since issue #23 CPU models use
the host implementation, see below). The source archive includes all 111 migrated
source/data/test files checked by the packaging audit. Both data generators
reproduce all six binaries, parameter JSON files and manifests byte for byte
from hash-checked pinned sources with networking disabled.

## Performance method

Measurements use an RTX 4080 SUPER, GCC 13, nvcc 12.4, Python 3.12 and PyTorch
2.8.0+cu126. The input is a periodic grid of water molecules with seeded
synthetic MACE weights, fp32 MACE features and float64 geometry/dispersion.
PBE parameters and native default cutoffs are identical across paths. The
cached dispersion paths use a 1 Å skin. Outputs are energy, forces and strain
derivative. Timings synchronize completed GPU work and include output
allocation and accumulation, with three rounds of rotating path order.

The comparisons are:

- **Separate host:** resident MACE followed by coordinate download, native host
  dispersion evaluation and correction upload/addition. This path already
  benefits from the new changing-cell cache.
- **Integrated:** resident MACE and dispersion through one native binding call.
- **Forced rebuild:** separate host composition with explicitly invalidated
  neighbors on every changing-cell frame. This models the legacy rebuilding
  frequency with identical skin and candidate-list sizes; it is not a
  measurement of an unmodified Vanderfast binary.

Inputs start on the GPU and the MACE graph is prebuilt. The frames prescribe
small displacements and strains; they are not a thermodynamic NPT simulation.
These results do not establish production-model, ASE, batch-throughput or CPU
dispersion speedups. The desktop GPU was not exclusively reserved. In
particular, small differences whose latency distributions overlap should not
be treated as robust speedups.

## Measured combined timings

Changing-cell medians, with identical 1 Å skins and candidate-list capacities:

| Correction | Atoms | Forced rebuild (ms) | Integrated (ms) | Ratio | Integrated atom-steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| D3 pair | 81 | 6.120 | 0.956 | 6.40× | 84,759 |
| D3 pair | 192 | 4.504 | 1.533 | 2.94× | 125,225 |
| D4 pair | 81 | 7.333 | 2.099 | 3.49× | 38,586 |
| D4 pair | 192 | 8.481 | 5.398 | 1.57× | 35,567 |
| D3 + ATM | 81 | 99.375 | 93.686 | 1.06× | 865 |
| D4 + ATM | 81 | 101.903 | 96.473 | 1.06× | 840 |

Pair-only cases have 45 timed samples per path; ATM cases have 27. For pair-only
changing-cell cases, the cached context built once in 63 evaluations while the
forced context built 63 times. The native results agree with host composition
and forced rebuilding to a maximum absolute difference of 5.6e-17 across the
checked energy (eV), force (eV/Å) and strain-derivative (eV) components.

Against separate host composition that already uses the new cache, resident
composition spans **0.99–1.04×** for pair-only and **0.99–1.00×** with ATM.
Latency distributions overlap: these small differences do not establish a
general speedup from resident composition alone. The full-range ATM calculation
dominates these periodic water cases; the migration does not accelerate the
three-body kernel itself. D4 normally enables ATM, so pair-only numbers must not
be presented as the performance of its default configuration.

Native dispersion buffer capacity is 21.2/50.2 MiB for D3 pair at 81/192 atoms
and 29.1/77.8 MiB for D4 pair. At 81 atoms, ATM raises these to 21.5/29.4 MiB.
Across these runs, the largest Torch allocator peak was 3.64 MiB, process peak
RSS was 1.31 GiB, and device-wide used-memory snapshot was 1.68 GiB. These
include the benchmark's multiple paths and are not per-path memory peaks.
The raw reports include Torch peak allocation, process peak RSS and device-wide
snapshots with their limitations:
[pair results](../../bench/baselines/rtx4080-dispersion-pair.json) and
[ATM results](../../bench/baselines/rtx4080-dispersion-atm.json). They also retain
the resolved parameters, fixture/program/source hashes and build/runtime
provenance. Earlier local zero-skin experiments are superseded by these
matched-skin comparisons.

## Transfer profile

CUDA-correlated events for three D3/81-atom, pair-only, fixed-cell calls:

| Work | Separate host | Integrated |
| --- | ---: | ---: |
| Device-to-host copies | 9 / 11,856 bytes | 3 / 48 bytes |
| Host-to-device copies | 12 / 11,904 bytes | 0 |
| Device-to-device copies | 15 / 319,056 bytes | 15 / 319,056 bytes |
| `cudaStreamSynchronize` calls | 15 | 3 |

The resident path retains a 16-byte validity/rebuild decision per system per
call. D4 also retains charge-solver checks. Device-to-device MACE graph staging
is unchanged. CUDA events order the private dispersion and caller streams.
CPU profiler annotation spans exclude some asynchronous work and are not used
as latency measurements. External capture of the complete corrected call is
unsupported; MACE's internal CUDA graph replay remains available.

## MACE-only regression check

All 17 cases in `bench/configs/cuda.json` passed their accuracy checks with
dispersion disabled. The first unpaired comparison had one median above the
3% threshold: 64-atom fp64 increased from 0.985 to 1.018 ms (+3.35%). A repeat
with the saved original and integrated native binaries in six alternating
isolated processes did not reproduce it: medians across three runs were
0.972 and 0.970 ms respectively (-0.18%). Each process used 20 warmups and
25 samples of 20 calls, with the same current Python wrapper for both binaries.

The strict `bench.suite compare` result is **incomparable**, because build
provenance changed when adding the dispersion target and making compiler/backend
options explicit. This is not a formal 3% gate pass. Shared-desktop timing
variation also means the large apparent improvements in some unpaired
rebuild/end-to-end cases are not attributed to this migration. MACE convolution
kernels were not changed.

## Reproduction and retained evidence

Commands for the dedicated benchmark are in [bench/README.md](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/README.md).
Run focused qualification with a CUDA-enabled installation:

```bash
python -m pytest -q tests/test_dispersion_api.py tests/test_dispersion_cuda.py
cmake --build build/dispersion --target turbomace_dispersion_device_test
ctest --test-dir build/dispersion/cpp/dispersion --output-on-failure
compute-sanitizer --tool memcheck --leak-check full --error-exitcode=1 \
    build/dispersion/cpp/dispersion/turbomace_dispersion_device_test
```

Configure `TURBOMACE_BUILD_DISPERSION_TESTS=ON` to build the native harness.
Local validation evidence is retained under `build/dispersion/`: test XML,
native memcheck and offline generator logs, composition JSON/Chrome trace,
CPU-wheel and source-archive audits, and an environment snapshot. The CUDA
environment is a venv over `.conda/dev`; the snapshot records both layers.
Native build manifests are under `build/provenance/`.

## Cleanup validation (29 October 2026)

The binding, context-management and benchmark refactor passed 153 non-CUDA
integration tests, all 89 focused dispersion tests and the native parity harness.
Eight pair-only D3/D4 cases (81/192 atoms, fixed/changing cells, 45 timed samples
per path) were rerun before and after cleanup with the same benchmark runner.
Combined median latencies changed by -1.9% to +2.9%; this is a shared-desktop
sanity check, not a new speedup claim or a formal `bench.suite compare` gate.
After cleanup, medians were 0.952–5.450 ms, or 35,230–124,413 atom-steps/s.
Torch peak allocation remained 3.64 MiB, peak process RSS remained 1.38 GiB,
and native buffer capacities and cache counts were unchanged. Output differences
between composition paths stayed below 5.6e-17. Local evidence is in
`build/dispersion/cleanup-{before,after,comparison}.json` and `cleanup-tests.xml`.

## Host (CPU) implementation, issue #23 (2 November 2026)

CPU models evaluate the same D3(BJ), D4/EEQ and ATM terms on the host in
float64 with OpenMP (`cpp/dispersion/src/host/host_context.cpp`, adapter
`cpp/dispersion/host_bridge.cpp`), built without nvcc from the shared host
setup in `cpp/dispersion/src/core`. `tests/test_dispersion_cpu.py` checks it
against every non-`known_issue` simple-dftd3 1.6.0 and dftd4 4.2.0 fixture
(about 500 cases: energy, gradient, virial and EEQ charges at rtol 2e-10,
atol 2e-9 eV), against the CUDA contexts on periodic and molecular systems
(D3, D3+ATM, D4+ATM, both Ewald conventions; rtol 1e-10), finite differences
of forces and strain derivatives, skin reuse against forced rebuilds under
strain, the binned neighbour builder against the brute-force one, index
scatter/accumulation, geometry rejection and the CPU-model front ends
(`compute_graph`, `compute_torch` and the autograd op, interleaved batches,
ASE with charge-only invalidation, torch-sim, relax and MD). On the A100 node
(2 November) `tests/test_dispersion_{api,cuda,drivers,cpu}.py` passed 647
tests (10 skipped).

