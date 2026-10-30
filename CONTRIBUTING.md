# Contributing to TurboMACE

## 1. Speed first, at every stage
Efficiency and speed are the top priority. Only correctness against the accuracy targets outranks them.

- **Hot-path layouts and kernels.** Contiguous layouts, no per-call allocation, no host-device syncs, no Python in the per-step loop beyond one binding call.
- **Simple vs fast.** When a simpler and a faster implementation compete, the faster one wins unless it costs accuracy. Temporary simplifications are tracked as `TODO(perf)` with the expected cost.
- **Benchmarks.** Every PR that touches the engine runs `bench/` and reports wall time, atoms·steps/s and peak memory. A regression of more than 3% must be justified.
- **Profiling.** Profile before and after any non-trivial change (perf/Instruments/VTune on CPU; Nsight Systems/Compute on GPU).
- **Competing designs.** Implement both behind a switch, benchmark them, and keep the winner per backend.
- **Validation code stays off the default path.** That means the exact radial-MLP mode and the torch reference executor.

Use `make dev` for the local Conda environment and `make test` for CPU validation.
Run `make bench-smoke` to check the benchmarking pipeline, then `make bench-cpu`
for representative CPU measurements. For GPU runs and custom workloads, see
[bench/README.md](bench/README.md). Retain the JSON reports and the environment
snapshot (`make snapshot`), and use `python -m bench.suite compare baseline.json
candidate.json` on the same hardware and configuration to check the 3% threshold.
Shared CI runners check benchmark execution and accuracy, not timing regressions;
performance gates belong on an otherwise idle, controlled machine.

## 2. Clean-room provenance
TurboMACE is written only from:
- the design notes kept in the repository (`CLAUDE.md`, `PERF_NOTES.md`) and the user documentation in `docs/` (usage and configuration, not a derivation of the model);
- the MACE and e3nn papers;
- the public mace-torch and e3nn model APIs, which the exporter calls.

The native D3/D4 component in `cpp/dispersion` was explicitly migrated from
Vanderfast. Its original revision and file hashes are in `UPSTREAM.json` in
that directory; preserve its source licence, scientific data provenance and
third-party notices. This exception applies to dispersion, not to MACE operators.

**Do not open or copy code** from symmetrix, torch-sim internals, cuEquivariance or openEquivariance. You may still:
- use mace-torch as the numerical oracle in tests and as the export-time API;
- use torch-sim's public `ModelInterface` and neighbour-list signatures;
- benchmark other implementations as black boxes.

## 3. Accuracy
**Exact mode vs mace-torch (fp64), absolute tolerances:**
- Interaction energy within 1e-10 eV/atom.
- Forces within 1e-9 eV/Å.
- Stress within 1e-10 eV/Å³.

**Spline mode:** report the error achieved. Default targets are 1e-6 eV/atom and 1e-5 eV/Å.

**Backward passes:** every op's backward is checked against fp64 central finite differences.
