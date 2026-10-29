# Recorded baselines (issue #7, item 7)

Baselines for the 3% gate in `CONTRIBUTING.md`. Compare a candidate run on the same hardware and
build configuration with `python -m bench.suite compare bench/baselines/<file> <candidate.json>`.

| File | Config | Hardware | Notes |
|---|---|---|---|
| `a100-cuda.json` | `bench/configs/cuda.json` (17 cases, 64 to 1000 atoms, fp64 and fp32) | one A100-40GB, CUDA 12.6 | git revision and build provenance are in the file |
| `icelake-cpu.json` | `bench/configs/cpu.json` (23 cases, 8 to 1000 atoms, one thread unless the case says otherwise) | Intel Xeon Platinum 8360Y (Ice Lake), same node as the GPU | the job had 8 of the node's 72 CPUs and the node was not exclusive, so other jobs may have shared it; re-record on an idle node before using it to gate a CPU change |
| `m1max-metal.json` | `bench/configs/metal.json` (20 cases, 64 to 1000 atoms, fp32, 32- and 128-channel models, host arrays, resident MPS tensors, end-to-end, ASE, torch-sim) | Apple M1 Max (32-core GPU), macOS | recorded from a clean tree at revision `f52691f`, `dirty: false`; a laptop with Spotlight and the desktop app running, so single cases vary by up to 2x between runs: compare minima or rerun noisy cases before acting on a 3% difference |

Recorded on 28 October 2026. The files record revision `0df7941` and `dirty: true`: the two config files with the new 1000-atom cases were not yet committed when the run started (the engine sources were those of `main` at `cf5bc9d`). Re-record from a clean tree when the engine changes.
The 1000-atom cases (`cuda-1000-fp64`, `cuda-1000-fp32`, `graph-1000-spline`) are the ones that are
not launch-bound.

## Combined dispersion measurements

[Pair](rtx4080-dispersion-pair.json) and [ATM](rtx4080-dispersion-atm.json) reports
were produced by `bench.bench_dispersion` on 28 October 2026. They use that
script's report schema, not the `bench.suite compare` schema. The reports compare
resident MACE plus D3/D4, separate host composition, and matched-skin forced rebuilding of the same
migrated engine. They use synthetic MACE and prescribed small cell changes;
they do not time the original Vanderfast package. They include parameters,
hashes, runtime/build provenance, correctness differences, timings and memory
measurement limits. See the [validation report](../../docs/workflow/dispersion-validation.md)
before interpreting the speedups, especially for default D4 with ATM.
