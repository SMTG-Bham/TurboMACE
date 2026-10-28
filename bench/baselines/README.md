# Recorded baselines (issue #7, item 7)

Baselines for the 3% gate in `CONTRIBUTING.md`. Compare a candidate run on the same hardware and
build configuration with `python -m bench.suite compare bench/baselines/<file> <candidate.json>`.

| File | Config | Hardware | Notes |
|---|---|---|---|
| `a100-cuda.json` | `bench/configs/cuda.json` (17 cases, 64 to 1000 atoms, fp64 and fp32) | one A100-40GB, CUDA 12.6 | git revision and build provenance are in the file |
| `icelake-cpu.json` | `bench/configs/cpu.json` (23 cases, 8 to 1000 atoms, one thread unless the case says otherwise) | Intel Xeon (Ice Lake) on the same node | measured on a shared node reservation, not an exclusive one; re-record on an idle node before using it to gate a CPU change |

Recorded on 28 October 2026 from the `qualification` branch (main at `cf5bc9d` plus the tests).
The 1000-atom cases (`cuda-1000-fp64`, `cuda-1000-fp32`, `graph-1000-spline`) are the ones that are
not launch-bound.
