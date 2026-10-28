# TurboMACE

Fast, standalone inference for [MACE](https://github.com/ACEsuit/mace) interatomic potentials. The backend is C++/CUDA, and you call it from Python directly, through ASE, or as a torch-sim model.

```bash
pip install -e .                                  # builds the C++ (and CUDA, if nvcc is found) backend
turbomace-export mace.model -o model.tmace        # needs torch + mace-torch, once
```

```python
import turbomace as tm
from turbomace.ase import TurboMACECalculator
from turbomace.torchsim import TorchSimModel     # needs the torchsim extra

model = tm.load("model.tmace", device="cpu")      # or "cuda"
res = model.compute(atoms, node_energy=True)      # atoms is an ase.Atoms or list of them
model32 = tm.load("model.tmace", device="cuda", precision="fp32")  # float32 features, float64 API (CPU too)
calc = TurboMACECalculator(model)                # ASE
ts_model = TorchSimModel(model)                  # torch-sim
```

See `CONTRIBUTING.md` for the speed-first and clean-room rules, and `PERF_NOTES.md` for profiling notes and what was tried.

`node_energy=True` returns atomic energies in input atom order, including for
ragged batches. ASE exposes these through `atoms.get_potential_energies()`.
Charge/spin features are validated before embedding, and changes to their
effective values invalidate ASE's cached results.

The torch-sim adapter reuses neighbors within the skin only at a fixed cell and
PBC. Any cell or PBC change rebuilds the list; `skin=0` rebuilds every call.
Skin values must be finite and nonnegative. The torch autograd wrapper supports
first-order position derivatives and rejects `create_graph=True` and higher
derivatives explicitly.

## Options

Everything you can switch, and where. Defaults are in bold.

**When loading a model:** `tm.load(path, ...)`

| Option | Values | Effect |
|---|---|---|
| `device` | **`"cpu"`**, `"cuda"`, `"cuda:N"` | Backend. |
| `precision` | **`"fp64"`**, `"fp32"` | Feature and activation precision, on CPU and CUDA. Geometry, spline tables and outputs are float64 either way. |
| `radial` | **`"spline"`**, `"exact"` | Spline tables, or the exact radial MLP. CUDA supports only `"spline"`. |
| `spline_tol` | float, **`1e-7`** | Spline accuracy relative to the column maximum. Smaller means larger tables. |
| `elements` | list of atomic numbers, **all** | Builds the spline tables only for these elements. |

**Per call:** `model.compute(atoms, ...)`, and the graph-level `compute_graph` / `compute_torch`

| Option | Effect |
|---|---|
| `forces=True/False` | Skip forces to make the call cheaper. |
| `stress=True/False` (`virial=` in `compute_graph` and `compute_torch`) | Skip the stress. |
| `node_energy=True/False` | Also return atomic energies, in input atom order. |

**Adapters**

| Adapter | Options |
|---|---|
| `TurboMACECalculator(model, radial=, spline_tol=)` | As above. Stress is only computed when the cell is periodic in all directions. |
| `TorchSimModel(model, ...)` | `skin` (**0.5** Å; `0` rebuilds the neighbour list every call), `compute_forces`, `compute_stress`, `radial`, `spline_tol`, `dtype`, `neighbor_list_fn` (a custom neighbour-list function). |

**Engine:** `model.engine.set_options(spline, tol, mem_budget)` also sets the spline memory budget (**512 MB**). Past it the CPU falls back to the exact radial MLP, and CUDA raises an error.

**Environment variables:** see [Environment variables](#environment-variables) below. `OMP_NUM_THREADS` sets the CPU thread count.

**Build time** (set as an environment variable of the same name, e.g. `TURBOMACE_CUDA=OFF pip install -e .`, or as `-Ccmake.define.<NAME>=<VALUE>`):

| Option | Values | Effect |
|---|---|---|
| `TURBOMACE_CUDA` | **`AUTO`**, `ON`, `OFF` | Build the CUDA backend (`AUTO` builds it when `nvcc` is found). |
| `TURBOMACE_OPENMP` | **`ON`**, `OFF` | OpenMP threading on the CPU backend. |
| `TURBOMACE_NATIVE` | `ON`, **`OFF`** | Compile with `-march=native`, for local builds only. |

## Local development with Conda

```bash
bash build_tools/create_env.sh
conda activate "$PWD/.conda/dev"
make test
make bench-smoke
```

This creates a repository-local CPU environment and builds an editable install.
See [build_tools/README.md](build_tools/README.md) for dependency snapshots,
rebuilding, optional torch-sim, and CUDA setup. The
[benchmark suite](bench/README.md) provides deterministic workloads, machine-readable
results, accuracy checks, and revision-to-revision regression comparisons.

## Status

| Area | State |
|---|---|
| Exporter + torch reference executor | 24 architecture variants match mace-torch to ~1e-15 |
| CPU engine (OpenMP + BLAS/Accelerate/OpenBLAS) | Exact mode within 1e-10 eV/atom of mace-torch. Spline mode ~1e-8 eV/atom, ~2e-6 eV/Å. Tested on macOS (Accelerate) and Linux (OpenBLAS + gcc) |
| CUDA engine, fp64 | Compiled with nvcc 12.6 and tested on an A100: matches the CPU engine to 1e-11 (scaled with output magnitude) and mace-torch within the spline tolerances; deterministic run to run |
| CPU engine, fp32 (`precision="fp32"`) | Float32 features, activations and gradients with `sgemm`; geometry, spline tables, ZBL and the force/virial accumulation stay float64. Same tolerances as CUDA fp32 against mace-torch on the tested variants. Built as a second copy of the CPU engine (`turbomace::f32`) |
| CUDA engine, fp32 (`precision="fp32"`) | Float32 features, activations and gradients with cuBLAS Sgemm; geometry and outputs stay float64. Within ~2e-5 eV/atom, ~2e-4 eV/Å of mace-torch on the tested variants |
| ASE calculator, torch-sim model (Verlet skin, batching, autobatchers), torch autograd op, native cell-list neighbour list | Done and tested (torch-sim also on GPU) |
| Charge/spin `embedding_specs`, AttResidual block | Done on CPU and CUDA |
| Not supported yet | LAMMPS pair style, Metal backend |

Run `pytest -m "not cuda and not slow"` for CPU validation and
`pytest tests/test_cuda.py tests/test_torchsim.py` on a GPU node for CUDA and
adapter validation. Run atomic-energy capture/replay checks in a fresh process:
`TM_GRAPH=1 pytest tests/test_cuda.py -k atomic_energy_output_modes`.
The latest full suite passed **445 tests with no skips** on an RTX 4080 SUPER;
all 22 CPU and 15 CUDA benchmark cases passed execution and accuracy checks.
The generic-kernel race fix, the input-validation contracts and the open
qualification backlog (spline continuity, geometry rejection, allocation failure,
timing limitations) are summarised in `CLAUDE.md`.

## Performance

CPU, MACE-MP-medium, fp64, M1 Max (10 threads), energy + forces + stress:

| Atoms | 64 | 216 | 512 | 1000 |
|---|---|---|---|---|
| Speedup vs mace-torch | 20× | 28× | 30× | 33× |

GPU, MACE-OMAT-0 medium, SrTiO3 supercells, A100-40GB, energy + forces + stress, in atom-steps/s. The reference is the `symmetrix bench` serial figure at the same precision, used as a black box (symmetrix-xl 0.1.1). "torch-sim" is the Verlet-skin MD path; "batched" runs 8 systems per call.

| Atoms | Precision | symmetrix serial | TurboMACE serial (torch-sim) | TurboMACE batched ×8 (torch-sim) |
|---|---|---|---|---|
| 320 | fp64 | 39.6k | 97.0k (2.5×) | 167.1k (4.2×) |
| 320 | fp32 | 54.9k | 115.2k (2.1×) | 240.4k (4.4×) |
| 1080 | fp64 | 59.1k | 148.3k (2.5×) | 178.3k (3.0×) |
| 1080 | fp32 | 107.3k | 202.7k (1.9×) | 280.4k (2.6×) |

These come from a single GPU model and one test system; treat them as indicative. The bare engine call is another 5-10% faster than the torch-sim path (see `PERF_NOTES.md`). `bench/` has the benchmark scripts.

How it gets there on CUDA: each convolution layer and the symmetric contraction are specialised at load time with NVRTC (paths, Clebsch-Gordan entries and component indices become compile-time constants, so accumulators live in registers). Models whose contraction is very large, or that use the Att block's materialised weights, fall back to the generic kernels automatically.

## Building and running on a GPU

`pip install -e .` builds the CUDA backend when `nvcc` is found. The CUDA build links `libnvrtc` and the CUDA driver library, so they must be available at runtime. On BlueBEAR, `scripts/cluster/env.sh` loads the right modules, `scripts/cluster/build.sh` builds in a venv on top of BEAR's PyTorch, and `test.slurm` / `bench.slurm` run the tests and benchmarks.

## Environment variables

| Variable | Effect |
|---|---|
| `TM_PROFILE=1` | Per-op timings on the CPU engine and CUDA-event timings per op on the GPU engine |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (use the generic CUDA kernels) |
| `TM_GRAPH=0/1` | Force CUDA graph replay off/on (default: automatic for systems under 256 atoms) |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy |
| `OMP_NUM_THREADS` | Number of CPU threads |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Needed to load some mace-torch checkpoints with torch 2.6 or later (the tests and the export CLI set it) |

Note: mace-torch's Chebyshev radial basis has no autograd, so its forces omit the radial term. TurboMACE's forces are the true derivative, checked against finite differences.
