# TurboMACE

Fast, standalone inference for [MACE](https://github.com/ACEsuit/mace) interatomic potentials. The backend is C++ with CUDA and Metal (Apple GPU) engines, and you call it from Python directly, through ASE, or as a torch-sim model.

```bash
pip install -e .                                  # builds the C++ backend (plus CUDA if nvcc is found, Metal on macOS)
turbomace-export mace.model -o model.tmace        # needs torch + mace-torch, once
```

```python
import turbomace as tm
from turbomace.ase import TurboMACECalculator
from turbomace.torchsim import TorchSimModel     # needs the torchsim extra

model = tm.load("model.tmace", device="cpu")      # or "cuda", or "metal" (Apple GPU, needs precision="fp32")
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

The torch-sim adapter and the ASE calculator reuse a neighbour list built out to
`r_max + skin` while no pair can have entered the cutoff, including under a changing
cell: the rule is `2u + eps (r_max + skin) < skin` with `u` the displacement relative to
the affinely deformed reference positions and `eps` the strain since the last build.
A change of the atoms, numbers, system assignment or periodic flags rebuilds; `skin=0`
rebuilds every call. Skin values must be finite and nonnegative. The torch autograd wrapper supports
first-order position derivatives and rejects `create_graph=True` and higher
derivatives explicitly.

## Options

Everything you can switch, and where. Defaults are in bold.

**When loading a model:** `tm.load(path, ...)`

| Option | Values | Effect |
|---|---|---|
| `device` | **`"cpu"`**, `"cuda"`, `"cuda:N"`, `"metal"` | Backend (`"cuda:N"` is GPU number N; `"metal"` is the Apple GPU: fp32 only, torch tensors on `mps` are used in place). |
| `precision` | **`"fp64"`**, `"fp32"` | Feature and activation precision, on CPU, CUDA and Metal (Metal supports only `"fp32"`). Geometry, spline tables and outputs are float64 either way. |
| `radial` | **`"spline"`**, `"exact"` | Spline tables, or the exact radial MLP. CUDA and Metal support only `"spline"`. |
| `spline_tol` | float, **`1e-7`** | Spline accuracy relative to the column maximum. Smaller means larger tables. |
| `elements` | list of atomic numbers, **none** | Prepare for these elements in advance. The spline tables are always built for the elements that are in the structure, so this does not make them smaller or the steps faster; it only avoids rebuilding them when a new element appears later. A list longer than the structure needs adds pair-tables and can exceed the memory budget (see below). |

**Per call:** `model.compute(atoms, ...)`, and the graph-level `compute_graph` / `compute_torch`

| Option | Effect |
|---|---|
| `forces=True/False` | Skip forces to make the call cheaper. |
| `stress=True/False` (`virial=` in `compute_graph` and `compute_torch`) | Skip the stress. |
| `node_energy=True/False` | Also return atomic energies, in input atom order. |

**Adapters**

| Adapter | Options |
|---|---|
| `TurboMACECalculator(model, radial=, spline_tol=, skin=, neighbor_backend=)` | `radial`, `spline_tol`: as above, applied when `model` is a path (CPU, fp64); with an already loaded model a conflicting value raises `ValueError`. `skin` (**0.5** Å; `0` rebuilds the list every call) enables the neighbour-list reuse above; `neighbor_backend` is `"native"`, `"vesin"` or `"cuda"` (the GPU cell list); the default is `"cuda"` for a model on the GPU and `"native"` otherwise. When the cell is periodic in all directions the stress is computed with the forces in one engine call (so a barostat's `get_stress()` does not trigger a second evaluation). |
| `TorchSimModel(model, ...)` | `skin` (**0.5** Å; `0` rebuilds the neighbour list every call), `compute_forces`, `compute_stress`, `radial`, `spline_tol`, `dtype`, `neighbor_list_fn` (a custom neighbour-list function; the default is the GPU cell list on CUDA models and torch-sim's list on the CPU). |
| `turbomace.relax.relax(structures, model, ...)` | Batched relaxation without torch-sim: `optimizer` (**`"lbfgs"`**, `"fire"`, `"fire2"`, `"abc_fire"`, `"bfgs"`), `fmax` (**0.01**), `steps` (**1500**), `relax_cell` (**True**; `False` = positions only), `pressure`, `skin`, `max_atoms`, `max_systems`, `batching` (**`"auto"`**, `"batched"`, `"serial"`), `refill` (**`"auto"`**, `"eager"`, a live fraction). See `docs/workflow/relax.md`. |
| `turbomace.md.md(structures, model, ...)` | Batched molecular dynamics without torch-sim, at fixed cells: `ensemble` (**`"nvt_langevin"`**, `"nve"`, `"nvt_bussi"`), `temperature` (**300** K, one or per structure), `timestep` (**1.0** fs), `steps` (**1000**), `friction` (**0.01**/fs), `tau` (**100** fs), `seed`, `fix_com` (**True**), `skin`, `max_atoms`, `max_systems`, `log_interval` (**10**), `trajectory_interval`, `callback`. See `docs/workflow/md.md`. |

**Engine:** `model.engine.set_options(spline, tol, mem_budget, rmin=0.4)` also sets the spline memory budget (**512 MB**). Past it the CPU falls back to the exact radial MLP (much slower) and emits a `turbomace.TurboMACEWarning`, and CUDA raises an error.

**Warnings:** whenever a slower fallback is used (spline tables over budget on the CPU, generic instead of NVRTC-specialised CUDA kernels or model-specialised Metal kernels, a forced `TM_ISA` that cannot be honoured) the result is still correct and a `turbomace.TurboMACEWarning` is emitted once per model; the messages are in `model.notices`. Turn them into errors with `warnings.simplefilter("error", turbomace.TurboMACEWarning)`.

**Environment variables:** see [Environment variables](#environment-variables) below. `OMP_NUM_THREADS` sets the CPU thread count.

**Build time** (set as an environment variable of the same name, e.g. `TURBOMACE_CUDA=OFF pip install -e .`, or as `-Ccmake.define.<NAME>=<VALUE>`):

| Option | Values | Effect |
|---|---|---|
| `TURBOMACE_CUDA` | **`AUTO`**, `ON`, `OFF` | Build the CUDA backend (`AUTO` builds it when `nvcc` is found). |
| `TURBOMACE_METAL` | **`AUTO`**, `ON`, `OFF` | Build the Metal backend (`AUTO` builds it on macOS). |
| `TURBOMACE_OPENMP` | **`ON`**, `OFF` | OpenMP threading on the CPU backend. |
| `TURBOMACE_NATIVE` | `ON`, **`OFF`** | Compile with `-march=native`, for local builds only. |
| `TURBOMACE_ISA_VARIANTS` | **`AUTO`**, `ON`, `OFF` | Also build the CPU engine as `_core_v3` (AVX2+FMA) and `_core_v4` (AVX-512) and pick the best at import (`AUTO`: x86-64 non-native builds off macOS). Each is a full extra module. |

## Documentation

The user guide, configuration reference, HPC notes and API reference are in `docs/` (Sphinx, MyST Markdown, pydata-sphinx-theme). The build does not need the compiled extension:

```bash
pip install -r docs/requirements.txt
make -C docs html          # output in docs/_build/html
```

`.readthedocs.yaml` configures the Read the Docs build (warnings are errors).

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
| CPU instruction sets (x86-64) | The wheel carries the CPU engine for baseline x86-64, AVX2+FMA and AVX-512 and imports the best one the CPU can run (`TM_ISA` overrides). The baseline is 1.4–1.7× slower than the others, which are within 2–9% of a `-march=native` build |
| CPU engine, fp32 (`precision="fp32"`) | Float32 features, activations and gradients with `sgemm`; geometry, spline tables, ZBL and the force/virial accumulation stay float64. Same tolerances as CUDA fp32 against mace-torch on the tested variants. Built as a second copy of the CPU engine (`turbomace::f32`) |
| CUDA engine, fp32 (`precision="fp32"`) | Float32 features, activations and gradients with cuBLAS Sgemm; geometry and outputs stay float64. Within ~2e-5 eV/atom, ~2e-4 eV/Å of mace-torch on the tested variants |
| ASE calculator, torch-sim model (Verlet skin, batching, autobatchers), torch autograd op, native cell-list neighbour list | Done and tested (torch-sim also on GPU) |
| Batched relaxation (`turbomace.relax`: FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, BFGS; fixed or variable cell; in-flight refill) | Reaches ASE's and torch-sim's minima in tests (Lennard-Jones, synthetic MACE, MACE-MP-0 against ASE + mace-torch); on an A100 2.7-48x faster than torch-sim driving TurboMACE and about 28x faster than torch-sim with mace-torch (see Performance) |
| Batched MD (`turbomace.md`: velocity Verlet NVE, Langevin BAOAB and Bussi NVT; fixed cell) | NVE matches ASE's `VelocityVerlet` step for step (CPU, CUDA, MACE-OMAT-0); Langevin and Bussi sample the canonical kinetic-energy distribution (CPU tests); NVT averages agree with torch-sim and ASE. On an A100 it is 2–10× faster than torch-sim with the same engine and about 30× faster than torch-sim with mace-torch (see Performance). No NPT yet |
| Charge/spin `embedding_specs`, AttResidual block | Done on CPU and CUDA |
| Metal engine, fp32 (`device="metal"`) | Apple GPUs: model-specialised conv and symmetric-contraction kernels compiled at run time, zero-copy torch `mps` tensors, torch-sim on `mps`, the torch op. Within 2e-5 eV/atom, 2e-4 eV/Å of mace-torch on eleven synthetic variants; deterministic. Synthetic models only so far |
| Rejected inputs | An edge of length zero, below 1e-12 A or not finite raises `RuntimeError` in the CPU and Metal engines (not CUDA yet); the engine stays usable. Element reference energies are added in float64 on the CPU and Metal, so large offsets cost fp32 no resolution |
| Not supported yet | LAMMPS pair style |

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

CPU, MACE-OMAT-0 medium, SrTiO3 supercells, one Ice Lake node (Xeon 8360Y, OpenMP threads pinned to cores), energy + forces + stress, graph-only (neighbour list excluded; the reference is `symmetrix bench` with its 0.5 Å skin, used as a black box, symmetrix-xl 0.1.1, `capacity` profile, run on the same node). TurboMACE is a `-march=native` build (the AVX2/AVX-512 modules are within 2–9% of it). Median ms per step:

| Threads | Atoms | symmetrix fp64 | TurboMACE fp64 | symmetrix fp32 | TurboMACE fp32 |
|---|---|---|---|---|---|
| 1 | 40 | 80.9 | 48.9 (1.65×) | 55.4 | 31.5 (1.76×) |
| 1 | 320 | 471.5 | 396.6 (1.19×) | 263.6 | 238.1 (1.11×) |
| 4 | 320 | 155.7 | 112.1 (1.39×) | 92.8 | 65.4 (1.42×) |
| 4 | 1080 | 461.0 | 364.3 (1.27×) | 243.5 | 215.7 (1.13×) |
| 16 | 40 | 32.1 | 23.6 (1.36×) | 30.2 | 14.4 (2.10×) |
| 16 | 320 | 60.5 | 45.4 (1.33×) | 45.1 | 26.9 (1.68×) |
| 16 | 1080 | 141.4 | 111.2 (1.27×) | 84.5 | 66.7 (1.27×) |

TurboMACE's fp32 engine is 1.9× faster than its own fp64 one. mace-torch (fp64, same node) takes 1026 ms (1 thread, 40 atoms), 8811 ms (1 thread, 320 atoms), 310 ms (16 threads, 40 atoms) and 2040 ms (16 threads, 320 atoms). One node and one model: treat the ratios as indicative.

Batched MD without torch-sim (`turbomace.md`, Langevin NVT, MgO supercells, A100-80GB, MACE-OMAT-0 medium), seconds per structure per 1000 steps; brackets: how many times slower than `turbomace.md`:

| Atoms × structures | Precision | `turbomace.md` | torch-sim + TurboMACE | torch-sim + mace-torch | ASE + TurboMACE |
|---|---|---|---|---|---|
| 8 × 1024 | fp64 | 0.052 | 0.224 (4.4×) | 1.65 (32×) | 7.55 (147×) |
| 512 × 16 | fp64 | 3.36 | 8.16 (2.4×) | 98.5 (29×) | 11.6 (3.5×) |
| 13824 × 1 | fp64 | 91.3 | 169 (1.9×) | fails | 129 (1.4×) |
| 8 × 1024 | fp32 | 0.033 | 0.323 (9.8×) | 1.10 (33×) | 7.39 (224×) |
| 512 × 16 | fp32 | 2.13 | 10.5 (4.9×) | 69.1 (32×) | 11.0 (5.2×) |
| 13824 × 1 | fp32 | 57.0 | 185 (3.2×) | fails | 94.3 (1.7×) |

`turbomace.md` runs at about 152k atom-steps/s (fp64) and 243k (fp32) at every size; `PERF_NOTES.md` has the full sweep and the accuracy comparison.

These come from a single GPU model and one test system; treat them as indicative. The bare engine call is another 5-10% faster than the torch-sim path (see `PERF_NOTES.md`). `bench/` has the benchmark scripts.

How it gets there on CUDA: each convolution layer and the symmetric contraction are specialised at load time with NVRTC (paths, Clebsch-Gordan entries and component indices become compile-time constants, so accumulators live in registers). Models whose contraction is very large, or that use the Att block's materialised weights, fall back to the generic kernels automatically.

### Batched relaxation (`turbomace.relax`)

A100 80 GB, MACE-OMAT-0 medium, rattled and strained MgO supercells, FIRE, fmax 0.02 eV/Å, variable cell, about 8192 atoms of structures per size. Seconds per structure, as multiples of `turbomace.relax` (higher = `turbomace.relax` is faster):

| atoms | torch-sim + TurboMACE fp64 / fp32 | torch-sim + mace-torch fp64 / fp32 | ASE + mace-torch fp64 / fp32 |
|---|---|---|---|
| 8 | 24x / 48x | 38x / 41x | 430x / 535x |
| 64 | 8.8x / 14.7x | 29x / 30x | 68x / 91x |
| 216 | 4.9x / 8.3x | 28x / 28x | 60x / 76x |
| 512 | 3.1x / 6.9x | 27x / 28x | 51x / 66x |
| 1000 | 2.7x / 4.3x | 28x / 28x | 41x / 51x |
| 1728 | 2.9x / 4.5x | 30x / 30x | 40x / 48x |

On 256 tiny strained structures (2-24 atoms, 7 elements, fmax 0.01) it is 125-660x faster than torch-sim driving TurboMACE, with the same minima for all but up to 6 structures (rattled starts that take a different path). Batching was never slower than serial (on the A100 and on a Xeon 8480 CPU), and `refill="auto"` is within 1.1% of the best fixed refill policy at every size. Reproduce with `python -m bench.sweep_relax` and `python -m bench.compare_relax`; details in `PERF_NOTES.md`.

### Apple GPU (Metal)

CPU engine for reference, M1 Max, 128-channel synthetic model (`128x0e+128x1o`, l_max 3), ASE calculator, energy + forces + stress, fp32: the Metal backend does 68k atom-steps/s at 512 atoms and 84k at 1728 atoms (7.5 and 20.5 ms/step), against 15.5k and 17.4k for the CPU fp32 engine and 12.9-13.9k and 13.8k for symmetrix-xl 0.1.1 at its best CPU configuration (8 threads; symmetrix has no Metal backend). mace-torch (fp64, CPU) manages about 0.3k and 0.2k. These are from a laptop with other software running (single runs vary by up to 2x), with synthetic weights. `python -m bench.compare_serial` and `python -m bench.compare_batched` reproduce the comparisons with your own model, and `bench/baselines/m1max-metal.json` is the recorded 20-case baseline.

## Building and running on a GPU

On Apple Silicon `pip install -e .` also builds the Metal backend; it needs only the Command Line Tools (shaders are compiled when a model is first used): `tm.load(path, device="metal", precision="fp32")`.

`pip install -e .` builds the CUDA backend when `nvcc` is found. The CUDA build links `libnvrtc` and the CUDA driver library, so they must be available at runtime. On BlueBEAR, `scripts/cluster/env.sh` loads the right modules, `scripts/cluster/build.sh` builds in a venv on top of BEAR's PyTorch, and `test.slurm` / `bench.slurm` run the tests and benchmarks.

## Environment variables

| Variable | Effect |
|---|---|
| `TM_PROFILE=1` | Per-op timings on the CPU engine and CUDA-event timings per op on the GPU engine; on for any value except empty or `0`, on both backends |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (use the generic CUDA kernels) or the model-specialised Metal kernels |
| `TM_TIMING=1` | Metal: a line per call with host, encode, GPU and post-processing times and a dispatch census |
| `TM_FASTMATH=0`, `TM_FUSE=1`, `TM_GPU_FORCES=1`, `TM_RECV_J=n` | Metal tuning switches (strict-rounding shaders, fused conv backward, float32 GPU forces on the array path, receiver chunk count); defaults are the fastest measured. See `docs/workflow/configuration.md` |
| `TM_GRAPH=0/1` | Force CUDA graph replay off/on (default: automatic for systems under 256 atoms) |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy |
| `TM_ISA=base\|v3\|v4` | Force the CPU instruction-set module: `base` (portable x86-64), `v3` (AVX2+FMA), `v4` (AVX-512). Default: the newest one the CPU supports; an unsupported or missing choice falls back to `base` |
| `OMP_NUM_THREADS` | Number of CPU threads |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Needed to load some mace-torch checkpoints with torch 2.6 or later (the tests and the export CLI set it) |

Note: mace-torch's Chebyshev radial basis has no autograd, so its forces omit the radial term. TurboMACE's forces are the true derivative, checked against finite differences.
