# Configuration reference

This page lists every option and environment variable. Defaults are shown in the tables. All names were checked against the source.

## Loading a model

`turbomace.load(path_or_program, device="cpu", radial="spline", spline_tol=1e-7, elements=None, precision="fp64")`

| Option | Values | Default | Effect |
| --- | --- | --- | --- |
| `device` | `"cpu"`, `"cuda"`, `"cuda:N"`, `"metal"` | `"cpu"` | Backend. Anything else raises `ValueError` (`"mps"` is not a device name here: use `"metal"`). `"cuda"` is normalised to `"cuda:0"`. `"metal"` is the Apple GPU: it needs a macOS build with Metal and `precision="fp32"`. |
| `precision` | `"fp64"`, `"fp32"` | `"fp64"` | Feature and activation precision. Geometry, spline tables and outputs are float64 either way. fp32 works on the CPU, on CUDA and on Metal (Metal supports only fp32: Apple GPUs have no float64). |
| `radial` | `"spline"`, `"exact"` | `"spline"` | Spline tables, or the exact radial MLP. CUDA and Metal support only `"spline"`. |
| `spline_tol` | float | `1e-7` | Spline accuracy relative to the column maximum. Smaller means larger tables. |
| `elements` | list of atomic numbers | none | Prepare for these elements in advance. Tables are always built for the elements in the structure, so this neither shrinks them nor speeds up steps; it only avoids a rebuild when a new element appears. Extra elements add pair-tables and can exceed the memory budget. |

:::{note}
`precision="fp32"` runs on the CPU (with `sgemm`) and on CUDA. Values other than `"fp64"` and `"fp32"` raise `ValueError`.
:::

## Per call

`TurboMACE.compute(atoms, forces=True, stress=True, node_energy=False, max_atoms=None)` and the graph-level calls `compute_graph(g, forces=True, virial=True, node_energy=False, features=None)` and `compute_torch(..., forces=True, virial=True, features=None, node_energy=False)`.

| Option | Effect |
| --- | --- |
| `forces=True/False` | Skip forces to make the call cheaper. |
| `stress=True/False` (`virial=` in `compute_graph` and `compute_torch`) | Skip the stress. |
| `node_energy=True/False` | Also return atomic energies, in input atom order. |
| `max_atoms` (`compute` only) | Atoms per engine call on a CUDA model; the default is chosen from the free GPU memory, as in `relax`. Larger batches are split into consecutive chunks, and a chunk that runs out of memory is retried at half the size. Ignored on the CPU and Metal, and for calls under 128 atoms (which keep the host neighbour list). |
| `features` | Per-system features for models with embeddings; see {doc}`features`. |

## Adapters

| Adapter | Options |
| --- | --- |
| `TurboMACECalculator(model, radial=, spline_tol=, skin=, neighbor_backend=)` | `radial` and `spline_tol` apply when `model` is a path (default `"spline"`, `1e-7`; loaded on the CPU in fp64). With an already loaded model, leave them unset: a value that differs from how the model was loaded raises `ValueError`. `skin` (default `0.5` Å; `0` rebuilds the neighbour list on every call) enables reuse of the neighbour list, also under a changing cell; `neighbor_backend` is `"native"`, `"vesin"` or `"cuda"` (the GPU cell list); the default is `"cuda"` for a model on the GPU and `"native"` otherwise. When the cell is periodic in all directions the stress is computed together with the forces. |
| `TorchSimModel(model, ...)` | `device`, `dtype` (default `torch.float64`), `skin` (default `0.5` Å; `0` rebuilds the neighbour list every call; reuse under a changing cell follows the strain rule in {doc}`torchsim`), `compute_forces`, `compute_stress`, `radial`, `spline_tol`, `neighbor_list_fn`. See {doc}`torchsim`. |
| `turbomace.relax.relax(structures, model, ...)` | `optimizer` (default `"lbfgs"`), `fmax`, `steps`, `relax_cell`, `pressure`, `skin`, `max_atoms` (auto: free GPU memory, halved after an out-of-memory error; 4096 on the CPU), `max_systems`, `batching`, `serial_atoms`, `refill`, `optimizer_kwargs`, `return_stats`. A CUDA out-of-memory error during a step halves the atom budget and requeues the batch from its current geometry with fresh optimiser state; a single structure that still does not fit is returned as `failed` (no warning: it is reported in the result). See {doc}`relax`. |
| `turbomace.md.md(structures, model, ...)` | `ensemble` (default `"nvt_langevin"`; `"nve"`, `"nvt_bussi"`), `temperature` (K, one or per structure), `timestep` (fs), `steps`, `friction` (1/fs), `tau` (fs), `seed`, `fix_com`, `skin`, `max_atoms` (auto as for `relax`), `max_systems`, `log_interval`, `trajectory_interval`, `callback`, `return_stats`. A CUDA out-of-memory error halves the atom budget and continues the batch's structures from their last completed step; a single structure that still does not fit, or one whose energy or forces become non-finite, is returned as `failed` (no warning: it is reported in the result). See {doc}`md`. |

## Engine

`model.engine.set_options(spline, tol, mem_budget, rmin=0.4)` sets the radial mode, tolerance, the spline memory budget (default 512 MB) and `rmin`, the distance below which the table accuracy is not enforced (it must be positive and below the cutoff; otherwise `ValueError`). Past the budget the CPU falls back to the exact radial MLP, and CUDA raises an error asking you to raise the budget or `spline_tol`. Changing the radial mode or options on a prepared engine rebuilds the tables.

:::{note}
The spline memory budget behaviour for models with many elements or element-pair-dependent radials has not been tested at scale.
:::

## Warnings

When the engine has to use a slower fallback it still returns correct results, and says so with a `turbomace.TurboMACEWarning` (a `UserWarning`), once per model. The messages are also available as `model.notices` (empty before the first call, because the engine prepares lazily). The cases are:

| Where | Condition | Fallback |
|---|---|---|
| CPU | The spline tables exceed the memory budget (512 MB by default) | The exact radial MLP, much slower (about 20 times on MACE-OMAT-0 medium with eight listed elements) |
| CUDA | A convolution or symmetric-contraction layer cannot use the NVRTC-specialised kernels (the model exceeds the size limits, or NVRTC fails or `libnvrtc` is missing) | The generic CUDA kernels, several times slower |
| Metal | A convolution layer cannot use the model-specialised kernels (the run-time shader compilation fails) | The generic Metal kernels, several times slower |
| Metal | The symmetric contraction exceeds the specialisation limits (more than 160 stored monomials, 1500 entries per block, 64 input components or 4000 entries in total) | The generic Metal kernels, much slower |
| CPU | `TM_ISA=v3` or `v4` is set but the CPU does not support it or the module was not built; or a module exists but fails to import | The next best instruction-set module (the baseline one is 1.4-1.7 times slower) |

Choices you make yourself do not warn: `radial="exact"`, `TM_JIT=0` (CUDA and Metal), and the CUDA convolution with feature-dependent (Att block) weights, which has no specialised kernel. To fail on a fallback, or to silence the messages:

```python
import warnings
import turbomace

warnings.simplefilter("error", turbomace.TurboMACEWarning)    # raise instead of falling back silently
warnings.simplefilter("ignore", turbomace.TurboMACEWarning)   # or hide them
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `TM_PROFILE=1` | Per-op timings on the CPU engine and CUDA-event timings per op on the GPU engine. See below. |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (CUDA) or the model-specialised kernels (Metal) and use the generic ones. |
| `TM_GRAPH=0/1` | Force CUDA graph replay off or on. Default: automatic for systems under 256 atoms. |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy. On Metal also the pipeline thread limits (a register-pressure indicator) and the conv and symmetric-contraction sizes. |
| `TM_TIMING=1` | Metal: one line per call with host, encode, GPU and post-processing times and a dispatch census. |
| `TM_FASTMATH=0` | Metal: compile the specialised kernels without fast math (slower, strict IEEE rounding). |
| `TM_FUSE=1` | Metal: fuse the conv backward passes through a per-edge dE/dh buffer (slower than the default). |
| `TM_GPU_FORCES=1` | Metal host-array path: compute forces and the virial on the GPU in float32 instead of float64 on the host (no measurable gain). |
| `TM_RECV_J=n` | Metal: override the number of chunks per node in the conv receiver pass (debugging). |
| `OMP_NUM_THREADS` | Number of CPU threads. |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Needed to load some mace-torch checkpoints with torch 2.6 or later. The tests and the export command set it. |

`TM_PROFILE` and `TM_DEBUG` are read once per process, before the first call, and behave the same on the CPU and CUDA engines: they are on when set to anything except an empty value or `0`. `TM_JIT` disables NVRTC only for the exact value `0`. `TM_GRAPH` is parsed as an integer; unset means automatic.

## Build time

Set as an environment variable of the same name, for example `TURBOMACE_CUDA=OFF pip install -e .`, or as `-Ccmake.define.<NAME>=<VALUE>`.

| Option | Values | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` (default), `ON`, `OFF` | Build the CUDA backend (`AUTO` builds it when `nvcc` is found). |
| `TURBOMACE_METAL` | `AUTO` (default), `ON`, `OFF` | Build the Metal backend. `AUTO` builds it on macOS; `ON` fails elsewhere. Needs the Metal and MetalPerformanceShaders frameworks, not the offline Metal compiler. |
| `TURBOMACE_OPENMP` | `ON` (default), `OFF` | OpenMP threading on the CPU backend. |
| `TURBOMACE_NATIVE` | `ON`, `OFF` (default) | Compile with `-march=native`, for local builds only. |
| `TURBOMACE_CUDA_ARCH` | for example `80;90` | Read by `build_tools/build.sh`, which forwards it as `CMAKE_CUDA_ARCHITECTURES`. Also read by `scripts/cluster/build.sh`. |
| `CMAKE_BUILD_PARALLEL_LEVEL` | integer | Build parallelism for `build_tools/build.sh` (default 4). |
