# Configuration reference

This page lists every option and environment variable. Defaults are shown in the tables. All names were checked against the source.

## Loading a model

`turbomace.load(path_or_program, device="cpu", radial="spline", spline_tol=1e-7, elements=None, precision="fp64", dispersion=None)`

| Option | Values | Default | Effect |
| --- | --- | --- | --- |
| `device` | `"cpu"`, `"cuda"`, `"cuda:N"`, `"metal"` | `"cpu"` | Backend. Anything else raises `ValueError` (`"mps"` is not a device name here: use `"metal"`). `"cuda"` is normalised to `"cuda:0"`. Metal requires a macOS build, `precision="fp32"` and `radial="spline"`. |
| `precision` | `"fp64"`, `"fp32"` | `"fp64"` | Feature and activation precision; spline coefficients use the same precision. CPU/CUDA geometry and outputs remain float64. Metal host-array geometry and outputs are float64; resident MPS tensors are float32. |
| `radial` | `"spline"`, `"exact"` | `"spline"` | Spline tables, or the exact radial MLP (CPU and CUDA). Metal supports only `"spline"`. |
| `spline_tol` | float | `1e-7` | Sampled spline error target relative to the column maximum. Smaller generally means larger tables; unmet targets warn. |
| `elements` | list of atomic numbers | none | Prepare for these elements in advance. Tables are always built for the elements in the structure, so this neither shrinks them nor speeds up steps; it only avoids a rebuild when a new element appears. Extra elements add pair-tables and can exceed the memory budget. |
| `dispersion` | `None`, `tm.Dispersion(...)` | `None` | Add native D3(BJ) or D4 energy, forces, strain derivative and atomic energies on CUDA (GPU) and CPU (host OpenMP float64) models; Metal raises `ValueError`. See {doc}`dispersion`. |

:::{note}
`precision="fp32"` runs on the CPU (with `sgemm`), CUDA and Metal. Metal requires it explicitly. Values other than `"fp64"` and `"fp32"` raise `ValueError`.
:::

`elements` is checked before preparing the engine: non-integers raise `TypeError`,
numbers outside `[0, 118]` raise `IndexError`, and elements absent from the model
raise `ValueError`. `model.species_of(numbers)` applies the same checks.

## Per call

`TurboMACE.compute(atoms, forces=True, stress=True, node_energy=False, max_atoms=None)` and the graph-level calls `compute_graph(g, forces=True, virial=True, node_energy=False, features=None)` and `compute_torch(..., forces=True, virial=True, features=None, node_energy=False, *, check_geometry=False)`.

| Option | Effect |
| --- | --- |
| `forces=True/False` | Skip forces to make the call cheaper. |
| `stress=True/False` (`virial=` in `compute_graph` and `compute_torch`) | Skip the stress. |
| `node_energy=True/False` | Also return atomic energies, in input atom order. |
| `max_atoms` (`compute` only) | Atoms per engine call on a CUDA model; the default is chosen from the free GPU memory, as in `relax`. Larger batches are split into consecutive chunks, and a chunk that runs out of memory is retried at half the size. Ignored on the CPU and Metal, and for calls under 128 atoms (which keep the host neighbour list). |
| `features` | Per-system features for models with embeddings; see {doc}`features`. |
| `check_geometry` | `compute_torch` only, default `False`. CUDA calls remain asynchronous with trusted geometry by default; `True` synchronizes and raises recoverable geometry errors. CPU/Metal always check geometry. CUDA `compute_graph` checks automatically after transferring outputs to the host. |

## Adapters

| Adapter | Options |
| --- | --- |
| `TurboMACECalculator(model, radial=, spline_tol=, skin=, neighbor_backend=)` | `radial` and `spline_tol` apply when `model` is a path (default `"spline"`, `1e-7`; loaded on the CPU in fp64). With an already loaded model, leave them unset: a value that differs from how the model was loaded raises `ValueError`. `skin` (default `0.5` Å; `0` rebuilds the neighbour list on every call) enables reuse of the neighbour list, also under a changing cell; `neighbor_backend` is `"native"`, `"vesin"` or `"cuda"` (the GPU cell list); the default is `"cuda"` for a CUDA model and `"native"` otherwise. When the cell is periodic in all directions the stress is computed together with the forces. |
| `TorchSimModel(model, ...)` | `device`, `dtype` (default `torch.float64`; MPS requires `torch.float32` explicitly), `skin` (default `0.5` Å; `0` rebuilds the neighbour list every call; reuse under a changing cell follows the strain rule in {doc}`torchsim`), `compute_forces`, `compute_stress`, `radial`, `spline_tol`, `neighbor_list_fn`. See {doc}`torchsim`. |
| `turbomace.relax.relax(structures, model, ...)` | `optimizer` (an object: default `LBFGS()`; `FIRE(...)`, `FIRE2(...)`, `FIRE2(abc=True)`, `BFGS(...)`, `CellAwareBFGS(...)` (bulk modulus in GPa), `LBFGSLineSearch(...)`, `BFGSLineSearch(...)`, `ConjugateGradient(...)`, `MDMin(...)`, `GradientDescent(...)`, `RFO(...)`, `TrustRegionQuasiNewton(...)`, `GPMin(...)`, `PreconLBFGS(...)`, `PreconFIRE(...)`, each with its own parameters), `cell` (a cell filter: default `ExpCell()`, with `pressure` in eV/Å^3, `mask`, `hydrostatic_strain`, `constant_volume`; `FrechetCell(..., cell_factor)`, `UnitCell(...)` (linear deformation gradient) and `StrainCell(...)` (strain only, fractional coordinates fixed) take the same options; `NoCell()` for a fixed cell), `fmax`, `steps`, `skin`, `max_atoms` (auto: free GPU memory, halved after an out-of-memory error; 4096 on the CPU), `max_systems`, `batching`, `serial_atoms`, `refill`, `return_stats`. A CUDA out-of-memory error during a step halves the atom budget and requeues the batch from its current geometry with fresh optimiser state; a single structure that still does not fit is returned as `failed` (no warning: it is reported in the result). See {doc}`relax`. |
| `turbomace.md.md(structures, model, ...)` | `ensemble` (an object: default `NVT(Langevin(friction=0.01))`; `NVE()`, `NVT(Bussi(tau=100))`, `NVT(Berendsen(tau=100))`, `NVT(Andersen(collision_frequency=0.01))`, `NVT(NoseHooverChain(tau=100, chain_length=3))`, `NVT(GJF(friction=0.01))`, `NVT(VECLangevin(friction=0.01))` (the non-splitting Langevin scheme of ASE's `Langevin`), `Contour(ContourExploration(energy_target, maxstep, angle_limit, parallel_drift))` (energy contour exploration), `NPT(thermostat, CRescale(pressure, compressibility, tau, anisotropic))`, `NPT(thermostat, BerendsenBarostat(pressure, compressibility, tau, mode))` (`mode` `"isotropic"` (default), `"orthorhombic"` or `"anisotropic"`; weak coupling, which does not sample the isothermal-isobaric ensemble: use it to equilibrate), `NPT(GJF(friction), LangevinPiston(pressure, compressibility, tau, friction, anisotropic))` (Langevin piston), `NPT(thermostat, IsotropicMTK(pressure, tau))` (also `MTK`, and `MaskedMTK(mask, ...)`; Martyna-Tobias-Klein, `tau` in fs), `NVT(MelchionnaThermostat(tau=25))`, `NPT(MelchionnaThermostat(tau), Melchionna(pressure, compressibility, tau, mask))` (Melchionna NpT; `mask` three or 3x3 symmetric 0/1 values); friction and collision frequency in 1/fs, times in fs, pressure in GPa, compressibility in 1/GPa), `temperature` (K, one or per structure), `timestep` (fs), `steps`, `seed`, `noise`, `fix_com`, `skin`, `max_atoms` (auto as for `relax`), `max_systems`, `log_interval`, `trajectory_interval`, `callback`, `return_stats`. A CUDA out-of-memory error halves the atom budget and continues the batch's structures from their last completed step; a single structure that still does not fit, or one whose energy or forces become non-finite, is returned as `failed` (no warning: it is reported in the result). See {doc}`md`. |

For `relax` and `md`, `max_atoms` and `max_systems` must be positive integers or
`None`; the same applies to `relax`'s `serial_atoms`. Relaxation requires finite,
positive `fmax` and positive integer `steps`. MD requires
nonnegative integer `steps` and `trajectory_interval`, and positive integer
`log_interval`. Invalid controls raise `ValueError` before simulation starts. The
ensemble, thermostat, barostat, optimiser and cell-filter classes check their own
arguments in their constructors (positive, finite; `ValueError`), and an ensemble,
optimiser or cell given as a string (the API before #48) raises `ValueError`.

## Engine

`model.engine.set_options(spline, tol, mem_budget, rmin=0.4)` sets the radial mode, tolerance, the coefficient-table budget per radial operation (default per device: 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 2 GiB on CPU, 512 MiB on Metal; `turbomace.load(..., spline_mem_budget=bytes)` sets it) and `rmin`, the distance below which the table accuracy is not enforced (it must be positive and below the cutoff; otherwise `ValueError`). The budget excludes other operations, host/device copies and workspaces; it is not a whole-engine memory limit. Past the budget the CPU and CUDA fall back to the exact radial MLP with a warning, and Metal raises an error asking you to raise the budget or `spline_tol`. Changing the radial mode or options on a prepared engine rebuilds the tables.

:::{note}
The spline memory budget behaviour for models with many elements or element-pair-dependent radials has not been tested at scale.
:::

On CUDA, `model.engine.auto_tile` (default `True`) runs interaction layers over receiver tiles when the untiled plan does not fit in free device memory; `model.engine.tile_rows = n` fixes the tile size (`0`: automatic or off), and `model.engine.keep_tiles` (`-1` automatic, `0`, `1`) chooses between keeping the tile values each layer's backward reads and recomputing them per tile (`TM_TILE_KEEP=0/1` sets the initial value). `model.engine.tf32` (default `False`) runs the float32 engine's dense layers on TF32 tensor cores (faster, less accurate; see {doc}`compute`). `model.engine.tile_geometry`, `lazy_tile_lists`, `keep_narrow`, `recompute_inputs` and `regrow_tiles` switch the other large-system memory/speed trade-offs individually; see the table in {doc}`compute`. `model.prepare_graph(...)` lets the engine own a neighbour list's graph so later `compute_torch` calls pass `sender=receiver=shifts=None` with `cells=`, and `model.engine.release_workspace()` frees the node arena and tile buffers until the next call. See {doc}`compute` (Large systems).

On CUDA, `model.engine.checkpointing = True` recomputes each interaction layer's internal values just before that layer's backward pass instead of keeping them from the forward pass. Results are bit-identical; on MACE-OMAT-0 medium it lowers device memory per atom by about 1.3x (fp32 71 to 55 KB/atom, fp64 132 to 100 KB/atom) and costs about 8% of the call time. It is off by default. `model.engine.memory_report()` returns the engine's device memory by category.

## Warnings

Fallbacks and unmet spline-accuracy targets produce a `turbomace.TurboMACEWarning` (a `UserWarning`), once per distinct message per model. The messages are also available as `model.notices` (empty before the first call, because the engine prepares lazily). The cases are:

| Where | Condition | Fallback |
|---|---|---|
| CPU | The spline tables exceed the memory budget (2 GiB by default on CPU) | The exact radial MLP, evaluated for every edge once per call in batched GEMMs (about 1.6 times slower than the tables on MACE-OMAT-0 medium; it keeps the radial weights and dW/dr of every edge, 2 x K values per edge and radial operation). Past `TM_REX_MB` (a quarter of the physical memory) it evaluates the MLP per edge inside each consumer, about 25 times slower |
| CUDA | The spline tables exceed the memory budget (1/16 of GPU memory between 512 MiB and 4 GiB by default) | The exact radial MLP on the GPU, about 2 times slower on MACE-OMAT-0 medium. It also keeps the radial weights and dW/dr of every edge (2 x K values per edge and radial operation: 15 KB per edge in fp32 and 30 KB in fp64 for MACE-OMAT-0 medium), which tiling cannot reduce, so it caps the system size (MACE-OMAT-0 medium on SrTiO3: about 60,000 atoms in fp32 or 30,000 in fp64 per 80 GB GPU). A system whose weights do not fit fails up front with an out-of-memory error that names the remedies |
| CUDA | A convolution or symmetric-contraction layer cannot use the NVRTC-specialised kernels (the model exceeds the size limits, or NVRTC compilation fails) | The generic CUDA kernels, several times slower |
| Metal | A convolution layer cannot use the model-specialised kernels (the run-time shader compilation fails) | The generic Metal kernels, several times slower |
| Metal | The symmetric contraction exceeds the specialisation limits (more than 160 stored monomials, 1500 entries per block, 64 input components or 4000 entries in total) | The generic Metal kernels, much slower |
| CPU | `TM_ISA=v3` or `v4` is set but the CPU does not support it or the module was not built; or a module exists but fails to import | The next best instruction-set module (the baseline one is 1.4-1.7 times slower) |
| CPU, CUDA, Metal | Refinement reaches 4096 intervals per segment without meeting `spline_tol` | Capped tables remain in use; the notice reports the missed target and sampled stored error |
| CPU, CUDA, Metal | Sampled stored-coefficient error exceeds `spline_tol`, including float rounding | Tables remain in use with an explicit accuracy notice; tightening the target cannot remove float rounding |
| `relax`, `Exp(solver="cg")` | The CG solve of the preconditioner reaches `max_iter` before `tol` | The last CG iterate is used, so `P^-1` is approximate (the relaxation still converges on forces, possibly in more steps). Raised by the optimiser through `warnings.warn`, not `model.notices` |

FP64 coefficients require eight bytes each, versus four for FP32/Metal. The memory
budget accounts for this difference. The sampled diagnostic checks both interval
endpoints and interior quarter/midpoints above `spline_rmin`; it is not a uniform
bound over all distances or a total-energy/force tolerance.

Choices you make yourself do not warn: `radial="exact"` and `TM_JIT=0` (CUDA and Metal). On CUDA the convolution with materialised weights (the Att block's feature-dependent weights, or the exact radial MLP) has its own NVRTC-specialised kernels (`TM_JIT_WM=0` keeps the generic ones for it, for A/B comparisons). To fail on a fallback, or to silence the messages:

```python
import warnings
import turbomace

warnings.simplefilter("error", turbomace.TurboMACEWarning)    # raise instead of falling back silently
warnings.simplefilter("ignore", turbomace.TurboMACEWarning)   # or hide them
```

## Environment variables

| Variable | Effect |
| --- | --- |
| `TM_PROFILE=1` | Per-op timings on the CPU engine and CUDA-event timings per op on the GPU engine; CPU-model dispersion prints its per-stage times to stderr. See below. |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (CUDA) or the model-specialised kernels (Metal) and use the generic ones. |
| `TM_JIT_WM=0` | CUDA: keep the generic convolution kernels for materialised weights (attention blocks, exact radial MLP); the other specialised kernels stay on (A/B). |
| `TM_ATT_MLP=0` | CPU and CUDA: the original attention edge MLP instead of the lean one (the output layer's GEMM writes the convolution weights directly and the cutoff mask scales the last hidden layer, so no `[E, K]` pre-activation, copy or gradient buffers exist). For A/B comparisons; with `apply_cutoff=True` the results are identical, otherwise they differ at rounding level. |
| `TM_ATT_OVW=0` | CPU and CUDA: zero the gradient of the attention convolution weights and add into it, instead of letting the convolution's receiver pass write every element (untiled CUDA runs without checkpointing or a halo; CPU runs without a halo). For A/B comparisons; results are identical. |
| `TM_ATT_PAIR=0` | Exporter (read by `export_model`): keep the per-edge `edge_mlp` op for the first attention block. By default a first attention block that reads the bare species embedding has its radial MLP exported as an element-pair radial (columns of the shared radial op, splined per present element pair like the NonLinear block's), since its input is then a function of r and the two species only. |
| `TM_SYMCON_DFS=0` | CPU and CUDA: per-block symmetric contraction kernels instead of the depth-first walk (A/B; the walk is 4.5x faster on CUDA for correlation 4, neutral for correlation 2-3, and on the CPU 5-8% faster for correlation 3 and 13-37% for correlation 4). |
| `TM_SYMCON_CHUNK=n` | CPU: channels per chunk of the depth-first symmetric contraction (default 32; 4, 8, 16, 32 or 64). With `TM_SYMCON_DFS=0`, `0` selects the whole-row kernels (default) and `n>0` chunked per-block kernels (A/B). |
| `TM_SYMCON_JIT_MAX=n` | CUDA: largest symmetric contraction (walk monomials plus coefficient entries, default 20000) compiled with NVRTC; larger ones use the generic depth-first kernels with a notice. `TM_SYMCON_JIT_PART=n` (default 2000) splits the NVRTC code into parts compiled in parallel. |
| `TM_REX=0` | CPU, exact radial MLP: evaluate the MLP per edge inside each consumer (the old path) instead of materialising the weights and dW/dr of every edge once per call with batched GEMMs (A/B) |
| `TM_REX_MB=n` | CPU, exact radial MLP: largest materialised weights + dW/dr per radial operation in MB (default a quarter of the physical memory); above it the per-edge path is used |
| `TM_REX_DIRECT=0` | CUDA, exact radial MLP: the previous layer kernels (last layer through the scratch and `k_rex_out`, per-group basis input) instead of the last GEMM writing straight into the weights (A/B) |
| `TM_TABLE_BATCH=0` | Spline table build (CPU and CUDA hosts): evaluate the radial MLP one distance at a time instead of in batched GEMMs (A/B) |
| `TM_TABLE_LEVEL=0` | Spline table build: search the intervals per segment with one task per segment walking its powers of two (A/B) instead of one task per (segment, element pair) at each power; same tables |
| `TM_TABLE_PAR=0` | Spline table build: zero the host table on one thread before the fill, and on CUDA interleave the device layout serially into a host vector (A/B); default: the fill tasks first-touch the table and the CUDA interleave runs in parallel into the device-typed buffer; same tables |
| `TM_TABLE_SIMD=0` | Spline table build: measure the stored-table error column by column instead of in one vectorised pass per sample point (A/B); same tables and error |
| `TM_GRAPH=0/1` | Force CUDA graph replay off or on. Default: automatic for systems under 256 atoms. |
| `TM_GRAPH_UPDATE=0` | CUDA: when graph replay is on, destroy and re-instantiate the captured graph after a neighbour-list rebuild (or any change of atom, edge or system counts) instead of updating the executable graph in place with `cudaGraphExecUpdate` (it falls back to instantiation when the update is refused). For A/B comparisons; the update saves about 0.15 ms per rebuild on A100. |
| `TM_PLAN=0` | CUDA and CPU: keep every node value (data and gradient) in its own buffer for the whole call instead of placing them in one arena by lifetime. For A/B comparisons and debugging; it uses about 2.6x more device memory on MACE-OMAT-0 medium (CPU: about 3x more memory for the values, 172 instead of 57 MB at 1080 atoms in fp32). On CUDA it also disables tiling. |
| `TM_OVERWRITE=0` | CPU: zero every gradient when its lifetime starts and accumulate into it, instead of letting the op that writes it first overwrite it (no zeroing). For A/B comparisons; results are identical and about 1% slower. |
| `TM_CONV_FUSE=0/1` | CPU and CUDA: run the conv sender pass (dE/dH) as a separate pass over the edges grouped by sender. By default, when every edge s->n has the reverse edge n->s with the negated vector (a full neighbour list) and the radial weights do not depend on the direction (spline tables or exact radial functions, not ordered element-pair tables or attention weights), the receiver pass of node n also forms dE/dH[n] from the reverse edges, which saves the sender pass's spline evaluations. Only the summation order changes. On CUDA it applies to untiled plans with the NVRTC kernels, the symmetry is checked on the device once per graph, and it is off by default: with two channels per receiver thread (128 channels) the extra registers made the receiver pass slower than the two passes together, and with three (MACE-OFF23 small) it was not faster either. `TM_CONV_FUSE=1` turns it on (CUDA), `0` turns it off (CPU). |
| `TM_CONV_CHUNK=n` | CPU: nodes per OpenMP dynamic-schedule chunk in the three conv node loops. Default `4` (it was 16, which left a long tail at about a thousand atoms on 16 threads: 5-7% slower complete call). For A/B comparisons. |
| `TM_NODE_DIV=0/1` | Density-normalised interaction blocks (MPA-0 style; also the NonLinear block): `0` runs the previous `node_div` kernels on the CPU and CUDA engines; `1` (CUDA) keeps the vectorised kernels but runs `edge_sum` as its own kernels. Default: on the CPU one parallel pass over the nodes for every irreps block, and `edge_sum` keeps the radial derivative of its forward for the backward (one value per edge); on CUDA 16-byte vector loads, and on untiled plans `edge_sum` computed inside `node_div` (the forward also without checkpointing). For A/B comparisons; energies are unchanged, forces and stress agree to rounding (the dE/drho sums run in a different order). |
| `TM_PAIR_GRID=0` | CPU and CUDA: build element-pair spline tables (Agnesi or Soft distance transforms, NonLinear blocks with pair inputs) on one grid shared by all pairs, as before #23, instead of a grid per pair. Per-pair grids meet the same `spline_tol` with 1.7-3.8x less table memory (MACE-OMAT-0 medium on SrTiO3: 1742 -> 464 MB in fp64; with 7 elements 8131 -> 2045 MiB; with 8 elements 2621 MiB, and 1979 MiB, inside the 2 GiB CPU budget, once pairs with equal radii share tables, `TM_PAIR_DEDUP`) and build 2-4x faster. For A/B comparisons. |
| `TM_PAIR_DEDUP=0` | Agnesi or Soft transforms without pair inputs: the radial MLP sees an element pair only through the sum of its covalent radii, so pairs with equal sums (Zr and Hf are both 1.75 A, so O-Zr and O-Hf, and Zr-Zr, Zr-Hf and Hf-Hf) share one table by default; results are bit-identical. This switch builds one table per unordered pair, for A/B (#23). |
| `TM_GRID_STEPS=0` | CPU and CUDA per-pair grids: use only power-of-two interval counts per segment (by default 5/8, 3/4 and 7/8 of the power of two are tried too). For A/B comparisons. |
| `TM_PAIR_SEGS=n` | CPU and CUDA per-pair grids: segments per pair grid (default 128; finer segments follow the steep short-range part more closely). Testing only. |
| `TM_ZBL_SKIP=0` | CPU and CUDA: evaluate the ZBL pair repulsion of every edge in full instead of returning before the exponentials for edges beyond the sum of the covalent radii (where the envelope is exactly zero). Results are bit-identical. For A/B comparisons. |
| `TM_NL_FUSE=0` | CPU and CUDA: models with `RealAgnosticResidualNonLinearInteractionBlock` keep `node_div`, `add` and `gate` as three ops instead of one fused `nl_gate` op (which forms `x = m1 / (a rho + b) + res` inside the gate kernel and narrows the `linear_res` output to the blocks it writes). Read when the model is loaded (`turbomace.model.lower`, the native `.tmace` reader). For A/B comparisons; results agree to rounding. Metal never fuses. |
| `TM_EMB_SYSTEM=0` | Joint embedding (charge/spin features): evaluate the per-atom embedding rows on the host and upload them on every call, instead of one row per system that is cached while the feature values do not change and gathered to the atoms by the CPU or CUDA engine. For A/B comparisons; results are identical. |
| `TM_INPUT_GRAPH=0` | CUDA: do not replay CUDA graphs for models with a node input (the joint embedding), as before; by default the input is copied into an engine-owned staging buffer like the positions, so small systems replay graphs. For A/B comparisons. |
| `TM_DEVICE_GRAPH_EDGES=n` | CUDA: build the internal graph on the GPU from `n` edges up (default `262144`; smaller graphs are sorted on the host). Both builds give identical graphs; `1` forces the GPU build (testing). |
| `TM_EEQ_MAX_BYTES=n` | CPU-model D4 dispersion: largest dense EEQ matrix in bytes (8 (N+1)^2 per system). Default: half of the physical memory. Above it the evaluation raises `RuntimeError`. Read when the dispersion context is created. |
| `TM_ISA=base\|v3\|v4` | Force a CPU instruction-set module. Unset selects the best supported module; unavailable forced variants warn and fall back to the baseline. |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy. On Metal also the pipeline thread limits (a register-pressure indicator) and the conv and symmetric-contraction sizes. |
| `TM_TIMING=1` | Metal: one line per call with host, encode, GPU and post-processing times and a dispatch census. |
| `TM_FASTMATH=0` | Metal: compile the specialised kernels without fast math (slower, strict IEEE rounding). |
| `TM_FUSE=1` | Metal: fuse the conv backward passes through a per-edge dE/dh buffer (slower than the default). |
| `TM_GPU_FORCES=1` | Metal host-array path: compute forces and the virial on the GPU in float32 instead of float64 on the host (no measurable gain). |
| `TM_RECV_J=n` | Metal: override the number of chunks per node in the conv receiver pass (debugging). |
| `OMP_NUM_THREADS` | Number of CPU threads. |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Needed to load some mace-torch checkpoints with torch 2.6 or later. The tests and the export command set it. |

`TM_PROFILE` and `TM_DEBUG` are read once per process, before the first call, and behave the same on the CPU and CUDA engines: they are on when set to anything except an empty value or `0`. `TM_JIT` and `TM_JIT_WM` disable NVRTC only for the exact value `0`. `TM_GRAPH` is parsed as an integer; unset means automatic. `TM_GRAPH_UPDATE` turns the in-place update off only for the exact value `0`. `TM_PLAN` turns the arena off only for the exact value `0`.

## Build time

Set CMake options with `-Ccmake.define.<NAME>=<VALUE>`. `TURBOMACE_CUDA`, `TURBOMACE_DISPERSION`, `TURBOMACE_OPENMP` and `TURBOMACE_NATIVE` also accept environment variables of the same name, for example `TURBOMACE_CUDA=OFF pip install -e .`. Script-specific environment variables are identified below.

| Option | Values | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` (default), `ON`, `OFF` | Build the CUDA backend (`AUTO` builds it when `nvcc` is found). |
| `TURBOMACE_DISPERSION` | `ON` (default), `OFF` | Include the integrated native D3/D4 component: the host (CPU) part with every backend, the CUDA part with the CUDA backend. No correction is applied unless requested at model load. |
| `TURBOMACE_METAL` | `AUTO` (default), `ON`, `OFF` | Build the Metal backend. `AUTO` builds it on macOS; `ON` fails elsewhere. Needs the Metal and MetalPerformanceShaders frameworks, not the offline Metal compiler. |
| `TURBOMACE_OPENMP` | `ON` (default), `OFF` | OpenMP threading on the CPU backend. |
| `TURBOMACE_NATIVE` | `ON`, `OFF` (default) | Compile with `-march=native`, for local builds only. |
| `TURBOMACE_CUDA_ARCH` | for example `80;90` | Read by `build_tools/build.sh`, which forwards it as `CMAKE_CUDA_ARCHITECTURES`. Also read by `scripts/cluster/build.sh`. |
| `CMAKE_BUILD_PARALLEL_LEVEL` | integer | Build parallelism for `build_tools/build.sh` (default 4). |
