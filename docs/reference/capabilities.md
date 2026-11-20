# Capability matrix

What works on which backend. Rows are features, columns are backends. The table is the single place where the
boundaries are written down; the guide pages explain each feature, and {doc}`configuration` lists the options.
The source of the table is `python/turbomace/_capabilities.py`, and `tests/interfaces/test_capabilities.py` keeps it
honest (see "How the table is checked").

| Cell | Meaning |
| --- | --- |
| **yes** | Supported. |
| **partial** | Supported with the limit named in the cell. |
| **no** | Rejected: the request raises, or the option does not exist on that backend. |
| **gap** | Not supported, and nothing rejects the request. A defect or an unchecked path, tracked in the issue named in the cell. |
| **n/a** | The question does not arise on that backend. |

The HIP backend is experimental (qualified on one GPU type, the MI210, with synthetic models; see {doc}`../accuracy`).
The Gaudi2 backend (`device="hpu"`, {doc}`../guide/gaudi`) is in development on branch `gaudi_dev`; its cells were
checked on Sol's Gaudi2 nodes against the CPU engine.
Hardware evidence for CUDA and HIP is recorded in the qualification reports, not here.

<!-- capability-matrix:begin -->
## Model options

| Feature | CPU | CUDA | HIP (experimental) | Metal | Gaudi2 (in development) |
| --- | --- | --- | --- | --- | --- |
| fp64 network values | **yes** | **yes** | **yes** | **no**: Apple GPUs have no fp64; `load` raises `ValueError` | **no**: the card computes in float32; `load` raises `ValueError` |
| fp32 network values | **yes** | **yes**: optional TF32 | **yes** | **yes**: the only precision | **yes**: the only precision |
| Splined radial functions | **yes** | **yes** | **yes** | **yes** | **yes**: the default spline options |
| Exact radial MLP | **yes** | **yes** | **yes** | **yes**: also the fallback, with a warning, when the spline tables exceed `spline_mem_budget` | **no**: `ValueError` |
| Polar models (long-range electrostatics) | **yes** | **yes**: untiled; no checkpointing or graph replay | **no**: not in the HIP build; loading a polar model raises `ValueError` naming the first polar op (#355) | **yes**: the six polar ops run on the host in fp64, synchronising the GPU before each | **no**: `NotImplementedError` at load: unsupported op kinds (#190) |
| D3(BJ) / D4 dispersion | **yes**: host, fp64 | **yes**: on the GPU | **partial**: host fp64 correction on host-array and CPU-tensor calls; resident tensors raise | **yes**: host fp64 correction, also for `mps` tensors | **yes**: D3(BJ) on the card; D4 and ATM on the host in fp64 |
| Joint embeddings (charge, spin) | **yes** | **yes** | **yes** | **yes**: per-atom rows | **yes** |
| NonLinear (fused `nl_gate`) and attention blocks, ZBL | **yes** | **yes** | **yes** | **yes** | **partial**: NonLinear (gate) blocks and ZBL; attention blocks raise `NotImplementedError` at load |
| `num_threads` (OpenMP threads per model) | **yes** | **no**: `ValueError` | **no**: `ValueError` | **no**: `ValueError` | **gap**: `load(device='hpu', num_threads=...)` ignores it; host threads follow `OMP_NUM_THREADS` |

## Engine features

| Feature | CPU | CUDA | HIP (experimental) | Metal | Gaudi2 (in development) |
| --- | --- | --- | --- | --- | --- |
| Device-resident tensors in `compute_torch` | **n/a**: CPU tensors | **yes** | **partial**: ROCm PyTorch and a rebuilt extension; no dispersion | **yes**: `mps` tensors in fp32 | **n/a**: no torch device for the card: `compute_torch` takes CPU tensors |
| `prepare_graph` (engine-owned graph) | **yes**: host | **yes** | **partial**: resident tensors, rebuilt extension | **yes**: host sort; the GPU search builds it without edge arrays | **yes**: host |
| Counts-only graphs (`prepare_graph_counts`, `set_cell_list`) | **no**: `ValueError` | **yes**: for fully tiled plans that regenerate edges | **no**: `NotImplementedError` | **no**: `NotImplementedError`: the engine is not tiled | **no**: no such method |
| Neighbour list and graph built on the device | **n/a**: host lists | **yes**: `batched_neighbor_list` | **no**: host lists; `neighbor_backend='cuda'` raises | **partial**: GPU cell-list search (`prepare_graph_search`) for the drivers; `compute(atoms)` builds on the host | **partial**: host lists; skin lists below 2^17 edges form their edge geometry on the card |
| Receiver tiling and tile budgets | **no**: no such engine option | **yes**: automatic | **partial**: explicit `tile_rows`; `auto_tile` rejects true | **no**: no such engine option | **partial**: only the R1 radial buffers are tiled (`r1_budget`), R0 beyond it; no receiver tiling |
| Checkpointing (recompute layers in backward) | **no**: no such engine option | **yes** | **yes**: opt-in | **no**: no such engine option | **no**: no such option |
| CUDA-graph replay | **n/a**: a CUDA feature | **yes**: small systems, `TM_GRAPH` | **no**: eager execution | **no**: not implemented | **n/a**: a CUDA feature; launch plans replay recorded steps below 2^17 edges |

## Frontends and workflows

| Feature | CPU | CUDA | HIP (experimental) | Metal | Gaudi2 (in development) |
| --- | --- | --- | --- | --- | --- |
| ASE calculator, `compute(atoms)` | **yes** | **yes** | **yes**: host neighbour lists | **yes** | **yes**: skin lists, device geometry below 2^17 edges |
| Batched MD and relaxation | **yes** | **yes**: state on the GPU | **no**: `NotImplementedError`; use the ASE calculator | **yes**: float32 `mps` state from 1024 atoms per call (MD), 6144 (relaxation) and 192 (BFGS); float64 host state below that, for polar models and for the components without an `mps` path (`TM_METAL_STATE`) | **yes**: state on the host; `GaudiModel.md_nve` keeps NVE on the card |
| Path-integral MD | **yes** | **yes** | **gap**: not offered and not tested; a HIP model is not rejected and would take the CPU-tensor path | **yes**: state on the host; polar models rejected on every backend | **yes**: state on the host (CPU tensors); checked against the CPU engine on H2O, 4 beads |
| Vibrations and phonons | **yes** | **yes** | **yes**: host-batched forces | **yes** | **yes** |
| Autograd op `torch_op.energy` (first derivatives) | **yes** | **yes** | **yes**: resident ROCm tensors | **yes**: `mps` tensors in fp32 | **yes**: CPU tensors |
| Second derivatives (`create_graph=True`, Hessians) | **no**: `RuntimeError` | **no**: `RuntimeError` | **no**: `RuntimeError` | **no**: `RuntimeError` | **no**: `RuntimeError` |
| Charge and spin inputs through MD, relaxation, PIMD and `torch_op` | **yes**: read from `atoms.info` as `compute` reads them; `torch_op.energy` takes `features` or `total_charges`/`total_spins` | **partial**: `domains=` does not forward them and raises `NotImplementedError` for a charge or spin other than 0 and 1 (#355) | **yes**: `torch_op.energy`; HIP has no MD or relaxation drivers | **yes** | **partial**: `compute`, `compute_graph` and `compute_torch` take `features`; `md_nve` raises `ValueError`; not checked through MD, relaxation or PIMD |
| torch-sim model | **yes** | **yes** | **no**: `NotImplementedError` | **yes**: `mps` tensors in fp32; the neighbour list is built on the host | **yes**: state on `device='cpu'` |
| LAMMPS `pair_style turbomace` | **yes** | **yes**: also KOKKOS | **no**: `device` takes cuda, metal, cpu or auto | **partial**: one MPI rank, fp32; polar models are not supported by the pair style on any backend | **no**: `device` takes cuda, metal, cpu or auto |

## Several devices

| Feature | CPU | CUDA | HIP (experimental) | Metal | Gaudi2 (in development) |
| --- | --- | --- | --- | --- | --- |
| Domain decomposition (`domains=`) | **no**: `ValueError`: needs CUDA | **yes**: fully periodic structures | **no**: `NotImplementedError` | **no**: `ValueError`: needs CUDA | **partial**: host-staged halo exchange (gloo), `pin_rank` per rank; fully periodic, no dispersion |
| `MultiGPU` (batches over devices) | **no**: CUDA and HIP devices only; `compute` fails inside torch, with no message of its own | **yes** | **partial**: inference only: its MD and relaxation raise | **no**: CUDA and HIP devices only; `compute` fails inside torch, with no message of its own | **yes**: through `turbomace.gaudi.MultiHPU`: one worker process per card |
<!-- capability-matrix:end -->

## Intentional boundaries

These are limits of the hardware or of the design, not work waiting to be done.

- **Metal is fp32 only.** Apple GPUs have no fp64 arithmetic. `load(..., device="metal", precision="fp64")` raises
  `ValueError`. Positions, cells and the host-side long-range and dispersion sums stay in float64; the network values
  and the engine's outputs on the GPU are float32.
- **Domain decomposition and `MultiGPU` are CUDA features** (`MultiGPU` also runs HIP inference). One structure over
  several devices needs the halo exchange between ranks, which exists for CUDA only. `MultiGPU` does not reject a CPU
  or Metal model when you build it: `compute` then fails inside PyTorch (`torch.cuda.device`) with a message about the
  device type, not about `MultiGPU`.
- **Metal has no tiling, checkpointing, counts-only graphs or graph replay.** Tiling and checkpointing exist for the
  memory of very large systems on CUDA and HIP; counts-only graphs exist so that a fully tiled CUDA plan can
  regenerate every tile's edges. Metal's engine is not tiled, so `prepare_graph_counts` and `set_cell_list` raise
  `NotImplementedError`; the GPU cell-list search (`prepare_graph_search`) builds a stored graph without host edge
  arrays instead.
- **Metal's polar and dispersion corrections run on the host in float64**, so each polar op waits for the GPU
  ({doc}`../guide/polar`, {doc}`../guide/dispersion`).
- **LAMMPS on Metal runs on one MPI rank**, because the Metal engine has no exchange of layer features between ranks
  ({doc}`../guide/lammps`).
- **Second derivatives are not provided on any backend.** `torch_op.energy` has a hand-written first-order VJP;
  `create_graph=True` and Hessians raise `RuntimeError` ({doc}`../guide/compute`).
- **HIP runs inference from the host or from ROCm tensors.** It has no MD or relaxation drivers, torch-sim model,
  LAMMPS device, domain decomposition or device neighbour list.

## Known gaps

Rows marked **gap** are not boundaries. Nothing rejects the request, so it is easy to run it and get a wrong or
unqualified result.

- **PIMD with a HIP model.** The path-integral driver does not reject a HIP model and has not been run with one; it
  is not offered.

## Simulation state on Metal

Metal MD and relaxation keep their state (positions, velocities, forces, cells, thermostat, barostat and optimiser
state) as float32 `mps` tensors that the engine reads in place, with the GPU cell-list search building the graph,
once an engine call has at least 1024 atoms (MD), 6144 (relaxation) or 192 (the dense-Hessian BFGS and
CellAwareBFGS). Below that, and for polar models, constraints, replica exchange, HMA and the components without an
`mps` path, the state stays in float64 on the host and only the model evaluation runs on the GPU.
`TM_METAL_STATE=auto` (default), `mps` (any size; raises for runs it does not cover) or `cpu` selects it. Logged and
final energies are summed in float64 either way. PIMD keeps its state on the host. On CUDA the state lives on the GPU.

## How the table is checked

`tests/interfaces/test_capabilities.py` runs in a few seconds and checks four things.

- **The page equals the table.** The tables between the markers above are exactly what
  `python -m turbomace._capabilities` prints; after changing `_capabilities.py`, paste its output there.
- **Every "no" and "gap" cell names evidence.** CPU and Metal cells (Metal only on a Mac) are probes that call
  the API on a tiny model and check that it raises, or that the engine has no such option. CUDA and HIP cells are
  source checks: the message or marker of the guard must still be in the code. A "gap" probe or source check
  fails when the gap is closed, so the cell has to be updated.
- **Probe names resolve**, and CUDA and HIP cells never rely on a probe that needs the device.
- **The page is linked** from the reference index and the README.

The test does not run CUDA or HIP code, and a **yes** cell is not tested beyond the few that fit in seconds (fp32
and the exact radial MLP on CPU and Metal). The parity and qualification tests under `tests/` and the reports in
{doc}`../accuracy` are the evidence for the numerical claims.
