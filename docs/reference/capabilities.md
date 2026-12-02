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
| Polar models (long-range electrostatics) | **yes**: also mace-torch's box around an open structure (`mixed_periodic`, `molecule_in_box`, and `pbc`, `slab` by default, #511) | **yes**: tiled up to the long-range stage; also mace-torch's box around an open structure (as on the CPU, #511): its k-vectors follow the positions, so such a call reads the positions back, rebuilds them and runs no CUDA graph; refused under a domain decomposition | **no**: not in the HIP build; loading a polar model raises `ValueError` naming the first polar op (#355) | **yes**: the six polar ops run on the host in fp64, synchronising the GPU before each | **no**: `NotImplementedError` at load: unsupported op kinds (#190) |
| MACEField models (uniform electric field: polarisation, Born charges, susceptibility; #545) | **yes**: the field blocks between the interaction layers on 0e and 1o hidden features (the checkpoints of mace-field's tutorial); `compute(response=True)`, the ASE properties, `FieldContributionCalculator` | **no**: `NotImplementedError` at load: the field blocks have no kernels on this backend yet (#545) | **no**: `NotImplementedError` at load: the field blocks have no kernels on this backend yet (#545) | **no**: `NotImplementedError` at load: the field blocks have no kernels on this backend yet (#545) | **no**: `NotImplementedError` at load: unsupported op kinds (#545) |
| MACELES models (latent Ewald long-range energy, monopole charges) | **yes**: native `lr_les` op (direct k-sum, erf pair sum for open structures): `compute`, the ASE calculator (`charges`), MD, relaxation, torch-sim, path-integral MD, committees and LAMMPS (CUDA on any number of ranks in a periodic box; the CPU and open boxes on one rank; not `turbomace/kk`); slabs raise (#544) | **yes**: as on the CPU, and `domains=` (the structure factors all-reduced over the ranks, #544) | **no**: `NotImplementedError` at load: the latent Ewald op has no kernels on this backend yet (#544) | **no**: `NotImplementedError` at load: the latent Ewald op has no kernels on this backend yet (#544) | **no**: `NotImplementedError` at load: unsupported op kinds (#544) |
| Sum of independent potentials (compute, MD, relaxation) | **yes** | **yes**: single device | **no**: CPU and CUDA only | **no**: CPU and CUDA only | **no**: CPU and CUDA only |
| Fixed-charge Ewald, PME and DSF potentials (compute, MD, relaxation) | **yes** | **yes**: single device | **no**: CPU and CUDA only | **no**: CPU and CUDA only | **no**: CPU and CUDA only |
| D3(BJ) / D4 dispersion | **yes**: host, fp64 | **yes**: on the GPU | **partial**: host fp64 correction on host-array and CPU-tensor calls; resident tensors raise | **yes**: host fp64 correction, also for `mps` tensors | **yes**: D3(BJ) on the card; D4 and ATM on the host in fp64 |
| FourierD3 (reciprocal-space D3(BJ), opt-in, fully periodic) | **yes**: native host fp64 | **yes**: native, cuFFT | **no**: CPU, CUDA and Metal (host) models | **yes**: host fp64 correction | **no**: `TypeError` at load: the card takes a `Dispersion` (D3(BJ), D4) only |
| Models outside the exporter's set: harmonics above l = 6, classes other than MACE, ScaleShiftMACE, MACELES, PolarMACE and MACEField, polar multipoles above l = 1, splined GTO integrals | **no**: the exporter raises | **no**: the exporter raises | **no**: the exporter raises | **no**: the exporter raises | **no**: the exporter raises |
| Joint embeddings (charge, spin) | **yes**: per-atom features from `atoms.arrays` (#431) | **yes**: per-atom features from `atoms.arrays` (#431), not with `domains=` | **yes** | **yes**: per-system rows gathered by the engine (#508) | **partial**: per-system features; a model with per-atom features raises `NotImplementedError` at load (#431) |
| Mixed heads in one batch (a head per structure) | **yes**: programs exported with `heads=`; the head from `atoms.info['head']`, torch-sim's `state.system_extras['head']` (#516) | **no**: a program with several heads runs its default head for every structure, with a warning; `load(..., head=...)` chooses one (#549) | **no**: a program with several heads runs its default head for every structure, with a warning; `load(..., head=...)` chooses one (#549) | **no**: a program with several heads runs its default head for every structure, with a warning; `load(..., head=...)` chooses one (#549) | **no**: `NotImplementedError` at load; `load(..., head=...)` chooses one (#549) |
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
| Per-atom virials: `compute(atom_virial=True)`, ASE `stresses`, torch-sim `per_atom_stresses` (#477) | **partial**: polar models and dispersion corrections raise `ValueError` | **partial**: as on the CPU | **no**: `NotImplementedError`; the ASE calculator does not list `stresses` | **partial**: as on the CPU (#513): float64 from host arrays, float32 on resident `mps` tensors | **no**: `compute` has no `atom_virial`; the ASE calculator does not list `stresses` |
| Batched MD and relaxation | **yes** | **yes**: state on the GPU | **no**: `NotImplementedError`; use the ASE calculator | **yes**: float32 `mps` state from 1024 atoms per call (MD), 6144 (relaxation) and 192 (BFGS); float64 host state below that, for polar models and for the components without an `mps` path (`TM_METAL_STATE`) | **yes**: state on the host; `GaudiModel.md_nve`, `md_nvt` and `relax_fire` keep it on the card at any list size, `md_nve` and `relax_fire` also for a batch (#168) |
| Path-integral MD | **yes** | **yes** | **no**: `NotImplementedError`: not qualified on AMD (#269) | **yes**: state on the host | **yes**: state on the host (CPU tensors); checked against the CPU engine on H2O, 4 beads |
| Vibrations and phonons | **yes** | **yes** | **yes**: host-batched forces | **yes** | **yes** |
| Vibrations with constraints other than FixAtoms, FixCartesian, FixedPlane and FixedLine; constrained Phonons | **no**: `ValueError`: a partial constraint keeps an atom's free directions (#431), others have no per-atom free directions; phonons are the periodic crystal's modes with every atom free | **no**: `ValueError`: a partial constraint keeps an atom's free directions (#431), others have no per-atom free directions; phonons are the periodic crystal's modes with every atom free | **no**: `ValueError`: a partial constraint keeps an atom's free directions (#431), others have no per-atom free directions; phonons are the periodic crystal's modes with every atom free | **no**: `ValueError`: a partial constraint keeps an atom's free directions (#431), others have no per-atom free directions; phonons are the periodic crystal's modes with every atom free | **no**: `ValueError`: a partial constraint keeps an atom's free directions (#431), others have no per-atom free directions; phonons are the periodic crystal's modes with every atom free |
| Autograd op `torch_op.energy` (first derivatives) | **yes** | **yes** | **yes**: resident ROCm tensors | **yes**: `mps` tensors in fp32 | **yes**: CPU tensors |
| Second derivatives through `torch_op.energy` (`create_graph=True`, Hessians) | **partial**: served by the training path (slow) for `radial="exact"` fp64 models; `RuntimeError` for the default spline radial | **partial**: served by the training path on the model's GPU for `radial="exact"` fp64 models (#516); `RuntimeError` for the spline radial or fp32 | **no**: `RuntimeError` | **no**: `RuntimeError` | **no**: `RuntimeError` |
| Training path `training.TrainableProgram` (any-order derivatives, weight gradients) | **partial**: pure torch in float64 with the exact radial MLP, much slower than the engine; no polar models or dispersion | **partial**: the same pure-torch path on CUDA tensors (`.to("cuda", dtype)`, fp64 or fp32) | **no**: not supported; `ValueError` unless the tensors are on the weights' device | **no**: not supported; `ValueError` unless the tensors are on the weights' device | **no**: not supported; `ValueError` unless the tensors are on the weights' device |
| `torch_op` gradients with respect to shifts, cells, total charges or external fields | **no**: `ValueError`: positions only; model weights are not torch parameters | **no**: `ValueError`: positions only; model weights are not torch parameters | **no**: `ValueError`: positions only; model weights are not torch parameters | **no**: `ValueError`: positions only; model weights are not torch parameters | **no**: `ValueError`: positions only; model weights are not torch parameters |
| Charge and spin inputs through MD, relaxation, PIMD and `torch_op` | **yes**: read from `atoms.info` as `compute` reads them; `torch_op.energy` takes `features` or `total_charges`/`total_spins` | **yes**: also `domains=`, from the `ase.Atoms` input; a `DistributedAtoms` input has no `info` and gets the defaults (charge 0, spin 1) | **yes**: `torch_op.energy`; HIP has no MD or relaxation drivers | **yes** | **partial**: `compute`, `compute_graph` and `compute_torch` take `features`; `md_nve` raises `ValueError`; not checked through MD, relaxation or PIMD |
| torch-sim model | **yes** | **yes** | **no**: `NotImplementedError` | **yes**: `mps` tensors in fp32; the neighbour list is built on the host | **yes**: state on `device='cpu'` |
| LAMMPS `pair_style turbomace` | **yes**: polar models on one rank, with `charge`, `spin` and `efield` keywords (#554); MACELES models on one rank (#544) | **yes**: also KOKKOS; polar models with `pair_style turbomace` with `charge`, `spin` and `efield` keywords: fully periodic boxes on any number of ranks (#429), open and slab boxes on one rank (#554); MACELES models in periodic boxes on any number of ranks, open boxes on one rank, not with KOKKOS (#544) | **no**: `device` takes cuda, metal, cpu or auto | **partial**: fp32; any number of MPI ranks, the layer features exchanged through host memory (#513); polar models as on the CPU (#554; tested on an M1 Max in periodic, slab and open boxes, with and without a field); MACELES models raise at load (#544) | **no**: `device` takes cuda, metal, cpu or auto |
| LAMMPS with per-atom virials, dispersion or per-atom input features | **partial**: per-atom virials (`compute stress/atom`) work; per-atom input features raise (fix a charge and spin at export); D3 through LAMMPS's own pair style; no D4, whose EEQ charges are a global solve (#429) | **partial**: as on the CPU; `pair_style turbomace/kk` raises for per-atom virials | **n/a**: no HIP device in LAMMPS | **partial**: per-atom virials (`compute stress/atom`) work on one and several ranks (#513); per-atom input features raise (fix a charge and spin at export); no D4 (#429) | **n/a**: no Gaudi device in LAMMPS |

## Several devices

| Feature | CPU | CUDA | HIP (experimental) | Metal | Gaudi2 (in development) |
| --- | --- | --- | --- | --- | --- |
| Domain decomposition (`domains=`) | **no**: `ValueError`: needs CUDA | **yes**: fully periodic structures; polar (#427) and MACELES (#544) models with their long-range sums all-reduced over the ranks | **no**: `NotImplementedError` | **no**: `ValueError`: needs CUDA | **partial**: host-staged halo exchange (gloo), `pin_rank` per rank; fully periodic, no dispersion |
| `MultiGPU` (batches over devices) | **no**: `MultiGPU` raises `ValueError` at construction | **yes** | **partial**: inference only: its MD and relaxation raise | **no**: `MultiGPU` raises `ValueError` at construction | **yes**: through `turbomace.gaudi.MultiHPU`: one worker process per card |
<!-- capability-matrix:end -->

## Intentional boundaries

These are limits of the hardware or of the design, not work waiting to be done.

- **Metal is fp32 only.** Apple GPUs have no fp64 arithmetic. `load(..., device="metal", precision="fp64")` raises
  `ValueError`. Positions, cells and the host-side long-range and dispersion sums stay in float64; the network values
  and the engine's outputs on the GPU are float32.
- **Domain decomposition and `MultiGPU` are CUDA features** (`MultiGPU` also runs HIP inference). One structure over
  several devices needs the halo exchange between ranks, which exists for CUDA only. `MultiGPU` raises `ValueError` at construction
  for CPU and Metal models.
- **Metal has no tiling, checkpointing, counts-only graphs or graph replay.** Tiling and checkpointing exist for the
  memory of very large systems on CUDA and HIP; counts-only graphs exist so that a fully tiled CUDA plan can
  regenerate every tile's edges. Metal's engine is not tiled, so `prepare_graph_counts` and `set_cell_list` raise
  `NotImplementedError`; the GPU cell-list search (`prepare_graph_search`) builds a stored graph without host edge
  arrays instead.
- **Metal's polar and dispersion corrections run on the host in float64**, so each polar op waits for the GPU
  ({doc}`../guide/polar`, {doc}`../guide/dispersion`).
- **LAMMPS on several ranks with Metal exchanges through host memory** (Apple GPUs have no GPU-aware MPI): each
  exchange waits for the GPU, and the ranks of one Mac share its GPU ({doc}`../guide/lammps`).
- **The engines provide first derivatives only.** `torch_op.energy` has a hand-written first-order VJP;
  `create_graph=True` and Hessians are served by the slow training path for CPU float64 `radial="exact"` models and raise `RuntimeError` otherwise ({doc}`../guide/compute`). The VJP is with respect to the
  positions only: shifts, cells, total charges and external fields that require gradients raise `ValueError`, and the
  exported weights are fixed. Second derivatives and weight gradients (training) come from
  `turbomace.training.TrainableProgram` ({doc}`../guide/training`), which evaluates the program in plain torch on
  the CPU, much more slowly than the engines.
- **The exporter supports a fixed set of models**: MACE, ScaleShiftMACE, MACELES (monopole latent charges; CPU and
  CUDA engines, {doc}`../guide/maceles`) and PolarMACE, spherical harmonics up to
  l = 6 (the generated native kernels), polar multipoles and field features up to l = 1, and analytic GTO radial
  integrals. Anything else raises at export ({doc}`../guide/export`).
- **HIP runs inference from the host or from ROCm tensors.** It has no MD or relaxation drivers, torch-sim model,
  LAMMPS device, domain decomposition or device neighbour list, and the path-integral driver rejects a HIP model
  until it is qualified on AMD (#269).

## Known gaps

Rows marked **gap** are not boundaries. Nothing rejects the request, so it is easy to run it and get a wrong or
unqualified result.

None at present. The last one, PIMD with a HIP model, now raises `NotImplementedError` (#355).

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
