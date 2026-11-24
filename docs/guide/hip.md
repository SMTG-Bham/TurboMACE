# AMD GPUs with HIP / ROCm

The experimental HIP backend runs MACE inference on AMD GPUs in fp64 or fp32, with
exact or spline radial functions. It is a separate Linux extension; see
{doc}`../getting-started/installation` for the build command. A missing or incompatible
extension raises an error instead of selecting another inference backend.

MI210 (`gfx90a`, wave64, ROCm 6.3.4) qualification covers the workflows listed below.
Radeon/wave32 remains unqualified, and some trained-model accuracy cases remain unresolved.
See {doc}`../accuracy` for those limits and the {doc}`../reference/capabilities` for current
backend boundaries.

## Choose a workflow

| Workflow | HIP support |
| --- | --- |
| `compute(ase.Atoms)` or a batch | Synchronous host arrays; host neighbour lists; energy, forces, stress and per-atom energy. |
| `compute_graph(Graph)` | Synchronous host arrays and explicit Cartesian shifts. |
| ASE calculator | Host-array evaluation, including ASE-driven optimisation and MD. |
| `compute_torch` with CPU tensors | Host staging; explicit Cartesian shifts; float64 geometry and outputs. |
| `compute_torch` with resident ROCm tensors | Caller streams, reusable outputs, integer image shifts and prepared graphs. |
| `torch_op.energy` | First-order position derivatives, including resident ROCm tensors. |
| `MultiGPU.compute` | Independent models on explicit HIP devices; see {doc}`multi-gpu`. |
| `Vibrations` and `Phonons` | Host force-evaluation workflow; see {doc}`vibrations`. |
| D3/D4 dispersion | Explicit host correction for host arrays/CPU tensors; resident correction is unsupported. |
| TurboMACE `MD`, `Relaxation`, PIMD, domain decomposition and `TorchSimModel` | Unsupported; these reject HIP models. |
| Polar models, mixed-head programs, `SumModel` and `Electrostatics` | Unsupported; see {doc}`../reference/capabilities`. |
| LAMMPS | No HIP device; see {doc}`lammps`. |

The default engine uses generic kernels and eager execution, without TF32. Optional HIPRTC
node-add preparation and HIP graph replay are separate experimental opt-ins; see
{doc}`hip-runtime-preparation` for their restrictions and acceptance status. CUDA-specific
controls do not enable CUDA kernels or memory policies on HIP.

## Host arrays and batching

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="hip:0", precision="fp32")
atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
result = model.compute(atoms, node_energy=True)
print(result["energy"], result["forces"].shape)
```

Host-only inference does not require PyTorch. If PyTorch is installed, the HIP loader imports it
first so both components share one HIP runtime. Model construction pins the native device;
positions, Cartesian shifts and outputs are float64 in either feature precision.
Host calls finish all transfers and evaluation before returning.

For batches, `max_atoms` bounds the atoms submitted in one call. The automatic budget
uses native HIP free memory, including allocations outside TurboMACE. A structure is
never split: one larger than the budget is evaluated alone. On a typed
`turbomace._hip.OutOfMemoryError`, `compute` releases workspace and reduces the batch;
subsequent retries group structures by their exact species sets to avoid unused tables.
Completed structures are retained, and results return in their original order. A single
structure gets one retry with its own species before the allocation failure propagates.
Other runtime errors are not treated as allocation failures.

For repeated `compute_graph` calls, use `turbomace.next_graph_version()` and retain that
nonnegative version only while species, system and edge values are unchanged. Host array
addresses may change without forcing an upload; the version is your promise that their
contents have not changed. Positions and Cartesian shifts are uploaded each call.
Negative versions rebuild every time. Workspace release, errors and entry through the
resident/prepared route invalidate host-upload reuse.

An explicit `dispersion=tm.Dispersion(...)` adds float64 host D3/D4 after HIP output
readback. The selected CPU extension must include dispersion. `compute` supplies cells,
periodic flags and charges from ASE structures; lower-level calls must supply the metadata
described in {doc}`dispersion`. Resident requests with dispersion raise instead of returning
a MACE-only result or downloading implicitly.

## Resident ROCm tensors

Import and initialise ROCm PyTorch before constructing a resident HIP model. If ROCm
Torch is installed, the HIP loader imports it before the native extension, and initialises ROCm
Torch before model construction. Loading two different HIP runtimes can leave one without device
access. A host-only installation without PyTorch remains supported. Native device selection is `hip:N`, while ROCm
PyTorch names the same device `cuda:N`. An imported ROCm Torch build also makes a
`cuda:N` model selection map to HIP. The native HIP runtime and Torch's compiled ROCm
major/minor versions must agree.

```python
import torch
import turbomace as tm
from ase.build import bulk
from turbomace.neighbors import build_graph

torch.cuda.init()  # this must be a ROCm PyTorch build
model = tm.load("model.tmace", device="hip:0", precision="fp64")
atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
g, _, _ = build_graph([atoms], model.r_max, model.species_of)

def resident(array):
    return torch.as_tensor(array, device="cuda:0").contiguous()

pos, species, system = map(resident, (g.positions, g.species, g.system))
sender, receiver, shifts = map(resident, (g.sender, g.receiver, g.shifts))
version = tm.next_graph_version()
result = model.compute_torch(pos, species, system, sender, receiver, shifts,
                             g.n_systems, version=version, check_geometry=True)
```

Geometry and outputs are float64, and index tensors are int32, in both feature precisions.
All tensors must have contiguous strided layouts on the model's device, valid logical
storage extents, and resolved negative/conjugate bits. Public atom and edge counts must
fit int32; CUDA's counts-only graphs with larger edge counts are not available here.

`out=(energy, forces, virial)` reuses those output buffers. A fourth `node_energy` tensor
can reuse per-atom output too; with three entries it is allocated separately when requested.
Use `None` for disabled outputs. Output buffers cannot overlap inputs, features or each
other, and cannot require gradients. `compute_torch` itself returns detached results;
for derivatives use `torch_op.energy` ({doc}`interfaces`). Model weights, shifts, cells and
total charges are fixed inputs; higher derivatives are unsupported.

Host or resident embedding features follow the model's metadata. Resident features must
be contiguous, and embeddings run in float64 on the device. Finiteness/category validation
reads scalar status on the caller stream, so features can introduce synchronization without
transferring whole arrays to the host.

### Graph ownership and changing cells

`model.prepare_graph(species, system, sender, receiver, image_shifts, n_systems, version)`
copies resident int32 topology and image indices into engine ownership. Later calls may
pass `sender=receiver=shifts=None` with the same version/counts and current float64
`cells` of shape `(S, 3, 3)`. Integer image shifts can also be supplied directly with cells;
each Cartesian shift uses the receiver system's row-vector cell.

Explicit preparation always replaces topology, even when a version is reused. For cached
compute calls, species/system/edges and image indices remain immutable until the version
changes or the graph is prepared again; positions and cells may change every call. Host,
explicit-resident and prepared calls use separate graph generations. Replacing an owned
graph or changing counts/version invalidates prepared use.

Input edge buffers may be released after submission through Torch's stream-aware allocator.
Old extensions lacking resident, caller-stream or prepared-graph capabilities reject those
operations explicitly; rebuild the extension from the same TurboMACE version.

### Streams, checks and concurrency

Calls enqueue on `torch.cuda.current_stream()` for the model's device. The caller must
order external producers and consumers with events or `wait_stream`; successive calls on
one model are event-ordered across streams. Caller-owned stream handles must remain valid
until completion. Workspace release and destruction wait for queued engine work.

Warmed, untiled calls with an unchanged nonnegative graph version, allocated workspaces
and `check_geometry=False` can enqueue asynchronously. First use, changed topology and
the default `version=-1` may block: graph preparation currently copies indices to the host
sorter. Feature validation and `check_geometry=True` also synchronize. Tiled list/enqueue
behaviour is outside the asynchronous measurement scope.

`model.engine.check_geometry()` waits for the last call and reports geometry errors;
`model.engine.synchronize()` waits without checking geometry. Metadata validation alone
does not check positions or edge lengths.

Concurrent host/resident calls from separate threads on one model fail fast. Use independent
model instances for parallel work, and serialize direct `model.engine` controls with model
calls. See {doc}`multi-gpu` for the supported multi-device wrapper.

## Memory controls

The default is untiled execution with checkpointing off. These controls require the normal
arena planner; `TM_PLAN=0` disables checkpoint replay and rejects positive tile sizes.
The complete attributes are listed in {doc}`../reference/configuration`.

### Explicit receiver tiling

```python
model.engine.tile_rows = 1024     # choose a receiver-row limit for this workload
model.engine.keep_tiles = -1     # retain backward values if memory permits
model.engine.lazy_tile_lists = 1  # construct receiver tile lists on demand
result = model.compute(atoms)
report = model.engine.memory_report()
```

`tile_rows=0` is untiled. `auto_tile` only accepts false. `keep_tiles` accepts `-1`
(automatic), `0` (replay) or `1` (retain); `lazy_tile_lists` accepts `0` (eager, default)
or `1` (lazy), not `-1`. `release_workspace()` refreshes automatic retention even when
graph dimensions are unchanged.

During a synchronous host call, a typed allocation failure under automatic retention
retries once with replay, then restores the automatic setting. Explicit keep/replay failures
propagate. Resident calls propagate allocation failures after caller-stream cleanup; they
do not use this host retry.

Exact radial weights/derivatives, geometry and virials still have full-graph allocations,
so tiling cannot make every graph fit. CUDA's `TM_REX_VIEW` and `TM_TILE_LOCAL_IDS` switches
do not change HIP's allocation or index policies.

When assessing a plan, check both `tile_arena > 0` and `tile_layer_count > 0`; not every
segment can be tiled. `memory_report()` also exposes `tile_keep_mask`, `tile_lists_lazy`,
`tile_kept_value_bytes`, `tile_keep_fallbacks` and `tile_keep_fallback_active`.
Kept-value bytes overlap `node_values`; adding overlapping categories overstates owned memory.

### Interaction-layer checkpointing

```python
model.engine.checkpointing = True  # recompute layer intermediates during backward
# Alternatively, select it when the untiled estimate does not fit:
model.engine.checkpointing = False
model.engine.auto_checkpoint = -1
result = model.compute(atoms)
print(model.engine.checkpoint_active)
```

Defaults are `checkpointing=False` and `auto_checkpoint=0`. The latter accepts `-1`
(automatic), `0` (off) or `1` (force for force/virial calls). Explicit checkpointing takes
precedence; energy-only calls have no backward intermediates to replay. Automatic decisions
are cached for an unchanged graph size. Resetting `auto_checkpoint` or releasing workspace
refreshes the decision after external memory use changes.

Checkpointing trades recomputation for a smaller live node arena. The
[MI210 checkpoint report](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md) records
the tested replay and memory-recovery scope. Arena savings are not whole-device memory savings.
Previously reported MI210 speed figures were withdrawn pending controlled remeasurement (#366).

Recovery requires a typed HIP allocation failure. Extreme exhaustion can abort the
ROCm/HSA process before Python can recover. The recorded pressure tests retained a
512 MiB free-memory reserve; they do not establish recovery near zero free memory or
under arbitrary external allocation changes.

## Qualification and profiling

{doc}`../accuracy` separates synthetic-model qualification, trained-model exceptions and
compiler-dependent rounding. The
[integrated MI210 report](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md)
records resident, tiling and host-dispersion scope; the
[host-upload report](https://github.com/SMTG-Bham/TurboMACE/blob/main/bench/baselines/hip-host-uploads-2026-11/REPORT.md) records topology
reuse checks and timing. These are measured scopes, not guarantees for every AMD GPU.

`OMP_NUM_THREADS` controls host spline preparation. Dynamic LibSci batched table evaluation
is serialized across workers/engines to avoid a reproduced concurrency failure; warmed GPU
execution remains parallel. Other or unrecognised BLAS providers retain their own path.
Use `TM_PROFILE=1` for operation/host-dispersion timings, and compare cold preparation
separately from steady-state inference ({doc}`../performance`).
