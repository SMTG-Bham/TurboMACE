# Energies, forces and stress

HIP host-array calls reuse engine-owned species, system and edge-index uploads after a successful nonnegative graph generation. New host array addresses do not invalidate identical version/count metadata. Increment `version` when topology values change; negative versions rebuild every call. Positions and Cartesian shifts always upload, including shifts changed by a new cell. Binding shape/type checks still run. Errors, workspace release and resident/prepared entry invalidate upload readiness; the next host call restages topology. Feature updates and requested-output changes do not reuse geometry or outputs. The host call still waits for all transfers/evaluation before returning. #218 passes MI210 correctness/copy and default regression checks; minimal reversed-order whole-call confirmation also passes. See the [measurement report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-uploads-2026-11/REPORT.md).
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


Qualified on MI210 (#214/#228/#230), HIP host-array engines expose `tile_rows=0` (untiled) or a positive receiver-row limit. `auto_tile` stays false and rejects true. `keep_tiles=-1` selects retained backward values from available memory, `0` replays them and `1` forces retention. `lazy_tile_lists=0` builds lists eagerly; `1` rebuilds each receiver tile on demand. Its automatic value `-1` is rejected. These controls require the arena planner (`TM_PLAN` enabled); the default remains untiled.

`release_workspace()` refreshes automatic retention even when graph dimensions are unchanged. During synchronous host-array evaluation, a typed allocation failure under automatic retention retries once with replay, then restores the automatic setting; explicit keep/replay failures propagate. Other runtime errors are not retried. Extreme ROCm exhaustion may abort before a typed failure, as described for checkpointing below. Exact radial weights and derivatives, geometry and virials remain full-graph allocations: tiling cannot make every graph fit. A failed first exact-weight upload remains unpublished so the same engine can retry preparation. Resident calls propagate allocation failures after caller-stream cleanup; they do not use the host staging retry.

`memory_report()` adds `tile_keep_mask`, `tile_layer_count`, `tile_lists_lazy`, `tile_kept_value_bytes`, `tile_keep_fallbacks` and `tile_keep_fallback_active`. Kept-value bytes are logical bytes overlapping `node_values`, not extra owned memory. Confirm both positive `tile_arena` and `tile_layer_count` when measuring tiling; some segments cannot be tiled. MI210 qualification is scoped in the integrated report; Radeon remains unqualified.

On MI210 (#215), an explicit `dispersion=Dispersion(...)` uses the existing float64 host D3/D4 implementation after HIP host-array output readback. Host cells/PBC and charges are required as documented in [dispersion](dispersion.md); `compute` supplies them from ASE structures. CPU-tensor calls use this same host correction; resident requests remain rejected, with no implicit download or MACE-only result.

This page covers loading a model and evaluating structures with it: one structure or a batch, on the
CPU or a GPU, in double or single precision.

## Load a model

```python
import turbomace as tm

model = tm.load("model.tmace")                                   # CPU, fp64
print(model.r_max, model.atomic_numbers)                         # cutoff (Å), supported elements
```

`tm.load` reads a `.tmace` file written by `turbomace-export` ({doc}`export`). It also accepts a
{class}`turbomace.Program` already in memory (`tm.Program.load(path)` reads one,
`program.save(path)` writes one).

| Argument | Default | Meaning |
| --- | --- | --- |
| `device` | `"cpu"` | `"cpu"`, `"cuda"`, `"cuda:N"`, `"metal"`, or experimental `"hip"` / `"hip:N"` |
| `precision` | `"fp64"` | `"fp64"` or `"fp32"` (Metal: `"fp32"` only) |
| `radial` | `"spline"` | `"spline"` (tables) or `"exact"` (the radial network itself; CPU, CUDA and HIP) |
| `spline_tol` | `1e-7` | Accuracy target of the spline tables, relative to each radial function's maximum |
| `elements` | `None` | Atomic numbers to prepare for in advance (see below) |
| `spline_mem_budget` | per device | Largest size of the spline tables in bytes |
| `dispersion` | `None` | A {class}`turbomace.Dispersion` correction ({doc}`dispersion`) |

Invalid values raise `ValueError`; asking for a backend that is not in your build raises
`RuntimeError`. All options are listed in {doc}`../reference/configuration`.

Experimental AMD evaluation uses `device="hip"` / `"hip:N"` in a Linux HIP build. The host `compute`
and `compute_graph` paths support energies, forces, stress/virial and per-atom energies in fp64/fp32,
with exact or spline radial evaluation. They stage arrays into native HIP buffers; neighbour lists are
built on the host. Default ASE evaluation uses this path. CPU tensors with Cartesian shifts can also
use `compute_torch`. A rebuilt extension additionally exposes experimental resident tensors, prepared/image graphs and output reuse; these new paths await GPU qualification.
Synthetic-model numerical qualification passed on ARCHER2 MI210 (`gfx90a`, ROCm 6.3.4).
Controlled MI210 host-workflow/table comparisons pass their scoped 3% gates; Radeon/wave32
remains unqualified. See {doc}`../accuracy` and {doc}`../performance`.

### Experimental resident ROCm calls

Asynchronous submission applies to a warmed cached graph with an unchanged
nonnegative `version`, initialized workspaces and `check_geometry=False`. The
default `version=-1` intentionally rebuilds topology on every call and may copy
metadata to the host and synchronize; first use and changed topology may also
block. Explicit checked geometry and feature value/category validation can
synchronize. Output reuse avoids per-call output allocation. These distinctions
do not imply a silent CPU inference fallback. Device positions and Cartesian
shifts remain per-call inputs even when topology metadata is cached.

The HIP adapter keeps full-graph exact radial weights and global lazy-list edge
IDs on current main. CUDA's `TM_REX_VIEW` and `TM_TILE_LOCAL_IDS` switches cannot
enable their separately unqualified HIP policies. HIP public atom/edge counts
still fit int32; CUDA's newer counts-only/int64 graph support is unchanged.

The resident cluster (#207/#217/#234/#233) is qualified on MI210. Warmed untiled cached calls can enqueue asynchronously; new/default-negative topology setup, feature value checks and explicit geometry checks may block. Tiled enqueue/list behavior is outside that asynchronous measurement scope.
Loading the HIP backend imports an installed PyTorch first, so that both use one HIP runtime: with the
native extension loaded first, a second runtime appears and whichever opens the device first leaves the
other with no GPU (#457). If ROCm Torch is already imported, model construction initializes it first;
host-only installations without PyTorch do not need it.
Native selection stays `hip:N`; ROCm Torch calls the same device `cuda:N`. A Torch `cuda:N` model
selection maps to HIP when the imported Torch build identifies ROCm. NVIDIA helpers never receive
ROCm pointers. The native HIP runtime and Torch's compiled ROCm major/minor must agree.

```python
import torch
import turbomace as tm

torch.cuda.init()  # ROCm PyTorch build
model = tm.load("model.tmace", device="hip:0", precision="fp64")
# pos: float64 [N,3]; species/system/sender/receiver: int32, all on cuda:0.
result = model.compute_torch(pos, species, system, sender, receiver, shifts,
                             n_systems, version=version, check_geometry=True)
```

Inputs/outputs use contiguous strided tensors on the model's device, with resolved negative/conjugate
bits and valid logical storage extents. Geometry and outputs are float64 in both feature precisions.
`out=(energy, forces, virial)` reuses those outputs; an optional fourth `node_energy` tensor reuses that
output too. With three entries, requested node energies are allocated separately. Disabled outputs
must be `None`. Output buffers cannot overlap inputs, features or one another, and cannot require gradients.
`compute_torch` returns detached engine outputs. For first-order position derivatives on resident
ROCm tensors, use `turbomace.torch_op.energy(model, positions, species, system, sender, receiver,
shifts, n_systems, version=version)` with `positions.requires_grad_(True)`. Its backward multiplies
the saved negative forces by each system's incoming energy gradient, including weighted batches.
Each forward owns its saved force tensor, so later evaluations and workspace release do not replace
that VJP. Normal Torch stream dependencies still apply. Exported model weights are fixed;
higher derivatives and gradients of shifts, cells or total charges are unsupported (differentiable
geometry/charge metadata is rejected). `create_graph=True` and Hessians are served by the slow training path for a
CPU float64 model loaded with `radial="exact"` and raise `RuntimeError` otherwise; weight gradients come from the
training path ({doc}`training`). Resident dispersion remains unsupported.

Host or resident feature values follow the existing embedding metadata. Resident features must be
contiguous; graph and atom embeddings run in float64 on the ROCm device, with cached immutable weights.
Finiteness/category checks read scalar validity on the caller stream and therefore synchronize that
stream when features are present. They do not transfer feature arrays back to the host or synchronize
unrelated device streams. Registering allocator ownership precedes every queued consumer, including
feature-validation failures.

Calls enqueue on `torch.cuda.current_stream()` for the model's device. Producer/consumer ordering
outside the model is the caller's responsibility (`wait_stream`/events); successive calls on one model
are event-ordered across streams. `check_geometry=False` permits asynchronous execution after any
required graph rebuild; `model.engine.check_geometry()` is the explicit last-call synchronization/error
boundary. `model.engine.synchronize()` waits without checking geometry. Graph rebuild currently reads
indices back for the host sorter and synchronizes the caller stream; device graph construction is #250.

Every host/resident model entry shares a fail-fast gate against concurrent threads. Internal nested
calls are allowed; two independent model instances can execute independently. Direct `model.engine`
controls must be externally serialized with all model calls. Caller-owned external stream handles must
remain valid until completion. Release/destruction waits for queued engine work; host-array calls always
finish all accesses to host memory before returning. Invalid metadata/ranges/aliases fail before native
pointer access; typed HIP OOM and other native exceptions retain their existing meanings.

`model.prepare_graph(species, system, sender, receiver, image_shifts, n_systems, version)` accepts
resident int32 indices, copies the topology/image shifts into engine ownership, and permits later
`sender=receiver=shifts=None` with the same version/counts and current float64 `cells` [S,3,3]. Input edge
buffers may be freed after submission through Torch's stream-aware allocator. Integer shifts can also
be supplied directly with current cells; cells use receiver-system row-vector convention.

An explicit preparation always replaces topology, even for a reused version. For cached compute calls,
species/system/edges and image indices are immutable until the caller changes `version` or prepares
again; geometry/cells may change each call. Host, explicit-resident and prepared calls use separate
native graph generations. Replacing an owned graph or changing counts/version invalidates prepared use.
Missing/old extensions fail through capability gates rather than falling back to NVIDIA or host inference.

HIP interaction-layer checkpointing is opt-in:

```python
model.engine.checkpointing = True   # recompute layer intermediates during backward
# Or select it automatically when the untiled memory estimate does not fit:
model.engine.checkpointing = False
model.engine.auto_checkpoint = -1
result = model.compute(atoms)
print(model.engine.checkpoint_active)
```

The HIP defaults remain `checkpointing=False` and `auto_checkpoint=0`. Set the latter to `1`
to force checkpointing for calls requesting forces or virials. Explicit checkpointing takes
precedence; energy-only calls have no backward intermediates to replay. Replay requires
the normal arena planner (`TM_PLAN=0` disables checkpoint replay). Automatic decisions
are cached for an unchanged graph size; setting `auto_checkpoint` again or calling
`release_workspace()` refreshes the decision after external memory use changes. This trades
recomputation for a smaller live node arena, while graph and exact-radial buffers still need
device memory. The [MI210 checkpoint report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md)
records the replay cost and the memory saved on synthetic cases (not whole-device VRAM savings); the default-off
warm 3% gate passes. MI210 speed figures are left out of these pages until they are measured again (#366).

Checkpoint recovery applies when HIP returns a typed allocation failure. Extreme device-memory
exhaustion can instead abort the ROCm/HSA process, which Python cannot catch or recover. The #213
pressure qualification uses measured allocation traces and a 512 MiB free-memory reserve; it does
not establish recovery at near-zero free memory or under arbitrary external allocation changes.

### Devices

::::{tab-set}
:::{tab-item} CPU
```python
model = tm.load("model.tmace", device="cpu")
```
The CPU backend uses OpenMP; set the number of threads with `OMP_NUM_THREADS`, or per model with
`tm.load(..., num_threads=8)` / `model.num_threads = 8` (see {doc}`../reference/configuration`, "Threads").
:::
:::{tab-item} CUDA
```python
model = tm.load("model.tmace", device="cuda")      # first GPU
model = tm.load("model.tmace", device="cuda:1")    # a particular GPU
```
The first call compiles kernels specialised for the model (a second or two, on several threads). The compiled kernels are cached on
disk (`TM_KERNEL_CACHE`, see {doc}`../reference/configuration`), so later processes skip the compilation.
:::
:::{tab-item} Metal
```python
model = tm.load("model.tmace", device="metal", precision="fp32")
```
Apple GPUs; fp32 and spline radials only. Shaders are compiled on the first call.
:::
::::

A model stays on the device it was loaded on. To use several GPUs, see {doc}`multi-gpu`.

### Precision

`precision="fp64"` (the default) evaluates the network in double precision; `"fp32"` in single
precision, which is faster and needs about half the memory. In both, positions, forces and stress
are returned as float64 and energies are summed in double precision. fp32 agrees with mace-torch to
about 2e-5 eV/atom and 2e-4 eV/Å; see {doc}`../accuracy` for the measured tolerances.

Use fp64 for reference numbers, finite differences and very long NVE runs where energy drift
matters; fp32 for screening, relaxation and thermostatted MD.

### Spline or exact radial functions

By default the radial networks are replaced by spline tables, built on the first call for the
elements in the structure. `spline_tol` sets their accuracy (smaller values give larger tables).
`radial="exact"` evaluates the networks themselves: slower, and useful as a reference. How much slower on the CPU
is in {doc}`../performance` ("CPU engine", exact against splines); on CUDA about twice as long. After a call, `model.spline_error` reports the largest sampled error of the tables.

If the tables for the elements present would exceed `spline_mem_budget` (by default 4 GiB on the
CPU, 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 512 MiB on Metal), the engines fall
back to the exact radial functions and emit a `TurboMACEWarning`. This can
happen with many elements in models whose radial functions depend on the element pair (for example
MACE-OMAT-0). It also happens with very wide radial networks. For H, C and O, MACE-OMOL-0 extra-large (1024
channels) needs 5.1 GB of tables on the CPU in fp64 and 6.9 GB on Metal in fp32, so by default it runs the exact
networks. On CUDA the default budget is at most 4 GiB, even on an 80 GB A100. There, H, C and O run the exact networks in fp64
(5.1 GB of tables) but splines in fp32, and H and O alone (water) fit in both precisions
(`bench/baselines/checkpoints-cuda-a100-80gb-2026-11-30`). A 40 GB card's default budget is 2.5 GiB, so less fits
there. On an M1 Max, `spline_mem_budget=8 << 30` made Metal 3.1x faster on 81-atom water (measured at high CPU load)
(`bench/baselines/checkpoints-metal-2026-11-29`, #486).

`elements=[...]` prepares the tables for more elements than the first structure has, so that a new
element appearing later does not trigger a rebuild. It does not make anything faster. On the CPU and on CUDA, a
structure with a new element no longer rebuilds the tables of the pairs it already has: only the
new pairs are built, and the tables are bit-identical to a full rebuild (`TM_TABLE_INCR=0` rebuilds
everything). This is the host build: on CUDA the tables are built on the GPU by default (#507; fast enough to build
all of them again, at rounding-level differences from the host build's values), and `TM_TABLE_DEVICE=0` selects the
host build with the reuse.
On the CPU the old rows are copied into the new tables in the order they are stored, and on Linux the memory of the old rows already copied (or not kept) goes back to the system as the copy proceeds, so the peak of such a call is about the larger of the old and the new tables plus 64 MB, not their sum (`spline_mem_budget` is checked against the new tables; `TM_TABLE_RELEASE=0` keeps the old rows until the copy ends, as before #507; on other systems both are held during the copy). On CUDA the host peak of such a call is set by the host copy of the device layout, as before.

## Compute one structure

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
atoms.rattle(0.05, seed=0)

res = model.compute(atoms, node_energy=True)
print(res["energy"], res["forces"].shape, res["stress"].shape)
print(abs(res["node_energy"].sum() - res["energy"]))   # per-atom energies sum to the total
```

`compute` takes `ase.Atoms` and honours their cell and periodic boundary conditions. On the CPU, large
structures whose atoms are in random order run faster after sorting the atoms spatially: see "Order of the atoms
in the input" in {doc}`../performance`.

A structure periodic in some directions only (a slab, `pbc=(True, True, False)`, or a wire) needs only its periodic
cell vectors: the vector along a non-periodic direction may be zero, as in ASE's `Atoms(pbc=[1, 1, 0],
cell=[a, b, 0])`, or otherwise dependent on the periodic ones. When such a cell is singular, the neighbour searches
(CPU, CUDA and Metal) replace its non-periodic vectors by unit vectors orthogonal to the periodic ones, for their
fractional coordinates only; no periodic image is taken along those directions, so the edges, energies and forces
are those of the same structure with any proper vacuum vector (#490). A cell that is invertible is used as it is,
bit for bit as before. The periodic vectors themselves must be independent, and a singular cell periodic in all
three directions still raises. The stress stays zero for such structures (a singular cell has no volume). Paths that sum images along all three cell vectors still need a cell of non-zero volume
and raise a `RuntimeError` for a singular one: D4's charge model (`D4 ... needs a cell of non-zero volume`,
{doc}`dispersion`) and the k-space sums of polar models (`polar: system ... has a singular cell`, {doc}`polar`);
in a batched `md()` run only those structures fail.
The torch-sim adapter refuses such a cell with torch-sim's default neighbour list, which returned wrong pairs for
it ({doc}`interfaces`).

| Key | Present when | Shape | Unit |
| --- | --- | --- | --- |
| `energy` | always | scalar | eV |
| `forces` | `forces=True` (default) | `(N, 3)` | eV/Å |
| `stress` | `stress=True` (default) | `(3, 3)` | eV/Å³ |
| `node_energy` | `node_energy=True` | `(N,)` | eV |
| `atom_virial` | `atom_virial=True` | `(N, 3, 3)` | eV |
| `charges`, `dipoles`, `dipole` | polar models ({doc}`polar`) | `(N,)`, `(N, 3)`, `(3,)` | e, e Å, e Å |

The stress is the virial (`dE/dstrain`) over the cell volume for any cell whose three vectors span a positive volume:
fully periodic structures, and also vacuum-padded slabs, wires and molecules in a box (#552). The virial is a sum over
edge vectors, so the stress does not change when the atoms are shifted rigidly. Along an open axis its components
are virial terms rather than a pressure the structure could hold; the in-plane components of a slab are what an
in-plane cell relaxation, a surface stress or a lattice-mismatch strain needs. mace-torch divides by the volume its
neighbour search extends along open axes instead, which moves with the atoms, so the two differ by the ratio of the
volumes on such cells. The stress is zero for a cell with a volume below `1e-10` Å³, and polar models report it only
for structures periodic in all three directions ({doc}`polar`). Its sign follows ASE: positive stress means the cell
wants to shrink. `model.compute(atoms, forces=False,
stress=False)` returns the energy alone.

**Per-atom virials.** `atom_virial=True` (also in `compute_graph` and `compute_torch`) returns each atom's share
of `dE/dstrain`: every bond's symmetrised `vec ⊗ dE/dvec` goes half to each of its two atoms (the convention of
LAMMPS `compute stress/atom` and of mace-torch's atomic stresses, times the volume). The atoms of a structure sum to
its `stress` times the cell volume whenever the stress is reported; for a singular cell they are still returned and
sum to `dE/dstrain`. Divided by the volume they are ASE's per-atom stresses
(`atoms.get_stresses()` with the ASE calculator, {doc}`interfaces`). They are computed only when asked for and leave
the other outputs unchanged. CPU, CUDA and Metal models (#513: float64 from host arrays, formed on the host from the
engine's float64 gradient as the forces; float32 on resident `mps` tensors): polar models (the long-range strain terms
belong to no atom) and models with a dispersion correction raise `ValueError`, HIP models `NotImplementedError`.

### Reusing the neighbour list between calls

By default every `compute` call builds a fresh neighbour list within `r_max`. When you evaluate one structure
over and over with small moves (your own MD or optimisation loop, finite differences), pass a Verlet skin on a CPU
model:

```python
for step in range(1000):
    atoms.positions += ...
    res = model.compute(atoms, skin=0.5)
```

The model then keeps the list of the last call, built out to `r_max + skin`, and reuses it while no pair can have
entered the cutoff (the rule of the ASE calculator: same atomic numbers and periodic flags, and twice the largest
displacement plus the strain times `r_max + skin` below `skin`). The list and the engine's graph preparation are
then skipped: with MACE-MP-0 small and a 0.5 Å skin, 4-20% of a call for 2-40 atoms and 1-8% for 216-4096
atoms at 16 threads, less at one thread (#507). The results agree with `skin=0` to rounding, not bit for bit: pairs
beyond `r_max` contribute zero, but the edges can come in another order (a 2-atom cell differed by 3.6e-15 eV in fp64).
Calls on unrelated structures rebuild the wider list every time, which is slower than `skin=0`. The option takes
one structure (batches build a fresh list per call) and raises on GPU models; there the ASE calculator
({doc}`interfaces`) and `TorchSimModel` keep skin lists.

## Compute a batch

```python
structures = [bulk("Cu", cubic=True) * (n, n, n) for n in (2, 3, 4)]
res = model.compute(structures)
print(res["energy"])                 # (3,)
print(res["stress"].shape)           # (3, 3, 3)
print(res["forces"].shape)           # (8 + 27 + 64) * 4 atoms, 3
```

A list (or any iterable) of structures is evaluated as one batch: `energy` has shape `(S,)`,
`stress` `(S, 3, 3)` (and a polar model's `dipole` `(S, 3)`), and `forces`, `node_energy` and `atom_virial`
(and `charges`, `dipoles`) are concatenated over the atoms in input order. To split them per structure:

```python
import numpy as np

split = np.cumsum([len(a) for a in structures])[:-1]
forces_per_structure = np.split(res["forces"], split)
```

On a GPU, batching small structures is the most effective way to use the device. On CUDA, a large
batch is split into chunks of at most `max_atoms` atoms (by default chosen from the free GPU memory;
a chunk that runs out of memory is retried at half the size). Results do not depend on the chunking
beyond rounding.

## Scan continuous composition on the CPU

`AlchemicalReference` evaluates one structure with shared or site-specific fractions of candidate elements at the sites
of a chosen element. It uses the frozen weights of a single-head, two-interaction MACE or ScaleShiftMACE program.

```python
from turbomace.program import Program
from turbomace.reference import AlchemicalReference

scan = AlchemicalReference(Program.load("model.tmace"), atoms,
                           reference_element="Sr", candidates=["Sr", "Ba"])
pure = scan.compute([1.0, 0.0])
mixture = scan.compute([0.7, 0.3])
dE_dx = mixture["dE_dlambda"][1] - mixture["dE_dlambda"][0]  # Sr(1-x)Ba(x), in eV
```

For two Sr sites, a matrix sets their compositions independently. Rows follow the original atom order.
For example, `scan.compute([[1.0, 0.0], [0.25, 0.75]])` leaves the first Sr site pure and assigns
75% Ba to the second. Each row sums to one. `dE_dlambda` has the same shape as the input.

The constructor copies the geometry and prepares its neighbour list. The returned `energy` is in eV, `forces` has one row per
physical atom in eV/Å, and `stress` is a 3 × 3 tensor in eV/Å³ (zero for cells with no volume).
`dE_dlambda` contains the partial derivative with respect to each input fraction, before imposing the
sum constraint. Prepare a new instance after changing the positions or cell.

Each compositional state gets a copy of every mixed site. Copies in the same state interact with each
other and with the ordinary atoms. The state fraction weights messages from copies to ordinary atoms and
the energies of the mixed copies. A vector gives one state per candidate, with all mixed sites changing
species together. For a matrix, each assignment of candidates to sites is a joint state whose fraction
is the product of the corresponding row entries. Even equal rows therefore describe independently
occupied sites. The first matrix evaluation prepares the expanded graph and later fraction updates reuse it.
With K candidates and M mixed sites, the matrix form requires K<sup>M</sup> states. It defaults to a limit
of 256. Set `max_joint_states` on the constructor to choose a limit that fits the available memory.

The calculation runs in float64 using the CPU reference executor and supports Agnesi distance transforms.
For MACE's `RealAgnosticDensityInteractionBlock` and `RealAgnosticDensityResidualInteractionBlock`,
the same edge fraction weights both the message and the learned edge density. Each receiver divides its
summed message by one plus its summed weighted density. `RealAgnosticResidualNonLinearInteractionBlock`
also uses the sender and receiver species in its radial networks. Its denominator is
`alpha + beta * summed_weighted_density`, with the checkpoint's learned coefficients. The residual
and gate operate on the resulting node features. For models with ZBL pair repulsion, the two
directed halves of a physical pair together contribute its repulsive energy weighted by the state's
fraction. Ordinary–ordinary pairs retain their full weight. Auxiliary embeddings and long-range models are outside
the current scope.
[Nam, Peng and Gómez-Bombarelli, equations 4–7 and 14](https://arxiv.org/html/2404.10746v3).

`RealAgnosticAttResidualInteractionBlock` (attention) is an extension beyond the paper. Its message weights come
from an edge network over the radial basis and a projection (`linear_down`) of the sender's and the receiver's
features. That network reads each copy's own features, unweighted, and the edge fraction multiplies its output, at
the place where mace-torch applies its cutoff. The message is then fraction times the pure-state message, as for the
other blocks, and a fraction of zero removes it. The block has no density normalisation; it divides by the fixed
`avg_num_neighbors`. The first block's network, which then reads only the species, may be folded into the radial
functions (the export default); both forms give the same result.

On a five-atom SrTiO₃ cell (3.905 Å cubic lattice, positions rattled by 0.02 Å, seed 0), the fp64
CPU reference reproduced both pure Sr and Ba endpoints of MACE-OMAT-0 medium within 1.5e-14 eV,
9e-15 eV/Å and 3e-16 eV/Å³ of mace-torch. At 35% Ba, the energy, physical forces and stress
agreed with independently weighted mace-torch interactions and pure-state ZBL contributions within
8e-15 eV, 4e-15 eV/Å and 9e-16 eV/Å³. The derivative for transferring Sr fraction to Ba was
0.443187741 eV, within 1e-9 eV of central differences with a fraction step of 1e-5.
To reproduce, set `TM_OMAT_MODEL` to the released raw checkpoint and run
`pytest tests/parity/test_alchemical.py -k trained_omat`. Set `TM_OMAT_TMACE` to reuse its existing
export. [MACE-OMAT-0 checkpoint release](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_omat_0)

### On the native CPU engine

`turbomace.alchemical.Alchemical` takes a loaded model instead of a program and evaluates the same states on the
native CPU engine (#546), with the same inputs, outputs and fraction updates:

```python
import turbomace
from turbomace.alchemical import Alchemical

model = turbomace.load("model.tmace", radial="exact")  # CPU, float64
scan = Alchemical(model, atoms, reference_element="Sr", candidates=["Sr", "Ba"])
mixture = scan.compute([0.7, 0.3])
```

The engine takes a weight per node (its state's fraction in the energy sum) and per edge (the message, learned
density and ZBL term of a mixed copy at an ordinary receiver) and returns the derivative of the energy with respect to
each weight; `dE_dlambda` follows from those by the chain rule. With `radial="exact"` the results equal the reference
executor's to rounding; the default spline radial functions give the spline accuracy. The model's engine is shared,
and ordinary calls between scans are unaffected. Attention blocks need no engine change: every convolution reads the
weighted harmonics (checked against the reference on the CPU). On the CPU the engine must be float64; float32 CPU
models, dispersion corrections and long-range models are refused for now.

A CUDA model works the same way (`turbomace.load("model.tmace", device="cuda", radial="exact")`), in float64 or
float32. Weighted CUDA calls run untiled (an explicit `tile_rows` below the atom count is refused) and without
CUDA-graph replay; ordinary calls before and after them keep their bits.

On the rattled SrTiO₃ cell above (MACE-OMAT-0 medium, exact radial), the native results agreed with the reference
executor within 1e-13 eV, 1e-14 eV/Å and 2e-15 eV/Å³ at both endpoints and at 35% Ba, and the Sr-to-Ba transfer
derivative within 1e-13 eV (0.443187740893 eV; central difference 0.443187741084). A call took 3.9 ms against the
reference's 93 ms on 16 Ice Lake threads, and 24 ms against 1.7 s for the 135-atom 3 × 3 × 3 cell. With the
default spline radial functions the energy was within 3e-9 eV and the forces within 3e-7 eV/Å of the exact path.
`pytest tests/parity/test_alchemical_native.py` reproduces the comparisons (`-k trained_omat` with `TM_OMAT_TMACE`).

On an A100 the CUDA float64 engine agreed with the CPU engine within 7e-15 eV, 4e-15 eV/Å, 3e-16 eV/Å³ and 5e-14 eV
in `dE_dlambda` on the five-atom cell (7e-13 eV and 2e-14 eV/Å on the 135-atom cell), with the same transfer
derivative; float32 was within 6e-5 eV, 7e-6 eV/Å and 2e-4 eV in `dE_dlambda`. A call took 1.3 ms (float32 1.2 ms)
on the five-atom cell and 2.9 ms (2.2 ms) on the 135-atom cell, against 3.9 and 24 ms on 16 Ice Lake threads.
`pytest tests/backends/cuda/test_cuda_alchemical.py` compares CUDA with the CPU engine.

## A committee of models

`turbomace.Committee` evaluates several models on the same structures (#547), for example a fine-tuned committee
whose spread estimates the uncertainty:

```python
from turbomace import Committee
from turbomace.committee import CommitteeCalculator

committee = Committee(["m0.tmace", "m1.tmace", "m2.tmace"], device="cuda", precision="fp32")
res = committee.compute(atoms)
res["energy"], res["energy_comm"], res["energy_var"]   # mean, one value per member, population variance
res["force_dev"]                                      # per atom: sqrt(sum over x, y, z of the force variance)
atoms.calc = CommitteeCalculator(committee)            # ASE: the means, plus *_comm and *_var in calc.results
```

`compute` returns the mean under the usual keys, the members' values under `<key>_comm` (members on the first axis)
and the population variances (`ddof=0`) under `<key>_var`, for `energy`, `forces`, `stress` and `node_energy`. The
members run back to back on one neighbour graph, built at the largest cutoff (each member drops the edges beyond its
own), and the results equal separate calls to rounding. All members must be on one CPU or CUDA device; polar models
are not supported. `MD` and `Relaxation` run on the mean, and MD logs `force_dev`, the largest per-atom force deviation
of every structure. `Committee(..., max_force_dev=x)` stops a structure in MD or a relaxation once that deviation
exceeds `x` eV/Å: it finishes as failed, at its last step below the threshold (an out-of-distribution guard for
active learning).

## Charge and spin

Some models take the total charge and spin of each system as inputs. Set them in `atoms.info`:

```python
atoms.info["charge"] = -1           # or "total_charge"
atoms.info["spin"] = 2              # or "total_spin"
res = model.compute(atoms)
```

A missing value uses the model's default (`total_charge` 0, `total_spin` 1). A value the model needs
but has no default for raises `ValueError`. The ASE calculator recomputes when these values change,
and the torch-sim model reads them from the state's `charge` and `spin`.

A model whose embedding declares a feature per atom reads it from `atoms.arrays`, one row per atom (#431):

```python
atoms.arrays["total_spin"] = spins   # shape (len(atoms),) or (len(atoms), width)
```

The rows travel with the atoms: copies, MD and relaxation batches, PIMD beads, the displaced structures of
`Vibrations` and the supercells of `Phonons` (`atoms.repeat`) keep them. A missing array takes the feature's
default on every atom, or raises `ValueError` naming `atoms.arrays` when there is none. `domains=` does not take
per-atom features (their rows would have to move with the atoms between ranks).

## Your own neighbour lists

If you build neighbour lists yourself, pass them as a {class}`turbomace.Graph` to `compute_graph`.
Atoms are given as model element indices (`model.species_of(numbers)`), edges as sender and receiver
atom indices plus the Cartesian shift of the periodic image.

```python
from turbomace.neighbors import build_graph

g, cells, pbcs = build_graph([atoms], model.r_max, model.species_of)   # or build your own Graph
out = model.compute_graph(g, forces=True, virial=True)
stress = out["dE_dstrain"][0] / atoms.get_volume()       # equals res["stress"] above
```

`compute_graph` returns the energy per system, the forces and `dE_dstrain`, the derivative of the
energy with respect to strain, in eV. If you call it repeatedly with the same edges,
set `g.version` to a value from `turbomace.next_graph_version()` and take a new value whenever the
edges, species or system assignment change; the engine then reuses its graph preparation.

`compute_torch` is the same for torch tensors on the model's device, without copies (CPU and CUDA
tensors in float64, int32 indices; on Metal also float32 `mps` tensors). For gradients through
PyTorch, see {doc}`interfaces`.

The built-in neighbour list rejects coincident atoms (including coincident periodic images),
non-finite positions and singular periodic cells with a `RuntimeError`; a partially periodic cell may be singular
along its non-periodic directions (see above).

A thin or skewed cell with a large cutoff spans many periodic images: the search takes
`ceil(cutoff / plane spacing)` images on each side of each periodic direction, and every atom in every image is
a candidate point. Before it allocates anything, the CPU search raises
`RuntimeError: neighbour list: periodic image count exceeds ...` when the image count does not fit int32
(`... integer range`) or when images times atoms exceeds the enumeration limit (`... the enumeration limit`, up
to 40 bytes per point). The limit is 2^28 candidate points for a thin cell, one whose plane spacing along some
periodic direction is below the cutoff (more than one image on each side): nearly every point of such a cell lies
in the search box and is kept, so 2^28 points are about 11 GB on the earlier path (`TM_NL_PAR=0`) and 19 GB at
the peak of the default path. Any other cell enumerates 27 images per atom but keeps only the points inside the
search box (the atoms' extent plus the cutoff), so it is admitted up to 2^31 - 1 points, a structure of up to
79.5 million atoms. `TM_NL_MAX_POINTS` raises either limit (a smaller value is ignored). The limits guard against
counts no machine can hold, not a memory budget: below them a search can still need more memory than the machine
has (2^31 points are 86 GB on the earlier path). The GPU searches (CUDA, Metal) scan bins around each
atom instead of listing image points; they refuse more than 2^20 images along a direction and, since #490, more
than 2^31 - 1 bin offsets per atom (`... integer range`).

On CUDA, two slow tests (	ests/backends/cuda/test_cuda_int64_edges.py, 80 GB GPU) cover the int64 indexing: more than 2^31 edges (3.24M atoms with a 10 A cutoff), and more than 2^31 flat node-feature elements (4.41M atoms with 64-channel l <= 3 features, 2.26e9 elements in the widest array) in fp32 with spline and exact radial functions and in fp64 with splines, forward and backward, all matching a small-cell reference to rounding.

### Metal prepared graphs and the GPU neighbour search

On Metal, `prepare_graph` takes int32 CPU or `mps` tensors (read in place) and sorts the graph on the host
once; later `compute_torch` calls with the same version pass `sender=receiver=shifts=None` and `cells`
(float64 on the CPU, or float32 on `mps`). The engine forms each shift from the image indices on the GPU for
`mps` tensors (validating the geometry there and raising the host check's message after the call) or in float64
on the host for CPU tensors.

`model.prepare_graph_search(positions, species, system, cells, pbc, n_systems, version, cutoff=None)` builds the
same engine-owned graph with a cell-list search on the Apple GPU instead: the search runs in the engine's node
order and its output is the graph, so no edge array is copied to, sorted or validated on the host. The MD and
relaxation drivers use it for Metal models (`TM_METAL_GRAPH=0` keeps the host list and host sort).
`turbomace.neighbors.metal_neighbor_list` is the search on its own (torch-sim signature, as `cuda_neighbor_list`),
and `batched_neighbor_list` uses it for `mps` tensors.

Limitations: the search is float32 (Apple GPUs have no float64), with the engine's own geometry as the pair
test, so a pair within about a float32 rounding of the cutoff can be listed or not where the float64 host
list decides the other way (such an edge carries no weight). Each receiver's edges are in ascending
(sender, image shift). There is no Metal counts-only graph (`prepare_graph_counts` raises): it exists for the
per-tile edge regeneration of tiled CUDA plans, and the Metal engine is not tiled; `set_cell_list` raises for
the same reason. Graph replay and checkpointing are not implemented on Metal.

### CUDA counts-only prepared graphs

`prepare_graph_counts` prepares topology from the CUDA neighbour search's degrees and retains its cell list.
With unchanged topology and `version`, later `compute_torch` calls can switch `engine.tile_geometry` between
`1` (per-tile geometry) and `0` (graph-sized geometry). Required edge arrays are materialised automatically.
Host-offload planning may materialise them temporarily too; a regenerating plan drops them and restores the
counts-only state. `memory_report()["graph_counts_only"]` describes that current state. Keep the cell list
available for regeneration, and advance the graph version when topology, species or system assignments change.

## Warnings

When TurboMACE takes a slower path than you asked for (exact radial functions because the spline
tables did not fit, generic GPU kernels because a model is too large to specialise), it emits a
`turbomace.TurboMACEWarning` once and records it in `model.notices`:

```python
import warnings
warnings.simplefilter("error", tm.TurboMACEWarning)   # turn fallbacks into errors
```

The full list is in {doc}`../reference/configuration`.

## Very large structures

On CUDA, a structure too large for the GPU is evaluated in tiles of atoms automatically, which allows
millions of atoms on one GPU at some cost in speed. For structures larger than one GPU can hold, see
{doc}`large-systems`; for memory and speed trade-offs, see {doc}`../performance`.

Runtime preparation (#208/#220/#209) is experimental (#279). The experimental generated CAdd forward candidate requires TM_HIP_RTC_ADD=1 and an absolute TM_HIP_RTC_LIBRARY; TM_JIT=0 vetoes it. Repeated identical preparations share a bounded per-engine code object even without disk, and transient allocation pressure remains retriable for all waiting callers. Defaults remain generic and graph replay is separate. See [preparation contracts](hip-runtime-preparation.md) for cache controls, and its development notes for the MI210 results.

Tiled force and stress calls that build lazy sender lists or receiver sub-blocks during execution need
host synchronization. They run directly instead of replaying a CUDA graph, including with `TM_GRAPH=1`,
and issue one notice per model. Host-offload statistics under `TM_DEBUG` have the same restriction.
The selected memory plan and numerical work are retained; stored-list tiles and energy-only calls remain
eligible for replay.

Experimental HIP graph replay is separately opt-in with `TM_HIP_EXPERIMENTAL_GRAPH=1`; `TM_GRAPH=0` vetoes it. Only eligible untiled calls without halos, node inputs, profiling or HIPRTC add attempt capture. Defaults and unsupported schedules remain eager. It passes on an MI210 but has not shown a speed-up; see [runtime preparation](hip-runtime-preparation.md).
