# Loading and computing

`turbomace.load` builds an engine for a device and precision; `TurboMACE.compute` evaluates it on `ase.Atoms`. For pre-built neighbour graphs, use `compute_graph` (NumPy) or `compute_torch` (torch tensors).

## Loading

```python
import turbomace as tm

model = tm.load("model.tmace")                                   # CPU, fp64, spline radial
gpu = tm.load("model.tmace", device="cuda")                      # first CUDA device
gpu1 = tm.load("model.tmace", device="cuda:1", precision="fp32")
metal = tm.load("model.tmace", device="metal", precision="fp32") # macOS Metal build
exact = tm.load("model.tmace", radial="exact")                   # CPU and CUDA
```

`load` also accepts a `turbomace.Program` instead of a path. The arguments are described in {doc}`configuration`. Invalid values raise `ValueError` rather than being ignored: an unknown `device`, `radial` or `precision`, `radial="exact"` on Metal, or `precision="fp64"` on Metal. Loading a backend missing from the build raises `RuntimeError`.

`elements=` and `model.species_of(numbers)` validate integer atomic numbers in
`[0, 118]` and reject elements absent from `model.atomic_numbers` before passing
species indices to the engine.

### CPU or GPU

A CUDA model is pinned to its device index at load time. Use `device="cuda:N"` to choose a device explicitly.

`device="metal"` runs the network on the Apple GPU (macOS builds, `precision="fp32"` only, spline radial only). It takes NumPy arrays and CPU tensors like the CPU engine, and also torch tensors on the `mps` device without copies (see below). Geometry, forces and the virial are float64 on the host for array input; shaders are compiled when the model is first used, which takes about a second.

### fp64 or fp32

`precision="fp32"` runs features, activations, gradients and spline coefficients in float32, with `sgemm` on the CPU and cuBLAS `Sgemm` on CUDA. CPU/CUDA geometry and outputs remain float64, and final energies accumulate in double. Metal uses float32 features and spline coefficients too: its host-array geometry and outputs are float64, while resident MPS geometry and outputs are float32.

::::{tab-set}
:::{tab-item} fp64
```python
model = tm.load("model.tmace", device="cuda")                    # default
```
:::
:::{tab-item} fp32 (CUDA)
```python
model = tm.load("model.tmace", device="cuda", precision="fp32")
```
:::
:::{tab-item} fp32 (CPU)
```python
model = tm.load("model.tmace", device="cpu", precision="fp32")
```
:::
::::

:::{note}
Metal supports fp32 only. Resident MPS outputs cannot preserve interaction-energy changes smaller than a float32 ULP at the total energy's magnitude; use the host-array interface when double outputs are needed. See the {doc}`../faq`.
:::

fp32 agrees with mace-torch to about 2e-5 eV/atom and 2e-4 eV/Å on the tested variants; see {doc}`validation`.

### Spline or exact radial

By default the radial network is evaluated from spline tables prepared on the first call. `spline_tol` (default `1e-7`) sets a sampled radial error target relative to the column maximum; smaller values generally mean larger tables. FP64 CPU/CUDA models store double coefficients; FP32 and Metal models store float coefficients. `radial="exact"` evaluates the radial MLP itself: it is the validation mode, it runs on the CPU and on CUDA (not Metal), and it is slower (about 1.6 times on the CPU, where the MLP of every edge is evaluated once per call in batched GEMMs and its weights and dW/dr are kept for the convolution; on CUDA the MLP runs per edge on the GPU and the convolution reads its materialised weights and dW/dr, about 2 times slower than the tables on MACE-OMAT-0 medium). `model.spline_error` measures sampled value and derivative errors after coefficient rounding, using double arithmetic for the diagnostic. It excludes backend evaluation roundoff and is not an energy/force error bound. Unmet targets produce accuracy notices; see {doc}`validation`.

The spline tables are built, on the first call, only for the elements that are in the structure (for a model with element-pair-dependent radials such as OMAT, one table per pair of those elements). `elements=[...]` (a list of atomic numbers) prepares for more elements in advance: it does not make the tables smaller or the steps faster, it only avoids rebuilding them when a new element shows up later. A longer list than the structure needs adds tables, and past the memory budget the CPU and CUDA fall back to the exact radial MLP (on the CPU about 1.6 times slower for MACE-OMAT-0 medium on SrTiO3; on CUDA about 2 times slower, and its per-edge radial weights, 15 KB per edge in fp32 for MACE-OMAT-0 medium, cap the system size because tiling cannot reduce them); see {doc}`../faq`.

## Computing for ASE atoms

```python
res = model.compute(atoms)                                   # one structure
res = model.compute([atoms1, atoms2, atoms3])                # a batch
res = model.compute(atoms, forces=False, stress=False)       # energy only
```

| Key | Present when | Shape for a single structure | Unit |
| --- | --- | --- | --- |
| `energy` | always | scalar | eV |
| `forces` | `forces=True` (default) | `(N, 3)` | eV/Å |
| `stress` | `stress=True` (default) | `(3, 3)` | eV/Å³ |
| `node_energy` | `node_energy=True` | `(N,)` | eV |

For a list of structures, `energy` has shape `(S,)`, `stress` has shape `(S, 3, 3)`, and `forces` and `node_energy` are flat arrays over all atoms in input order. Stress is zero for a system that is not periodic in all three directions.

### Per-atom energies

`node_energy=True` returns atomic energies in input atom order, including for batches with different system sizes; per-system sums agree with the total energies within accumulation roundoff. Through ASE, they are available as `atoms.get_potential_energies()`. Resident MPS node outputs are rounded to float32, so their sums can differ from the separately compensated system totals.

### Batching

Batches are passed as a list, tuple or any other iterable of `ase.Atoms`. The engine builds one graph for the whole batch and evaluates it in one call, which is the cheapest way to use a GPU with small systems. Mixed heads within one batch are not supported.

On a CUDA model, `compute` builds the neighbour list on the GPU for calls of 128 atoms or more (the cell list of `turbomace.neighbors.cuda_neighbor_list`, as `relax` and `md` do), which made batched calls 1.8 to 2.9 times faster for MACE-OMAT-0 medium on an A100; smaller calls keep the host list, which is faster for them. It splits a large batch into consecutive chunks of at most `max_atoms` atoms, one engine call each; the default is chosen from the free GPU memory. If a chunk runs out of memory, it is retried at half the size, so very large inputs (a million atoms of small cells) finish instead of failing; a single structure that does not fit raises `torch.cuda.OutOfMemoryError`. Chunking costs nothing measurable, and the results do not depend on the chunk size beyond summation order. The CPU and Metal backends evaluate the batch in one call.

```python
res = gpu.compute(structures)                    # chunks chosen from the free GPU memory
res = gpu.compute(structures, max_atoms=8192)    # at most 8192 atoms per engine call
```

## Working with graphs

Use `compute_graph` when you build your own neighbour lists. A `turbomace.Graph` holds positions, species (model element indices), the system index of each atom, `sender` and `receiver` edge arrays, Cartesian shift vectors and the number of systems.

```python
import numpy as np
from turbomace import Graph
from turbomace.neighbors import build_graph

g, cells, pbcs = build_graph([atoms], model.r_max, model.species_of)
res = model.compute_graph(g, forces=True, virial=True)
res["energy"], res["forces"], res["dE_dstrain"]
```

`compute_graph` returns the energy per system, forces, `dE_dstrain` (the virial; divide by the cell volume for the stress) and, with `node_energy=True`, per-atom energies. The `version` field of a graph lets the engine reuse cached graph metadata: **callers must change it whenever topology, species or system mappings change.** Take new versions from `turbomace.next_graph_version()`: the ASE calculator and the torch-sim model use the same process-wide counter, so a model shared by several front ends is never handed another one's cached graph (versions chosen by hand can collide). A negative version (what `build_graph` sets, `-1`) makes the engine rebuild its graph metadata on every call; a non-negative version lets it reuse the metadata while the version and the atom and edge counts are unchanged.

`compute_torch` is the zero-copy variant for torch tensors. CPU/CUDA models require tensors on the model's device; Metal accepts CPU or resident MPS tensors. Index tensors must be `int32` and all tensors contiguous. Float tensors and outputs are `float64` on CPU/CUDA and the Metal CPU-tensor path, or `float32` on MPS. Metadata is validated before native code runs:

| Problem | Exception |
| --- | --- |
| Not a `torch.Tensor`, wrong dtype, non-integer or tensor `n_systems` | `TypeError` |
| Wrong device, non-contiguous, wrong shape, invalid `n_systems` | `ValueError` |

Outputs are freshly allocated torch tensors on the same device. CPU/Metal evaluations and CUDA `compute_graph` validate geometry on every call. CUDA `compute_torch` remains asynchronous by default and trusts the supplied geometry: pass `check_geometry=True` to synchronize and raise recoverable geometry errors, or call `model.engine.check_geometry()` before the next evaluation overwrites its status. See {doc}`validation` for the checks and their limits.

On a Metal model, resident `mps` tensors are used in place. Geometry, forces and the virial are computed on the GPU in float32, and `torch.mps.synchronize()` runs before each call. CPU tensors (float64) use the host-array path through unified memory.

## Neighbour lists

`compute` builds neighbour lists with a native cell-list implementation on the CPU and Metal, and with the GPU cell list on CUDA (from 128 atoms per call). It rejects coincident atoms (including coincident periodic images), non-finite positions or cells, and singular periodic cells with a `RuntimeError`. Positive separations are not regularised. Checked engine evaluations also reject distances whose squared norm underflows or whose consumed radius/inverse cannot be represented; these limits depend on the backend and requested outputs.

## Large systems (CUDA)

The CUDA engine sizes its device memory by plan rather than keeping every intermediate for the whole
call, and switches to receiver tiling on its own when a call would not otherwise fit:

- **Buffer planning.** Node values (data and gradients) share one arena by lifetime. On MACE-OMAT-0
  medium (SrTiO3, fp32) this alone takes the engine from 213 to 71 KB/atom; results are unchanged.
- **Receiver tiling.** When the untiled plan does not fit in free device memory, every interaction layer
  runs over tiles of receivers (`model.engine.auto_tile`, on by default; `model.engine.tile_rows = n` fixes
  the tile size, `0` with `auto_tile = False` disables it). Only each layer's inputs and outputs stay
  graph-sized; edge geometry, spherical harmonics, forces and the virial are formed per tile. The values a
  layer's backward pass reads are kept graph-sized when that still fits (about 24 KB/atom more for
  MACE-OMAT-0 medium, fp32; 16% faster at 400k atoms); otherwise each tile recomputes its layer's forward
  pass during the backward pass (`model.engine.keep_tiles`: `-1` automatic, `0` always recompute, `1`
  always keep; both give the same bits). Tiled results are deterministic and agree with untiled ones to
  rounding (about 1e-15 relative in fp64), but are not bit-identical.
- **Memory/speed trade-offs.** Each is its own switch on `model.engine`; none changes results beyond the
  rounding differences between tiled and untiled runs (every switch gives the same bits at a fixed tile
  size):

  | Switch | Default | Effect |
  |---|---|---|
  | `auto_tile` / `tile_rows` | on / 0 | tile layers when the untiled plan does not fit / fixed tile size |
  | `checkpointing` | off | recompute each layer's internals before its backward |
  | `keep_tiles` | -1 | keep what a tiled layer's backward reads (when it fits) instead of recomputing it |
  | `tf32` | off | float32 engine: dense layers (cuBLAS GEMMs) on TF32 tensor cores, any size. MACE-OFF23 on an A100: 11-15% faster, with energies 1e-5 to 7e-5 eV/atom and forces up to about 3e-3 eV/A away from the float32 results (float32 alone is within 1e-7 eV/atom and 2e-6 eV/A of mace-torch); not qualified for long NVE runs. No effect on float64 |
  | `tile_geometry` | -1 | when every layer is tiled: edge geometry and harmonics computed once per call in graph-sized buffers (about 110 bytes per edge more) instead of per tile and layer in both passes (-1: graph-sized when that plan fits after `keep_tiles` and tile lists are kept; 0 always, 1 never); results differ at rounding level between the two; `geometry_tiled` reports the last call. MACE-OFF23 small, 2.65M atoms on an A100: 11% faster |
  | `lazy_tile_lists` | -1 | build each tile's sender lists in the backward pass instead of keeping them for every tile (-1: when the kept lists would not fit); `tile_lists_lazy` reports the last call |
  | `keep_narrow` | 64 | recomputing tiled layers keep values up to this many columns (0: recompute everything) |
  | `recompute_inputs` | on | rebuild a recomputing layer's species-derived inputs just before its backward instead of holding them |
  | `regrow_tiles` | on | when no tile size met the automatic margin, grow the tiles on the next call from the measured free memory |
  | `node_virial` | -1 | tiled runs: keep the per-atom virial (72 bytes per atom) or add each tile's virials to per-system sums (-1: per-system when tile lists are built lazily; the stress then differs at rounding level) |
  | `regen_edges` | -1 | fully tiled runs drop the graph's stored senders and image shifts (5 bytes per edge) and rebuild each tile's from the neighbour search's cell list (about 88 bytes per atom) whenever a pass needs them; same order, same bits, about 2% slower (-1: when tile lists are built lazily); `compute()` hands the cell list over from 1M atoms (`model.set_cell_list` for your own `prepare_graph` calls) |
  | `sender_chunk_rows` | 0 | untiled runs: conv sender pass in blocks of this many receivers (4 bytes per edge; about 1% faster at 400k atoms) |

  With the defaults, MACE-OMAT-0 medium, fp32, one A100 80 GB, SrTiO3: up to 16.9M atoms (10.0M: 37 s,
  15.2M: 56 s, 16.2M: 79 s, 16.9M: 95 s per call after the first; the first call near the limit uses small
  tiles).
- **Graph build on the GPU.** Large neighbour lists (2^18 edges or more) are sorted on the device.
- **Engine-owned graphs.** `model.prepare_graph(species, system, sender, receiver, image_shifts, S, version)`
  builds the internal graph and keeps the int32 image indices (packed into one byte per edge when they
  are -1, 0 or 1); later `compute_torch` calls with that version pass `sender=receiver=shifts=None` and
  `cells=`, so the caller can free its neighbour list. `compute_torch` also accepts int32 image indices as
  `shifts` together with `cells` (the engine forms the shift vectors). `compute()`, `turbomace.relax` and
  `turbomace.md` use both on CUDA, and `model.engine.release_workspace()` before building a neighbour list
  for 1M atoms or more. The CPU engine has the same API (#23): `prepare_graph` with int32 CPU tensors keeps
  the internal graph and the image indices (one byte per edge for -1/0/1, else int8 or int32), and
  `compute_torch(..., None, None, None, ..., cells=)` forms each shift as `n . cell` in float64, so NpT runs
  need no per-step shift update in Python; `relax` and `md` take this path on CPU models too (Metal keeps
  Cartesian shifts). The CPU binding `model.engine.compute` converts any integer `shifts` array given with
  `cells=` (int64, non-contiguous) to int32 image indices, and raises for integer shifts without `cells`
  or float shifts with `cells`, so image indices are never taken as Cartesian shifts. `model.engine.release_workspace()` frees the CPU engine's per-call buffers (values,
  gradients, op workspaces; the graph is kept) and `model.engine.memory_report()` gives host bytes by
  category (`values_allocated`, `arena`, `node_values`/`edge_values` as unplanned sizes, `graph`,
  `graph_shifts`, `edge_geometry`, `op_workspaces`, `halo`, per value).

On one A100 80 GB, MACE-OMAT-0 medium in fp32 evaluates about 375k atoms of SrTiO3 untiled and 12.3M
atoms tiled (energy, forces and stress; two consecutive calls with a neighbour-list rebuild between them).
Tiling costs time: at 400k atoms a call takes 1.29 s untiled, 1.73 s with 32k-row tiles and 2.35 s with
1k-row tiles; a 12.3M-atom call takes about 80 s. `model.engine.memory_report()` lists device memory by
category and the active tile size (`tile_rows_active`); `TM_PROFILE=1` times each step inside tiled layers.

## Several GPUs

`turbomace.MultiGPU` holds one model per CUDA device and splits a batch of independent structures across
them (largest first, each to the device with the fewest atoms so far); each device runs its share in its
own thread with the single-device code, and results come back in input order:

```python
from turbomace import MultiGPU
from turbomace.md import NVT, Langevin

multi = MultiGPU.load("model.tmace", precision="fp32")  # every visible GPU, or devices=["cuda:0", "cuda:1"]
res = multi.compute(atoms_list)                          # same format as TurboMACE.compute
relaxed = multi.relax(atoms_list, fmax=0.01)             # turbomace.relax arguments
traj = multi.md(atoms_list, ensemble=NVT(Langevin(friction=0.01)), steps=1000)  # turbomace.md classes
```

Results agree with one GPU to rounding (a different batch can take the host neighbour list or another
summation order). MD initial velocities follow each structure (`md(..., structure_ids=)`), so NVE
trajectories match; thermostat noise is drawn per batch, so stochastic trajectories differ from a
one-GPU run with the same statistics. 24 SrTiO3 cells (450k atoms, MACE-OMAT-0 medium, fp32) on two
A100 80 GB: `compute` 1.94x and 20 relaxation steps 1.99x faster than one GPU (`bench/multi_gpu.py`).

### One large system across GPUs

`turbomace.domain.DomainDecomposition` splits one periodic structure across GPUs, one process per GPU
(`torch.distributed` with NCCL; `init_from_slurm()` sets it up under `srun -n P` or `torchrun`):

```python
from turbomace import load
from turbomace.domain import DomainDecomposition, init_from_slurm

rank, size, device = init_from_slurm()
model = load("model.tmace", device=device, precision="fp32")
out = DomainDecomposition(model).compute(atoms)  # same atoms on every rank; every rank gets the result
```

The structure is cut into slabs along its periodic lattice direction with the widest plane spacing. A rank
owns the atoms in its slab and holds as ghosts the atoms (periodic images included) within one cutoff of
it; only owned atoms receive edges. Before every interaction layer after the first, the engine exchanges
the ghost rows of that layer's input with the ranks that own them, and after that layer's backward pass
it returns the ghosts' gradients to their owners (as symmetrix-xl does through LAMMPS, here with NCCL).
Forces on ghosts go back to their owners; energies and virials are summed. Results agree with one GPU to
rounding; tiling and the other large-system switches work per rank. 10.0M atoms of SrTiO3
(MACE-OMAT-0 medium, fp32) on two A100 80 GB: 18.95 s per call against 37.3 s on one (1.97x); two
A100s hold 29.2M atoms (60 s per call after the first).

Current limits of this slab version: slabs along one direction (each slab plus two cutoffs must fit in one
period), positions replicated on every rank, single-point evaluations. For many GPUs use `turbomace.dd`.

### Billions of atoms: `turbomace.dd`

`turbomace.dd` scales the same scheme to a 3D grid of domains over hundreds of GPUs. No rank holds the
whole structure: each builds its own atoms from a unit cell and repetitions (or selects them from a
structure every rank has, for moderate sizes), keeps them on its GPU, and exchanges only with its 26
neighbouring domains (NCCL point to point). Molecular dynamics integrates the owned atoms, sends ghost
positions every step, and rebuilds the neighbour lists, moving atoms that crossed into another domain to
their new owner, when an atom has moved more than half the skin. Initial velocities and Langevin noise
come from each atom's id, the step and the seed, so a trajectory does not depend on the number of GPUs.

```python
from turbomace import load
from turbomace.domain import init_from_slurm
from turbomace.dd import Comm, DistributedAtoms, DomainSystem, Grid, md
from turbomace.md import NVT, Langevin

rank, size, device = init_from_slurm()             # srun: one task per GPU
model = load("model.tmace", device=device, precision="fp32")
grid = Grid(unit.cell.array * reps, size, model.r_max + 0.5)   # cutoff + skin
atoms = DistributedAtoms.from_unit_cell(unit, (reps,) * 3, grid, rank, device, rattle=0.02)
system = DomainSystem(model, atoms, Comm(), skin=0.5)
out = system.compute()                             # energy, forces on this rank's atoms, stress
log = md(system, steps=1000, timestep=2.0, ensemble=NVT(Langevin(friction=0.01)), temperature=300.0)
```

A single large structure from a file (too big for one process or `ase.io`) is converted once into spatial
blocks; every rank then reads only the blocks overlapping its domain, on any number of ranks:

```python
from turbomace.dd.io import convert, read_gro   # or read_pdb
convert(read_gro("system.gro"), "system.tmd")   # once, one process
atoms, _ = restart("system.tmd", Grid(cell, size, model.r_max + 0.5), rank, device)   # every rank
```

`read_gro` takes positions and velocities (converted from nm and nm/ps) and the box, and finds elements from
residue and atom names (protein atoms, water, common ions; `elements={"CA1": "C", ("LIG", "X1"): "S"}`
overrides). `read_pdb` takes the element columns and the CRYST1 cell. Atom ids are the input order; positions
are wrapped into the cell with image counters, so molecules stay whole when unwrapped. Conversion parses the
file once (about 0.84M atoms/s, so about 20 minutes for a billion atoms) and needs about 180 bytes per atom
of temporary disk. Check that the model covers every element: MACE-OFF23 has no Na or K, for example.

Runs longer than one job checkpoint and restart. Every rank writes its own file (no gathering), `latest` moves
only once every rank has written, and a restart may use a different number of GPUs (each rank reads only the
saved domains that overlap its own). Steps carry on from the checkpoint, so Langevin noise is the same as in
an unbroken run:

```python
from turbomace.dd import restart

log = md(system, steps=100000, timestep=2.0, ensemble=NVT(Langevin()), temperature=300.0,
         checkpoint_dir="run/ck", checkpoint_interval=5000)
# next job (same cell, any number of ranks):
atoms, step = restart("run/ck", Grid(cell, size, model.r_max + 0.5), rank, device)
system = DomainSystem(model, atoms, Comm(), skin=0.5)
log = md(system, steps=100000, first_step=step, timestep=2.0, ensemble=NVT(Langevin()), temperature=300.0,
         checkpoint_dir="run/ck", checkpoint_interval=5000)
```

Trajectories: `md(..., trajectory="run/traj", trajectory_interval=100)` makes every rank append its atoms'
ids and unwrapped positions (fp32 by default; `trajectory_velocities=True` adds velocities) to its own file,
one file per rank for the whole run. `turbomace.dd.traj.read_frames(dir)` gathers each frame ordered by id
(for systems that fit in memory), `iter_rank_frames(path)` reads one rank's file. A restarted run cuts frames
written after its checkpoint before appending.

Load balance: every rank waits for the slowest at each per-layer exchange, so the most loaded domain sets the
step time. The grid starts with even cut planes, which suits uniform systems; for proteins in water,
interfaces or systems with voids, `system.rebalance()` moves the cut planes along each axis so every slab of
ranks has the same work (the grid stays a tensor product, so each domain keeps the same 26 neighbours, and
every domain stays at least one cutoff plus skin thick), sends the atoms to their new owners and rebuilds.
`rebalance("edges")` weighs atoms by their neighbour count; `rebalance("time")` (the default once calls have
been timed) also scales each rank's atoms by its measured compute time per edge. `system.imbalance()` returns
the max/mean over the ranks of the compute time per call (waits in the exchange excluded) and of the edges;
`system.stats` holds them (`time_imbalance`, `edges_imbalance`, also `owned_imbalance`, `ghosts_imbalance`).
In MD, `md(..., balance=1.1)` checks the time imbalance at every neighbour-list rebuild and rebalances above
the threshold. Checkpoints record the cut planes; a restart on any grid reads the overlapping parts. On two
A100s (NCCL, MACE-OMAT-0 medium fp32, 192k atoms of SrTiO3 filling 60% of the cell along the split axis) the
even grid takes 389 ms per call at a time imbalance of 1.67, the balanced grid 234 ms at 1.00.

```python
system = DomainSystem(model, atoms, Comm(), skin=0.5)
system.rebalance()                                  # before the run: cut planes by work
log = md(system, steps=100000, timestep=2.0, balance=1.1)   # and again when the imbalance passes 1.1
```

`scripts/cluster/dd_md.slurm` runs this across nodes (checkpoints, resumes, and writes a trajectory when
`TM_TRAJ_EVERY` is set). Results match one GPU to rounding (2 ranks with
NCCL, 2x2x2 and 3x3x3 grids with gloo; 40 NVE steps with 13 rebuilds and migrations agree to 2e-14 A).
Two A100 80 GB: 10.0M atoms 17.1 s per call, 29.2M atoms 54 s, 31.1M atoms 69 s (the largest; about 15.6M
owned atoms per GPU). The per-layer exchange goes through two buffers of `halo_buffer_mb` (default 256 MB)
each, in column chunks when a layer's ghost rows do not fit. Every domain must be at least
one cutoff plus skin thick along each split direction. Tested on at most two GPUs (BlueBEAR's limit);
with `Comm` over gloo, any number of ranks can share the GPUs for correctness checks.

## Threads

The CPU backend uses OpenMP; set the thread count with `OMP_NUM_THREADS`.
