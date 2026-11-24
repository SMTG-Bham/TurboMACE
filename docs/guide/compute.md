# Energies, forces and stress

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
| `radial` | `"spline"` | `"spline"` (tables) or `"exact"` (the radial network itself; all backends) |
| `spline_tol` | `1e-7` | Accuracy target of the spline tables, relative to each radial function's maximum |
| `elements` | `None` | Atomic numbers to prepare for in advance (see below) |
| `spline_mem_budget` | per device | Largest size of the spline tables in bytes |
| `dispersion` | `None` | A {class}`turbomace.Dispersion` correction ({doc}`dispersion`) |
| `num_threads` | `None` | CPU OpenMP threads per model; `None` or `0` uses `OMP_NUM_THREADS` |

Invalid values raise `ValueError`; asking for a backend that is not in your build raises
`RuntimeError`. All options are listed in {doc}`../reference/configuration`.

See the {doc}`backend capability matrix <../reference/capabilities>` for model and workflow limits.
For AMD installation, batching, memory controls and qualification, see {doc}`hip`.

### Experimental resident ROCm calls

ROCm tensor dtypes, graph ownership and stream ordering are described in
{doc}`hip`. The host-array and resident routes have different synchronization contracts.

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
Apple GPUs; fp32 with spline or exact radial evaluation. Shaders are compiled on the first call.
:::
::::

A model stays on the device it was loaded on. To use several GPUs, see {doc}`multi-gpu`.

### Precision

`precision="fp64"` (the default) evaluates the network in double precision; `"fp32"` in single
precision, which reduces feature-buffer memory. Host-array geometry and outputs are float64 on all
backends, and CUDA/ROCm tensor geometry and outputs are float64 too. Resident Metal (`mps`)
tensors use float32 geometry and outputs. See {doc}`../accuracy` for measured errors, validation
tolerances and model-specific exceptions.

Use fp64 for reference numbers, finite differences and very long NVE runs where energy drift
matters; fp32 for screening, relaxation and thermostatted MD.

### Spline or exact radial functions

By default the radial networks are replaced by spline tables, built on the first call for the
elements in the structure. `spline_tol` sets their accuracy (smaller values give larger tables).
`radial="exact"` evaluates the networks themselves and is useful as a reference. Its extra cost
depends on the model and workload; see {doc}`../performance`. After a call, `model.spline_error` reports the largest sampled error of the tables.

If the tables for the elements present would exceed `spline_mem_budget` (by default 4 GiB on the
CPU, 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA/HIP, 512 MiB on Metal), the engines fall
back to the exact radial functions and emit a `TurboMACEWarning`. This can
happen with many elements in models whose radial functions depend on the element pair (for example
MACE-OMAT-0).

`elements=[...]` prepares the tables for more elements than the first structure has, so that a new
element appearing later does not trigger a rebuild. It does not make anything faster. On the CPU, a
structure with a new element no longer rebuilds the tables of the pairs it already has: only the
new pairs are built, and the tables are bit-identical to a full rebuild (`TM_TABLE_INCR=0` rebuilds
everything).
While the old tables are copied into the new ones, both are in memory, and `spline_mem_budget` is checked against the new tables alone, so the transient peak can be up to twice the budget (`TM_TABLE_INCR=0` avoids the second copy).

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
three directions still raises. The stress stays zero for such structures (it is defined for cells periodic in all
three directions only). Paths that sum images along all three cell vectors still need a cell of non-zero volume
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
| `charges`, `dipoles`, `dipole` | polar models ({doc}`polar`) | `(N,)`, `(N, 3)`, `(3,)` | e, e Å, e Å |

The stress is zero for a structure that is not periodic in all three directions. Its sign follows
ASE: positive stress means the cell wants to shrink. `model.compute(atoms, forces=False,
stress=False)` returns the energy alone.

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
`stress` `(S, 3, 3)` (and a polar model's `dipole` `(S, 3)`), and `forces` and `node_energy` (and `charges`,
`dipoles`) are concatenated over the atoms in input order. To split them per structure:

```python
import numpy as np

split = np.cumsum([len(a) for a in structures])[:-1]
forces_per_structure = np.split(res["forces"], split)
```

Batching small structures helps use a GPU efficiently. CUDA switches to GPU neighbour lists and
`max_atoms` chunking from 128 effective atoms per call; atoms in a structure with a non-periodic
axis count half towards that threshold. Smaller CUDA calls use one host-built graph. HIP chunks
at every batch size with host neighbour lists ({doc}`hip`). The automatic budget uses free GPU
memory and shrinks after allocation failures; a single structure is never split. CPU and Metal
evaluate the batch in one call and ignore `max_atoms`. Results can differ with chunking at rounding level.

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

## Select a model head

A CPU program exported with `heads=` can evaluate a different head for each structure in one batch.
Set `atoms.info["head"]` to the exported head name; an omitted value uses the program's default.
Single-head files ignore this key. See {doc}`export` for export options and tensor-level selectors.

## Your own neighbour lists

If you build neighbour lists yourself, pass them as a {class}`turbomace.Graph` to `compute_graph`.
Atoms are given as model element indices (`model.species_of(numbers)`), edges as sender and receiver
atom indices plus the Cartesian shift of the periodic image. Use a full directed list, including
both directions of each neighbour pair. Each edge vector is
`positions[receiver] - positions[sender] + shifts`; exclude zero-length self edges.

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

`compute_torch` evaluates tensor inputs: contiguous float64 geometry and int32 indices on CPU,
CUDA or resident ROCm, or float32 geometry on Metal's `mps` device. Metal also accepts CPU tensors;
HIP CPU tensors use host staging. Outputs are newly allocated unless a supported `out=` tuple is
provided. CUDA and warmed resident ROCm calls can be asynchronous; use `check_geometry=True`
while validating your inputs. For PyTorch derivatives, see {doc}`interfaces`.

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

On CUDA, automatic receiver tiling reduces workspace memory for large structures. Capacity still
depends on the model, graph, precision and available host/device memory. For structures larger than one GPU can hold, see
{doc}`large-systems`; for memory and speed trade-offs, see {doc}`../performance`.

Tiled force and stress calls that build lazy sender lists or receiver sub-blocks during execution need
host synchronization. They run directly instead of replaying a CUDA graph, including with `TM_GRAPH=1`,
and issue one notice per model. Host-offload statistics under `TM_DEBUG` have the same restriction.
The selected memory plan and numerical work are retained; stored-list tiles and energy-only calls remain
eligible for replay.
