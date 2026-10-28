# Loading and computing

`turbomace.load` builds an engine for a device and precision; `TurboMACE.compute` evaluates it on `ase.Atoms`. For pre-built neighbour graphs, use `compute_graph` (NumPy) or `compute_torch` (torch tensors).

## Loading

```python
import turbomace as tm

model = tm.load("model.tmace")                                   # CPU, fp64, spline radial
gpu = tm.load("model.tmace", device="cuda")                      # first CUDA device
gpu1 = tm.load("model.tmace", device="cuda:1", precision="fp32")
exact = tm.load("model.tmace", radial="exact")                   # CPU only
```

`load` also accepts a `turbomace.Program` instead of a path. The arguments are described in {doc}`configuration`. Invalid values raise `ValueError` rather than being ignored: an unknown `device`, `radial` or `precision`, or `radial="exact"` on CUDA. Loading on CUDA from a build without CUDA raises `RuntimeError`.

### CPU or GPU

A CUDA model is pinned to its device index at load time. Use `device="cuda:N"` to choose a device explicitly.

### fp64 or fp32

`precision="fp32"` runs features, activations and gradients in float32, with `sgemm` on the CPU and cuBLAS `Sgemm` on CUDA. Geometry, spline tables and the outputs stay float64, so the API is unchanged and energies accumulate in double.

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
model = tm.load("model.tmace", device="cpu", precision="fp32")   # next release
```
:::
::::

:::{note}
fp32 on the **CPU** is available from the next release. In the current release, `precision="fp32"` with `device="cpu"` raises `ValueError`. fp32 on CUDA works now. See the {doc}`../faq`.
:::

fp32 agrees with mace-torch to about 2e-5 eV/atom and 2e-4 eV/Å on the tested variants; see {doc}`validation`.

### Spline or exact radial

By default the radial network is evaluated from spline tables built at load time. `spline_tol` (default `1e-7`) sets the accuracy relative to the column maximum; smaller values mean larger tables. `radial="exact"` evaluates the radial MLP itself: it is the validation mode, it is CPU only, and it is slower. `model.spline_error` reports the estimated sampled interpolation error before the tables are stored in float, not the achieved error of the stored tables; see {doc}`validation`.

The spline tables are built, on the first call, only for the elements that are in the structure (for a model with element-pair-dependent radials such as OMAT, one table per pair of those elements). `elements=[...]` (a list of atomic numbers) prepares for more elements in advance: it does not make the tables smaller or the steps faster, it only avoids rebuilding them when a new element shows up later. A longer list than the structure needs adds tables, and past the memory budget the CPU falls back to the exact radial MLP (about 20 times slower for MACE-OMAT-0 medium with eight elements, in a test on SrTiO3); see {doc}`../faq`.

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

`node_energy=True` returns atomic energies in input atom order, including for batches with different system sizes; per-system sums equal the total energies. Through ASE, they are available as `atoms.get_potential_energies()`.

### Batching

Batches are passed as a list. The engine builds one graph for the whole batch and evaluates it in one call, which is the cheapest way to use a GPU with small systems. Mixed heads within one batch are not supported.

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

`compute_graph` returns the energy per system, forces, `dE_dstrain` (the virial; divide by the cell volume for the stress) and, with `node_energy=True`, per-atom energies. The `version` field of a graph lets the engine reuse cached graph metadata: **callers must change it whenever topology, species or system mappings change.** A negative version (what `build_graph` sets, `-1`) makes the engine rebuild its graph metadata on every call; a non-negative version lets it reuse the metadata while the version and the atom and edge counts are unchanged.

`compute_torch` is the zero-copy variant for torch tensors on the model's device. Index tensors must be `int32`, float tensors `float64`, and all tensors contiguous. Metadata is validated before native code runs:

| Problem | Exception |
| --- | --- |
| Not a `torch.Tensor`, wrong dtype, non-integer or tensor `n_systems` | `TypeError` |
| Wrong device, non-contiguous, wrong shape, invalid `n_systems` | `ValueError` |

Outputs are freshly allocated torch tensors on the same device. The graph-level API trusts you to supply valid geometry. See {doc}`validation` for what is and is not rejected.

## Neighbour lists

`compute` builds neighbour lists with a native cell-list implementation by default. It rejects coincident atoms (including coincident periodic images), non-finite positions or cells, and singular periodic cells with a `RuntimeError`. Positive but tiny separations are not regularised.

## Threads

The CPU backend uses OpenMP; set the thread count with `OMP_NUM_THREADS`.
