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
use `compute_torch`; resident GPU tensors, prepared/image graphs and output reuse are rejected.
Synthetic-model numerical qualification passed on ARCHER2 MI210 (`gfx90a`, ROCm 6.3.4).
Controlled MI210 host-workflow/table comparisons pass their scoped 3% gates; Radeon/wave32
remains unqualified. See {doc}`../accuracy` and {doc}`../performance`.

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
device memory. The [MI210 checkpoint report](../../bench/baselines/hip-checkpoint-2026-11/REPORT.md)
records 10.881–13.104% opt-in replay overhead. Its 36.066% arena saving corresponds to 3.518–3.535%
total-owned savings in exact mode and 27.554–28.238% in spline mode for the measured synthetic cases;
these are not whole-device VRAM savings. The separate default-off 124-case warm 3% gate passes.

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
The CPU backend uses OpenMP; set the number of threads with `OMP_NUM_THREADS`.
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
`radial="exact"` evaluates the networks themselves: slower (roughly 1.5 to 2 times), and useful as a
reference. After a call, `model.spline_error` reports the largest sampled error of the tables.

If the tables for the elements present would exceed `spline_mem_budget` (by default 2 GiB on the
CPU, 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 512 MiB on Metal), the CPU and CUDA fall
back to the exact radial functions and emit a `TurboMACEWarning`; Metal raises an error. This can
happen with many elements in models whose radial functions depend on the element pair (for example
MACE-OMAT-0).

`elements=[...]` prepares the tables for more elements than the first structure has, so that a new
element appearing later does not trigger a rebuild. It does not make anything faster.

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

`compute` takes `ase.Atoms` and honours their cell and periodic boundary conditions.

| Key | Present when | Shape | Unit |
| --- | --- | --- | --- |
| `energy` | always | scalar | eV |
| `forces` | `forces=True` (default) | `(N, 3)` | eV/Å |
| `stress` | `stress=True` (default) | `(3, 3)` | eV/Å³ |
| `node_energy` | `node_energy=True` | `(N,)` | eV |

The stress is zero for a structure that is not periodic in all three directions. Its sign follows
ASE: positive stress means the cell wants to shrink. `model.compute(atoms, forces=False,
stress=False)` returns the energy alone.

## Compute a batch

```python
structures = [bulk("Cu", cubic=True) * (n, n, n) for n in (2, 3, 4)]
res = model.compute(structures)
print(res["energy"])                 # (3,)
print(res["stress"].shape)           # (3, 3, 3)
print(res["forces"].shape)           # (8 + 27 + 64) * 4 atoms, 3
```

A list (or any iterable) of structures is evaluated as one batch: `energy` has shape `(S,)`,
`stress` `(S, 3, 3)`, and `forces` and `node_energy` are concatenated over the atoms in input
order. To split them per structure:

```python
import numpy as np

split = np.cumsum([len(a) for a in structures])[:-1]
forces_per_structure = np.split(res["forces"], split)
```

On a GPU, batching small structures is the most effective way to use the device. On CUDA, a large
batch is split into chunks of at most `max_atoms` atoms (by default chosen from the free GPU memory;
a chunk that runs out of memory is retried at half the size). Results do not depend on the chunking
beyond rounding.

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
non-finite positions and singular periodic cells with a `RuntimeError`.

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
