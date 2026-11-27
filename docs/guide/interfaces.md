# ASE, torch-sim and PyTorch

TurboMACE plugs into three Python ecosystems: an ASE calculator, a torch-sim model and a
differentiable PyTorch op. All three use the same loaded model, so load it once with the device and
precision you want ({doc}`compute`) and pass it in.

## ASE calculator

```python
import turbomace as tm
from ase.build import bulk
from turbomace.ase import TurboMACECalculator

model = tm.load("model.tmace", device="cpu")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
atoms.calc = TurboMACECalculator(model)

print(atoms.get_potential_energy())        # eV
print(atoms.get_forces().shape)            # (N, 3), eV/Å
print(atoms.get_stress())                  # Voigt 6-vector, eV/Å³
print(atoms.get_potential_energies()[:3])  # per-atom energies, eV
```

The calculator provides `energy`, `free_energy`, `forces`, `stress`, `energies` (per-atom) and `stresses`
(per-atom), and for polar models `charges` and `dipole` ({doc}`polar`). Use it with any ASE tool: optimisers,
filters, MD integrators, NEB, phonons.

**Per-atom stresses.** `atoms.get_stresses()` returns ASE's per-atom stress, shape `(N, 6)` in Voigt order,
eV/Å³: each atom's share of the virial divided by the cell volume, so the atoms sum to `atoms.get_stress()`. This is
the convention of ASE's Lennard-Jones calculator and of mace-torch's `stresses`. Each bond's virial
`vec ⊗ dE/dvec` (symmetrised) goes half to each of its two atoms, as in LAMMPS `compute stress/atom`; any such split
is a choice, so only the sum is physical. They are computed only when asked for, and only for structures periodic
in all three directions (otherwise ASE raises its "property not implemented" error). Polar models (the long-range
strain terms belong to no atom), models with a dispersion correction and Metal and HIP models do not list
`stresses`. The same values come from `compute(atoms, atom_virial=True)["atom_virial"]` divided by the volume
({doc}`compute`).

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | | A loaded `TurboMACE`, or a path to a `.tmace` file (a `SumModel`, `Electrostatics` term or `MultiGPU` raises `TypeError`: those run in `MD` and `Relaxation`) |
| `skin` | `"auto"` | Verlet skin (Å) for reusing the neighbour list between calls: `"auto"` is 1.0 for a structure of under 1024 atoms on a CUDA model and 0.5 otherwise; `0` builds a fresh list every call |
| `neighbor_backend` | `"cuda"` on a GPU model, else `"native"` | Neighbour-list builder: `"native"`, `"cuda"` or `"vesin"` (another name raises `ValueError`) |
| `device`, `precision`, `radial`, `spline_tol`, `dispersion`, `elements`, `spline_mem_budget`, `num_threads`, `head` | as `tm.load` | The options of `tm.load`: how to load a path (`head`: one head of a multi-head file, #549) |
| `restart`, `ignore_bad_restart_file`, `label`, `atoms`, `directory` | | ASE's own; any other keyword raises `TypeError` |

**Change detection.** `check_state` returns the same list of changed properties as ASE's `compare_atoms`
(`positions`, `numbers`, `cell`, `pbc`, `initial_charges`, `initial_magmoms`, an array present on one side only),
plus `features`, `polar_inputs` and `dispersion_charge` when the model reads them from `atoms.info`. Its comparison
is a cheaper equivalent of ASE's (identical arrays and a finite largest difference are decided without
`np.allclose`; NaN or infinity defer to ASE's own test), 14-19 us per call instead of 115-145 us (#505; Ice Lake
node, 5 to 216 atoms, ASE 3.29).
`TM_ASE_CHECK=0` uses ASE's own comparison. ASE lists the changed arrays in set order; this one lists `cell` and
`pbc` first, then the arrays in ASE's `all_changes` order.

With a path, the model is loaded with these options: on the CPU unless you pass `device`, in fp64
unless you pass `precision` (fp32 on `device="metal"`). With an already loaded model, an option
that differs from its configuration raises `ValueError` (`device="cuda"` matches any CUDA device;
`elements` only prepares a model while loading). The torch-sim model follows the same rule.

**Stress.** Stress is computed for any structure whose cell spans a positive volume: fully periodic
structures and also vacuum-padded slabs, wires and molecules in a box (the virial over the cell volume, as
`compute` returns it, {doc}`compute`). Without such a cell, or for a polar model that is not periodic in all three
directions, asking for it raises ASE's usual "property not implemented" error. When it is computed, it comes
together with the forces, so a barostat that asks for both costs one evaluation.

**Neighbour lists.** The list is built out to `r_max + skin` and reused while no atom pair can have
entered the cutoff, also when the cell changes, so MD and cell relaxations rebuild it only now and
then. The results are the same as with a fresh list. For single-point calculations on unrelated
structures, `skin=0` avoids the small cost of the extra edges.

An NPT run with ASE, for example:

```python
import numpy as np
from ase import units
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

MaxwellBoltzmannDistribution(atoms, temperature_K=600, rng=np.random.default_rng(0))
dyn = NPTBerendsen(atoms, timestep=1 * units.fs, temperature_K=600, pressure_au=0.0,
                   taut=100 * units.fs, taup=1000 * units.fs, compressibility_au=4.57e-5 / units.bar)
dyn.run(100)
print(atoms.calc.neighbors.n_builds, "neighbour-list builds in 100 steps")
```

For many structures or long runs, TurboMACE's own drivers
({doc}`relax`, {doc}`md`) avoid ASE's per-step Python overhead and batch structures on the GPU.

## torch-sim model

`TorchSimModel` wraps a model as a [torch-sim](https://pypi.org/project/torch-sim-atomistic/)
`ModelInterface`, so torch-sim's integrators, optimisers and autobatchers can drive it. Install the
`torchsim` extra (`torch-sim-atomistic`); importing `turbomace.torchsim` without it raises
`ImportError`.

```python
import torch
import torch_sim as ts
from ase.build import bulk

import turbomace as tm
from turbomace.torchsim import TorchSimModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TorchSimModel(tm.load("model.tmace", device=device.type))

systems = [bulk("Cu", cubic=True) * (3, 3, 3) for _ in range(4)]      # four systems, one call per step
state = ts.io.atoms_to_state(systems, device=device, dtype=torch.float64)

out = model(state)
print(out["energy"].shape, out["forces"].shape, out["stress"].shape)   # (4,), (432, 3), (4, 3, 3)
```

All systems of a state are evaluated in one engine call. This example was written for
torch-sim-atomistic 0.5; torch-sim's own API can change between releases.

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | | A loaded `TurboMACE`, or a `.tmace` path (loaded on `device`); other potentials raise `TypeError`, as in the ASE calculator |
| `device` | the model's device | torch device of the state; must match the model's device (`mps` for a Metal model, loaded in fp32 from a path) |
| `precision`, `radial`, `spline_tol`, `dispersion`, `elements`, `spline_mem_budget`, `num_threads`, `head` | as `tm.load` | How to load a path; for a loaded model, a different value raises `ValueError` |
| `dtype` | `torch.float64` | dtype of the returned tensors; must be `torch.float32` on `mps` |
| `compute_forces`, `compute_stress` | `True` | What to return; can be changed later as attributes |
| `skin` | `"auto"` | Verlet skin (Å), as for the ASE calculator: `"auto"` is 1.0 for a call of under 1024 atoms on a CUDA model and 0.5 otherwise; `0` rebuilds the neighbour list every call |
| `neighbor_backend` | `"cuda"` on a GPU model, else `"native"` | Neighbour-list builder by the ASE calculator's names: `"native"`, `"vesin"` or `"cuda"` (CUDA models only) |
| `neighbor_list_fn` | the `neighbor_backend` default | A neighbour-list function with torch-sim's signature (not together with `neighbor_backend`). torch-sim 0.5's `torchsim_nl` falls back, without vesin's torch module or a working nvalchemiops, to a list that misses the periodic images of slabs and wires |
| `per_atom_energies` | `False` | Also return per-atom energies as `"energies"` |
| `per_atom_stresses` | `False` | Also return per-atom stresses as `"stresses"` (CPU and CUDA; polar models and dispersion raise `ValueError`, Metal `NotImplementedError`) |
| `polar_open_cell` | `"given"` | Polar models exported with `pbc_handling` `"pbc"` or `"slab"`: an open structure's k-space sum in the state's cell (`"given"`, as mace-torch's torch-sim model), in mace-torch's box around the atoms (`"box"`, as `compute` and the ASE calculator by default; on CUDA too since #511), or `None` for the model's own choice. A loaded model with another choice is not changed: the adapter wraps a copy built from its program ({doc}`polar`) |

The neighbour list is reused under the same rule as the ASE calculator, including under a changing
cell. A change to `atomic_numbers` or `system_idx` rebuilds the cached graph, including when a
CPU state is edited through a NumPy view. Charge and spin, for models that use them, are read
from the state's `charge` and `spin`.
Stress is the virial over the cell volume for any cell with a positive volume (slabs and molecules in a box too,
{doc}`compute`); it is zero for a singular cell and, for polar models, for systems not periodic in all three
directions.

A system periodic in some directions only whose cell is singular (ASE's slab cell `[a, b, 0]`, #490) is searched
by the default lists, as in `compute()`. With torch-sim's `torchsim_nl` passed as `neighbor_list_fn` it raises
`ValueError`, since that list returned wrong pairs for it (a 4.5% energy error on a test slab); give the
non-periodic directions a cell vector there. A fully periodic system with a singular cell raises `RuntimeError`
with the default lists.

The output dictionary holds:

| Key | Shape | Unit | When |
| --- | --- | --- | --- |
| `energy` | `(S,)` | eV | always |
| `forces` | `(N, 3)` | eV/Å | `compute_forces` |
| `stress` | `(S, 3, 3)` | eV/Å³ | `compute_stress` |
| `energies` | `(N,)` | eV | `per_atom_energies`; sum to `energy` per system |
| `stresses` | `(N, 3, 3)` | eV/Å³ | `per_atom_stresses`; each atom's virial share over its system's volume, summing to `stress` per system (zero where `stress` is), as the ASE calculator's `stresses` |
| `charges`, `dipoles`, `dipole` | `(N,)`, `(N, 3)`, `(S, 3)` | e, e Å | polar models, on every call (the engine reads them back on every call anyway); as `compute` returns them ({doc}`polar`) |

torch-sim's `ModelInterface` documents only `energy`, `forces` and `stress` (and "model-specific outputs");
`energies`, `stresses`, `per_atom_energies` and `per_atom_stresses` are the names its own pair-potential models use.
`energies` and `stresses` cost nothing unless asked for; a polar model's outputs are always returned, since the
engine call reads them back anyway (with a `dtype` other than float64 they are cast like the other outputs).

### Species-swap Monte Carlo

For a mixture, torch-sim 0.5 can drive fixed-composition Metropolis swaps using TurboMACE energies.
Load a model trained for every element in the mixture. The RNG persists across steps, and `kT` is in eV.

```python
from ase import units

state = ts.io.atoms_to_state(mixed_structures, device=device, dtype=torch.float64)
loaded = tm.load("model.tmace", device=device.type)
potential = TorchSimModel(loaded, compute_forces=False, compute_stress=False)
mc = ts.swap_mc_init(state, potential)
rng = torch.Generator(device=device).manual_seed(7)
for _ in range(100):
    mc = ts.swap_mc_step(mc, potential, kT=units.kB * 300, rng=rng)
structures = mc.to_atoms()
```

For a hybrid swap/MD sweep, use the accepted sites as the initial coordinates of a fixed-cell NVT leg.
Draw fresh velocities at the same temperature. Use a different MD seed for each leg and keep the
swap generator across sweeps.

```python
from turbomace.md import Langevin, MD, NVT

for atoms in structures:
    atoms.set_momenta(None)
md = MD(loaded, ensemble=NVT(Langevin(friction=0.02)), timestep=0.25, seed=123, fix_com=False)
runs = md.run(structures, steps=100, temperature=300)
if any(result.failed for result in runs):
    raise RuntimeError("MD leg failed")
state = ts.io.atoms_to_state([result.atoms for result in runs], device=device, dtype=torch.float64)
mc = ts.swap_mc_init(state, potential)
```

## PyTorch autograd op

`turbomace.torch_op.energy` returns per-system energies as a differentiable torch tensor, so
TurboMACE can be part of a larger PyTorch computation: a combined potential, a custom restraint, or
an optimisation with a torch optimiser. The backward pass is TurboMACE's own force calculation.

```python
import torch
import turbomace as tm
from ase.build import bulk
from turbomace.neighbors import build_graph
from turbomace.torch_op import energy

model = tm.load("model.tmace", device="cpu")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
atoms.rattle(0.05, seed=0)
g, _, _ = build_graph([atoms], model.r_max, model.species_of)

as_t = lambda x: torch.from_numpy(x)
pos = as_t(g.positions).requires_grad_(True)
e = energy(model, pos, as_t(g.species), as_t(g.system), as_t(g.sender), as_t(g.receiver),
           as_t(g.shifts), n_systems=g.n_systems)
e.sum().backward()
forces = -pos.grad                     # equals model.compute(atoms)["forces"]
```

The tensors must be on the model's device and contiguous: positions and shifts float64 (float32 on
`mps`), the index tensors int32. The shifts are fixed Cartesian vectors, so keep moves small or
rebuild the graph when atoms move far.

:::{warning}
Only first derivatives with respect to positions come from the engine. `create_graph=True` and Hessians are
evaluated by the (much slower) training path for a CPU or CUDA float64 model loaded with `radial="exact"` (on the
model's device) and raise `RuntimeError` for any other model; gradients with respect to the model weights are not provided, so the op
cannot be used for training. For stress, use `compute` or `compute_graph`. For second derivatives and
weight gradients, use the (much slower) training path, {doc}`training`.
:::
