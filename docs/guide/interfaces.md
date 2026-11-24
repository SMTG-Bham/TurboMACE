# ASE, torch-sim and PyTorch

TurboMACE plugs into three Python ecosystems: an ASE calculator, a torch-sim model and a
differentiable PyTorch op. All three use the same loaded model, so load it once with the device and
precision you want ({doc}`compute`) and pass it in. Check {doc}`../reference/capabilities` for
backend limits; the HIP backend supports ASE and autograd but rejects `TorchSimModel`.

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

The calculator provides `energy`, `free_energy`, `forces`, `stress` and `energies` (per-atom), and for polar
models `charges` and `dipole` ({doc}`polar`). Use it with any ASE tool: optimisers, filters, MD integrators, NEB,
phonons.

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | | A loaded `TurboMACE`, or a path to a `.tmace` file |
| `skin` | `"auto"` | Verlet skin (Å) for reusing the neighbour list between calls: `"auto"` is 1.0 for a structure of under 1024 atoms on a CUDA model and 0.5 otherwise; `0` builds a fresh list every call |
| `neighbor_backend` | `"cuda"` on a CUDA model, else `"native"` | Neighbour-list builder: `"native"`, `"cuda"` or `"vesin"` |
| `device`, `radial`, `spline_tol`, `dispersion` | | Only when `model` is a path: how to load it |

**Change detection.** `check_state` returns the same list of changed properties as ASE's `compare_atoms`
(`positions`, `numbers`, `cell`, `pbc`, `initial_charges`, `initial_magmoms`, an array present on one side only),
plus `features`, `polar_inputs` and `dispersion_charge` when the model reads them from `atoms.info`. Its comparison
is a cheaper equivalent of ASE's (identical arrays and a finite largest difference are decided without
`np.allclose`; NaN or infinity defer to ASE's own test), 14-19 us per call instead of 115-145 us (#505; Ice Lake
node, 5 to 216 atoms, ASE 3.29).
`TM_ASE_CHECK=0` uses ASE's own comparison. ASE lists the changed arrays in set order; this one lists `cell` and
`pbc` first, then the arrays in ASE's `all_changes` order.

With a path, the model is loaded on the CPU in fp64 unless you pass `device`. To control precision,
load the model yourself. Passing `radial` or `spline_tol` that differ from an already loaded model
raises `ValueError`.

**Stress.** Stress is computed only for structures periodic in all three directions; for others,
asking for it raises ASE's usual "property not implemented" error. When the structure is fully
periodic, the stress is computed together with the forces, so a barostat that asks for both costs
one evaluation.

**Neighbour lists.** The list is built out to `r_max + skin` and reused while no atom pair can have
entered the cutoff, also when the cell changes, so MD and cell relaxations rebuild it only now and
then. Results agree with a fresh list to rounding; extra zero-weight edges can change summation order. For single-point calculations on unrelated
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

device = torch.device("cuda" if torch.cuda.is_available() and torch.version.hip is None else "cpu")
model = TorchSimModel(tm.load("model.tmace", device=device.type), skin=0.5)

systems = [bulk("Cu", cubic=True) * (3, 3, 3) for _ in range(4)]      # four systems, one call per step
state = ts.io.atoms_to_state(systems, device=device, dtype=torch.float64)

out = model(state)
print(out["energy"].shape, out["forces"].shape, out["stress"].shape)   # (4,), (432, 3), (4, 3, 3)
```

All systems of a state are evaluated in one engine call. This example was written for
torch-sim-atomistic 0.5; torch-sim's own API can change between releases.

| Argument | Default | Meaning |
| --- | --- | --- |
| `model` | | A loaded `TurboMACE`, or a `.tmace` path (loaded on `device`) |
| `device` | the model's device | torch device of the state; must match the model's device type (`mps` for a Metal model) |
| `dtype` | `torch.float64` | dtype of the returned tensors; must be `torch.float32` on `mps` |
| `compute_forces`, `compute_stress` | `True` | What to return; can be changed later as attributes |
| `skin` | `0.5` | Verlet skin (Å); `0` rebuilds the neighbour list every call |
| `neighbor_list_fn` | GPU cell list on CUDA, torch-sim's on the CPU | A neighbour-list function with torch-sim's signature |

The neighbour list is reused under the same rule as the ASE calculator, including under a changing
cell. Charge and spin, for models that use them, are read from the state's `charge` and `spin`.
Stress is zero for systems that are not periodic in all three directions.

A system periodic in some directions only whose cell is singular (ASE's slab cell `[a, b, 0]`, #490) raises
`ValueError` with torch-sim's neighbour list (the default on the CPU and Metal), which returned wrong pairs for it (a 4.5% energy
error on a test slab); give the non-periodic directions a cell vector, or pass a `neighbor_list_fn` that takes such
cells. TurboMACE's own searches do (CUDA's default, and {func}`turbomace.neighbors.batched_neighbor_list`).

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

Inputs must be on the model's device. The op converts positions to contiguous float64 for
CPU/CUDA/ROCm evaluation, or float32 on `mps`; returned energies and position gradients follow
the input positions' dtype. Shifts must already have the engine's real dtype and indices must be
contiguous int32. Shifts are fixed Cartesian vectors: rebuild the graph and shifts when necessary,
and advance `version` whenever topology, species or system assignments change.

For embedding models pass `features=`, or `total_charges=` / `total_spins=`. Polar models also
need cells and periodic flags ({doc}`polar`). Resident ROCm stream and ownership rules are in {doc}`hip`.

:::{warning}
Only first derivatives with respect to positions are available. `create_graph=True`, Hessians and
gradients through model weights are not provided, so the op cannot be used for training.
Cells, shifts, total charges and external fields must be fixed inputs; tensors requesting
those gradients raise `ValueError`. For stress, use `compute` or `compute_graph`.
:::
