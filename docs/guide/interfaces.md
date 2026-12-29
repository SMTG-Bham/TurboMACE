# ASE, torch-sim and PyTorch

## Attach an ASE calculator

```python
from ase.build import bulk
from turbomace.ase import TurboMACECalculator

atoms = bulk("Cu", cubic=True) * (2, 2, 2)
atoms.calc = TurboMACECalculator("model.tmace")
print(atoms.get_potential_energy(), atoms.get_forces().shape)
print(atoms.get_stress())  # ASE Voigt order: xx, yy, zz, yz, xz, xy
```

For a fixed periodic cell, the calculator can often confirm that the list is valid
without allocating an array of displacements. It still compares against the positions
at the last build. Larger moves and cell changes use the full displacement and strain test.

A path accepts the loading options in [Options and environment variables](../reference/configuration.md). You can also pass an already loaded model. The calculator reuses the neighbour list across small displacements and cell changes. Use `skin=0` for unrelated single points. Stress requires a cell with positive volume, and polar models require full periodicity. Call `atoms.get_stresses()` for per-atom stresses on compatible CPU, CUDA or Metal models with a positive cell volume. Request `becs` or `polarizability` through the ASE calculator for supported field models. MACELES exposes latent charges through `get_charges()`. Use ASE's optimisers or dynamics with this calculator, or use the batched [Structure relaxation](relax.md) and [Molecular dynamics](md.md) drivers.

`copy.copy(calc)` gives a calculator that shares the loaded model but has its own cached atoms, results and neighbour list, as ASE's NEB expects when each image gets its own copy. Evaluating one copy leaves the others' cached results valid, so `ase.io.write` still stores them.

For a [nudged elastic band](neb.md), `turbomace.neb.attach_calculators` batches changed images on a shared model.
Use `turbomace.neb.NEB` or `DyNEB` to also share the calculation of tangents and springs.

### Scan energies without derivatives

For energy-only scans, set `energy_only=True` to avoid the backward pass.
The flag also covers force-consistent energy and atomic energies.

```python
from ase.eos import calculate_eos

atoms.calc = TurboMACECalculator("model.tmace", energy_only=True)
scan = calculate_eos(atoms, npoints=11, eps=0.04)
volume, energy, bulk_modulus = scan.fit()
```

ASE continues to apply constraints. Calling `get_forces()` or `get_stress()`
after the energy now costs a second evaluation. Leave the flag off for
optimisation or dynamics when both quantities are needed at the same step.

## Tune a CUDA calculator

For a long run, calibrate once on a representative structure with the GPU idle.
Use the same model, skin and neighbour backend as the run.

```python
from ase.build import bulk
from turbomace.ase import TurboMACECalculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 6
atoms.calc = TurboMACECalculator("mpa.tmace", device="cuda", precision="fp32")
report = atoms.calc.autotune(atoms)
print(report["schedule"], report["cached"], report["seconds"])
print(atoms.get_forces().shape)
```

The search uses a copy of the structure. It can cost hundreds of evaluations.
`schedule` names the chosen kernel. `auto` keeps the normal choice for that list.
The available alternatives depend on the model and GPU. Look at
`report["confirmation_ms"]` to see how the fastest candidate fared
against `auto` in fresh measurements. A second confirmation runs only if it
can still affect the choice. `report["screen_calls"]` tells you
which medians used 16 calls and which used 32. `report["pruned_calls"]` lists
schedules that lost during screening and the number of calls timed for each.

The main result covers the original neighbour list. If a shorter list
is available, `report["inner"]` gives its own schedule and timings.
Its `first_call` field is the first call on a fresh list that can try the
shorter one. Motion can prevent the switch or return the calculator to the
original list. Calibration leaves the calculator’s list and the
delay before the trial unchanged. Each call replaces the choices on the
loaded model, including other calculators that share it. Use separate models
to keep different choices. Finish tuning before starting concurrent work.
Even on a cache hit, allow time for model fingerprinting and checking the
selected kernel on the supplied structure.

See [eligibility and cache settings](../reference/configuration.md#cuda-forward-calibration)
and [how to measure the benefit](../performance.md#timing-a-calibrated-calculator).

## Evaluate a torch-sim state

Install the `torchsim` extra under Python 3.12 or newer. This example uses the torch-sim 0.5 API and a single-head model.

```python
import torch
import torch_sim as ts
from ase.build import bulk
from turbomace.torchsim import TorchSimModel

systems = [bulk("Cu", cubic=True), bulk("Cu", cubic=True) * (2, 1, 1)]
device = torch.device("cpu")
state = ts.io.atoms_to_state(systems, device=device, dtype=torch.float64)
potential = TorchSimModel("model.tmace", device=device)
out = potential(state)
print(out["energy"].shape, out["forces"].shape)  # (2,), (12, 3)
```

The state and model must use the same device. On Apple GPUs use `device="mps", dtype=torch.float32, precision="fp32"` when constructing the adapter from a path. CUDA uses its GPU neighbour builder. [Experimental HIP](hip.md#run-a-torch-sim-state-on-rocm) uses its own device builder. Other models use native lists by default. `compute_forces` and `compute_stress` control those outputs. `per_atom_energies=True` adds `energies` in input order. Per-system head indices for a mixed-head CPU model belong in `state.system_extras["head"]` on torch-sim 0.6 or newer. Use `per_atom_stresses=True` for compatible CPU, CUDA and Metal models. The default TurboMACE neighbour list supports partially periodic cells with a missing open-axis vector. An explicitly selected `torchsim_nl` requires a full cell in that case. For state inputs and optional properties, see the [adapter API](../reference/modules/torchsim.rst).

## Differentiate energies in PyTorch

Use `torch_op.energy` to combine the energy with a differentiable restraint or loss. Its backward pass uses the forces saved during the forward call.

```python
import torch
import turbomace as tm
from ase.build import bulk
from turbomace.neighbors import build_graph
from turbomace.torch_op import energy

model = tm.load("model.tmace")
atoms = bulk("Cu", cubic=True)
graph, _, _ = build_graph([atoms], model.r_max, model.species_of)
positions = torch.from_numpy(graph.positions).requires_grad_()
indices = [torch.from_numpy(x) for x in
           (graph.species, graph.system, graph.sender, graph.receiver)]
energies = energy(model, positions, *indices, torch.from_numpy(graph.shifts),
                  n_systems=graph.n_systems)
forces, = torch.autograd.grad(-energies.sum(), positions)
```

Geometry uses float64 on CPU, CUDA and HIP, or float32 on resident MPS. Indices are contiguous int32 tensors on the same device. Rebuild the graph when a change in geometry can introduce new neighbours. For Hessians and weight gradients, see [Train weights or compute second derivatives](training.md).
