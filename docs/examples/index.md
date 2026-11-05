# Examples

Short, runnable scripts. Each assumes a `model.tmace` exported with `turbomace-export` that contains the elements used (the examples use copper), as described in {doc}`../workflow/export`. They were written against the API signatures in this repository.

## Energy and forces for a bulk cell

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cpu")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
atoms.rattle(0.05, seed=0)

res = model.compute(atoms, node_energy=True)
print("energy (eV):", res["energy"])
print("max |force| (eV/A):", abs(res["forces"]).max())
print("stress (eV/A^3):\n", res["stress"])
print("sum of atomic energies:", res["node_energy"].sum())

# a batch of two structures in one call
batch = model.compute([atoms, bulk("Cu", cubic=True) * (2, 2, 2)], stress=False)
print(batch["energy"])           # shape (2,)
```

## ASE relaxation

```python
import turbomace as tm
from ase.build import bulk
from ase.optimize import BFGS
from turbomace.ase import TurboMACECalculator

model = tm.load("model.tmace", device="cpu")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
atoms.rattle(0.1, seed=1)
atoms.calc = TurboMACECalculator(model)

BFGS(atoms, logfile="relax.log").run(fmax=0.01)
print(atoms.get_potential_energy(), abs(atoms.get_forces()).max())
```

## torch-sim molecular dynamics

This example needs the `torchsim` extra and was written for `torch-sim-atomistic` 0.5 (the version used by the repository's tests and benchmark); torch-sim's own API can change between releases. It runs a few Langevin steps; the neighbour list is reused within the skin.

```python
import torch
import torch_sim as ts
from ase.build import bulk

import turbomace as tm
from turbomace.torchsim import TorchSimModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TorchSimModel(tm.load("model.tmace", device=device.type), skin=0.5)

atoms = [bulk("Cu", cubic=True) * (3, 3, 3) for _ in range(4)]   # four systems, one call
state = ts.io.atoms_to_state(atoms, device=device, dtype=torch.float64)

kT = torch.tensor(0.025)
dt = torch.tensor(1e-3 * 10.18)                  # as in bench/bench_torchsim.py
state = ts.integrators.nvt_langevin_init(state, model, kT=kT, seed=0)
for _ in range(20):
    state = ts.integrators.nvt_langevin_step(state, model, dt=dt, kT=kT)
print(state.positions.shape)
```

`dt` and `kT` follow the conventions of `bench/bench_torchsim.py` in the repository. See {doc}`../workflow/torchsim` for the skin and rebuild behaviour.

## Batched MD without torch-sim

The same four systems with TurboMACE's own driver (Langevin, 300 K, 1 fs steps; all four in one engine call per step):

```python
import turbomace as tm
from ase.build import bulk
from turbomace.md import NVT, Langevin, md

model = tm.load("model.tmace", device="cuda")
atoms = [bulk("Cu", cubic=True) * (3, 3, 3) for _ in range(4)]
results = md(atoms, model, ensemble=NVT(Langevin(friction=0.01)), temperature=300, timestep=1.0, steps=20,
             log_interval=5)
print(results[0].log["temperature"])
```

See {doc}`../workflow/md` for the ensembles, logging and batching.
