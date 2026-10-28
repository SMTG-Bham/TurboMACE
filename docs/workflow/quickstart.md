# Quickstart

This example exports a model, computes energy, forces and stress for a bulk cell, and reads per-atom energies. You need a mace-torch `.model` file and the `export` and `ase` extras installed.

## 1. Export the model

```bash
turbomace-export mace.model -o model.tmace
```

You do this once per model. The exporter needs torch and mace-torch; loading the result does not need mace-torch.

## 2. Load and compute

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cpu")
atoms = bulk("Cu", cubic=True) * (3, 3, 3)
res = model.compute(atoms, node_energy=True)

print(res["energy"])               # eV
print(res["forces"].shape)         # (N, 3), eV/A
print(res["stress"])               # (3, 3), eV/A^3
print(res["node_energy"].sum())    # equals the energy
```

Pass a list of `ase.Atoms` to compute several structures in one call; see {doc}`compute`.

## 3. Use a GPU

::::{tab-set}
:::{tab-item} CPU
```python
model = tm.load("model.tmace", device="cpu")
```
:::
:::{tab-item} CUDA
```python
model = tm.load("model.tmace", device="cuda")        # or "cuda:1"
```
:::
::::

Continue with {doc}`ase` or {doc}`torchsim` for simulations, and {doc}`configuration` for every option.
