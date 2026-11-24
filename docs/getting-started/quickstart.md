# Quick start

This page takes about five minutes. You convert a model, compute energy, forces and stress, use the
ASE calculator, relax a structure and run a short MD simulation. Install TurboMACE with the `export`
and `ase` extras first ({doc}`installation`).

The examples use bulk copper, so the model must contain Cu. Any MACE foundation model trained on
materials (for example MACE-MP-0 or MACE-MPA-0) will do.

## 1. Convert the model

```bash
turbomace-export mace-mpa-0-medium.model -o model.tmace
```

You do this once per model; it needs torch and mace-torch. The `.tmace` file holds everything
TurboMACE needs, and loading it does not need mace-torch. Multi-head models take `--head NAME`, or
`--heads all` for a head per structure on the CPU (`atoms.info["head"]`). See {doc}`../guide/export` for details.

## 2. Energy, forces and stress

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cpu")        # "cuda" for an NVIDIA GPU
atoms = bulk("Cu", cubic=True) * (3, 3, 3)          # 108 atoms
atoms.rattle(0.05, seed=0)

res = model.compute(atoms)
print(res["energy"])          # eV
print(res["forces"].shape)    # (108, 3), eV/Å
print(res["stress"])          # (3, 3), eV/Å³
```

Pass a list of structures to evaluate them together in one call; on a GPU that is much faster than
one at a time:

```python
batch = model.compute([atoms, bulk("Cu", cubic=True) * (2, 2, 2)])
print(batch["energy"])        # shape (2,)
```

## 3. The ASE calculator

`TurboMACECalculator` works with anything in ASE: optimisers, MD, phonons, equations of state.

```python
from ase.optimize import BFGS
from turbomace.ase import TurboMACECalculator

atoms.calc = TurboMACECalculator(model)
print(atoms.get_potential_energy(), atoms.get_stress())    # stress in Voigt order

BFGS(atoms, logfile=None).run(fmax=0.01)
print("relaxed energy:", atoms.get_potential_energy())
```

## 4. Relax structures in a batch

`turbomace.relax.Relaxation` relaxes many structures at once on the model's device, here with the cell
free to change:

```python
from turbomace.relax import Relaxation, LBFGS, ExpCell

starts = []
for seed in range(4):
    a = bulk("Cu", cubic=True, a=3.7) * (2, 2, 2)
    a.rattle(0.05, seed=seed)
    starts.append(a)

results = Relaxation(model, optimizer=LBFGS(), cell=ExpCell()).run(starts, fmax=0.01)
for r in results:
    print(r.converged, r.steps, r.energy, r.atoms.cell.lengths())
```

Each result holds the relaxed `ase.Atoms`. See {doc}`../guide/relax`.

## 5. A short MD run

`turbomace.md.MD` runs molecular dynamics for one structure or many, here 200 steps of 1 fs with a
Langevin thermostat at 300 K:

```python
from turbomace.md import MD, NVT, Langevin

result = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, log_interval=50).run(atoms, temperature=300, steps=200)
print(result.log["step"], result.log["temperature"])
final = result.atoms          # positions and velocities after 200 steps
```

See {doc}`../guide/md` for ensembles, trajectories and batching.

## Using a GPU

Load the model on the GPU and everything above runs there without other changes:

::::{tab-set}
:::{tab-item} NVIDIA (CUDA)
```python
model = tm.load("model.tmace", device="cuda", precision="fp32")    # or "cuda:1"; fp64 is the default
```
:::
:::{tab-item} Apple (Metal)
```python
model = tm.load("model.tmace", device="metal", precision="fp32")
```
:::
::::

Single precision (`fp32`) is faster, needs less memory and is accurate enough for most simulations;
see {doc}`../guide/compute` and {doc}`../accuracy`.

## Where next

- {doc}`../guide/compute`: batches, per-atom energies, precision and devices.
- {doc}`../guide/interfaces`: ASE, torch-sim and PyTorch.
- {doc}`../guide/lammps`: running large simulations in LAMMPS.
