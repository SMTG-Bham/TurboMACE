# Quick start

Convert a model, compute energy, forces and stress, use the ASE calculator, then run a relaxation
and a short MD simulation. Install TurboMACE with the `export` and `ase` extras first
({doc}`installation`). The examples below share variables and can be run in order in one Python
session after the export command.

The examples use bulk copper, so choose a materials model that supports Cu, such as an appropriate
MACE-MP-0 or MACE-MPA-0 checkpoint.

## 1. Convert the model

Start with a trusted local mace-torch checkpoint. Replace the filename below with yours;
the command does not download it. The {doc}`../guide/export` explains how to obtain a foundation
model and choose a head.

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

Pass a list of structures to evaluate them in one call. Batching can reduce the per-structure
overhead, especially for small structures on a GPU:

```python
batch = model.compute([atoms, bulk("Cu", cubic=True) * (2, 2, 2)])
print(batch["energy"])        # shape (2,)
```

## 3. The ASE calculator

`TurboMACECalculator` supplies energy, force and stress properties for ASE workflows such as
optimisation, MD, phonons and equations of state.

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

relaxer = Relaxation(model, optimizer=LBFGS(), cell=ExpCell())
results = relaxer.run(starts, fmax=0.01)
for r in results:
    print(r.converged, r.steps, r.energy, r.atoms.cell.lengths())
```

Each result holds the relaxed `ase.Atoms`; check `converged` before using it as a converged minimum.
The input structures are not modified. Reusing `relaxer` starts fresh optimiser state for each
`run()`. See {doc}`../guide/relax`.

## 5. A short MD run

`turbomace.md.MD` runs molecular dynamics for one structure or many, here 200 steps of 1 fs with a
Langevin thermostat at 300 K:

```python
from turbomace.md import MD, NVT, Langevin

dynamics = MD(
    model,
    ensemble=NVT(Langevin(friction=0.01)),
    timestep=1.0,
    log_interval=50,
)
result = dynamics.run(atoms, temperature=300, steps=200)
print(result.log["step"], result.log["temperature"])
final = result.atoms          # positions and velocities after 200 steps
```

The time step is in fs, temperature in K and Langevin friction in fs⁻¹. This is a usage example;
choose the time step and equilibration length for your system. See {doc}`../guide/md` for ensembles,
trajectories, initial velocities and batching.

## Using a GPU

To run the examples on CUDA or Metal, replace the `tm.load(...)` line in step 2 and then create
the calculator and simulation objects with that model:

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

Single precision (`fp32`) reduces feature memory and can improve throughput. Check the numerical
requirements of your workload against {doc}`../accuracy`; Metal supports only fp32 features.
AMD users should follow {doc}`../guide/hip`: inference and displacement workflows have a different
support scope, and the MD/relaxation steps above are not enabled there.

## Where next

- {doc}`../guide/compute`: batches, per-atom energies, precision and devices.
- {doc}`../guide/interfaces`: ASE, torch-sim and PyTorch.
- {doc}`../guide/relax` and {doc}`../guide/md`: simulation settings and outputs.
- {doc}`../guide/vibrations`: vibrations and phonons from finite displacements.
- {doc}`../guide/lammps`: running large simulations in LAMMPS.
