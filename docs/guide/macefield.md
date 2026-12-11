# Apply a uniform electric field with MACEField

MACEField takes a uniform electric field as a network input. Its scalar energy gives the forces, stress and total dipole at that field. Export a trusted checkpoint in a separate environment with `mace-field-torch` installed. That package provides the same Python namespace as mace-torch.

```bash
turbomace-export MACE-Field-BaTiO3.model -o batio3-field.tmace
```

```python
from ase.io import read
import turbomace as tm

atoms = read("batio3.extxyz")
atoms.info["external_field"] = [0.0, 0.0, 0.1]  # V/Å
model = tm.load("batio3-field.tmace")
out = model.compute(atoms, response=True)
print(out["dipole"], out["becs"].shape, out["polarizability"])
```

The default field is zero. The dipole is the negative energy derivative with respect to field. `response=True` adds six evaluations for the field derivatives. `polarizability` is the derivative of dipole with respect to field. The dimensionless quantity that mace-field's calculator calls polarisability appears here as `susceptibility`. See the [field response definitions](polar.md#measure-field-response).

With ASE, `TurboMACECalculator` reads the same `external_field` key. See [Add a field contribution to an existing potential](polar.md#add-a-field-contribution-to-an-existing-potential) for using a separate zero-field potential.

## Device and model coverage

CPU and single-device CUDA support fp32 and fp64, including higher angular orders. Metal supports fp32 with scalar-even and vector-odd hidden features. CUDA domain decomposition (`domains=`) runs MD and relaxation at the field in `atoms.info["external_field"]`, with energies, forces and stress; it reports no dipole or response. HIP is unavailable for MACEField. The LAMMPS plugin supports CPU, CUDA or Metal ranks with `efield EX EY EZ`; the KOKKOS style does not. See [Run a model in LAMMPS](lammps.md).

For multihead checkpoints, use `head=` when loading one head, or select the head per structure in a CPU batch. See [Export a model](export.md).
