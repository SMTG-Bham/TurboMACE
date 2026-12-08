# Run a first calculation

This example needs [TurboMACE with the ASE and export extras](installation.md) and a trusted local mace-torch checkpoint trained for copper. The [MACE-MP-0 medium checkpoint](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model) works. Save it as `copper.model` next to your script. If you already have a `.tmace` file for Cu, go straight to the Python example.

## Export the checkpoint

Replace `copper.model` with the path to your checkpoint. The exporter writes the weights and model operations into a portable file. See [model export](../guide/export.md) for head selection and supported model families.

```bash
turbomace-export copper.model -o copper.tmace
```

## Calculate energy, forces and stress

```python
from ase.build import bulk
import turbomace as tm

atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
atoms.rattle(stdev=0.02, seed=7)
model = tm.load("copper.tmace", device="cpu")
result = model.compute(atoms)

print(result["energy"])        # total energy in eV
print(result["forces"].shape)  # (4, 3), one force vector per atom in eV/Å
print(result["stress"].shape)  # (3, 3), stress tensor in eV/Å³
```

To evaluate several structures together, pass a list to `model.compute`. For a simulation, reuse the loaded model with the [ASE calculator](../guide/interfaces.md), [relaxation driver](../guide/relax.md) or [MD driver](../guide/md.md).
