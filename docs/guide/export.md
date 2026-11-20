# Converting models (export)

TurboMACE does not read mace-torch checkpoints at run time. You convert a model once into a `.tmace` file,
an op program plus its weights, and load that file with {func}`turbomace.load`. Exporting needs torch and
mace-torch; running the `.tmace` file needs neither.

## From the command line

```bash
turbomace-export mace.model -o model.tmace
```

The command prints the number of ops and tensors and the model's elements:

```text
wrote model.tmace: 87 ops, 140 tensors, elements [1, 6, 7, 8]
```

| Argument | Meaning |
| --- | --- |
| `model` | mace-torch model file (`.model`, saved with `torch.save`) |
| `-o`, `--output` | `.tmace` file to write (required) |
| `--head NAME` | Head to export from a multihead model |

For a multihead model without `--head`, the head named `Default` (any case) is exported, or else the first
head, with a warning naming the heads. A name that is not a head raises `ValueError`. Export one file per head
if you need several.

:::{warning}
The model file is read with `torch.load(..., weights_only=False)`, which can execute code stored in the file.
Only export checkpoints you trust.
:::

The command sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` if it is not already set; some mace-torch checkpoints
need it with torch 2.6 or later.

## Foundation models

The MACE foundation models are downloaded by mace-torch. Save the raw model, then export it:

```python
import torch
from mace.calculators import mace_mp

torch.save(mace_mp(model="medium", return_raw_model=True), "mace-mp-0-medium.model")
```

```bash
turbomace-export mace-mp-0-medium.model -o mace-mp-0-medium.tmace
```

The same works for `mace_mp(model="medium-omat-0", ...)` and the other `mace_mp` and `mace_off` models.

## From Python

```python
import torch

from turbomace.export import export_model

model = torch.load("mace.model", map_location="cpu", weights_only=False)
program = export_model(model)              # head="NAME" for a multihead model
program.save("model.tmace")
print(program.meta["atomic_numbers"], program.meta["r_max"])
```

`export_model` converts the model to float64, puts it in evaluation mode and freezes its parameters in place,
so export a copy if you still want to train it. You can pass the returned
{class}`~turbomace.program.Program` straight to `turbomace.load` without saving it.

## What can be exported

| Feature | Supported |
| --- | --- |
| Model classes | `MACE`, `ScaleShiftMACE`, `PolarMACE` (MACE-POLAR, long-range electrostatics: {doc}`polar`; exporting needs graph_longrange) |
| Interaction blocks | `RealAgnosticInteractionBlock`, `RealAgnosticResidualInteractionBlock`, the density-normalised variants (`RealAgnosticDensity...`, as in MACE-MPA-0), `RealAgnosticResidualNonLinearInteractionBlock`, `RealAgnosticAttResidualInteractionBlock` |
| Radial bases | Bessel, Gaussian, Chebyshev |
| Distance transforms | none, Agnesi, Soft |
| Pair repulsion | ZBL. For `PolarMACE`, the default omits ZBL as in mace-torch through 0.3.17. Set `polar_pair_repulsion=True` for models trained with ACEsuit/mace#1799. See {doc}`polar`. |
| Multihead models | one head per file |
| Charge and spin conditioning | per-system features (`embedding_specs`, e.g. total charge and spin) |
| Symmetric contraction | e3nn's `SymmetricContraction` |

Anything else raises {class}`~turbomace.export.UnsupportedModelError` (a `ValueError`) naming the part, for
example `interaction block ... not supported`. Models converted to cuEquivariance must be converted back to
e3nn before export.

## Check an export

TurboMACE is tested against mace-torch on many model variants ({doc}`../accuracy`), but it is good practice
to compare your own model on a few of your structures. With `radial="exact"` the agreement is at rounding
level in float64:

```python
import numpy as np
from ase.build import bulk
from mace.calculators import MACECalculator

from turbomace.ase import TurboMACECalculator

atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (2, 2, 2)
atoms.rattle(0.05, seed=1)

atoms.calc = MACECalculator(model_paths="mace.model", device="cpu", default_dtype="float64")
e_ref, f_ref = atoms.get_potential_energy(), atoms.get_forces()

atoms.calc = TurboMACECalculator("model.tmace", radial="exact")
print(abs(atoms.get_potential_energy() - e_ref) / len(atoms))   # about 1e-15 eV/atom
print(np.abs(atoms.get_forces() - f_ref).max())                 # about 1e-14 eV/A
```

With the default splined radial functions expect about 1e-10 eV/atom and 1e-7 eV/Å.

## The `.tmace` file

A `.tmace` file is a safetensors file whose metadata holds the op list and the model's metadata (elements,
cutoff, heads). It has a format version: loading a file written by a newer TurboMACE than the one installed
raises `ValueError`, so re-export or upgrade. `turbomace.Program.load(path)` reads a file without building an
engine. The LAMMPS plugin reads the same files ({doc}`lammps`).
