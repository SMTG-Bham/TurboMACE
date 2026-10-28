# Exporting a model

`turbomace-export` converts a mace-torch model file into a `.tmace` file: an architecture-independent op program plus its weights. The engine runs this program; it never needs mace-torch at inference time.

## Command line

```bash
turbomace-export mace.model -o model.tmace
turbomace-export multihead.model -o head.tmace --head MY_HEAD
```

| Argument | Meaning |
| --- | --- |
| `model` | mace-torch `.model` file |
| `-o`, `--output` | Output `.tmace` file (required) |
| `--head` | Head to export, for multihead models |

For a multihead model without `--head`, the exporter picks the head named `Default` (case-insensitive) or else the first head, and logs a warning; a head that is not in the model raises `ValueError`. On success the command prints the number of ops and tensors and the element list of the model. The command sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` if it is not already set, which some mace-torch checkpoints need under torch 2.6 or later.

:::{warning}
`turbomace-export` loads the checkpoint with `torch.load(..., weights_only=False)`, which can execute code stored in the file. Only export checkpoints you trust.
:::

## From Python

```python
import torch
from turbomace.export.mace_export import export_model

model = torch.load("mace.model", map_location="cpu", weights_only=False)
program = export_model(model)            # optionally head="MY_HEAD"
program.save("model.tmace")
```

`export_model` accepts the `MACE` and `ScaleShiftMACE` model classes; other model classes, and unsupported radial bases or distance transforms, raise `UnsupportedModelError` (a `ValueError`). A saved file can be loaded with `turbomace.load` or `turbomace.Program.load`.

## The `.tmace` file

A `.tmace` file is a safetensors file whose metadata holds the op list. It carries a format version; loading a file written with a newer format than the installed turbomace supports raises a `ValueError`.

Generated `*.tmace` files are ignored by the repository `.gitignore`.

## Checking an export

The exporter and the torch reference executor were tested on 24 architecture variants, which match mace-torch to about 1e-15. See {doc}`validation`. For your own model, compare TurboMACE against mace-torch on a few structures before relying on it:

```python
import numpy as np
from mace.calculators import MACECalculator
from turbomace.ase import TurboMACECalculator

atoms.calc = MACECalculator(model_paths="mace.model", device="cpu", default_dtype="float64")
e_ref, f_ref = atoms.get_potential_energy(), atoms.get_forces()
atoms.calc = TurboMACECalculator("model.tmace", radial="exact")
print(abs(atoms.get_potential_energy() - e_ref) / len(atoms), abs(atoms.get_forces() - f_ref).max())
```

Exact mode is the validation mode; it should agree to the tolerances listed in {doc}`validation`.
