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
| `model` | mace-torch model file (`.model`, saved with `torch.save`), metatrain MACE training checkpoint (`.ckpt`) or its metatomic archive (`.pt`) |
| `-o`, `--output` | `.tmace` file to write (required) |
| `--head NAME` | Head to export from a multihead model, alone in its file |
| `--heads all` or `--heads A,B` | Several heads in one file, a head per structure (CPU; see below) |

For a multihead model without `--head`, every head goes into one file (#549, as `--heads all`), with the head
named `Default` (any case), or else the first, as its default head. Choose a head when loading:
`turbomace.load("mh.tmace", head="omat")` keeps the shared backbone and that head's readouts only, on any
device, with the same results as a file exported with `--head omat`. `turbomace.embedding.available_heads(path)`
and `model.available_heads` list the heads; the ASE calculator, the torch-sim model and the drivers take the same
`head=` option for a path. `--head NAME` still writes a single-head file. A name that is not a head raises
`ValueError`. A `PolarMACE` model exports one head per file (the default head, with a warning, without `--head`).

On the trained MACE-MH-1 checkpoint, selecting each of its six heads from a shared file gave bit-identical
CPU energy, atomic energies, forces and stress to exporting that head separately on a periodic water molecule.
For every head, energy, forces and stress also passed the CPU fp64 exact-radial tolerances against mace-torch.
Set `TM_MH1_MODEL` to the checkpoint path and run
`tests/interfaces/test_head_selection.py::test_trained_mh1_heads_match_single_exports_and_mace` with pytest.
To check one head, also set `TM_QUAL_HEAD` to its name.

## Metatrain checkpoints and metatomic archives

Install `metatrain[mace]` in the conversion environment (tested with 2026.4.1). The converter supports
`experimental.mace` training checkpoints (`.ckpt`) and the scripted metatomic archives that metatrain exports
from them (`.pt`), with one scalar system energy in eV, coordinates
in angstrom, a uniform energy scale and per-element composition baselines.
For a pretrained `MACE` or `ScaleShiftMACE` backbone, the converter takes the
readout that metatrain assigned to energy, including a selected readout of a
multihead backbone. The resulting program exposes the single `energy` head and
includes the checkpoint’s scale and baselines. Standard MACE ZBL pair repulsion
is included in the scaled interaction energy for both scratch and pretrained
backbones. Other pair terms and embedding readouts need additional support.

A metatomic archive does not keep metatrain's hyperparameters. The converter rebuilds the
MACE backbone with mace-torch from the irreps, flags and radial settings that the archive
keeps, loads the archived weights, and checks the rebuilt backbone against the scripted one
on a periodic test cell before it exports. The archive's own scaler and composition model
give the energy scale and baselines, so the program equals the one converted from the
training checkpoint. Converting an archive written with a different mace-torch version can
fail this check; the error names the output that differs. Other metatomic models (not
`experimental.mace`) are refused by name.

```bash
turbomace-export model.ckpt -o model.tmace
turbomace-export model.pt -o model.tmace
```

In Python, `from turbomace.export import export_model_file` and
`export_model_file("model.ckpt").save("model.tmace")` (or `"model.pt"`) run the same conversion.

## Several heads in one file (mixed heads in a batch)

`--heads all` (or a comma-separated list of head names; `heads="all"` or `heads=["A", "B"]` in
`export_model`) writes one file holding every listed head's readout, energy offsets and scale/shift. The
backbone is shared, so it is evaluated once per structure, and each structure of a call is evaluated with its
own head: the name in `atoms.info["head"]` (the key mace-torch reads), or the default head for a structure
without one: `--head` (`head=`), else `Default` (any case) if listed, else the first listed head.

```python
program = export_model(model, heads="all")
tm = turbomace.load(program)
a.info["head"] = "pt_head"
b.info["head"] = "Default"
res = tm.compute([a, b])         # a with pt_head, b with Default, in one engine call
```

Every structure gets the same bits as the single-head file of its head gives it in the same batch (on macOS the
same values to rounding: {doc}`../accuracy`, "The CPU engine on macOS"): the program
computes every head's readout for every atom (a few small linears per head) and the energy op picks each atom's
head. The batched drivers (`turbomace.md`, `turbomace.relax`, PIMD, vibrations) and the ASE calculator read
`atoms.info["head"]` the same way; the torch-sim model needs the head of every system as
`state.system_extras["head"] = torch.tensor([...])` (program-head indices; torch-sim 0.6 or later), which
torch-sim keeps through the split and concatenation of its autobatchers. torch-sim 0.5 has no per-system extras:
there, set a plain `state.head` on the state the model is called with; its split and concatenation drop the
attribute. A state without a head raises `ValueError` rather than taking the default head. The low-level calls (`compute_graph`, `compute_torch`, `torch_op.energy`)
take `features={"head": ...}`: one head name or index for every system, or one per system (an index counts in
`program.meta["program_heads"]`). A head the file does not hold raises `ValueError`.

Evaluating several heads per batch runs on the CPU only: loading such a file on CUDA, HIP or Metal without
`head=` takes its default head for every structure, with a `TurboMACEWarning` (with `head=` it runs as that
single-head model and does not warn). The LAMMPS pair styles take one head per run
with `head NAME`, defaulting to the head recorded in the file. `domains=` needs CUDA, so it does not take such a
file either. It is written with format version 2, so older
TurboMACE versions refuse it with a clear message; single-head files are unchanged. `PolarMACE` models export
one head per file. A single-head file ignores `atoms.info["head"]`.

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
program = export_model(model)              # head="NAME" for a multihead model, heads="all" for several
program.save("model.tmace")
print(program.meta["atomic_numbers"], program.meta["r_max"])
```

`export_model` moves the model to the CPU, converts it to float64, puts it in evaluation mode and freezes its
parameters in place, so export a copy if you still want to train it. You can pass the returned
{class}`~turbomace.program.Program` straight to `turbomace.load` without saving it.

A model saved on a GPU keeps e3nn's generated TorchScript modules on that GPU, whatever `map_location` you pass to
`torch.load`. Without a visible GPU, `torch.load` cannot read the file at all. `turbomace-export` and
{func}`~turbomace.export.export_model_file` load these modules on the CPU, so they export such a file on any
machine (#621):

```python
from turbomace.export import export_model_file

program = export_model_file("fine_tuned_on_gpu.model", head="NAME")
```

## What can be exported

| Feature | Supported |
| --- | --- |
| Model classes | `MACE`, `ScaleShiftMACE`, `MACELES` (latent Ewald summation, monopole charges: {doc}`maceles`; exporting needs the `les` package), `PolarMACE` (MACE-POLAR, long-range electrostatics: {doc}`polar`; exporting needs graph_longrange), `MACEField` (external electric field features: {doc}`macefield`) |
| Interaction blocks | `RealAgnosticInteractionBlock`, `RealAgnosticResidualInteractionBlock`, the density-normalised variants (`RealAgnosticDensity...`, as in MACE-MPA-0), `RealAgnosticResidualNonLinearInteractionBlock`, `RealAgnosticAttResidualInteractionBlock` |
| Radial bases | Bessel, Gaussian, Chebyshev |
| Distance transforms | none, Agnesi, Soft |
| Pair repulsion | ZBL. For `PolarMACE`, the default omits ZBL as in mace-torch through 0.3.17. Set `polar_pair_repulsion=True` for models trained with ACEsuit/mace#1799. See {doc}`polar`. |
| Multihead models | one head per file, or several heads in one file with a head per structure (CPU, `heads=`) |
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
