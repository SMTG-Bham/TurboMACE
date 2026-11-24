# Converting models (export)

TurboMACE does not read mace-torch checkpoints at run time. You convert a model once into a `.tmace` file,
an op program plus its weights, and load that file with {func}`turbomace.load`. Exporting needs torch and
mace-torch. CPU host-array inference and the LAMMPS plugin do not need mace-torch or torch;
tensor interfaces and the simulation drivers need torch. See {doc}`../getting-started/installation`.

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
| `--heads all` or `--heads A,B` | Several heads in one file, a head per structure (CPU; see below) |
| `--total-charge`, `--total-spin` | Fix a joint embedding at export for runtimes without feature inputs, such as LAMMPS ({doc}`lammps`) |

For a multihead model without `--head`, the head named `Default` (any case) is exported, or else the first
head, with a warning naming the heads. A name that is not a head raises `ValueError`. Export one file per head
if you need several on a GPU, or several heads in one file for the CPU (below).

## Several heads in one file (mixed heads in a batch)

`--heads all` (or a comma-separated list of head names; `heads="all"` or `heads=["A", "B"]` in
`export_model`) writes one file holding every listed head's readout, energy offsets and scale/shift. The
backbone is shared, so it is evaluated once per structure, and each structure of a call is evaluated with its
own head: the name in `atoms.info["head"]` (the key mace-torch reads), or the default head for a structure
without one: `--head` (`head=`), else `Default` (any case) if listed, else the first listed head.

```python
import turbomace
from turbomace.export import export_model

program = export_model(model, heads="all")
tm = turbomace.load(program)
a.info["head"] = "pt_head"
b.info["head"] = "Default"
res = tm.compute([a, b])         # a with pt_head, b with Default, in one engine call
```

Every structure gets the same bits as the single-head file of its head gives it in the same batch: the program
computes every head's readout for every atom (a few small linears per head) and the energy op picks each atom's
head. The batched drivers (`MD`, `Relaxation`, PIMD, vibrations) and the ASE calculator read
`atoms.info["head"]` the same way; the torch-sim model needs the head of every system as
`state.system_extras["head"] = torch.tensor([...])` (program-head indices), which torch-sim keeps through the
split and concatenation of its autobatchers; a state without a head raises `ValueError` rather than taking the
default head. The low-level calls (`compute_graph`, `compute_torch`, `torch_op.energy`)
take `features={"head": ...}`: one head name or index shared by every system, or one per system (an index counts in
`program.meta["program_heads"]`). A head the file does not hold raises `ValueError`.

Such a file runs on the CPU only: loading it on CUDA, HIP or Metal raises `NotImplementedError`, and the
LAMMPS pair style refuses it (it reads a per-structure input). `domains=` needs CUDA, so it does not take such a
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
| Multihead models | one head per file, or several heads in one file with a head per structure (CPU, `heads=`) |
| Charge and spin conditioning | per-system and per-atom features (`embedding_specs`, e.g. charge and spin; {doc}`compute`) |
| Symmetric contraction | e3nn's `SymmetricContraction` |

Anything else raises {class}`~turbomace.export.UnsupportedModelError` (a `ValueError`) naming the part, for
example `interaction block ... not supported`. Models converted to cuEquivariance must be converted back to
e3nn before export.

## Check an export

TurboMACE is tested against mace-torch on many model variants ({doc}`../accuracy`), but support for an architecture does not qualify every trained checkpoint. Compare your own model
on representative structures, using the same head and feature values. Start with fp64 and
`radial="exact"`, then check the precision and spline settings you intend to use:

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
print(abs(atoms.get_potential_energy() - e_ref) / len(atoms))   # eV/atom
print(np.abs(atoms.get_forces() - f_ref).max())                 # eV/Å
```

Compare stress as well for cell relaxation or NPT. Measured errors, test tolerances and known
exceptions are in {doc}`../accuracy`; they are not universal guarantees for new checkpoints.

## The `.tmace` file

A `.tmace` file is a safetensors file whose metadata holds the op list and the model's metadata (elements,
cutoff, heads). Its format version is separate from the package version: a reader that does not support
the file's format version raises `ValueError`. Upgrade the reader or re-export with a compatible exporter. `turbomace.Program.load(path)` reads a file without building an
engine. The LAMMPS plugin reads the same files ({doc}`lammps`).

Device, feature precision and radial mode are chosen at load time; they are not baked into a single-head
export. Backend restrictions still apply to model operations ({doc}`../reference/capabilities`).
