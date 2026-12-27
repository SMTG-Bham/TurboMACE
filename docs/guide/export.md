# Export a model

Convert a trusted checkpoint once, in an environment with its training package installed. Export uses Python checkpoint deserialization, which can execute code from the checkpoint. The resulting `.tmace` file holds the model program, weights, supported elements and cutoff. Inference runs without mace-torch.

```bash
turbomace-export mace.model -o model.tmace
```

For an in-memory mace-torch model, call `export_model(model).save("model.tmace")`. For a checkpoint on disk, use the file helper. It also handles checkpoints saved on a GPU.

```python
from turbomace.export import export_model_file

program = export_model_file("mace.model")
print(program.meta["atomic_numbers"], program.meta["r_max"])
program.save("model.tmace")
```

## How linear weights are recovered

Export evaluates linear layers on basis inputs using the model's own
normalisation. For standard e3nn linear layers and tensor products selected
by a scalar element label, one call can probe several input coordinates
together. Coordinates with different angular momentum, parity or spherical
component cannot contribute to the same output coordinate. Repeated copies
of the same component still need separate probes.

For example, a layer with 128 channels at each angular momentum from 0 to 3
has 2,048 input coordinates. Export can use 128 basis rows and one independent
check instead of a 2,048-row identity matrix for each element. It checks the
reconstructed response for every component and the extra input. Other maps
keep the full basis. This reduces CPU work during conversion. Existing
`.tmace` files need no changes.

## Compact symmetric contractions

Export automatically removes weight slices and monomials unused by the
retained coupling terms. It keeps intermediate products needed to form longer
monomials. The pass uses indices alone, so it also keeps referenced weights
whose current value is zero. No extra packages or flags are required.

Existing files still load. Re-export the original checkpoint to benefit from
compaction. If you train from a saved program, keep its matching optimiser
state. A fresh export can have smaller weight tensors.
See [what the proof covers](../accuracy.md#symmetric-contraction-compaction).

## Merge duplicate contraction paths

For a smaller inference file, try the optional merge after ordinary compaction.

```bash
turbomace-export mace.model -o merged.tmace --merge-symcon exact
```

Two paths can share a weight slice when their full coupling columns are
identical or have opposite signs. The exporter adds or subtracts their weights
for each element and channel. It reports the number of tensor bytes saved.

- `exact` keeps both paths if any sum or difference needs rounding in float64.
  A saving of zero is possible.
- `fp64` allows rounding each weight update to float64. This can merge more
  paths in checkpoints trained in double precision.

Both modes can change evaluation rounding. Neither changes inference precision.
Keep the original program and optimiser state for further training because
merging changes the trainable parameters. Leave the flag out to disable merging.

You can also apply the same operation to an existing program.

```python
from turbomace import Program
from turbomace.export import merge_symcon

program = Program.load("model.tmace")
merge_symcon(program, mode="exact").save("merged.tmace")
```

Check energy, forces and stress on your intended backend before adopting the
smaller file. See [accuracy and proof scope](../accuracy.md#symmetric-contraction-compaction).

## Factor cubic moment products

Use this optional pass to reduce repeated work in a trained model's
symmetric contractions. It requires no training data or new model parameters.

```bash
turbomace-export mace.model -o factored.tmace --factor-symcon
```

You can also process a previously exported program.

```python
from turbomace import Program
from turbomace.export import factor_symcon

original = Program.load("model.tmace")
factor_symcon(original).save("factored.tmace")
```

For example, two cubic terms `a*b*c` and `b*b*c` can reuse `b*c`. The
exporter first uses pairs already required by quadratic terms. It then
chooses the pair that serves the most remaining cubics across all output
blocks of that operation. Terms keep their coefficients, weight indices
and repeated factors. The exporter keeps the original layout unless both
the shared product tree and its pair count shrink without increasing the
total stored row count. It skips orders above three, noncanonical factor
orders and shared index tables.

The option is off by default. If both flags are supplied, merging runs
first. Factoring alone keeps all weights unchanged. Products and sums can
round differently, so [check accuracy](../accuracy.md#symmetric-contraction-compaction)
and time both files on the intended backend. CUDA can already use a
different contraction algorithm.

## Export for a subset of elements

If every structure contains only hydrogen and oxygen, keep just those
two elements. Retain the full model for any other chemistry.

```sh
turbomace-export mace.model -o ho.tmace --elements 1 8
```

You can also restrict a previously exported program without the checkpoint.

```python
from turbomace import Program, load
from turbomace.export import restrict_elements

restrict_elements(Program.load("model.tmace"), [1, 8]).save("ho.tmace")
model = load("ho.tmace", device="cuda", precision="fp32", radial="exact")
```

Use distinct, supported atomic numbers. The exporter preserves model order
and slices the element tables, including any distance-transform and ZBL
radii. Excluded elements become invalid inputs. The same architecture
limits as for [one element](#export-for-one-element) apply.

With two retained elements the Python CUDA loader can use two groups of
64 channels for the first convolution. Each sender contributes to its own
group. All four angular paths share the same radial values. This requires
a compatible 128-channel first layer, a 64-wide radial hidden layer and
exact radial evaluation in fp32 or fp64. The saved file keeps the ordinary
operations. CPU, CUDA spline and mixed inference keep the two-element
graph as exported. Larger subsets only reduce element storage.

## Export for one element

When every atom is silicon, export a copy restricted to atomic number 14.
Keep the original for compounds, training and other elements.

```bash
turbomace-export mace.model -o silicon.tmace --single-element 14
```

You can also specialise an existing file without the original checkpoint.

```python
from turbomace import Program
from turbomace.export import single_element

single_element(Program.load("model.tmace"), 14).save("silicon.tmace")
```

This inference option supports ordinary single-head MACE and ScaleShiftMACE
models. It rejects multi-head, joint embedding, attention, nonlinear interaction,
field, polar and LES programs. It keeps only the selected rows of element
tables, including energy offsets, covalent radii and element-dependent weights.
The file accepts only the selected atomic number.

The saved graph keeps its original operations. The Python loader can run
a compatible first convolution at 64 channels instead of 128 on CPU
and on CUDA with `radial="exact"` in fp32 or fp64. With one
element, the sender embedding is constant, so all four angular blocks can
share the last 64 radial activations. The loader moves their final projection
after the neighbour sum. This requires an unshared scalar embedding, a
bias-free linear radial output and matching convolution and message paths.
Other layouts keep their widths. CUDA spline and mixed precision, HIP,
Metal and the native LAMMPS loader keep their usual execution paths.
Existing files made with `--single-element` already carry the required metadata.

```python
from turbomace import load

model = load("silicon.tmace", device="cuda", precision="fp32", radial="exact")
```

Use exact mode when you need the radial network evaluated directly.
The default spline path can still be faster.
See [accuracy](../accuracy.md#single-element-exports) and
[performance](../performance.md) before deploying.

## Export a foundation model

```python
from mace.calculators import mace_mp
from turbomace.export import export_model

model = mace_mp(model="medium", return_raw_model=True)
export_model(model).save("mace-mp-medium.tmace")
```

The exporter supports MACE and ScaleShiftMACE, including supported attention and density blocks. Specialised models have additional requirements. See [Run a MACE-POLAR model](polar.md), [Apply a uniform electric field with MACEField](macefield.md) and [Evaluate latent charges with MACELES](maceles.md). An unsupported component raises `UnsupportedModelError`.

## Select energy heads

A multihead checkpoint normally exports all heads. Select one for every calculation with `tm.load("model.tmace", head="NAME")`, or write a smaller single-head file with `--head NAME` at export. To keep a subset use `--heads A,B`. The saved default is the head named `Default` when available, otherwise the first selected head.

On CPU, a structure can choose its own head with `atoms.info["head"]` in a mixed batch. GPU engines take one head per model. Loading a multihead file on a GPU without `head=` selects the saved default and issues a warning. PolarMACE and MACELES export one head per file. The exporter supports system and per-atom embedding features on compatible models. Use `--total-charge` and `--total-spin` to fix system inputs for interfaces that cannot supply them, or `--polar-pair-repulsion {omit,include}` to match the PolarMACE checkpoint’s training convention.

## Convert metatrain MACE models

Install `metatrain[mace]` in the conversion environment. Pass an `experimental.mace` training checkpoint (`.ckpt`) or its metatomic archive (`.pt`) to the same command. Archive conversion reconstructs the backbone and checks it against the archived model before writing. See [Capability matrix](../reference/capabilities.md) for supported models.

## Check the converted potential

Run both calculators on the same structure, at the same head and in fp64. Compare energy per atom and the largest force difference. Use `radial="exact"` on the TurboMACE side to isolate export accuracy from spline interpolation. [Accuracy and validation](../accuracy.md) gives the tolerances used in the test suite.

For the copper checkpoint in the [Quickstart](../getting-started/quickstart.md), run this in the directory containing the two files.

```python
from ase.build import bulk
from mace.calculators import MACECalculator
import numpy as np
import turbomace as tm

atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
atoms.rattle(stdev=0.02, seed=7)
atoms.calc = MACECalculator(model_paths="copper.model", device="cpu", default_dtype="float64")
model = tm.load("copper.tmace", precision="fp64", radial="exact")
result = model.compute(atoms)

print("Energy error (eV/atom):",
      abs(result["energy"] - atoms.get_potential_energy()) / len(atoms))
print("Largest force-component error (eV/Å):",
      np.max(np.abs(result["forces"] - atoms.get_forces())))
```
