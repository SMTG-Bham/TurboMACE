# TurboMACE

<p class="hero-tagline">Fast inference and simulation with MACE interatomic potentials.</p>

TurboMACE runs trained [mace-torch](https://github.com/ACEsuit/mace) models in a native C++ inference
engine. You convert a model once to a `.tmace` file, then evaluate it on CPU or CUDA
(fp64/fp32), Metal (fp32), or the experimental {doc}`AMD HIP backend <guide/hip>` (fp64/fp32,
with workflow limits). On top of the engine sit the tools you
need for simulations: an ASE calculator, a torch-sim model, a differentiable PyTorch op, a LAMMPS
pair style, and batched drivers for relaxation and molecular dynamics that run many
structures on one GPU at once.

## A first calculation

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cpu")          # or "cuda", or "metal" with precision="fp32"
res = model.compute(bulk("Cu", cubic=True) * (3, 3, 3))
print(res["energy"], res["forces"].shape, res["stress"].shape)
```

Here `model.tmace` is a model converted with `turbomace-export` that contains copper; see
{doc}`getting-started/quickstart` for the complete export and calculation workflow.

## What you can do

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Get started
:link: getting-started/index
:link-type: doc

Install TurboMACE, convert a model and run a calculation, a relaxation and a short MD run.
:::

:::{grid-item-card} Compute
:link: guide/compute
:link-type: doc

Energies, forces, stress and per-atom energies for one structure or a batch, on any device.
:::

:::{grid-item-card} Use it from your code
:link: guide/interfaces
:link-type: doc

ASE calculator, torch-sim model, PyTorch autograd op, and the {doc}`LAMMPS plugin <guide/lammps>`.
:::

:::{grid-item-card} Relax and simulate
:link: guide/relax
:link-type: doc

Batched {doc}`relaxation <guide/relax>`, {doc}`molecular dynamics <guide/md>` and
{doc}`path-integral MD <guide/pimd>` on one device.
:::

:::{grid-item-card} Scale up
:link: guide/large-systems
:link-type: doc

Choose between independent batches over several GPUs and CUDA domain decomposition for one large structure.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

Public Python APIs, engine options, environment variables and fallback notices.
:::
::::

## Supported features

| Area | Support |
| --- | --- |
| Outputs | Energy, forces, stress (virial), per-atom energies |
| Vibrational analysis | {doc}`Molecular vibrations and periodic phonons <guide/vibrations>` from batched finite-displacement forces; ASE bands, DOS and thermochemistry inputs |
| Devices | CPU (OpenMP, BLAS), NVIDIA GPUs (CUDA), Apple GPUs (Metal), experimental AMD GPUs (HIP); see {doc}`getting-started/installation` for workflow support |
| Precision | fp64 or fp32 on CPU, CUDA and HIP; fp32 on Metal |
| Models | MACE, ScaleShiftMACE and PolarMACE; head selection, charge/spin inputs and long-range electrostatics, subject to the {doc}`capability matrix <reference/capabilities>` |
| Simulation | Batched relaxation, classical MD and {doc}`path-integral MD <guide/pimd>`; fixed-composition swaps and hybrid MD |
| Extras | D3(BJ) and D4 dispersion, constraints, sums of potentials, fixed-charge electrostatics, independent multi-GPU batches and CUDA domain decomposition; see {doc}`reference/capabilities` for backend limits |
| Not provided | Training, gradients with respect to weights, analytic/autograd second derivatives |

Read {doc}`accuracy` before choosing numerical tolerances and {doc}`performance` before comparing
timings or memory use. For a failed calculation or unexpected warning, start with {doc}`faq`.

```{toctree}
:hidden:
:maxdepth: 2

Getting started <getting-started/index>
User guide <guide/index>
Accuracy <accuracy>
Performance <performance>
Reference <reference/index>
FAQ <faq>
```
