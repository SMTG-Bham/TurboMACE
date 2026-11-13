# TurboMACE

<p class="hero-tagline">Fast inference for MACE interatomic potentials: energies, forces and stress from a standalone C++ engine on CPUs, NVIDIA GPUs and Apple GPUs.</p>

TurboMACE runs trained [mace-torch](https://github.com/ACEsuit/mace) models without PyTorch in the
loop. You convert a model once to a `.tmace` file; the engine then evaluates it on the CPU, on CUDA
(in fp64 or fp32) or on an Apple GPU through Metal (fp32). On top of the engine sit the tools you
need for simulations: an ASE calculator, a torch-sim model, a differentiable PyTorch op, a LAMMPS
pair style, and batched drivers for relaxation, molecular dynamics and global search that run many
structures on one GPU at once.

```{mermaid}
:alt: A mace-torch model is converted once to a .tmace file. The C++ engine runs it on CPU, CUDA or Metal, and is used from Python, ASE, torch-sim, PyTorch, LAMMPS and the built-in relax, MD and search drivers.
:align: center

flowchart LR
    M("mace-torch<br/>.model") -->|turbomace-export| P[(".tmace")]
    P --> E("C++ engine<br/>CPU · CUDA · Metal")
    E --> A("Python API<br/>ASE · torch-sim · PyTorch")
    E --> B("relax · md · search")
    E --> C("LAMMPS")
```

## A first calculation

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cpu")          # or "cuda", or "metal" with precision="fp32"
res = model.compute(bulk("Cu", cubic=True) * (3, 3, 3))
print(res["energy"], res["forces"].shape, res["stress"].shape)
```

Here `model.tmace` is a model converted with `turbomace-export` that contains copper; see
{doc}`getting-started/quickstart`.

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
{doc}`global search <guide/search>` on one device.
:::

:::{grid-item-card} Scale up
:link: guide/large-systems
:link-type: doc

Many GPUs for many structures, or one structure of up to billions of atoms across GPUs.
:::

:::{grid-item-card} Reference
:link: reference/index
:link-type: doc

Every public function and class, all options and environment variables.
:::
::::

## Supported features

| Area | Support |
| --- | --- |
| Outputs | Energy, forces, stress (virial), per-atom energies |
| Vibrational analysis | {doc}`Molecular vibrations and periodic phonons <guide/vibrations>` from batched finite-displacement forces; ASE bands, DOS and thermochemistry inputs |
| Devices | CPU (OpenMP, BLAS), NVIDIA GPUs (CUDA), Apple GPUs (Metal) |
| Precision | fp64 or fp32 on CPU and CUDA; fp32 on Metal |
| Models | MACE models exported from mace-torch, including multi-head models, charge/spin embeddings and polar models with long-range electrostatics (MACE-POLAR) |
| Extras | D3(BJ) and D4 dispersion, constraints, several GPUs, domain decomposition |
| Not provided | Training, gradients with respect to weights, analytic/autograd second derivatives |

How closely the results agree with mace-torch is described in {doc}`accuracy`, and typical speeds in
{doc}`performance`.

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
