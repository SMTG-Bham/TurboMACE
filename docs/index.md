# Fast MACE inference with TurboMACE

<p class="hero-tagline">A standalone inference engine for MACE interatomic potentials: energy, forces and stress from a C++ engine on CPU, CUDA or the Apple GPU (Metal).</p>

TurboMACE exports a trained [mace-torch](https://github.com/ACEsuit/mace) model once to a `.tmace` op program. A C++ engine then runs that program with hand-written backward passes, on the CPU (OpenMP and BLAS) or CUDA with fp64 or fp32 feature precision, or on an Apple GPU through Metal with fp32. You call it from Python directly, through an ASE calculator, as a torch-sim model, or as a torch autograd op.

Start with {doc}`installation`, then follow the {doc}`workflow/index` from exporting a model to batched molecular dynamics. Short runnable scripts are collected under {doc}`examples/index`.

## Why it is fast

- Backward passes are written by hand, so forces and stress do not go through an autograd graph.
- The radial network is evaluated from spline tables by default (`radial="spline"`), with an exact mode kept for validation.
- On CUDA, each convolution layer and the symmetric contraction are specialised at load time with NVRTC, so paths, Clebsch-Gordan entries and component indices become compile-time constants and accumulators live in registers. Models that are too large for this fall back to generic kernels automatically; the attention block's materialised weights have their own specialised kernels.
- On Metal, the same model-specialised convolution and symmetric-contraction kernels are generated and compiled at run time, spline rows are stored interleaved for float4 loads, and the symmetric contraction shares its coefficient table between atoms through threadgroup memory.
- Reductions are deterministic, so results repeat from run to run.

On MACE-MP-medium (fp64, CPU) TurboMACE is 20-33 times faster than mace-torch for 64-1000 atoms; on an A100 it is 1.9-4.4 times faster than the symmetrix-xl 0.1.1 benchmark reference. These are indicative numbers from a single machine each; see {doc}`workflow/performance` for the tables and their caveats.

## What it supports

```{mermaid}
:alt: A mace-torch model is exported once to a .tmace file, which the C++ engine runs on CPU, CUDA or Metal, reached through the Python API, ASE calculator, torch-sim model or torch autograd op.
:align: center

flowchart LR
    M("mace-torch<br/>model") -->|turbomace-export| P[(".tmace<br/>program")]
    P --> E("C++ engine<br/>CPU/CUDA: fp64 or fp32<br/>Metal: fp32")
    E --> A("Python API")
    E --> B("ASE calculator")
    E --> C("torch-sim model")
    E --> D("torch autograd op")
```

:::{list-table}
:header-rows: 1

* - Area
  - Support
* - Outputs
  - Energy, forces, stress, optional per-atom energies
* - Backends
  - CPU (OpenMP, BLAS); CUDA (cuBLAS, NVRTC kernels); Metal (Apple GPUs: run-time compiled shaders, MPS GEMMs, zero-copy torch `mps` tensors)
* - Precision
  - `fp64` (default) or `fp32` on CPU/CUDA; Metal requires `fp32`. Resident MPS geometry and outputs are float32; host-array geometry and outputs are float64.
* - Radial mode
  - Spline tables (default, all backends); exact radial MLP (CPU and CUDA)
* - Batching
  - Several structures per call through `compute`, `compute_graph` and torch-sim
* - Model features
  - Charge and spin embeddings (`embedding_specs`)
* - Not supported yet
  - Second derivatives, weight gradients, LAMMPS on CPU/Metal
:::

## Quickstart

```bash
pip install -e .                                  # builds C++, CUDA if nvcc is found, Metal on macOS
turbomace-export mace.model -o model.tmace        # needs torch + mace-torch, once
```

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cpu")      # or "cuda"
res = model.compute(bulk("Cu", cubic=True) * (3, 3, 3), node_energy=True)
print(res["energy"], res["forces"].shape, res["stress"].shape)
```

(The model must contain the elements you pass in; the example uses copper.
Atomic numbers and any `elements=` preselection are validated before evaluation.)

## Where to go next

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} User guide
:link: workflow/index
:link-type: doc

Export a model, compute energies and forces, and use the ASE, torch-sim and torch front ends.
:::

:::{grid-item-card} Configuration
:link: workflow/configuration
:link-type: doc

Every load option, per-call option, adapter option, build option and environment variable.
:::

:::{grid-item-card} Performance
:link: workflow/performance
:link-type: doc

Run the benchmark suite, time GPU code correctly, and read the published tables.
:::

:::{grid-item-card} Validation
:link: workflow/validation
:link-type: doc

What is tested against mace-torch, the tolerances, and the behaviour contracts.
:::

:::{grid-item-card} HPC
:link: workflow/hpc
:link-type: doc

Build and run on BlueBEAR GPU nodes.
:::

:::{grid-item-card} API reference
:link: reference/index
:link-type: doc

Generated from the `turbomace` package docstrings.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1

Installation <installation>
User guide <workflow/index>
Configuration <workflow/configuration>
Performance <workflow/performance>
Benchmark plan <workflow/benchmark-plan>
Validation <workflow/validation>
Consolidation audit and validation <workflow/consolidation>
HPC <workflow/hpc>
Examples <examples/index>
API reference <reference/index>
FAQ <faq>
```
