# User guide

TurboMACE separates a one-off export step from fast, repeated inference. A typical run follows the stages below.

```{mermaid}
:alt: Export a mace-torch model to a .tmace file, load it on a device, then compute through the Python API, ASE, torch-sim or the torch autograd op.
:align: center

flowchart LR
    A("1 · Export<br/>turbomace-export") --> B[(".tmace")]
    B --> C("2 · Load<br/>tm.load")
    C --> D("3 · Compute<br/>compute, ASE,<br/>torch-sim, torch op")
```

For a first run, follow the quickstart. The remaining pages explain each front end and feature. Related reference pages are the {doc}`configuration`, {doc}`performance`, {doc}`validation` and {doc}`hpc` pages.

```{toctree}
:maxdepth: 1

quickstart
export
compute
ase
torchsim
relax
md
lammps
torch_op
features
accuracy
metal-parity
dispersion
```
