# Getting started

TurboMACE evaluates MACE interatomic potentials. You train a model with mace-torch as usual, convert
it once to a `.tmace` file, and then use TurboMACE for everything that only needs energies, forces and
stress: single-point calculations, relaxations, molecular dynamics and structure search, from Python,
ASE, torch-sim or LAMMPS.

What you need:

- Python 3.10 or newer and a C++ compiler with CMake (TurboMACE builds a native extension);
- for an NVIDIA GPU, the CUDA toolkit; for an Apple GPU, the Xcode Command Line Tools;
- a trained mace-torch model (a `.model` file), such as one of the MACE foundation models;
- PyTorch and mace-torch once, to convert the model. Running a converted model does not need mace-torch.

The two pages below take you from a clean environment to a relaxation and a short MD run.

```{toctree}
:maxdepth: 1

installation
quickstart
```
