# Getting started

TurboMACE evaluates MACE interatomic potentials. You train a model with mace-torch as usual, convert
it once to a `.tmace` file, and then use TurboMACE for everything that only needs energies, forces and
stress: single-point calculations, relaxations and molecular dynamics, from Python,
ASE, torch-sim or LAMMPS.

Choose a supported platform and backend in {doc}`installation`, then follow {doc}`quickstart`
to export a model and run a calculation. The quickstart uses the CPU so it does not require a GPU.

What you need for a source build:

- Python 3.10 or newer and a C++ compiler with CMake (TurboMACE builds a native extension);
- a supported Linux or macOS environment and a BLAS library;
- for an NVIDIA GPU, the CUDA toolkit; for an Apple GPU, the Xcode Command Line Tools;
  the experimental AMD backend needs a separate ROCm/HIP build;
- a trained mace-torch model (a `.model` file), such as one of the MACE foundation models;
- PyTorch and mace-torch to convert the model. Running a converted model does not need mace-torch;
  PyTorch is still needed for CUDA Python workflows, resident tensor interfaces, built-in simulation
  drivers and the vibrations/phonons workflows.

After the quickstart, choose a task from the {doc}`../guide/index` or use
{doc}`../faq` to diagnose installation and calculation errors.

```{toctree}
:maxdepth: 1

installation
quickstart
```
