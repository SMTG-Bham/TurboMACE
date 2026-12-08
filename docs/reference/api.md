# Python API

Start with `turbomace.load` to open a model and `TurboMACE.compute` to evaluate ASE structures.

## Load and evaluate a model

- [Loading and inference](modules/turbomace.rst)
- [Model helpers](modules/model.rst)
- [Neighbour lists](modules/neighbors.rst)
- [Model features](modules/embedding.rst)
- [Export](modules/export.rst)
- [Program format](modules/program.rst)

## Connect an interface

- [ASE](modules/ase.rst)
- [torch-sim](modules/torchsim.rst)
- [PyTorch autograd](modules/torch_op.rst)
- [Training](modules/training.rst)
- [i-PI](modules/ipi.rst)
- [Torch reference executor](modules/reference.rst)

## Run a simulation or analysis

- [Relaxation](modules/relax.rst)
- [Molecular dynamics](modules/md.rst)
- [Path-integral MD and units](modules/pimd.rst)
- [Constraints and restraints](modules/constraints.rst)
- [Molecular vibrations](modules/vibrations.rst)
- [Phonons](modules/phonons.rst)
- [Stochastic self-consistent harmonic approximation](modules/sscha.rst)

## Extend or distribute an evaluation

- [Polar inputs](modules/polar.rst)
- [Field response](modules/response.rst)
- [D2, D3 and D4 dispersion](modules/dispersion.rst)
- [Fourier D3](modules/fourier_d3.rst)
- [Committees](modules/committee.rst)
- [Alchemical mixing](modules/alchemical.rst)
- [Independent structures on multiple GPUs](modules/multi_gpu.rst)
- [Domain decomposition](modules/domain_decomposition.rst)

## Lower-level Python API

- [Model programs and export helpers](modules/model-internals.rst)
- [MD integration and scheduling](modules/md-internals.rst)
- [Relaxation and constraint helpers](modules/relax-internals.rst)
- [Distributed simulation helpers](modules/domain-internals.rst)
- [Ring-polymer state and forces](modules/pimd-sampling.rst)
- [Path-integral estimators and analysis](modules/pimd-analysis.rst)
- [Path-integral logs and checkpoints](modules/pimd-restarts.rst)
