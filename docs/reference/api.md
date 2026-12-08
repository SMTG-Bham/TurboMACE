# Python API

Each public module has its own page. Names starting with `_` are internal and not documented.

| Module | Contents |
| --- | --- |
| {doc}`modules/turbomace` | `load`, `TurboMACE`, `Graph`, `Program`, `MultiGPU`, `Dispersion`, `FourierD3`, `SumModel`, `Committee`, `Electrostatics`, `set_cuda_allocator`, `TurboMACEWarning` |
| {doc}`modules/model` | Model loading helpers and spline budgets |
| {doc}`modules/ase` | ASE calculator |
| {doc}`modules/torchsim` | torch-sim model |
| {doc}`modules/torch_op` | PyTorch autograd function |
| {doc}`modules/training` | Differentiable program for training: second derivatives and weight gradients |
| {doc}`modules/neighbors` | Neighbour lists |
| {doc}`modules/embedding` | Charge and spin features |
| {doc}`modules/relax` | Batched relaxation: optimisers and cell filters |
| {doc}`modules/md` | Batched molecular dynamics, ensembles, thermostats, barostats and swap Monte Carlo |
| {doc}`modules/pimd` | Batched path-integral MD, PLUMED centroid biases, umbrella sampling; `turbomace.units` |
| {doc}`modules/vibrations` | Molecular and selected-atom vibrations, with ASE result data |
| {doc}`modules/phonons` | Periodic phonons, bands and DOS, with ASE analysis |
| {doc}`modules/constraints` | Constraints and restraints |
| {doc}`modules/dispersion` | D3/D4 dispersion |
| {doc}`modules/fourier_d3` | Reciprocal-space D3(BJ) for periodic cells |
| {doc}`modules/committee` | Committees of models: mean and variance |
| {doc}`modules/alchemical` | Training-free alchemical mixing |
| {doc}`modules/response` | Field response of polar and MACEField models |
| {doc}`modules/sscha` | Stochastic self-consistent harmonic approximation |
| {doc}`modules/ipi` | i-PI socket client (`turbomace-ipi`) |
| {doc}`modules/reference` | Pure-torch reference executor |
| {doc}`modules/polar` | Inputs of polar (long-range electrostatic) models |
| {doc}`modules/multi_gpu` | Batches over several GPUs |
| {doc}`modules/domain_decomposition` | One structure over many GPUs |
| {doc}`modules/export` | Model export and the `turbomace-export` command |
| {doc}`modules/program` | The op program and the `.tmace` format |

```{toctree}
:hidden:
:maxdepth: 1

modules/turbomace
modules/model
modules/ase
modules/torchsim
modules/torch_op
modules/training
modules/neighbors
modules/embedding
modules/relax
modules/md
modules/pimd
modules/vibrations
modules/phonons
modules/constraints
modules/dispersion
modules/fourier_d3
modules/committee
modules/alchemical
modules/response
modules/sscha
modules/ipi
modules/reference
modules/polar
modules/multi_gpu
modules/domain_decomposition
modules/export
modules/program
```
