# Python API

Start with `tm.load(...)` and `model.compute(...)` for inference. For simulations, configure
`MD` or `Relaxation` once and call `.run(...)`; the constructor holds reusable settings while
`.run(...)` accepts the structures and run limits. The task guides show complete examples.

The reference below is generated from the current Python source. Objects re-exported by
several modules have one canonical documentation location. Names starting with `_` are internal.

## Models and interfaces

| Module | Contents |
| --- | --- |
| {doc}`modules/turbomace` | `load`, `TurboMACE`, `Graph`, `Program`, `MultiGPU`, `Dispersion`, `SumModel`, `Electrostatics`, `TurboMACEWarning`, `next_graph_version` |
| {doc}`modules/model` | Model loading helpers and spline budgets |
| {doc}`modules/ase` | ASE calculator |
| {doc}`modules/torchsim` | torch-sim model |
| {doc}`modules/torch_op` | PyTorch autograd function |
| {doc}`modules/neighbors` | Neighbour lists |
| {doc}`modules/embedding` | Charge and spin features |

## Simulation and analysis

| Module | Contents |
| --- | --- |
| {doc}`modules/relax` | `Relaxation`, results, optimisers and cell filters |
| {doc}`modules/md` | `MD`, results, ensembles, thermostats, barostats and swap Monte Carlo |
| {doc}`modules/pimd` | Path-integral MD, RPMD/TRPMD, centroid biases, umbrella sampling and `turbomace.units` |
| {doc}`modules/vibrations` | Molecular and selected-atom vibrations, with ASE result data |
| {doc}`modules/phonons` | Periodic phonons, bands and DOS, with ASE analysis |
| {doc}`modules/constraints` | Constraints and restraints |
| {doc}`modules/dispersion` | D3/D4 dispersion |
| {doc}`modules/polar` | Inputs for models with long-range electrostatics |

`Vibrations`, `Phonons` and their result/statistics classes are also available from
`import turbomace as tm`. Their full references are on the module pages above.

## Scaling and export

| Module | Contents |
| --- | --- |
| {doc}`modules/multi_gpu` | Batches over several GPUs |
| {doc}`modules/domain_decomposition` | One structure over many GPUs |
| {doc}`modules/export` | Model export and the `turbomace-export` command |
| {doc}`modules/program` | The op program and the `.tmace` format |

Engine attributes exposed by the native extensions are described in {doc}`configuration`.
For backend availability and workflow restrictions, see
{doc}`capabilities`, {doc}`../getting-started/installation` and {doc}`../guide/hip`.

```{toctree}
:hidden:
:maxdepth: 1

modules/turbomace
modules/model
modules/ase
modules/torchsim
modules/torch_op
modules/neighbors
modules/embedding
modules/relax
modules/md
modules/pimd
modules/vibrations
modules/phonons
modules/constraints
modules/dispersion
modules/polar
modules/multi_gpu
modules/domain_decomposition
modules/export
modules/program
```
