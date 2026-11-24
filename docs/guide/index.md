# User guide

Start with {doc}`../getting-started/quickstart` for a complete first run. These guides explain
individual tasks and the choices that affect them. Examples using `model.tmace` assume an
exported model that supports the elements in the example.

## Prepare and evaluate a model

{doc}`export` converts a trained checkpoint. {doc}`compute` covers loading, units, outputs and
batches. Use {doc}`interfaces` for ASE, torch-sim or PyTorch, and {doc}`lammps` for LAMMPS.

```{toctree}
:maxdepth: 1
:caption: Models and interfaces
:hidden:

export
compute
interfaces
lammps
```

## Run simulations and analysis

| Task | Guide |
| --- | --- |
| Minimise atomic positions or the cell | {doc}`relax` |
| Run NVE, NVT or NPT dynamics | {doc}`md` |
| Sample nuclear quantum effects or approximate quantum dynamics | {doc}`pimd` |
| Evaluate models with long-range electrostatics | {doc}`polar` |
| Calculate modes, phonon bands or thermochemistry inputs | {doc}`vibrations` |

{doc}`constraints` describes supported constraint combinations;
{doc}`dispersion` explains how to add a correction without double counting a model's own dispersion.
Check each guide's backend limits before selecting a device.

```{toctree}
:maxdepth: 1
:caption: Simulation and analysis
:hidden:

relax
md
pimd
polar
vibrations
constraints
dispersion
```

## Choose hardware and scale up

Use {doc}`multi-gpu` to distribute **independent structures** and {doc}`large-systems` to split
**one structure** across CUDA ranks. These are different execution models. {doc}`hpc` covers
launching cluster jobs; {doc}`hip` collects experimental AMD support, resident tensor use and limits.

```{toctree}
:maxdepth: 1
:caption: Hardware and scaling
:hidden:

multi-gpu
large-systems
hpc
hip
hip-runtime-preparation
```

For backend and interface support, use {doc}`../reference/capabilities`.
For option defaults and environment variables, use {doc}`../reference/configuration`.
For numerical criteria and measured performance, use {doc}`../accuracy` and {doc}`../performance`.
