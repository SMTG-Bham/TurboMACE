# TurboMACE

TurboMACE runs trained MACE interatomic potentials on CPUs and GPUs. Export a checkpoint once and reuse it across calculations and simulations.

<div class="landing-figure">

```{raw} html
:file: _static/landing.svg
```

</div>

## Run your first calculation

[Install TurboMACE](getting-started/installation.md), then [calculate the energy and forces of copper](getting-started/quickstart.md). The quickstart links to a suitable checkpoint, shows how to export it and evaluates two crystal structures in one call.

## What can I do with TurboMACE?

- [Calculate energies, forces and stress](guide/compute.md) for one structure or a batch.
- [Relax atomic positions and cell dimensions](guide/relax.md) or [run molecular dynamics](guide/md.md) for several structures at once.
- Find a migration barrier with a [nudged elastic band](guide/neb.md) and batched image forces.
- Search for a saddle from one minimum with a [dimer](guide/dimer.md).
- Calculate [molecular vibrations and crystal phonons](guide/vibrations.md), or estimate [anharmonic crystal free energies](guide/crystal-free-energy.md).
- Use [path-integral molecular dynamics](guide/pimd.md) to study nuclear quantum effects, isotope substitution and reaction rates.
- [Add dispersion corrections](guide/dispersion.md) or use a compatible model to predict [electric-field response](guide/macefield.md).
- On NVIDIA GPUs, [run millions of atoms on one GPU](guide/large-systems.md), [distribute independent structures](guide/multi-gpu.md) or [split one fully periodic simulation across devices](guide/large-systems.md#run-distributed-dynamics).

Check [support for your device and model](reference/capabilities.md) or compare [measured GPU performance](performance.md#typical-speed).

## Try a worked example

- [Relax three copper crystals and run molecular dynamics](tutorials/copper.md). Compare convergence at three volumes and save the final configuration from a 300 K run.
- [Plot the phonon bands of copper](tutorials/copper-phonons.md). Reuse the quickstart model and compare your plot with the three acoustic branches in the tutorial.
- [Compare classical and quantum water](tutorials/quantum-water.md). See how the kinetic energy of a water molecule changes when you include nuclear quantum effects.

## Use TurboMACE in your own workflow

[Export your model](guide/export.md), connect it to [ASE or PyTorch](guide/interfaces.md), or [run it in LAMMPS](guide/lammps.md). For function signatures and options, go directly to the [Python API](reference/api.md).

<details>
<summary>Browse all documentation sections</summary>

- [Getting started](getting-started/index.md)
- [Tutorials](tutorials/index.md)
- [User guide](guide/index.md)
- [Reference](reference/index.md)
- [Performance](performance.md)
- [Accuracy](accuracy.md)
- [Troubleshooting](faq.md)
- [Citation](citation.md)

</details>
