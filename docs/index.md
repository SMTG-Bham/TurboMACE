# TurboMACE

TurboMACE runs trained MACE interatomic potentials on CPUs and GPUs. Export a checkpoint once, then use the same model to calculate energies, forces and stress for one structure or a batch, relax crystals or run molecular dynamics.

## Run your first calculation

[Install TurboMACE](getting-started/installation.md), then [calculate the energy and forces of copper](getting-started/quickstart.md). The quickstart links to a suitable checkpoint, shows how to export it and evaluates two crystal structures in one call.

## Try a worked example

- [Relax three copper crystals and run molecular dynamics](tutorials/copper.md). Compare convergence at three volumes and save the final configuration from a 300 K run.
- [Plot the phonon bands of copper](tutorials/copper-phonons.md). Reuse the quickstart model and compare your plot with the three acoustic branches in the tutorial.
- [Compare classical and quantum water](tutorials/quantum-water.md). See how the kinetic energy of a water molecule changes when you include nuclear quantum effects.

## Use TurboMACE in your own workflow

[Export your model](guide/export.md), connect it to [ASE or PyTorch](guide/interfaces.md), or [run it in LAMMPS](guide/lammps.md). For function signatures and options, go directly to the [Python API](reference/api.md).

Choosing hardware? Check [which calculations your device supports](reference/capabilities.md) and the [GPU benchmarks](performance.md#typical-speed).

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
