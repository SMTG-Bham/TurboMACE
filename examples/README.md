# TurboMACE examples

The [quickstart](https://turbomace.readthedocs.io/en/latest/getting-started/quickstart.html) shows how to export `copper.tmace` and calculate energies, forces and stress for one structure or a batch. With that file in the repository root, run either copper example.

| Run | Result |
| --- | --- |
| [`python examples/copper_md.py`](copper_md.py) | Relax three crystals at fixed volumes and save the final configuration from a 300 K MD run. |
| [`python examples/copper_phonons.py`](copper_phonons.py) | Relax an fcc primitive cell, calculate phonons and save the band plot. |
| [`python examples/steinhardt_wall_md.py --model MODEL.tmace`](steinhardt_wall_md.py) | Superheated fcc copper at 2,000 K with and without a lower wall on the Steinhardt Q6 of every atom (`turbomace.cv.Steinhardt`). Needs a model covering Cu (`--synthetic` checks the workflow). |
| [`python examples/water_metad_md.py`](water_metad_md.py) | Well-tempered PLUMED metadynamics of a water molecule's bend in classical MD, eight replicas in one batch, against the same replicas unbiased. Needs PLUMED and MACE-OFF23 small (`--synthetic` checks the workflow). |

For molecular simulations, start with [classical and quantum water](https://turbomace.readthedocs.io/en/latest/tutorials/quantum-water.html). The [path-integral MD examples](pimd/README.md) cover independent replicas, isotopes and vibrational spectra.
