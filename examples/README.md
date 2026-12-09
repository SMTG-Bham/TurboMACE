# TurboMACE examples

The [quickstart](https://turbomace.readthedocs.io/en/latest/getting-started/quickstart.html) shows how to export `copper.tmace` and calculate energies, forces and stress for one structure or a batch. With that file in the repository root, run either copper example.

| Run | Result |
| --- | --- |
| [`python examples/copper_md.py`](copper_md.py) | Relax three crystals at fixed volumes and save the final configuration from a 300 K MD run. |
| [`python examples/copper_phonons.py`](copper_phonons.py) | Relax an fcc primitive cell, calculate phonons and save the band plot. |

For molecular simulations, start with [classical and quantum water](https://turbomace.readthedocs.io/en/latest/tutorials/quantum-water.html). The [path-integral MD examples](pimd/README.md) cover independent replicas, isotopes and vibrational spectra.
