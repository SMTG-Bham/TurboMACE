<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/logo/turbomace-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/logo/turbomace.svg">
    <img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/logo/turbomace.svg" alt="TurboMACE logo" width="640">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/SMTG-Bham/TurboMACE/actions/workflows/ci.yml"><img src="https://github.com/SMTG-Bham/TurboMACE/actions/workflows/ci.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://codecov.io/gh/SMTG-Bham/TurboMACE"><img src="https://codecov.io/gh/SMTG-Bham/TurboMACE/branch/main/graph/badge.svg" alt="Coverage"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10 or newer"></a>
  <a href="https://github.com/SMTG-Bham/TurboMACE/blob/main/docs/index.md"><img src="https://img.shields.io/badge/Docs-User%20guide-8CA1AF?logo=readthedocs&amp;logoColor=white" alt="Documentation"></a>
</p>

# TurboMACE

TurboMACE evaluates the energy, forces and stress of trained [MACE](https://github.com/ACEsuit/mace) interatomic potentials. Its C++ engine runs on CPUs, NVIDIA GPUs, Apple GPUs and experimental AMD HIP devices. See [backend capabilities](docs/reference/capabilities.md) to check support for a particular workflow.

## Install and run

Build on Linux or macOS with Python 3.10+, a C++20 compiler and BLAS. The [installation guide](docs/getting-started/installation.md) covers the toolchains for each device.

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
python -m pip install ".[ase,export]"
turbomace doctor
```

Export a trusted checkpoint that supports Cu with `turbomace-export copper.model -o copper.tmace`. Then evaluate a copper crystal on the CPU.

```python
from ase.build import bulk
import turbomace as tm

model = tm.load("copper.tmace", device="cpu")
result = model.compute(bulk("Cu", "fcc", a=3.6, cubic=True))
print(result["energy"], result["forces"].shape, result["stress"].shape)
```

The [user guide](docs/guide/index.md) covers interfaces, simulation methods and GPU scaling. Start with [relaxation](docs/guide/relax.md), [molecular dynamics](docs/guide/md.md), or [ASE and PyTorch integration](docs/guide/interfaces.md).

## Performance

Energy, forces and stress of SrTiO3 with MACE-OMAT-0 medium on one A100-80GB, on a prepared graph, against
mace-torch with cuEquivariance or OpenEquivariance. Against Symmetrix-XL 0.2.0, TurboMACE's whole calls (neighbour
list included) are 2.0-2.2x faster from 1,080 to 975,560 atoms in fp32, and in LAMMPS (one GPU) it runs 507k-518k
atom-steps/s at 40,000-975,560 atoms, 1.9-2.0x Symmetrix-XL in the same `lmp`
([typical speed](docs/performance.md#typical-speed), #369).

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/throughput.svg" alt="Atom-steps per second on a prepared graph against cell size for TurboMACE and mace-torch with cuEquivariance or OpenEquivariance, in fp32 and fp64" width="100%">

Largest SrTiO3 cell that completes three consecutive energy, force and stress calls on one 80 GB A100. The hatched
Symmetrix-XL bar is the 11.2 million atoms reported by its authors under a lighter test (one initial and one timed
evaluation in LAMMPS); the solid part, 8.86 million, is our tiled Symmetrix-XL 0.2.0 run under that same test.

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/capacity.svg" alt="Largest SrTiO3 cell on one 80 GB A100 in fp32 and fp64: TurboMACE tiled 25.74 and 13.05 million atoms, untiled 1.60 and 0.847 million, against Symmetrix-XL and mace-torch" width="100%">

<!-- benchmarks:start -->
Batched relaxation and MD of 512-atom rattled MgO cells with MACE-OMAT-0 medium on one A100-80GB (fp32): seconds per structure with TurboMACE's own drivers, and how many times longer the same work takes through other tools (single runs on a shared cluster: indicative).

| Driver | TurboMACE (s) | torch-sim + TurboMACE | torch-sim + mace-torch | ASE + TurboMACE | ASE + mace-torch |
|---|---|---|---|---|---|
| Relaxation | 0.668 | 6.9× | 28× | – | 66× |
| MD, 1000 steps | 2.13 | 4.9× | 32× | 5.2× | 52× |

On the CPU, one 16-thread socket evaluates 1,080 atoms of SrTiO3 (MACE-OMAT-0 medium, prebuilt graph) in 33.3-37.8 ms in fp32 and 55.1-64.6 ms in fp64 (Ice Lake, Sapphire Rapids, Emerald Rapids).
<!-- benchmarks:end -->

[Performance](docs/performance.md) has fp64, Metal and the other sizes, how each figure was measured, the
comparison with other codes on the CPU and how to choose settings.

## Documentation

Browse the [documentation](docs/index.md) in the repository. To build the searchable HTML manual and full API reference, run these commands with Python 3.12 and open `docs/_build/html/index.html`.

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

## Provenance and citation

TurboMACE is an independent implementation. Its operators, kernels and drivers were written from the MACE and
e3nn papers, the method papers cited in the code and the public mace-torch and e3nn model APIs, which the
exporter calls. mace-torch is the numerical oracle in the tests. No code was read or copied from symmetrix,
torch-sim internals, cuEquivariance or openEquivariance; those projects were used only as black boxes for
comparison. The rules are in [CONTRIBUTING.md](CONTRIBUTING.md) (section 2). The D3/D4 dispersion code was
migrated from Vanderfast and keeps its own licences ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

TurboMACE's code is MIT licensed ([LICENSE](LICENSE)); the D3/D4 reference tables it ships derive from LGPL-3.0-or-later
and Apache-2.0 projects, so the package as a whole is `MIT AND LGPL-3.0-or-later AND Apache-2.0`. To cite it, use [CITATION.cff](CITATION.cff), and cite the MACE
papers for the models you run.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development set-up, tests, benchmarks and rules, and
[CHANGELOG.md](CHANGELOG.md) for changes.
