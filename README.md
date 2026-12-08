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
  <a href="https://pypi.org/project/turbomace/"><img src="https://img.shields.io/pypi/v/turbomace?cacheSeconds=300&amp;logo=pypi&amp;logoColor=white" alt="PyPI version"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10 or newer"></a>
  <a href="https://turbomace.readthedocs.io/"><img src="https://img.shields.io/badge/Docs-Read%20the%20Docs-8CA1AF?logo=readthedocs&amp;logoColor=white" alt="Documentation"></a>
</p>

# TurboMACE

Fast, standalone inference for [MACE](https://github.com/ACEsuit/mace) interatomic potentials. A C++ engine
evaluates energies, forces and stresses of MACE models on CPUs, NVIDIA GPUs (CUDA) and Apple GPUs (Metal),
without mace-torch at run time. You use it from Python, ASE, torch-sim, PyTorch or LAMMPS, and it comes with
batched relaxation and molecular dynamics that run many structures at once on one or many
GPUs.

## Install

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
pip install ".[ase,export]"      # builds the C++ engine; CUDA if nvcc is found, Metal on macOS
```

See the [installation guide](docs/getting-started/installation.md) for CUDA, Metal, Conda and cluster builds,
and for the experimental AMD GPU (HIP) build. Run `turbomace doctor` to check which devices the installation
can use and compare their predictions on a bundled structure.

## Quick example

Convert a mace-torch model once, then load the `.tmace` file:

```bash
turbomace-export mace.model -o model.tmace
```

```python
from ase.build import bulk

import turbomace as tm
from turbomace.ase import TurboMACECalculator
from turbomace.md import NVT, Langevin, MD
from turbomace.relax import Relaxation

model = tm.load("model.tmace", device="cuda", precision="fp32")   # or device="cpu"

atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3)
res = model.compute(atoms)                     # energy, forces, stress
atoms.calc = TurboMACECalculator(model)        # or as an ASE calculator

structures = [atoms.copy() for _ in range(64)]
for i, s in enumerate(structures):
    s.rattle(0.05, seed=i)
relaxed = Relaxation(model).run(structures, fmax=0.01)             # all 64 relaxed together
runs = MD(model, ensemble=NVT(Langevin(friction=0.01))).run(structures, temperature=300, steps=1000)
print(relaxed[0].energy, runs[0].log["temperature"][-1])
```

## Features

| | |
| --- | --- |
| Backends | CPU (OpenMP, fp64 and fp32, AVX2/AVX-512 builds chosen at import), CUDA (fp64, fp32, optional TF32), Metal (fp32); experimental: AMD GPUs through HIP (inference only) |
| Interfaces | Python API, ASE calculator, torch-sim model, PyTorch autograd op, LAMMPS `pair_style turbomace` (CPU, CUDA, KOKKOS and Metal, on any number of MPI ranks), i-PI socket client (`turbomace-ipi`); a slower [training path](docs/guide/training.md) gives second derivatives and weight gradients |
| Simulation | On CPU, CUDA and Metal: batched relaxation (FIRE, L-BFGS, BFGS, line searches, preconditioned and more; fixed or variable cell), batched MD (NVE, Langevin, Bussi, Nose-Hoover chains, quantum thermal baths, NPT with stochastic cell rescaling, MTK and more), constraints, batched path-integral MD (PILE-L, PILE-G or PIGLET, Trotter, Suzuki-Chin or economised (Eco) springs, isotropic constant pressure (CPU and CUDA), replica exchange, fixed atoms and centre of mass, isotopes, centroid-virial estimators, restartable; optional shared centroid neighbour searches) |
| Sampling and composition | Fixed-composition swaps and hybrid Langevin MD. Scan shared or site-specific fractions and compute their energy derivatives with the native CPU or CUDA engine, or on CPU with the [alchemical reference](docs/guide/compute.md#scan-continuous-composition-on-the-cpu). On CPU and CUDA, sum independent potentials or add fixed-charge Ewald, PME or DSF electrostatics. |
| Vibrations | [Molecular vibrations and periodic phonons](docs/guide/vibrations.md): native batched displacement forces, ASE analysis, bands and DOS, and inputs for ASE thermochemistry |
| Extras | D3(BJ) and D4 dispersion (CUDA on the GPU; CPU, Metal and HIP on the host in float64) and opt-in reciprocal-space FourierD3, long-range electrostatics of polar models (charges, spin, external field), [MACELES](docs/guide/maceles.md) latent Ewald models and [MACEField](docs/guide/macefield.md) models in a uniform electric field (polarisation, Born charges) on CPU, CUDA and Metal, charge and spin conditioned models, multihead models |
| Scale | Batches over several GPUs (`MultiGPU`, CUDA and HIP inference); one structure over many GPUs with domain decomposition (CUDA); 25 million atoms on one 80 GB GPU (MACE-OMAT-0 medium, fp32) |
| Nuclear quantum methods | [PIMD guide](docs/guide/pimd.md), [crystal free energies](docs/guide/crystal-free-energy.md) and [issue-by-issue qualification](docs/development/pimd-handover-wip.md) |
| Capability matrix | [Which feature works on which backend](docs/reference/capabilities.md) (precisions, radial modes, polar, dispersion, MD/relaxation/PIMD, LAMMPS, torch-sim, MultiGPU, domain decomposition), checked by a test |
| Models | mace-torch `MACE`, `ScaleShiftMACE`, `PolarMACE`, `MACELES` and `MACEField`, including MACE-MP-0, MACE-OMAT-0, MACE-MPA-0, MACE-MH-1, MACE-OMOL-0, MACE-OFF23 and MACE-POLAR-1 |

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

The documentation is in [`docs/`](docs/index.md): getting started, a user guide for every task, accuracy and
performance, the API reference and an FAQ. Build it locally with:

```bash
pip install -r docs/requirements.txt
make -C docs html            # docs/_build/html/index.html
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

Experimental HIP runtime compilation and graph replay are opt-in development features; generic execution remains the default. Local compilation and failure tests do not qualify GPU accuracy or speed. See [runtime preparation](docs/guide/hip-runtime-preparation.md).
