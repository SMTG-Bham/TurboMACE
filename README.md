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

| Feature | What TurboMACE supports |
| --- | --- |
| Supported models | Export MACE and ScaleShiftMACE checkpoints such as MACE-MP-0, MACE-OMAT-0 and MACE-OFF23, including models with multiple heads, charge and spin inputs, attention or ZBL repulsion. The exporter also converts supported metatrain MACE checkpoints and archives. [Model export](docs/guide/export.md) |
| Hardware and precision | CPU, NVIDIA CUDA and experimental AMD HIP (tested on MI210) support fp32 and fp64. Apple Metal uses fp32. CUDA also offers TF32. All four engines support spline or exact radial evaluation. |
| Predictions and model committees | Compute energies, forces and stress for one structure or a batch. Request per-atom energies and, for supported short-range models, per-atom virials. CPU and CUDA model committees report means, variances and per-atom force disagreement. [Calculations](docs/guide/compute.md) |
| Charges and electric fields | PolarMACE predicts atomic charges and dipoles. MACELES predicts latent charges and their long-range energy. PolarMACE and MACEField support applied fields, Born effective charges and polarizability. [PolarMACE](docs/guide/polar.md) · [MACELES](docs/guide/maceles.md) · [MACEField](docs/guide/macefield.md) |
| Dispersion and electrostatics | DFT-D2 (H through Xe), D3 with standard or modified damping, charge-dependent D4, and FourierD3 for fully periodic cells. D3 and D4 support a three-body term. CPU and CUDA can sum potentials or add fixed-charge Ewald, particle-mesh Ewald or damped shifted-force electrostatics. [Dispersion](docs/guide/dispersion.md) |
| Interfaces and training | Python (including prepared graphs and device-resident tensors), ASE, torch-sim, PyTorch autograd, i-PI and LAMMPS with MPI or CUDA KOKKOS. A separate CPU/CUDA PyTorch path supports energy and force fitting, weight gradients and position Hessians. [Interfaces](docs/guide/interfaces.md) · [LAMMPS](docs/guide/lammps.md) · [Training](docs/guide/training.md) |
| Geometry relaxation | Relax positions, the cell or both in batches. Choose FIRE, L-BFGS, BFGS, line searches or preconditioned optimizers. MD and relaxation accept per-structure constraints and restraints. [Relaxation](docs/guide/relax.md) · [Constraints](docs/guide/constraints.md) |
| Classical dynamics and sampling | Run batched NVE, NVT or NPT trajectories with a choice of thermostats and barostats. Exchange replicas across temperatures or explore constant-energy contours. [Molecular dynamics](docs/guide/md.md) |
| Composition sampling | Sample fixed-composition Monte Carlo swaps alone or between Langevin MD steps. Scan shared or site-specific fractions and compute their energy derivatives on CPU (fp64) or CUDA (fp32 or fp64). [Swap Monte Carlo](docs/guide/md.md#fixed-composition-swap-monte-carlo) · [Alchemical mixing](docs/guide/compute.md#scan-continuous-composition-on-the-cpu) |
| Nuclear quantum dynamics | Run batched path-integral MD with PIGLET thermostats, Suzuki–Chin or Eco path integrals, or use quantum thermal baths. Compute spectra with RPMD or TRPMD and export centroid forces for coarse-graining. [PIMD](docs/guide/pimd.md) · [Quantum thermal baths](docs/guide/quantum-thermal-bath.md) · [Centroid force matching](docs/guide/pimd-coarse-graining.md) |
| Free-energy profiles and reaction rates | Use centroid umbrella sampling, replica exchange and optional PLUMED biasing. Calculate isotope free energies, kinetic isotope effects, RPMD or instanton reaction rates, and ground-state tunnelling splittings. [Path-integral methods](docs/guide/pimd.md) |
| Vibrations and phonons | Compute molecular modes, phonon bands and densities of states from batched displacements. Use the results in ASE thermochemistry. Born effective charges give infrared intensities and, with a dielectric tensor, LO–TO splitting in polar crystals. [Vibrations](docs/guide/vibrations.md) |
| Crystal thermodynamics | Calculate anharmonic Helmholtz and isotropic Gibbs free energies with nuclear quantum corrections, or estimate heat capacity. Obtain variational free energies and auxiliary phonons with the stochastic self-consistent harmonic approximation (SSCHA). [Crystal free energies](docs/guide/crystal-free-energy.md) · [SSCHA](docs/reference/modules/sscha.rst) |
| GPU scaling | On one CUDA GPU, tiling and host offload fit larger structures. Across CUDA GPUs, distribute independent calculations or PIMD walkers, or split one fully periodic structure for MD or relaxation. HIP distributes independent inference calls. [Multi-GPU batches](docs/guide/multi-gpu.md) · [Large structures](docs/guide/large-systems.md) |

The native relaxation, MD and PIMD drivers run on CPU, CUDA and Metal. For support by device, model and workflow, see the [backend capability matrix](docs/reference/capabilities.md).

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
