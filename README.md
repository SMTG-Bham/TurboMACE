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
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python requirement: 3.10 or newer"></a>
  <a href="https://turbomace.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/Docs-User%20guide-8CA1AF?logo=readthedocs&amp;logoColor=white" alt="Documentation"></a>
  <a href="https://arxiv.org/abs/2612.15932"><img src="https://img.shields.io/badge/arXiv-2612.15932-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv paper 2612.15932"></a>
</p>

# TurboMACE

TurboMACE evaluates the energy, forces and stress of trained [MACE](https://github.com/ACEsuit/mace) interatomic potentials. Its C++ engine runs on CPUs, NVIDIA GPUs, Apple GPUs and experimental AMD HIP devices. See [backend capabilities](https://turbomace.readthedocs.io/en/latest/reference/capabilities.html) to check support for a particular workflow.

## Install

Install from PyPI with Python 3.10–3.14:

```bash
pip install "turbomace[export]"
```

The wheels run on the CPU or NVIDIA CUDA (compute capability 8.0 or newer) on Linux x86_64, and on the CPU or Metal on Apple Silicon macOS. CUDA uses the CUDA 13 libraries of PyPI's default PyTorch, which the `export` extra installs, and needs an NVIDIA driver for CUDA 13 (580 or newer). With a CUDA 12 build of PyTorch, add the CUDA 12 engine with `pip install "turbomace[export,cuda12]"`. For AMD HIP, LAMMPS on the GPU or the experimental SM75 path (T4 and RTX 20 series, pending device validation), [build from source](https://turbomace.readthedocs.io/en/latest/getting-started/installation.html#build-from-source).

If you need a particular PyTorch build (CPU-only, a specific CUDA version or your cluster's), [install PyTorch](https://pytorch.org/get-started/locally/) first. Export requires PyTorch 2.3 through 2.15. For PyTorch 2.16 or later, convert the model in a separate environment and use the resulting `.tmace` file.

## Quick example

Convert a mace-torch model once, then load the `.tmace` file:

```bash
turbomace-export mace.model -o model.tmace
```

The exporter can also keep only the [elements you need](https://turbomace.readthedocs.io/en/latest/guide/export.html#export-for-a-subset-of-elements) or [merge duplicate contraction paths](https://turbomace.readthedocs.io/en/latest/guide/export.html#merge-duplicate-contraction-paths). See [Export a model](https://turbomace.readthedocs.io/en/latest/guide/export.html).

```python
from ase.build import bulk

import turbomace as tm
from turbomace.ase import TurboMACECalculator
from turbomace.md import NVT, Langevin, MD
from turbomace.relax import Relaxation

model = tm.load("model.tmace", device="cpu")   # GPU: device="cuda" or "metal", precision="fp32"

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

The [user guide](https://turbomace.readthedocs.io/en/latest/guide/) covers interfaces, simulation methods and GPU scaling. Start with [relaxation](https://turbomace.readthedocs.io/en/latest/guide/relax.html), [molecular dynamics](https://turbomace.readthedocs.io/en/latest/guide/md.html), or [ASE and PyTorch integration](https://turbomace.readthedocs.io/en/latest/guide/interfaces.html).

## Features

| Feature | What TurboMACE supports |
| --- | --- |
| Supported models | Export MACE and ScaleShiftMACE checkpoints such as MACE-MP-0, MACE-OMAT-0 and MACE-OFF23, including models with multiple heads, charge and spin inputs, attention or ZBL repulsion. The exporter also converts supported metatrain MACE checkpoints and archives. [Model export](https://turbomace.readthedocs.io/en/latest/guide/export.html) |
| Hardware and precision | CPU, NVIDIA CUDA and experimental AMD HIP (tested on MI210) support fp32 and fp64, and Apple Metal supports fp32. CUDA also offers TF32 and [mixed precision](https://turbomace.readthedocs.io/en/latest/accuracy.html#mixed-precision-cuda). These engines evaluate the radial network exactly or through splines, and choose their kernels, tables and neighbour lists for the device, model and graph. [Configuration](https://turbomace.readthedocs.io/en/latest/reference/configuration.html) lists the options. Intel Gaudi2 (`device="hpu"`, fp32, in development) runs inference, dispersion, MD and relaxation. [Gaudi2 guide](https://turbomace.readthedocs.io/en/latest/guide/gaudi.html) |
| Predictions and model committees | Compute energies, forces and stress for one structure or a batch. Request per-atom energies and, for supported short-range models, per-atom virials. CPU and CUDA model committees report means, variances and per-atom force disagreement. [Calculations](https://turbomace.readthedocs.io/en/latest/guide/compute.html) |
| Charges and electric fields | PolarMACE predicts atomic charges and dipoles. MACELES predicts latent charges and their long-range energy. PolarMACE and MACEField support applied fields, Born effective charges and polarizability. [PolarMACE](https://turbomace.readthedocs.io/en/latest/guide/polar.html) · [MACELES](https://turbomace.readthedocs.io/en/latest/guide/maceles.html) · [MACEField](https://turbomace.readthedocs.io/en/latest/guide/macefield.html) |
| Dispersion and electrostatics | DFT-D2 (H through Xe), D3 with standard or modified damping, charge-dependent D4, and FourierD3 for fully periodic cells. D3 and D4 support a three-body term. CPU and CUDA can sum potentials or add fixed-charge Ewald, particle-mesh Ewald or damped shifted-force electrostatics. [Dispersion](https://turbomace.readthedocs.io/en/latest/guide/dispersion.html) |
| Interfaces and training | Python (including prepared graphs and device-resident tensors), ASE, torch-sim, PyTorch autograd, i-PI and LAMMPS with MPI or CUDA KOKKOS. A separate CPU/CUDA PyTorch path supports energy and force fitting, weight gradients and position Hessians. [Interfaces](https://turbomace.readthedocs.io/en/latest/guide/interfaces.html) · [LAMMPS](https://turbomace.readthedocs.io/en/latest/guide/lammps.html) · [Training](https://turbomace.readthedocs.io/en/latest/guide/training.html) |
| Geometry relaxation | Relax positions, the cell or both in batches. Choose FIRE, L-BFGS, BFGS, line searches or preconditioned optimizers. RFO and trust-region optimizers automatically use compact Hessian storage for large CUDA batches. MD and relaxation accept per-structure constraints and restraints. [Relaxation](https://turbomace.readthedocs.io/en/latest/guide/relax.html) · [Constraints](https://turbomace.readthedocs.io/en/latest/guide/constraints.html) |
| Static scans | Fit an equation of state, sweep pressure, measure elastic constants or surface energies, and sample adsorption and stacking faults. Optionally relax internal positions at each probe. Stream predictions over stored trajectories. [Static scans](https://turbomace.readthedocs.io/en/latest/guide/scans.html) |
| Migration barriers | Batch changed images of an ASE nudged elastic band, grow an adaptive path or search from a single minimum. [NEB, DyNEB and AutoNEB](https://turbomace.readthedocs.io/en/latest/guide/neb.html) · [Dimer and minimum-mode following](https://turbomace.readthedocs.io/en/latest/guide/dimer.html) |
| Global optimisation | Run independent basin-hopping or minima-hopping searches together. Resume individual walkers or a whole batch from a checkpoint. [Global searches](https://turbomace.readthedocs.io/en/latest/guide/hopping.html) |
| Classical dynamics and sampling | Run batched NVE, NVT or NPT trajectories with a choice of thermostats and barostats. Opt into [quartic NVE](https://turbomace.readthedocs.io/en/latest/guide/md.html#opt-in-quartic-nve) for qualified 4,096-atom Si and Ge diamond crystals with CUDA fp64 MPA-0. Exchange replicas across temperatures or explore constant-energy contours. [Molecular dynamics](https://turbomace.readthedocs.io/en/latest/guide/md.html) |
| Composition sampling | Sample fixed-composition Monte Carlo swaps alone or between Langevin MD steps. Scan shared or site-specific fractions and compute their energy derivatives on CPU (fp64) or CUDA (fp32 or fp64). [Swap Monte Carlo](https://turbomace.readthedocs.io/en/latest/guide/md.html#fixed-composition-swap-monte-carlo) · [Alchemical mixing](https://turbomace.readthedocs.io/en/latest/guide/compute.html#scan-continuous-composition-on-the-cpu) |
| Nuclear quantum dynamics | Run batched path-integral MD with PIGLET thermostats, Suzuki–Chin or Eco path integrals, or use quantum thermal baths. Compute spectra with RPMD or TRPMD and export centroid forces for coarse-graining. [PIMD](https://turbomace.readthedocs.io/en/latest/guide/pimd.html) · [Quantum thermal baths](https://turbomace.readthedocs.io/en/latest/guide/quantum-thermal-bath.html) · [Centroid force matching](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html) |
| Free-energy profiles and reaction rates | Batch independent [classical umbrella windows](https://turbomace.readthedocs.io/en/latest/guide/md.html#batch-independent-umbrella-windows). Use centroid umbrella sampling, replica exchange or PLUMED biasing, including [MPI walkers that share one OPES or metadynamics history](https://turbomace.readthedocs.io/en/latest/guide/pimd.html#share-a-plumed-history-across-mpi-walkers) or exchange windows between ranks. Calculate isotope free energies, kinetic isotope effects, RPMD or instanton reaction rates, and ground-state tunnelling splittings. [Path-integral methods](https://turbomace.readthedocs.io/en/latest/guide/pimd.html) |
| Vibrations and phonons | Compute molecular modes, phonon bands and projected densities of states from batched displacements. Share symmetry-equivalent probes and opposite wave vectors. Born effective charges give infrared intensities and, with a dielectric tensor, LO–TO splitting in polar crystals. [Vibrations](https://turbomace.readthedocs.io/en/latest/guide/vibrations.html) |
| Thermochemistry | Reuse spectra for harmonic and ideal-gas free energies, heat capacities, transition-state rates and quasiharmonic thermal expansion over temperature and pressure grids. [Thermochemistry](https://turbomace.readthedocs.io/en/latest/guide/thermochemistry.html) |
| Crystal thermodynamics | Calculate anharmonic Helmholtz and isotropic Gibbs free energies with nuclear quantum corrections, or estimate heat capacity. Obtain variational free energies and auxiliary phonons with the stochastic self-consistent harmonic approximation (SSCHA). [Crystal free energies](https://turbomace.readthedocs.io/en/latest/guide/crystal-free-energy.html) · [SSCHA](https://turbomace.readthedocs.io/en/latest/reference/modules/sscha.html) |
| GPU scaling | On one CUDA GPU, tiling and host offload fit larger structures. Across CUDA GPUs, distribute independent calculations or PIMD walkers, or split one fully periodic structure for MD or relaxation. Requested load balancing can choose staggered cuts automatically on uneven four-GPU grids. HIP distributes independent inference calls. Gaudi2 batches go over several cards with `turbomace.gaudi.MultiHPU`; domain decomposition over Gaudi2 cards is partly supported: fully periodic structures without dispersion, with a halo exchange staged through the host. [Multi-GPU batches](https://turbomace.readthedocs.io/en/latest/guide/multi-gpu.html) · [Large structures](https://turbomace.readthedocs.io/en/latest/guide/large-systems.html) |

For support by device, model and workflow, see the [backend capability matrix](https://turbomace.readthedocs.io/en/latest/reference/capabilities.html).

## Performance

On one A100-80GB, fp32 MACE-OMAT-0 medium evaluated energy, forces and stress for 40,000 SrTiO₃ atoms at 547,000 atom-steps/s on a prepared graph and 508,000 including neighbour construction. The full call was 2.03× the rate of Symmetrix-XL 0.2.0 through ASE. In a 100-step LAMMPS run, TurboMACE reached 507,000 atom-steps/s, 1.94× the same comparator. These runs date from 30 November to 3 December 2026. See the [benchmark protocols](https://turbomace.readthedocs.io/en/latest/performance.html#typical-speed).

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/throughput.svg" alt="Atom-steps per second on a prepared graph against cell size for TurboMACE and mace-torch with cuEquivariance or OpenEquivariance, in fp32 and fp64" width="100%">

Largest SrTiO3 cell that completes three consecutive energy, force and stress calls on one 80 GB A100. Every bar
uses that test; tiled Symmetrix-XL 0.2.0 is its LAMMPS pair style, which reached 8.86 million atoms in fp32 and 5.46
million in fp64. Its authors report 11.2 million in fp32 under a lighter test (one initial and one timed evaluation),
which we could not reproduce: our run of that test also stopped at 8.86 million.

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/capacity.svg" alt="Largest SrTiO3 cell on one 80 GB A100 in fp32 and fp64: TurboMACE tiled 25.74 and 13.05 million atoms, untiled 1.60 and 0.847 million; Symmetrix-XL 0.2.0 tiled 8.86 and 5.46 million, untiled 1.35 and 0.541 million; mace-torch with cuEquivariance 0.0608 and 0.0292 million, with OpenEquivariance 0.0343 and 0.0169 million" width="100%">

[Performance](https://turbomace.readthedocs.io/en/latest/performance.html) describes the benchmark workloads, capacity by precision, CPU comparisons and how to time your own run.

To speed up your own runs:

- Evaluate small structures in batches and request only the outputs you need.
- Check fp32 against fp64 on a representative structure before you switch. See the [accuracy targets](https://turbomace.readthedocs.io/en/latest/accuracy.html).
- Repeated CUDA fp32 calls can [reuse a checked neighbour list](https://turbomace.readthedocs.io/en/latest/guide/compute.html#automatic-neighbour-list-reuse). Pass `skin=0` when the inputs are unrelated.
- For many ASE evaluations of one structure on an NVIDIA GPU, [`atoms.calc.autotune(atoms)`](https://turbomace.readthedocs.io/en/latest/guide/interfaces.html#tune-a-cuda-calculator) times alternative fp32 kernels and keeps the fastest. For native calls on a small periodic structure, use [`model.autotune(atoms)`](https://turbomace.readthedocs.io/en/latest/guide/compute.html#tune-short-native-cuda-calls).

## Documentation

Read the [documentation](https://turbomace.readthedocs.io/en/latest/) online. To build the HTML manual and API reference yourself, run these commands with Python 3.12 and open `docs/_build/html/index.html`.

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

## Provenance and citation

TurboMACE is an independent implementation. Its operators, kernels and drivers were written from the MACE and
e3nn papers, the method papers cited in the code and the public mace-torch and e3nn model APIs, which the
exporter calls. mace-torch is the numerical oracle in the tests. No code was read or copied from symmetrix,
torch-sim internals, cuEquivariance or openEquivariance; those projects were used only as black boxes for
comparison. See the [clean-room rules](CONTRIBUTING.md#clean-room-rules). The D3/D4 dispersion code was
migrated from Vanderfast and keeps its own licences ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

TurboMACE's code is MIT licensed ([LICENSE](LICENSE)); the D3/D4 reference tables it ships derive from LGPL-3.0-or-later
and Apache-2.0 projects, so the package as a whole is `MIT AND LGPL-3.0-or-later AND Apache-2.0`. To cite it, cite the
[TurboMACE paper](https://arxiv.org/abs/2612.15932) ([CITATION.cff](CITATION.cff) has the entry), and cite the MACE
papers for the models you run.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development set-up, tests, benchmarks and rules, and
[CHANGELOG.md](CHANGELOG.md) for changes.
