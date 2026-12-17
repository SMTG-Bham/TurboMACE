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

The wheels run on the CPU or NVIDIA CUDA (compute capability 8.0 or newer) on Linux x86_64, and on the CPU or Metal on Apple Silicon macOS. CUDA uses the CUDA 13 libraries of PyPI's default PyTorch, which the `export` extra installs, and needs an NVIDIA driver for CUDA 13 (580 or newer). With a CUDA 12 build of PyTorch, add the CUDA 12 engine with `pip install "turbomace[export,cuda12]"`. For AMD HIP, older NVIDIA GPUs or LAMMPS on the GPU, [build from source](https://turbomace.readthedocs.io/en/latest/getting-started/installation.html#build-from-source).

If you need a particular PyTorch build (CPU-only, a specific CUDA version or your cluster's), [install PyTorch](https://pytorch.org/get-started/locally/) first: pip keeps an existing PyTorch 2.3 or newer.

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
| Hardware and precision | CPU, NVIDIA CUDA and experimental AMD HIP (tested on MI210) support fp32 and fp64. Apple Metal uses fp32. CUDA also offers TF32 and [mixed precision](https://turbomace.readthedocs.io/en/latest/accuracy.html#mixed-precision-cuda). All four engines support spline or exact radial evaluation. |
| Predictions and model committees | Compute energies, forces and stress for one structure or a batch. Request per-atom energies and, for supported short-range models, per-atom virials. CPU and CUDA model committees report means, variances and per-atom force disagreement. [Calculations](https://turbomace.readthedocs.io/en/latest/guide/compute.html) |
| Charges and electric fields | PolarMACE predicts atomic charges and dipoles. MACELES predicts latent charges and their long-range energy. PolarMACE and MACEField support applied fields, Born effective charges and polarizability. [PolarMACE](https://turbomace.readthedocs.io/en/latest/guide/polar.html) · [MACELES](https://turbomace.readthedocs.io/en/latest/guide/maceles.html) · [MACEField](https://turbomace.readthedocs.io/en/latest/guide/macefield.html) |
| Dispersion and electrostatics | DFT-D2 (H through Xe), D3 with standard or modified damping, charge-dependent D4, and FourierD3 for fully periodic cells. D3 and D4 support a three-body term. CPU and CUDA can sum potentials or add fixed-charge Ewald, particle-mesh Ewald or damped shifted-force electrostatics. [Dispersion](https://turbomace.readthedocs.io/en/latest/guide/dispersion.html) |
| Interfaces and training | Python (including prepared graphs and device-resident tensors), ASE, torch-sim, PyTorch autograd, i-PI and LAMMPS with MPI or CUDA KOKKOS. A separate CPU/CUDA PyTorch path supports energy and force fitting, weight gradients and position Hessians. [Interfaces](https://turbomace.readthedocs.io/en/latest/guide/interfaces.html) · [LAMMPS](https://turbomace.readthedocs.io/en/latest/guide/lammps.html) · [Training](https://turbomace.readthedocs.io/en/latest/guide/training.html) |
| Geometry relaxation | Relax positions, the cell or both in batches. Choose FIRE, L-BFGS, BFGS, line searches or preconditioned optimizers. MD and relaxation accept per-structure constraints and restraints. [Relaxation](https://turbomace.readthedocs.io/en/latest/guide/relax.html) · [Constraints](https://turbomace.readthedocs.io/en/latest/guide/constraints.html) |
| Classical dynamics and sampling | Run batched NVE, NVT or NPT trajectories with a choice of thermostats and barostats. Opt into [quartic NVE](https://turbomace.readthedocs.io/en/latest/guide/md.html#opt-in-quartic-nve) for qualified 4,096-atom Si and Ge diamond crystals with CUDA fp64 MPA-0. Exchange replicas across temperatures or explore constant-energy contours. [Molecular dynamics](https://turbomace.readthedocs.io/en/latest/guide/md.html) |
| Composition sampling | Sample fixed-composition Monte Carlo swaps alone or between Langevin MD steps. Scan shared or site-specific fractions and compute their energy derivatives on CPU (fp64) or CUDA (fp32 or fp64). [Swap Monte Carlo](https://turbomace.readthedocs.io/en/latest/guide/md.html#fixed-composition-swap-monte-carlo) · [Alchemical mixing](https://turbomace.readthedocs.io/en/latest/guide/compute.html#scan-continuous-composition-on-the-cpu) |
| Nuclear quantum dynamics | Run batched path-integral MD with PIGLET thermostats, Suzuki–Chin or Eco path integrals, or use quantum thermal baths. Compute spectra with RPMD or TRPMD and export centroid forces for coarse-graining. [PIMD](https://turbomace.readthedocs.io/en/latest/guide/pimd.html) · [Quantum thermal baths](https://turbomace.readthedocs.io/en/latest/guide/quantum-thermal-bath.html) · [Centroid force matching](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html) |
| Free-energy profiles and reaction rates | Use centroid umbrella sampling, replica exchange and optional PLUMED biasing. Calculate isotope free energies, kinetic isotope effects, RPMD or instanton reaction rates, and ground-state tunnelling splittings. [Path-integral methods](https://turbomace.readthedocs.io/en/latest/guide/pimd.html) |
| Vibrations and phonons | Compute molecular modes, phonon bands and densities of states from batched displacements. Use the results in ASE thermochemistry. Born effective charges give infrared intensities and, with a dielectric tensor, LO–TO splitting in polar crystals. [Vibrations](https://turbomace.readthedocs.io/en/latest/guide/vibrations.html) |
| Crystal thermodynamics | Calculate anharmonic Helmholtz and isotropic Gibbs free energies with nuclear quantum corrections, or estimate heat capacity. Obtain variational free energies and auxiliary phonons with the stochastic self-consistent harmonic approximation (SSCHA). [Crystal free energies](https://turbomace.readthedocs.io/en/latest/guide/crystal-free-energy.html) · [SSCHA](https://turbomace.readthedocs.io/en/latest/reference/modules/sscha.html) |
| GPU scaling | On one CUDA GPU, tiling and host offload fit larger structures. Across CUDA GPUs, distribute independent calculations or PIMD walkers, or split one fully periodic structure for MD or relaxation. HIP distributes independent inference calls. [Multi-GPU batches](https://turbomace.readthedocs.io/en/latest/guide/multi-gpu.html) · [Large structures](https://turbomace.readthedocs.io/en/latest/guide/large-systems.html) |

For support by device, model and workflow, see the [backend capability matrix](https://turbomace.readthedocs.io/en/latest/reference/capabilities.html).

On B200, eligible [sparse-output NVE runs](docs/guide/md.md#sparse-output-nve)
automatically skip unused virials and tune the neighbour-list skin.
The same optimisation applies to eligible [fixed-cell NVT runs](docs/guide/md.md#fixed-cell-nvt)
with Langevin or Bussi, including the default thermostat and logging interval.

## Performance

In mixed precision, eligible CUDA linear layers can switch kernels from 256 atoms on NVIDIA A100
or 512 on B200. Above 64 edges per atom on average, both keep the small-row path through 768 atoms.
On A100, eligible mixed convolutions use one channel per lane for 48–96 atoms.
On A100, eligible mixed first-layer basis products can use fixed dimensions from 512 active rows.
From 1,536 atoms, eligible mixed linear layers can reuse each activation across 128 output columns.
The engine also adjusts how many blocks process each atom in the backward pass for fp32 and mixed calls.
On A100 and B200, complete 128-channel fp32 matrix tiles can reduce the cost of small graphs.
Synchronous graph replays can return energy, forces and virial directly to pinned
host memory for one system. Eligible calls include those on A100 through 768 atoms in fp32, mixed and fp64 and on B200 through 1,280 atoms in all three precisions.
On A100, eligible fp32 and mixed calls can reuse a CUDA graph through 4,096 atoms.
On B200, eligible small MPA-0 graphs can combine density and repulsion even
when a wide neighbour list contains over 64 edges per atom on average.
CUDA 13 builds also use wider loads in eligible B200 fp64 basis derivatives.
Eligible B200 mixed calculations also use smaller matrix tiles at
512–768 atoms. Large multi-element systems can overlap transfers of
angular features with radial lookup in fp32 and mixed precision.
Eligible A100 calls can combine MPA-0 density and repulsion for small graphs
and for graphs of 1,536–4,096 atoms. The average neighbour count also matters.
For eligible fp32 and fp64 graphs with 2,048–32,768 atoms, nearby receivers
process the same group of channels together to improve reuse of spline data.
Use a resident topology and update the positions between calls.
Repeated loads of MPA-0 fp64 on B200 can reuse checked interval counts
for three-element systems such as BaTiO₃. See [timing guidance](docs/performance.md).

See [A100 single-call measurements](docs/performance.md#single-call-timing-on-a100).

On NVIDIA B200, a reusable CUDA graph can reduce the cost of mixed-precision calls. Use `model.device_graph` to keep the topology on the device and update positions within the neighbour skin. The engine selects the linear and convolution kernels automatically. Eligible 128-channel mixed linear layers can use fixed matrix dimensions on large graphs. See [single-call measurements](docs/performance.md#single-call-timing-on-b200).

The [CUDA comparison guide](bench/README.md#warm-cuda-calls-against-a-matching-symmetrix-export)
includes reproducible silicon and BaTiO₃ inputs for timing both engines on the same GPU.

CUDA can restrict fixed-cell fp64 MP-0 and MPA-0 relaxations to the neighbourhood of a small set of mobile atoms. For finite displacements, request `coloring=True` in `Phonons` or `Vibrations` to group independent force calculations. For very large ASE structures, the default CUDA calculator can count neighbours before allocating edges. See the [large-system guide](docs/guide/large-systems.md) for the optional forward offload and its memory cost.

On one A100-80GB, fp32 MACE-OMAT-0 medium evaluated energy, forces and stress for 40,000 SrTiO₃ atoms at 547,000 atom-steps/s on a prepared graph and 508,000 including neighbour construction. The full call was 2.03× the rate of Symmetrix-XL 0.2.0 through ASE. In a 100-step LAMMPS run, TurboMACE reached 507,000 atom-steps/s, 1.94× the same comparator. See the [benchmark protocols](https://turbomace.readthedocs.io/en/latest/performance.html#typical-speed).

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/throughput.svg" alt="Atom-steps per second on a prepared graph against cell size for TurboMACE and mace-torch with cuEquivariance or OpenEquivariance, in fp32 and fp64" width="100%">

Largest SrTiO3 cell that completes three consecutive energy, force and stress calls on one 80 GB A100. Every bar
uses that test; tiled Symmetrix-XL 0.2.0 is its LAMMPS pair style, which reached 8.86 million atoms in fp32 and 5.46
million in fp64. Its authors report 11.2 million in fp32 under a lighter test (one initial and one timed evaluation),
which we could not reproduce: our run of that test also stopped at 8.86 million.

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/capacity.svg" alt="Largest SrTiO3 cell on one 80 GB A100 in fp32 and fp64: TurboMACE tiled 25.74 and 13.05 million atoms, untiled 1.60 and 0.847 million; Symmetrix-XL 0.2.0 tiled 8.86 and 5.46 million, untiled 1.35 and 0.541 million; mace-torch with cuEquivariance 0.0608 and 0.0292 million, with OpenEquivariance 0.0343 and 0.0169 million" width="100%">

[Performance](https://turbomace.readthedocs.io/en/latest/performance.html) describes the benchmark workloads, capacity by precision, CPU comparisons and how to time your own run.

On NVIDIA B200, eligible 128-channel convolutions select a forward schedule by graph size and precision.

The Python CUDA loader skips angular channels whose entire projection
rounds to zero in fp32 or mixed precision. This speeds up the tested MP-0
medium model on moving structures. See the
[B200 measurements](bench/baselines/b200-projection-929.md).

On CUDA, the ASE calculator can check one displacement bound for both
neighbour lists when the shorter list fits inside the outer one. It still
checks every atom. See the [moving-frame results](bench/baselines/b200-portable-929.md).

For a single system of at least 2,048 atoms, compatible fp32 and mixed
CUDA convolutions can reduce angular derivatives directly in Cartesian
coordinates. This applies to MPA-0 medium with moving atoms.

Eligible resident CUDA calls can combine position upload with embedding. On short CUDA graphs, force rows can run in parallel with the virial reduction. See [short force reductions](docs/accuracy.md#short-cuda-force-reductions).

For small single-element CUDA graphs, eligible fp32 and mixed models
can combine the first projection with spline interpolation. In fp64,
large angular tables can use shorter records after a stored-value and
derivative check. See [CUDA accuracy](docs/accuracy.md#cuda-angular-spline-storage)
and the [moving-structure benchmarks](bench/baselines/cuda-round44-929.md).

For large MP-0 medium systems on B200, try `TM_PACK_ANGULAR=1` before
loading a CUDA fp32 or mixed model. [Angular packing measurements](bench/baselines/b200-packing-929.md)
include the overhead on small systems. Eligible B200 ASE calls can return
energy, forces and stress through pinned host buffers on CUDA graph replay.

For larger B200 calculations, `TM_LIN_TC=3` enables compensated split-fp16
linear products on eligible fp32 layers above 1,024 atoms. This can change
rounding. Validate against fp64 before using it in production.
See [CUDA options](docs/reference/configuration.md) and
[B200 timings](bench/baselines/b200-tensor-929.md).

Mid-sized mixed graphs can stage coupling values in shared memory.
On small MPA-0 graphs, two warps can share density and repulsion work and reuse the same spline lookups in convolution.
CUDA 13 can pair independent fp32 operations in the forward convolution, the receiver, first-layer basis kernels and grouped matrix products with complete tiles.
Eligible 128-channel fp32 products can handle partial row tiles and use small matrix kernels through 1,024 atoms. For eligible fp32 and mixed calls with more than four and at most six atoms per streaming multiprocessor, four warps share the forward sum over neighbours.
The first interaction can also specialise partially filled fp32 tiles and mixed products with fixed channel dimensions. The fp64 receiver reuses intermediate values when evaluating spline derivatives. The fp64 path supports specialised grouped products with partial rows and reads paired spline coefficients directly in eligible forward convolutions.
For MP-0 and MPA-0 medium, B200 can skip a [second CUDA compilation](bench/baselines/b200-mixed-startup-2026-12-15.md) on the first mixed calculation.
On B200, large mixed calls can reuse the receiver's fp32 spline table for the ordered forward convolution. Eligible fp64 calls also combine radial and angular derivative writes into a single warp instruction.
With automatic settings on B200, the standard MPA-0 export can also combine density and repulsion from 64 atoms in fp64 and for wider neighbour lists in fp32 and mixed precision.
On B200, MPA-0 calls with packed density tables can use fixed column indices and the default repulsion settings in fp32, mixed and fp64 calculations with one or more elements. On eligible calls with at least 4,096 atoms, convolution can reuse the spline locations computed in that pass. The [experimental split export](bench/README.md#warm-cuda-calls-against-a-matching-symmetrix-export) also supports fused density and repulsion for eligible medium cells.
On B200, fitting the first convolution can copy just the columns it uses to the host. Large MPA-0 models can prepare independent element matrices in parallel with OpenMP.
For single-element MPA-0 medium in fp64, B200 users can opt into [smaller spline tables](docs/accuracy.md#changing-composition-on-cuda) with `TM_GRID_STEPS=2`.
For the same model in fp32, mixed or fp64, `TM_GRID_STEPS=3` tries a fixed 1,792-interval grid on B200. [Measure it on your workload](bench/baselines/b200-fixed-grid-2026-12-15.md) before adopting it.
For the [experimental split export](bench/README.md#warm-cuda-calls-against-a-matching-symmetrix-export), this option also enables a separate B200 grid for the last convolution in fp32, mixed and fp64. The standard export stays unchanged. On B200, large fp64 calculations can share density normalisation factors across channels in the linear layers.
On B200, MPA-0 can also process a full row of 128 channels in one block during the symmetric contraction in fp32, mixed and fp64.
For larger MPA-0 calls, it can read both density splines from one record per interval (32 bytes in fp32 or mixed, 64 bytes in fp64). With one prepared element, the density kernel can also skip per-edge species lookups.
See the [single-call timings](docs/performance.md#single-call-timing-on-b200) for silicon and BaTiO₃.

For CUDA performance measurements see [grouped fp64 products](docs/performance.md#timing-grouped-fp64-products).

On CUDA the first-layer basis uses only species in the current graph, even
when you prepare several compositions with `elements=`.

For a crystal with exactly repeated local environments, CUDA can reuse a
[compressed graph](docs/guide/compute.md#repeated-crystals) across calls with
`model.device_graph(graph)`. On SM100, regular crystals with a short species
motif can group on the first call from 4,096 atoms. Other eligible graphs
wait for reuse. CUDA can recognise a decimal lattice when it reproduces
all input coordinates and periodic shifts exactly. The representative
vectors can differ from ordinary subtraction by roundoff.
Use `repeated=False` to keep the full graph. For moving structures on CPU or CUDA,
`model.compute(atoms, skin=0.5)` reuses a neighbour list while its displacement and strain bound holds.

On B200, a first call on a new structure can use compact host transfers
for small inputs and a stable GPU bin sort for larger systems. These
paths also work on distorted crystals with no repeated motif.

For eligible CUDA fp64 models, the spline builder can refine coarse
Bessel segments to reduce accumulated energy and stress errors. Small
single-species CUDA calculations can share work between two projections
of the same features. See the [calculation guide](docs/guide/compute.md#preparing-a-cuda-model).

On B200, repeated `model.compute(atoms)` force calls on a single moving
MP-0 or MPA-0 structure can reuse a checked neighbour list automatically.
On small fixed periodic cells the GPU can also retain search metadata across rebuilds.
For CUDA file loads on B200 the first model can load kernel code while
the host reads and prepares model weights. Set `TM_CUDA_PRELOAD=0`
before loading to disable the background query.
On B200, CUDA prepares eligible linear layers and checks the first
convolution's hidden basis on the GPU. Repeated model loads can reuse
validated spline grid sizes for large sets of element pairs.
The first spline table can also use specialised double-precision
matrix products for the radial layers in MP-0 and MPA-0 medium.
For a single periodic NVE system on B200, the MD driver can also
combine its numerical checks and log calculations on the device.
Eligible runs also initialise the chunk counters together and reduce
masses and kinetic terms with the CUDA toolkit's segmented reduction.
Use `skin=0` to disable list reuse. See the [eligibility rules](docs/guide/compute.md#automatic-neighbour-list-reuse).

On B200, ordinary `model.compute(atoms)` also checks for an
[exactly repeated basis](docs/guide/compute.md#automatic-cell-recognition).
It can handle unequal repeat counts, repeated layers in a slab,
ordered defect patterns, uniform strain and internal motion shared by
all copies. Bases with 129–1,024 sites require at least eight copies. Large stationary cells with a few isolated defects can
also reuse verified local environments.
Subsequent calls can reuse the prepared periodic basis after verifying
all positions and atomic numbers. Set `TM_CRYSTAL_AUTO=0` to disable this check.

If only a few sites move within a fixed background, CUDA users can
[prepare local updates](docs/guide/compute.md#fixed-background-updates)
to obtain forces on all atoms. This also works in disordered structures.

For a series of [uniform deformations](docs/guide/compute.md#homogeneous-strain)
of one CUDA crystal, prepare `strain = model.prepare_crystal_strain(atoms)`
once. For eligible repeated cells on B200, preparation builds only the
periodic basis. Each `strain(F)` applies the deformation and returns
the energy, forces and strain derivative of the deformed structure.

For dense, nearly stationary structures, the CUDA ASE calculator can use a
[shorter neighbour list](docs/guide/compute.md#ase-calculator-lists) while retaining its outer list as a fallback.
On B200 this includes 64 to 1,023 atoms after 256 eligible calls.

For short CPU fp64 runs on multi-element systems, set `TM_TABLE_REACH=1` before
loading a model to build spline segments on demand. See the
[CPU measurements](bench/baselines/cpu-reachable-splines-2026-12-15.md) for first-call,
trajectory and memory costs.

## Documentation

Browse the [documentation](https://turbomace.readthedocs.io/en/latest/) in the repository. To build the searchable HTML manual and full API reference, run these commands with Python 3.12 and open `docs/_build/html/index.html`.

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
and Apache-2.0 projects, so the package as a whole is `MIT AND LGPL-3.0-or-later AND Apache-2.0`. To cite it, cite the
[TurboMACE paper](https://arxiv.org/abs/2612.15932) ([CITATION.cff](CITATION.cff) has the entry), and cite the MACE
papers for the models you run.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development set-up, tests, benchmarks and rules, and
[CHANGELOG.md](CHANGELOG.md) for changes.
