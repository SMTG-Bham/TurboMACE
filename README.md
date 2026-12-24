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

New exports omit unused symmetric contraction products and weight slices.
For inference, [`--merge-symcon exact`](docs/guide/export.md#merge-duplicate-contraction-paths)
can also combine duplicate paths whose weight sums are exactly representable.
[`--factor-symcon`](docs/guide/export.md#factor-cubic-moment-products) shares
quadratic products across cubic terms without changing the learned weights.
For a pure element such as silicon, [`--single-element 14`](docs/guide/export.md#export-for-one-element)
can narrow the first convolution on CPU and in CUDA fp32 or fp64
with `radial="exact"`. CUDA spline inference keeps its existing layout.
For a compound, [`--elements 1 8`](docs/guide/export.md#export-for-a-subset-of-elements)
keeps only H and O. Compatible two-element exports can share radial
activations across angular paths in CUDA exact mode.
On compatible MP-0 exports the Python CUDA loader also [skips unused radial
columns](bench/baselines/cuda-radial-prefix.md) in fp32 exact mode.
Default CUDA fp32 spline inference can [pack the retained coefficients](bench/baselines/cuda-spline-prefix.md)
when the angular table exceeds L2 cache capacity.
For large element sets, CUDA can [stop an over-budget cubic search
early](bench/baselines/cuda-quintic-search.md) and try a smaller quintic table.
[Energy-only calls](bench/baselines/cuda-quintic-evaluation.md) can skip the
quintic derivatives by passing `forces=False, stress=False`.
A100 and B200 can [validate the hidden basis on the GPU](bench/baselines/cuda-sm80-splines.md)
when preparing spline tables.
Eligible three-element MP-0 calculations also [combine the two interactions'
gradients](bench/baselines/cuda-edge-pullback.md) before computing forces and stress.
Existing MPA-0 exports can use [aligned spline rows and shared angular
gradients](docs/guide/compute.md#choose-an-engine) in CUDA fp32 without
re-exporting. The [Lean proofs and checkers](proofs/README.md) are optional developer tools.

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
| Hardware and precision | CPU, NVIDIA CUDA and experimental AMD HIP (tested on MI210) support fp32 and fp64. Apple Metal uses fp32 and [separate cubic and quintic spline limits](https://turbomace.readthedocs.io/en/latest/reference/configuration.html#metal-spline-memory). CUDA also offers TF32 and [mixed precision](https://turbomace.readthedocs.io/en/latest/accuracy.html#mixed-precision-cuda). All four engines support spline or exact radial evaluation. Intel Gaudi2 (fp32, spline radials, in development: `device="hpu"`, see the [Gaudi2 guide](docs/guide/gaudi.md)) runs `compute`, the ASE calculator, MD and relaxation on the card, with D3(BJ) on the card and D4 on the host. CUDA normally builds spline tables on the GPU, reuses unchanged pair grids and tries quintic tables when cubic tables exceed the budget. The CUDA fp32 [joint receiver](bench/baselines/cuda-receiver-radial.md) can combine radial derivatives before multiplying by sender features. On B200, eligible fp32 convolutions process two channels per lane on medium and large graphs, including cells just above six atoms per SM. On A100, eligible fp32 spline convolutions combine angular derivatives and [load four harmonics at a time](bench/baselines/cuda-receiver-loads.md) in the backward pass. At 1,024–2,048 atoms on A100, eligible fp32 linear layers can specialise for fixed channel counts. On A100, eligible fp32 spline convolutions group forward work by channel from 1,024 atoms, or 896 for dense two-species graphs. [Dense graphs](bench/baselines/cuda-dense-schedule.md) can also use paired channels and fewer backward splits on B200. Large single-element and dense three-element cells can use larger fp64 forward tiles for spline convolution. On SM80 and SM86, eligible single-pair fp32 models first try a checked 1,792-interval grid. On eligible SM86 cells, starting at 216 atoms for one species or 512 for three in fp32 and 8,192 in default mixed precision, forward convolution can process two receivers per warp, reuse coefficients on consecutive spline lookups and split backward work across two edge groups. Small single-element fp32 cells with short neighbour lists can use one ordered group. The fp32 and default mixed-precision backward passes can reuse the forward spline order in groups of 32 channels for single-element cells and 64 for dense three-element cells. |
| Predictions and model committees | Compute energies, forces and stress for one structure or a batch. Request per-atom energies and, for supported short-range models, per-atom virials. CPU and CUDA model committees report means, variances and per-atom force disagreement. [Calculations](https://turbomace.readthedocs.io/en/latest/guide/compute.html) |
| Charges and electric fields | PolarMACE predicts atomic charges and dipoles. MACELES predicts latent charges and their long-range energy. PolarMACE and MACEField support applied fields, Born effective charges and polarizability. [PolarMACE](https://turbomace.readthedocs.io/en/latest/guide/polar.html) · [MACELES](https://turbomace.readthedocs.io/en/latest/guide/maceles.html) · [MACEField](https://turbomace.readthedocs.io/en/latest/guide/macefield.html) |
| Dispersion and electrostatics | DFT-D2 (H through Xe), D3 with standard or modified damping, charge-dependent D4, and FourierD3 for fully periodic cells. D3 and D4 support a three-body term. CPU and CUDA can sum potentials or add fixed-charge Ewald, particle-mesh Ewald or damped shifted-force electrostatics. [Dispersion](https://turbomace.readthedocs.io/en/latest/guide/dispersion.html) |
| Interfaces and training | Python (including prepared graphs and device-resident tensors), ASE, torch-sim, PyTorch autograd, i-PI and LAMMPS with MPI or CUDA KOKKOS. A separate CPU/CUDA PyTorch path supports energy and force fitting, weight gradients and position Hessians. [Interfaces](https://turbomace.readthedocs.io/en/latest/guide/interfaces.html) · [LAMMPS](https://turbomace.readthedocs.io/en/latest/guide/lammps.html) · [Training](https://turbomace.readthedocs.io/en/latest/guide/training.html) |
| Geometry relaxation | Relax positions, the cell or both in batches. Choose FIRE, L-BFGS, BFGS, line searches or preconditioned optimizers. RFO and trust-region optimizers automatically use compact Hessian storage for large CUDA batches. MD and relaxation accept per-structure constraints and restraints. [Relaxation](https://turbomace.readthedocs.io/en/latest/guide/relax.html) · [Constraints](https://turbomace.readthedocs.io/en/latest/guide/constraints.html) |
| Classical dynamics and sampling | Run batched NVE, NVT or NPT trajectories with a choice of thermostats and barostats. Opt into [quartic NVE](https://turbomace.readthedocs.io/en/latest/guide/md.html#opt-in-quartic-nve) for qualified 4,096-atom Si and Ge diamond crystals with CUDA fp64 MPA-0. Exchange replicas across temperatures or explore constant-energy contours. [Molecular dynamics](https://turbomace.readthedocs.io/en/latest/guide/md.html) |
| Composition sampling | Sample fixed-composition Monte Carlo swaps alone or between Langevin MD steps. Scan shared or site-specific fractions and compute their energy derivatives on CPU (fp64) or CUDA (fp32 or fp64). [Swap Monte Carlo](https://turbomace.readthedocs.io/en/latest/guide/md.html#fixed-composition-swap-monte-carlo) · [Alchemical mixing](https://turbomace.readthedocs.io/en/latest/guide/compute.html#scan-continuous-composition-on-the-cpu) |
| Nuclear quantum dynamics | Run batched path-integral MD with PIGLET thermostats, Suzuki–Chin or Eco path integrals, or use quantum thermal baths. Compute spectra with RPMD or TRPMD and export centroid forces for coarse-graining. [PIMD](https://turbomace.readthedocs.io/en/latest/guide/pimd.html) · [Quantum thermal baths](https://turbomace.readthedocs.io/en/latest/guide/quantum-thermal-bath.html) · [Centroid force matching](https://turbomace.readthedocs.io/en/latest/guide/pimd-coarse-graining.html) |
| Free-energy profiles and reaction rates | Batch independent [classical umbrella windows](https://turbomace.readthedocs.io/en/latest/guide/md.html#batch-independent-umbrella-windows). Use centroid umbrella sampling, replica exchange or PLUMED biasing, including [MPI walkers that share one OPES or metadynamics history](https://turbomace.readthedocs.io/en/latest/guide/pimd.html#share-a-plumed-history-across-mpi-walkers) or exchange windows between ranks. Calculate isotope free energies, kinetic isotope effects, RPMD or instanton reaction rates, and ground-state tunnelling splittings. [Path-integral methods](https://turbomace.readthedocs.io/en/latest/guide/pimd.html) |
| Vibrations and phonons | Compute molecular modes, phonon bands and densities of states from batched displacements. Use the results in ASE thermochemistry. Born effective charges give infrared intensities and, with a dielectric tensor, LO–TO splitting in polar crystals. [Vibrations](https://turbomace.readthedocs.io/en/latest/guide/vibrations.html) |
| Crystal thermodynamics | Calculate anharmonic Helmholtz and isotropic Gibbs free energies with nuclear quantum corrections, or estimate heat capacity. Obtain variational free energies and auxiliary phonons with the stochastic self-consistent harmonic approximation (SSCHA). [Crystal free energies](https://turbomace.readthedocs.io/en/latest/guide/crystal-free-energy.html) · [SSCHA](https://turbomace.readthedocs.io/en/latest/reference/modules/sscha.html) |
| GPU scaling | On one CUDA GPU, tiling and host offload fit larger structures. Across CUDA GPUs, distribute independent calculations or PIMD walkers, or split one fully periodic structure for MD or relaxation. Requested load balancing can choose staggered cuts automatically on uneven four-GPU grids. HIP distributes independent inference calls. Gaudi2 batches go over several cards with `turbomace.gaudi.MultiHPU`; domain decomposition over Gaudi2 cards is partly supported: fully periodic structures without dispersion, with a halo exchange staged through the host. [Multi-GPU batches](https://turbomace.readthedocs.io/en/latest/guide/multi-gpu.html) · [Large structures](https://turbomace.readthedocs.io/en/latest/guide/large-systems.html) |

For support by device, model and workflow, see the [backend capability matrix](https://turbomace.readthedocs.io/en/latest/reference/capabilities.html).

On AVX-512 CPUs, eligible models use [wider convolution kernels](bench/baselines/cpu-conv-backward-avx512.md)
for forces and stress automatically. Existing `.tmace` files work unchanged.
The CPU backward pass also reads [identity angular paths](bench/baselines/cpu-direct-harmonics.md)
directly from the spherical harmonics.

On A100, eligible fp32 ASE calls with 1,280–2,048 atoms can replay a
CUDA graph after four calls with the same prepared neighbour list.

CUDA fp32 spline calls with eligible MP-0, MPA-0 and OMAT-0 models can
[reuse a checked neighbour list](docs/guide/compute.md#automatic-neighbour-list-reuse)
for 8–32,768 atoms. A100 and B200 also reuse lists in mixed precision, and
for larger structures passed directly as `compute(atoms)`. Both `compute(atoms)` and `compute([atoms])` keep
their usual output shapes. When the cell changes, CUDA can keep the
atom labels on the device and compute shifts and stress with the new
cell. In small, fixed cells the automatic policy can try 0.8 Å of
padding to avoid frequent searches. After 32 hits a dense list can use
the centre of the observed motion to cut padding to 0.48 Å. On eligible fixed cells it can then discard
pairs using separate displacement bounds for each atom.
On eligible fixed-cell repeats the CUDA binding checks every atom's
motion and submits the force calculation in one call. Results have
independent storage. Use `skin=0` for unrelated inputs.

On dense two-species graphs the CUDA fp32 spline receiver can share
angular work from 64 atoms. The first convolution can also sum radial
basis values by species from 64 atoms at 80–128 stored edges per atom. See the [small graph measurements](bench/baselines/cuda-small-joint.md).

For dense, nearly stationary ASE cells, the CUDA calculator can try a
[shorter neighbour list](docs/guide/compute.md#ase-calculator-lists)
after repeated calls. An explicit numeric skin keeps the original list.

Small periodic CUDA MD batches can [reuse neighbour lists](docs/guide/md.md#collective-motion)
through collective drift or cell rotation without changing the cutoff.

On B200, eligible [sparse-output NVE runs](docs/guide/md.md#sparse-output-nve)
automatically skip unused virials and tune the neighbour-list skin.
The same optimisation applies to eligible [fixed-cell NVT runs](docs/guide/md.md#fixed-cell-nvt)
with Langevin or Bussi, including the default thermostat and logging interval.

## Performance

For moving systems on A100, eligible fp32 calls overlap CUDA graph replacement
with the current evaluation. See [performance](docs/performance.md).

On A100, large single-species fp32 spline calculations with density scaling can
use compensated TF32 linear products. [Configuration](docs/reference/configuration.md)
covers the conditions and the `TM_LIN_TC=0` opt-out.

For repeated ASE evaluations on one NVIDIA GPU, try [`atoms.calc.autotune(atoms)`](docs/guide/interfaces.md#tune-a-cuda-calculator) with an fp32 spline model. It times the original neighbour list used during motion and any shorter list ASE can build for nearly stationary atoms. It screens alternatives in 16 calls, extends close races to as many as 32 calls and confirms a new choice against the default. It skips repeat timings that cannot change the outcome. Ordinary calculations skip the search. For repeated native calls on one small periodic structure, [`model.autotune(atoms)`](docs/guide/compute.md) runs a similar search on eligible A100 and B200 models.

CUDA checks the shared memory available per block before splitting a forward convolution across warps. This also lets wide fp64 layers run on GPUs with smaller shared memory limits.

Repeated loads of MPA-0 fp64 on B200 can reuse checked interval counts
for three-element systems such as BaTiO₃. See [timing guidance](docs/performance.md).

On A100, eligible dense fp32 spline convolutions above 12 atoms per streaming multiprocessor combine four warps’ distance and angular derivatives before updating each edge. This runs independently of ASE calibration.

On one A100-80GB, fp32 MACE-OMAT-0 medium evaluated energy, forces and stress for 40,000 SrTiO₃ atoms at 547,000 atom-steps/s on a prepared graph and 508,000 including neighbour construction. The full call was 2.03× the rate of Symmetrix-XL 0.2.0 through ASE. In a 100-step LAMMPS run, TurboMACE reached 507,000 atom-steps/s, 1.94× the same comparator. These runs date from 30 November to 3 December 2026. See the [benchmark protocols](https://turbomace.readthedocs.io/en/latest/performance.html#typical-speed).

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/throughput.svg" alt="Atom-steps per second on a prepared graph against cell size for TurboMACE and mace-torch with cuEquivariance or OpenEquivariance, in fp32 and fp64" width="100%">

Largest SrTiO3 cell that completes three consecutive energy, force and stress calls on one 80 GB A100. Every bar
uses that test; tiled Symmetrix-XL 0.2.0 is its LAMMPS pair style, which reached 8.86 million atoms in fp32 and 5.46
million in fp64. Its authors report 11.2 million in fp32 under a lighter test (one initial and one timed evaluation),
which we could not reproduce: our run of that test also stopped at 8.86 million.

<img src="https://github.com/SMTG-Bham/TurboMACE/raw/main/docs/_static/paper/capacity.svg" alt="Largest SrTiO3 cell on one 80 GB A100 in fp32 and fp64: TurboMACE tiled 25.74 and 13.05 million atoms, untiled 1.60 and 0.847 million; Symmetrix-XL 0.2.0 tiled 8.86 and 5.46 million, untiled 1.35 and 0.541 million; mace-torch with cuEquivariance 0.0608 and 0.0292 million, with OpenEquivariance 0.0343 and 0.0169 million" width="100%">

[Performance](https://turbomace.readthedocs.io/en/latest/performance.html) describes the benchmark workloads, capacity by precision, CPU comparisons and how to time your own run.

For a single system of at least 2,048 atoms, compatible fp32 and mixed
CUDA convolutions can reduce angular derivatives directly in Cartesian
coordinates. This applies to MPA-0 medium with moving atoms.

Eligible resident CUDA calls can combine position upload with embedding. On short CUDA graphs, force rows can run in parallel with the virial reduction. See [short force reductions](docs/accuracy.md#short-cuda-force-reductions).

For small single-element CUDA graphs, eligible fp32 and mixed models
can combine the first projection with spline interpolation. In fp64,
large angular tables can use shorter records after a stored-value and
derivative check. See [CUDA accuracy](docs/accuracy.md#cuda-angular-spline-storage)
and the [moving-structure benchmarks](bench/baselines/cuda-round44-929.md).

Large multispecies systems on NVIDIA B200 can use compensated TF32 for
one type of shared linear map in mixed precision. See the
[mixed precision checks](docs/accuracy.md#mixed-precision-cuda).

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
