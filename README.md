<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SMTG-Bham/TurboMACE/main/docs/_static/logo/turbomace-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/SMTG-Bham/TurboMACE/main/docs/_static/logo/turbomace.svg">
    <img src="https://raw.githubusercontent.com/SMTG-Bham/TurboMACE/main/docs/_static/logo/turbomace.svg" alt="TurboMACE logo" width="640">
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

Single-structure energy, forces and stress on one A100-SXM4-80GB, MACE-OMAT-0 medium on SrTiO3, every code in a
row run in the same job (median of three rounds; the LAMMPS row is from the set's 3 December rerun;
`bench/baselines/compete-sx020-a100-2026-12/` in
[TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store), #369). Atom-steps/s is atoms times
evaluations per second; "GPU neighbour list" is `compute(atoms)` with the list built every call. Scopes and
fidelity notes are in [typical speed](docs/performance.md#typical-speed).

| Precision | System | TurboMACE (atom-steps/s) | Compared with |
| --- | --- | --- | --- |
| fp32 | 40,000 atoms | 548k on a prepared graph, 508k with the GPU neighbour list | 2.0x Symmetrix-XL 0.2.0 (ASE), 6.0x mace-torch + cuEquivariance 0.13 |
| fp32 | 40,000 and 975,560 atoms in LAMMPS | 507k and 518k | 1.9x and 2.0x Symmetrix-XL 0.2.0 (same `lmp`), 5.1x and 4.5x mace-million (ML-IAP) |
| fp64 | 40,000 atoms | 265k with the GPU neighbour list (275k on a prepared graph) | 2.1x Symmetrix-XL 0.2.0 (ASE; its fp64 forces are 4e-5 eV/A from mace-torch fp64) |
| fp32 and fp64 | 1080 atoms | 275k and 191k with the GPU neighbour list (358k and 216k on a prepared graph) | 2.1x and 2.2x Symmetrix-XL 0.2.0 (ASE), 24x and 14x mace-torch + cuEquivariance 0.13 |

<!-- benchmarks:start -->
Batched drivers on one A100-80GB, MACE-OMAT-0 medium, rattled MgO supercells (fp64 / fp32). The first data column is seconds per structure (relaxation: FIRE to 0.02 eV/Å with the cell; MD: per 1000 Langevin steps); the others are how many times longer each tool takes. Single runs on a shared cluster: indicative. Full tables, plots and method: `docs/performance.md` (generated by `python -m bench.report`).

| Atoms | turbomace.relax (s) | torch-sim + TurboMACE | torch-sim + mace-torch | ASE + mace-torch |
|---|---|---|---|---|
| 8 | 0.0043 / 0.0032 | 24× / 48× | 38× / 41× | 431× / 536× |
| 512 | 0.976 / 0.668 | 3.1× / 6.9× | 27× / 28× | 51× / 66× |
| 1728 | 5.41 / 3.65 | 2.9× / 4.5× | 30× / 30× | 40× / 48× |

| Atoms | turbomace.md (s) | torch-sim + TurboMACE | torch-sim + mace-torch | ASE + TurboMACE | ASE + mace-torch |
|---|---|---|---|---|---|
| 8 | 0.0515 / 0.033 | 4.3× / 9.8× | 32× / 33× | 147× / 224× | 1191× / 1809× |
| 512 | 3.36 / 2.13 | 2.4× / 4.9× | 29× / 32× | 3.5× / 5.2× | 43× / 52× |
| 13824 | 91.3 / 57.0 | 1.8× / 3.2× | fails / fails | 1.4× / 1.7× | fails / fails |

CPU engine on one socket, 16 threads, default module, MACE-OMAT-0 medium on SrTiO3, energy, forces and stress on a prebuilt graph (main `30d33575`, 2026-11-15, three interleaved rounds on an exclusive node per CPU type):

| Atoms | Ice Lake (ms, fp64 / fp32) | Sapphire Rapids (ms, fp64 / fp32) | Emerald Rapids (ms, fp64 / fp32) |
|---|---|---|---|
| 135 | 9.03 / 5.99 | 9.20 / 5.37 | 8.33 / 5.15 |
| 320 | 20.0 / 11.7 | 19.2 / 11.8 | 17.5 / 10.8 |
| 1080 | 64.6 / 37.8 | 61.9 / 36.9 | 55.1 / 33.3 |
| 10985 | 664 / 378 | 643 / 352 | 567 / 311 |
<!-- benchmarks:end -->

See [performance](docs/performance.md) for the full tables, the comparison with other codes on the CPU and for
choosing settings.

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
