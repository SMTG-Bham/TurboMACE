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
and for the experimental AMD GPU (HIP) build. The [capability matrix](docs/reference/capabilities.md)
shows which workflows each backend supports.

## Quick example

Convert a trusted mace-torch checkpoint once, then load the `.tmace` file. The copper example below
needs a checkpoint trained for copper; see the [quickstart](docs/getting-started/quickstart.md) for a complete workflow:

```bash
turbomace-export mace.model -o model.tmace
```

```python
from ase.build import bulk

import turbomace as tm
from turbomace.ase import TurboMACECalculator
from turbomace.md import NVT, Langevin, MD
from turbomace.relax import Relaxation

model = tm.load("model.tmace", device="cpu")   # or device="cuda", precision="fp32"

atoms = bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3)
res = model.compute(atoms)                     # energy, forces, stress
atoms.calc = TurboMACECalculator(model)        # or as an ASE calculator

structures = [atoms.copy() for _ in range(64)]
for i, s in enumerate(structures):
    s.rattle(0.05, seed=i)
relaxed = Relaxation(model).run(structures, fmax=0.01)             # relaxed in batches
runs = MD(model, ensemble=NVT(Langevin(friction=0.01))).run(structures, temperature=300, steps=1000)
print(relaxed[0].energy, runs[0].log["temperature"][-1])
```

CPU and Metal host-array inference do not require PyTorch. Built-in MD/relaxation and displacement
workflows, CUDA Python calls and resident tensor interfaces do; install the relevant extras from the
[installation guide](docs/getting-started/installation.md).

## Features

| | |
| --- | --- |
| Backends | CPU (OpenMP, fp64 and fp32, AVX2/AVX-512 builds chosen at import), CUDA (fp64, fp32, optional TF32), Metal (fp32); experimental: AMD GPUs through HIP (inference only) |
| Interfaces | Python API, ASE calculator, torch-sim model, PyTorch autograd op, LAMMPS `pair_style turbomace` (CPU, CUDA, KOKKOS; Metal on one MPI rank) |
| Simulation | On CPU, CUDA and Metal: batched relaxation (FIRE, L-BFGS, BFGS, line searches, preconditioned and more; fixed or variable cell), batched MD (NVE, Langevin, Bussi, Nose-Hoover chains, NPT with stochastic cell rescaling, MTK and more), constraints, batched path-integral MD (PILE-L, isotopes, centroid-virial estimators, restartable; optional shared centroid neighbour searches) |
| Sampling and composition | Fixed-composition swaps and hybrid Langevin MD. On CPU and CUDA, sum independent potentials or add fixed-charge Ewald, PME or DSF electrostatics. |
| Vibrations | [Molecular vibrations and periodic phonons](docs/guide/vibrations.md): native batched displacement forces, ASE analysis, bands and DOS, and inputs for ASE thermochemistry |
| Extras | D3(BJ) and D4 dispersion (CUDA on the GPU; CPU, Metal and HIP on the host in float64), long-range electrostatics of polar models (charges, spin, external field), charge and spin conditioned models, multihead models |
| Scale | Batches over several GPUs (`MultiGPU`, CUDA and HIP inference); one structure over many GPUs with domain decomposition (CUDA); 25 million atoms on one 80 GB GPU (MACE-OMAT-0 medium, fp32) |
| Capability matrix | [Which feature works on which backend](docs/reference/capabilities.md) (precisions, radial modes, polar, dispersion, MD/relaxation/PIMD, LAMMPS, torch-sim, MultiGPU, domain decomposition), checked by a test |
| Models | mace-torch `MACE`, `ScaleShiftMACE` and `PolarMACE`, including MACE-MP-0, MACE-OMAT-0, MACE-MPA-0, MACE-OFF23 and MACE-POLAR-1 |

## Status

TurboMACE compares energies, forces and stresses with mace-torch using model-, precision- and
backend-specific criteria. The suite includes trained foundation checkpoints (MACE-MP-0,
MACE-OMAT-0, MACE-OFF23), synthetic architectures, and polar models with long-range electrostatics
(MACE-POLAR-1-S and synthetic `PolarMACE` models). Polar models run on CPU and CUDA, and on Metal
in fp32 with host long-range operations. See [accuracy and validation](docs/accuracy.md) for
measured errors, hardware coverage and known limits; an error measured for one model is not a
guarantee for every calculation.

The AMD HIP backend is experimental: it is qualified on one GPU type (MI210) with synthetic models, runs
inference only (no MD or relaxation), and is not built by default. Its status is in the
[HIP user guide](docs/guide/hip.md) and the [HIP development guide](build_tools/README.md#amd-hip-development).

Optional HIP runtime compilation and graph replay remain experimental. See
[runtime preparation](docs/guide/hip-runtime-preparation.md) for controls and qualification limits.

## Performance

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
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development set-up, tests, benchmarks and rules, and
[CHANGELOG.md](CHANGELOG.md) for changes.
