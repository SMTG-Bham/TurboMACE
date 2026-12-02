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
| Backends | CPU (OpenMP, fp64 and fp32, AVX2/AVX-512 builds chosen at import), CUDA (fp64, fp32, optional TF32), Metal (fp32); experimental: AMD GPUs through HIP (inference only), Intel Gaudi2 (fp32, in development: `device="hpu"`, see the [Gaudi2 guide](docs/guide/gaudi.md)) |
| Interfaces | Python API, ASE calculator, torch-sim model, PyTorch autograd op, LAMMPS `pair_style turbomace` (CPU, CUDA, KOKKOS; Metal on one MPI rank) |
| Simulation | On CPU, CUDA and Metal (relaxation and MD also on Gaudi2): batched relaxation (FIRE, L-BFGS, BFGS, line searches, preconditioned and more; fixed or variable cell), batched MD (NVE, Langevin, Bussi, Nose-Hoover chains, NPT with stochastic cell rescaling, MTK and more), constraints, batched path-integral MD (PILE-L or PILE-G, Trotter or economised (Eco) springs, isotropic constant pressure (CPU-tested), fixed atoms and centre of mass, isotopes, centroid-virial estimators, restartable; optional shared centroid neighbour searches) |
| Sampling and composition | Fixed-composition swaps and hybrid Langevin MD. Scan shared or site-specific fractions and compute their energy derivatives with the native CPU or CUDA engine, or on CPU with the [alchemical reference](docs/guide/compute.md#scan-continuous-composition-on-the-cpu). On CPU and CUDA, sum independent potentials or add fixed-charge Ewald, PME or DSF electrostatics. |
| Vibrations | [Molecular vibrations and periodic phonons](docs/guide/vibrations.md): native batched displacement forces, ASE analysis, bands and DOS, and inputs for ASE thermochemistry |
| Extras | D3(BJ) and D4 dispersion (CUDA on the GPU, Gaudi2 D3(BJ) on the card; CPU, Metal, HIP and Gaudi2 D4 on the host in float64), long-range electrostatics of polar models (charges, spin, external field), charge and spin conditioned models, multihead models |
| Scale | Batches over several GPUs (`MultiGPU`, CUDA and HIP inference) or Gaudi2 cards (`turbomace.gaudi.MultiHPU`); one structure over many GPUs with domain decomposition (CUDA; Gaudi2 cards in development); 25 million atoms on one 80 GB GPU (MACE-OMAT-0 medium, fp32) |
| Nuclear quantum methods | [PIMD guide](docs/guide/pimd.md), [crystal free energies](docs/guide/crystal-free-energy.md) and [issue-by-issue qualification](docs/development/pimd-handover-wip.md) |
| Capability matrix | [Which feature works on which backend](docs/reference/capabilities.md) (precisions, radial modes, polar, dispersion, MD/relaxation/PIMD, LAMMPS, torch-sim, MultiGPU, domain decomposition), checked by a test |
| Models | mace-torch `MACE`, `ScaleShiftMACE` and `PolarMACE`, including MACE-MP-0, MACE-OMAT-0, MACE-MPA-0, MACE-OFF23 and MACE-POLAR-1 |

## Status

TurboMACE is tested against mace-torch as the reference: in float64 it agrees to about 1e-10 eV/atom and
3e-7 eV/Å (exact radial mode: rounding level), in float32 to about 1e-7 eV/atom and 3e-6 eV/Å. Trained
foundation models (MACE-MP-0, MACE-OMAT-0, MACE-OFF23) and synthetic models of every supported architecture
are covered on CPU and CUDA; Metal is validated on synthetic models. Polar models with long-range
electrostatics (MACE-POLAR-1-S and synthetic `PolarMACE` models) agree with mace-torch at rounding level in
float64 with the exact radial MLP, on the CPU and CUDA, and run on Metal in fp32. See
[accuracy and validation](docs/accuracy.md) for the details and known limits.

The AMD HIP backend is experimental: it is qualified on one GPU type (MI210) with synthetic models, runs
inference only (no MD or relaxation), and is not built by default. Its status is in the
[FAQ](docs/faq.md) and the [HIP development guide](build_tools/README.md#amd-hip-development).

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
make -C docs html            # docs/_build/html/index.html
```

## Provenance and citation

TurboMACE is an independent implementation. Its operators, kernels and drivers were written from the MACE and
e3nn papers, the method papers cited in the code and the public mace-torch and e3nn model APIs, which the
exporter calls. mace-torch is the numerical oracle in the tests. No code was read or copied from symmetrix,
torch-sim internals, cuEquivariance or openEquivariance; those projects were used only as black boxes for
comparison. The rules are in [CONTRIBUTING.md](CONTRIBUTING.md) (section 2). The D3/D4 dispersion code was
migrated from Vanderfast and keeps its own licences ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

TurboMACE is MIT licensed ([LICENSE](LICENSE)). To cite it, use [CITATION.cff](CITATION.cff), and cite the MACE
papers for the models you run.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development set-up, tests, benchmarks and rules, and
[CHANGELOG.md](CHANGELOG.md) for changes.

Experimental HIP runtime compilation and graph replay are opt-in development features; generic execution remains the default. Local compilation and failure tests do not qualify GPU accuracy or speed. See [runtime preparation](docs/guide/hip-runtime-preparation.md).
