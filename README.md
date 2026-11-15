# TurboMACE

HIP host-array topology upload reuse (#218) passes MI210 correctness, direct-copy and strict124 regression checks; minimal reversed-order warmed graph/ASE confirmation also passes. Nonnegative graph versions retain the existing immutable-topology contract; geometry and requested outputs remain synchronous per call. Observed graph/ASE medians in both orders and their scope limitations are recorded in the [report](bench/baselines/hip-host-uploads-2026-11/REPORT.md).

`turbomace.torch_op.energy` uses resident ROCm inference for first-order position gradients;
weighted batched energies are supported. Model weights, cell/charge gradients and higher derivatives
remain unsupported. See [autograd and resident tensors](docs/guide/compute.md).

HIP independent-batch inference can use `MultiGPU.load(..., devices=["hip:0", "hip:1"])` (#246; qualified on MI210). Matched trained fp64 spline batches scale 1.800x/2.066x on two MI210 GPUs; see the [MI210 multi-GPU report](bench/baselines/hip-multigpu-2026-11/REPORT.md). HIP MD and relaxation remain unsupported.

HIP cold spline preparation serializes batched host MLP evaluations when the resolved BLAS provider is dynamic LibSci, covering concurrent engines and host OpenMP workers. Cached-table GPU calls remain parallel.

HIP on MI210 supports explicit `engine.tile_rows`, `keep_tiles` and `lazy_tile_lists` (#214/#228/#230); automatic receiver tiling stays disabled. See [compute options](docs/guide/compute.md).

On MI210 (#215), explicit `Dispersion(...)` on a HIP host-array model adds existing float64 host D3(BJ)/D4 after HIP result readback. MACE remains on HIP; dispersion is host work, not resident GPU dispersion. See [dispersion](docs/guide/dispersion.md).

Fast, standalone inference for [MACE](https://github.com/ACEsuit/mace) interatomic potentials. A C++ engine
evaluates energies, forces and stresses of MACE models on CPUs, NVIDIA GPUs (CUDA) and Apple GPUs (Metal),
without mace-torch at run time. You use it from Python, ASE, torch-sim, PyTorch or LAMMPS, and it comes with
batched relaxation, molecular dynamics and global search that run many structures at once on one or many
GPUs.

CUDA graph replay respects each schedule's host-synchronization requirements; see
[replay eligibility and notices](docs/reference/configuration.md#warnings-and-fallbacks).
CUDA graphs prepared from neighbour counts can switch between tiled and graph-sized geometry without
rebuilding their topology; see [prepared counts-only graphs](docs/guide/compute.md#cuda-counts-only-prepared-graphs).

## Install

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
pip install ".[ase,export]"      # builds the C++ engine; CUDA if nvcc is found, Metal on macOS
```

See the [installation guide](docs/getting-started/installation.md) for CUDA, Metal, Conda and cluster builds.

Experimental AMD HIP host-array inference passed synthetic-model qualification on ARCHER2's MI210 (`gfx90a`);
Radeon/wave32 execution remains unqualified. The [MI210 host-workflow comparison](bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes the same-device 3% timing gate for its 124 recorded cases.
[Trained-model checks](archive/reports/hip-foundation-2026-11.md) pass the selected OFF23-small cases;
MP-0/OMAT spline and fp32 accuracy findings remain open under the existing limits.
HIP host batches accept `max_atoms` and retry smaller batches after native allocation failures;
energies, forces, stresses and per-atom energies retain input order.
Host-batched [Vibrations and Phonons](docs/guide/vibrations.md) also support HIP; their synthetic MI210
qualification covers both precisions and radial modes. HIP MD and relaxation remain unavailable.
HIP spline preparation uses the C++ host compiler's OpenMP runtime, including GNU builds;
`OMP_NUM_THREADS` controls its host thread count when OpenMP is enabled. The
[MI210 table-preparation report](bench/baselines/hip-host-tables-2026-11/REPORT.md) passes a fresh
124-case 3% warm gate and records cold setup gains with an explicit host-memory tradeoff.
HIP also supports opt-in interaction-layer checkpointing. The
[MI210 qualification](bench/baselines/hip-checkpoint-2026-11/REPORT.md) records its replay cost,
arena versus total-owned memory savings and calibrated typed-OOM recovery limits; defaults stay off.
An experimental resident ROCm tensor API, caller streams, reusable outputs and prepared/image geometry
are qualified on MI210 behind extension capability gates (#207/#217/#234/#233).
See the [compute guide](docs/guide/compute.md). The [integrated MI210 report](bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md) records scope, costs and limits; warm cached untiled calls can enqueue asynchronously, while topology setup may block.
See the [HIP development guide](build_tools/README.md#amd-hip-development) for build and validation status.
The [controlled MI210 baseline](bench/baselines/hip-mi210-controlled-2026-11/REPORT.md) records 124 cases
and 12 per-op profiles for subsequent regression comparisons.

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
| Backends | CPU (OpenMP, fp64 and fp32, AVX2/AVX-512 builds chosen at import), CUDA (fp64, fp32, optional TF32), Metal (fp32) |
| Interfaces | Python API, ASE calculator, torch-sim model, PyTorch autograd op, LAMMPS `pair_style turbomace` (CUDA, KOKKOS) |
| Simulation | Batched relaxation (FIRE, L-BFGS, BFGS, line searches, preconditioned and more; fixed or variable cell), batched MD (NVE, Langevin, Bussi, Nose-Hoover chains, NPT with stochastic cell rescaling, MTK and more), basin and minima hopping, constraints, batched path-integral MD (PILE-L, isotopes, centroid-virial estimators, restartable; optional shared centroid neighbour searches) |
| Vibrations | [Molecular vibrations and periodic phonons](docs/guide/vibrations.md): native batched displacement forces, ASE analysis, bands and DOS, and inputs for ASE thermochemistry |
| Extras | D3(BJ) and D4 dispersion, long-range electrostatics of polar models (charges, spin, external field), charge and spin conditioned models, multihead models |
| Scale | Batches over several GPUs (`MultiGPU`); one structure over many GPUs with domain decomposition; 25 million atoms on one 80 GB GPU (MACE-OMAT-0 medium, fp32) |
| Models | mace-torch `MACE`, `ScaleShiftMACE` and `PolarMACE`, including MACE-MP-0, MACE-OMAT-0, MACE-MPA-0, MACE-OFF23 and MACE-POLAR-1 |

## Status

TurboMACE is tested against mace-torch as the reference: in float64 it agrees to about 1e-10 eV/atom and
3e-7 eV/Å (exact radial mode: rounding level), in float32 to about 1e-7 eV/atom and 3e-6 eV/Å. Trained
foundation models (MACE-MP-0, MACE-OMAT-0, MACE-OFF23) and synthetic models of every supported architecture
are covered on CPU and CUDA; Metal is validated on synthetic models. Polar models with long-range
electrostatics (MACE-POLAR-1-S and synthetic `PolarMACE` models) agree with mace-torch at rounding level in
float64 with the exact radial MLP, on the CPU and CUDA. See
[accuracy and validation](docs/accuracy.md) for the details and known limits.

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

CPU engine on one Ice Lake 8360Y socket, 16 threads, default module, MACE-OMAT-0 medium on SrTiO3, energy, forces and stress on a prebuilt graph (fp64 / fp32; main `30d33575`, 2026-11-15, three interleaved rounds on an exclusive node):

| Atoms | ms per call | atom-steps/s |
|---|---|---|
| 135 | 8.98 / 5.99 | 15k / 22.5k |
| 320 | 20.0 / 11.7 | 16k / 27.4k |
| 1080 | 64.4 / 37.7 | 16.8k / 28.7k |
| 10985 | 664 / 378 | 16.5k / 29k |
<!-- benchmarks:end -->

Other codes on the CPU were last timed on 4 November 2026, before the CPU roadmap (#281), on an Ice Lake node with
16 threads in ASE scope (`bench/baselines/plan-2026-11/REPORT-CPU2.md`; two runs at once, one per socket): TurboMACE
was then 1.06-1.22 times as fast as Symmetrix-XL 0.1.1 above about 300 atoms, 0.77-0.98 times at 5-200 atoms, and 63
(fp64) to 77 (fp32) times as fast as mace-torch at 1000-10000 atoms. Those runs were not repeated on present main.
See [performance](docs/performance.md) for the full tables and for choosing settings.

## Documentation

The documentation is in [`docs/`](docs/index.md): getting started, a user guide for every task, accuracy and
performance, the API reference and an FAQ. Build it locally with:

```bash
pip install -r docs/requirements.txt
make -C docs html            # docs/_build/html/index.html
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development set-up, tests, benchmarks and rules, and
[CHANGELOG.md](CHANGELOG.md) for changes.
The [CPU planner regression report](bench/baselines/cpu-nl-gate-2026-11/REPORT.md)
records the NonLinear determinism fix and its four-case performance gate.
