# TurboMACE

Fast, standalone inference for [MACE](https://github.com/ACEsuit/mace) interatomic potentials. The C++ engine runs on CPU, CUDA or Metal, and you call it from Python directly, through ASE, or as a torch-sim model.

```bash
pip install -e .                                  # builds C++, CUDA if nvcc is found, Metal on macOS
turbomace-export mace.model -o model.tmace        # needs torch + mace-torch, once
```

```python
import turbomace as tm
from turbomace.ase import TurboMACECalculator
from turbomace.torchsim import TorchSimModel     # needs the torchsim extra

model = tm.load("model.tmace", device="cpu")      # or "cuda", or "metal" (Apple GPU, needs precision="fp32")
res = model.compute(atoms, node_energy=True)      # atoms is an ase.Atoms or list of them
model32 = tm.load("model.tmace", device="cuda", precision="fp32")  # float32 features, float64 API (CPU too)
calc = TurboMACECalculator(model)                # ASE
ts_model = TorchSimModel(model)                  # torch-sim

from turbomace.relax import relax                 # batched relaxation, no torch-sim needed
from turbomace.relax import LBFGS, ExpCell, NoCell
from turbomace.md import md, NVE, NVT, NPT, Langevin, Bussi, CRescale   # batched NVE / NVT / NpT dynamics
# also Berendsen, Andersen (thermostats) and BerendsenBarostat (equilibration)
from turbomace.md import Melchionna, MelchionnaThermostat           # Melchionna NpT (deterministic, shape-varying cell)
structures = [atoms_a, atoms_b, atoms_c]          # any number of ase.Atoms, run together on the device
relaxed = relax(structures, model, optimizer=LBFGS(), cell=ExpCell(), fmax=0.01)   # relaxed[0].atoms, .energy
runs = md(structures, model, ensemble=NVT(Langevin(friction=0.01)), temperature=300, timestep=1.0, steps=10_000)
one = relax(atoms, model)                         # a single ase.Atoms gives a single result
```

Optional D3(BJ) and D4 corrections are compiled into the CUDA backend from the
migrated native Vanderfast implementation; no separate package or checkout is
required. Configure the correction once and use the same Python, ASE or torch-sim
interfaces:

```python
model = tm.load("model.tmace", device="cuda",
                dispersion=tm.Dispersion(model="d3", method="pbe", atm=False))
# D4: tm.Dispersion(model="d4", method="pbe", atm=True)
```

See the [dispersion guide](docs/workflow/dispersion.md) for parameters, charge and
periodicity conventions, resident tensor inputs and current synchronization limits.

See `CONTRIBUTING.md` for the speed-first and clean-room rules, and `archive/PERF_NOTES-2026-10.md` for the profiling notes and what was tried up to November 2026.

`node_energy=True` returns atomic energies in input atom order, including for
ragged batches. ASE exposes these through `atoms.get_potential_energies()`.
Charge/spin features are validated before embedding, and changes to their
effective values invalidate ASE's cached results.

Atomic numbers, including `elements=` at load time, must be integers in `[0, 118]`
supported by the model. In `relax` and `md`, batch limits must be positive integers
or `None`; invalid controls raise before starting a simulation.

The torch-sim adapter and the ASE calculator reuse a neighbour list built out to
`r_max + skin` while no pair can have entered the cutoff, including under a changing
cell: the rule is `2u + eps (r_max + skin) < skin` with `u` the displacement relative to
the affinely deformed reference positions and `eps` the strain since the last build.
A change of the atoms, numbers, system assignment or periodic flags rebuilds; `skin=0`
rebuilds every call. Skin values must be finite and nonnegative. The torch autograd wrapper supports
first-order position derivatives and rejects `create_graph=True` and higher
derivatives explicitly.

## Options

Everything you can switch, and where. Defaults are in bold.

**When loading a model:** `tm.load(path, ...)`

| Option | Values | Effect |
|---|---|---|
| `device` | **`"cpu"`**, `"cuda"`, `"cuda:N"`, `"metal"` | Backend. Metal requires a macOS build, `precision="fp32"` and `radial="spline"`. |
| `precision` | **`"fp64"`**, `"fp32"` | Feature and activation precision. Spline coefficients use the same precision. CPU/CUDA geometry and outputs stay float64; Metal host-array geometry and outputs are float64, while resident MPS tensors are float32. |
| `radial` | **`"spline"`**, `"exact"` | Spline tables, or the exact radial MLP (CPU and CUDA; Metal supports only `"spline"`). |
| `spline_tol` | float, **`1e-7`** | Sampled spline error target relative to the column maximum. Smaller generally means larger tables; see accuracy notices below. |
| `elements` | list of atomic numbers, **none** | Prepare for these elements in advance. The spline tables are always built for the elements that are in the structure, so this does not make them smaller or the steps faster; it only avoids rebuilding them when a new element appears later. A list longer than the structure needs adds pair-tables and can exceed the memory budget (see below). |
| `dispersion` | **none**, `tm.Dispersion(...)` | Add native D3(BJ) or D4 energy, forces, strain derivative and atomic energies on CUDA and CPU models (not Metal). See the [dispersion guide](docs/workflow/dispersion.md). |

**Per call:** `model.compute(atoms, ...)`, and the graph-level `compute_graph` / `compute_torch`

| Option | Effect |
|---|---|
| `forces=True/False` | Skip forces to make the call cheaper. |
| `stress=True/False` (`virial=` in `compute_graph` and `compute_torch`) | Skip the stress. |
| `node_energy=True/False` | Also return atomic energies, in input atom order. |
| `max_atoms` (`compute` only) | Atoms per engine call on a CUDA model; the default is chosen from the free GPU memory, as in `relax`. Larger batches are split into consecutive chunks, and a chunk that runs out of memory is retried at half the size. Ignored on the CPU and Metal, and for calls under 128 atoms (which keep the host neighbour list). |
| `check_geometry=True/False` (`compute_torch` only) | CUDA defaults to asynchronous evaluation with trusted geometry. `True` synchronizes and raises recoverable geometry errors. CPU/Metal always check geometry; `compute_graph` also checks on CUDA. |

**Adapters**

| Adapter | Options |
|---|---|
| `TurboMACECalculator(model, radial=, spline_tol=, skin=, neighbor_backend=)` | `radial`, `spline_tol`: as above, applied when `model` is a path (CPU, fp64); with an already loaded model a conflicting value raises `ValueError`. `skin` (**0.5** Å; `0` rebuilds the list every call) enables the neighbour-list reuse above; `neighbor_backend` is `"native"`, `"vesin"` or `"cuda"` (the GPU cell list); the default is `"cuda"` for a CUDA model and `"native"` otherwise. When the cell is periodic in all directions the stress is computed with the forces in one engine call (so a barostat's `get_stress()` does not trigger a second evaluation). |
| `TorchSimModel(model, ...)` | `skin` (**0.5** Å; `0` rebuilds the neighbour list every call), `compute_forces`, `compute_stress`, `radial`, `spline_tol`, `dtype`, `neighbor_list_fn` (a custom neighbour-list function; the default is the GPU cell list on CUDA models and torch-sim's list on the CPU). |
| `turbomace.relax.relax(structures, model, ...)` | Batched relaxation without torch-sim: `optimizer` (an object: **`LBFGS()`**, `FIRE()`, `FIRE2()`, `FIRE2(abc=True)`, `BFGS()`, `CellAwareBFGS()`, the line searches, `ConjugateGradient()`, `MDMin()`, `RFO()`, `TrustRegionQuasiNewton()`, `GPMin()`, the preconditioned ones, each with its parameters), `cell` (**`ExpCell()`**: variable cell, `pressure` in eV/Å^3, `mask`, `hydrostatic_strain`, `constant_volume`; `NoCell()` = positions only), `fmax` (**0.01**), `steps` (**1500**), `skin`, `max_atoms`, `max_systems`, `batching` (**`"auto"`**, `"batched"`, `"serial"`), `refill` (**`"auto"`**, `"eager"`, a live fraction). See `docs/workflow/relax.md`. |
| `turbomace.md.md(structures, model, ...)` | Batched molecular dynamics without torch-sim: `ensemble` (an object: **`NVT(Langevin(friction=0.01))`**, `NVE()`, `NVT(Bussi(tau=100))`, `NVT(Berendsen(tau=100))`, `NVT(Andersen(collision_frequency=0.01))` (1/fs), `NPT(thermostat, CRescale(pressure=0, compressibility=0.45, tau=1000, anisotropic=False))`, `NPT(thermostat, BerendsenBarostat(pressure=0, compressibility=0.45, tau=1000, mode="isotropic"))` (`mode` `"isotropic"`, `"orthorhombic"` or `"anisotropic"`; weak coupling, for equilibration only); GPa, 1/GPa, fs), `temperature` (**300** K, one or per structure), `timestep` (**1.0** fs), `steps` (**1000**), `seed`, `fix_com` (**True**), `skin`, `max_atoms`, `max_systems`, `log_interval` (**10**), `trajectory_interval`, `callback`. See `docs/workflow/md.md`. |

**Engine:** `model.engine.set_options(spline, tol, mem_budget, rmin=0.4)` also sets the spline memory budget (default per device: 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 2 GiB on CPU, 512 MiB on Metal; `turbomace.load(..., spline_mem_budget=bytes)` sets it). Past it the CPU and CUDA fall back to the exact radial MLP (much slower on the CPU, about 2x on CUDA, where it also keeps the radial weights of every edge, 15 KB per edge in fp32 for MACE-OMAT-0 medium, which caps the system size) and emit a `turbomace.TurboMACEWarning`, and Metal raises an error. Element-pair tables (Agnesi or Soft distance transforms, NonLinear blocks) grow with the number of present element pairs; on the CPU and CUDA each pair table has its own grid, which keeps MACE-OMAT-0 medium with 8 elements at 2045 MiB in fp64 (1022 MiB fp32), just inside the CPU default.
**Engine:** `model.engine.set_options(spline, tol, mem_budget, rmin=0.4)` also sets the spline memory budget (default per device: 1/16 of GPU memory between 512 MiB and 4 GiB on CUDA, 2 GiB on CPU, 512 MiB on Metal; `turbomace.load(..., spline_mem_budget=bytes)` sets it). Past it the CPU and CUDA fall back to the exact radial MLP (about 1.6x slower on the CPU and 2x on CUDA for MACE-OMAT-0 medium; both keep the radial weights and dW/dr of every edge, 15 KB per edge in fp32 for MACE-OMAT-0 medium, which caps the system size on CUDA; on the CPU, past `TM_REX_MB` the MLP is evaluated per edge, about 25x slower) and emit a `turbomace.TurboMACEWarning`, and Metal raises an error.

**Warnings:** slower fallbacks (spline tables over budget on the CPU, generic instead of NVRTC-specialised CUDA or model-specialised Metal kernels, a forced `TM_ISA` that cannot be honoured) and unmet sampled spline-accuracy targets emit a `turbomace.TurboMACEWarning` once per distinct message per model. Accuracy notices mean the tables remain in use despite missing the requested target; the messages are in `model.notices`. Turn them into errors with `warnings.simplefilter("error", turbomace.TurboMACEWarning)`.

**Environment variables:** see [Environment variables](#environment-variables) below. `OMP_NUM_THREADS` sets the CPU thread count.

**Build time** (set with `-Ccmake.define.<NAME>=<VALUE>`; `TURBOMACE_CUDA`, `TURBOMACE_DISPERSION`, `TURBOMACE_OPENMP` and `TURBOMACE_NATIVE` also accept environment variables, e.g. `TURBOMACE_CUDA=OFF pip install -e .`):

| Option | Values | Effect |
|---|---|---|
| `TURBOMACE_CUDA` | **`AUTO`**, `ON`, `OFF` | Build the CUDA backend (`AUTO` builds it when `nvcc` is found). |
| `TURBOMACE_DISPERSION` | **`ON`**, `OFF` | Include the integrated native D3/D4 component (host part with every backend, CUDA part with CUDA). No correction is applied unless requested at model load. |
| `TURBOMACE_METAL` | **`AUTO`**, `ON`, `OFF` | Build the Metal backend (`AUTO` builds it on macOS). |
| `TURBOMACE_OPENMP` | **`ON`**, `OFF` | OpenMP threading on the CPU backend. |
| `TURBOMACE_NATIVE` | `ON`, **`OFF`** | Compile with `-march=native`, for local builds only. |
| `TURBOMACE_ISA_VARIANTS` | **`AUTO`**, `ON`, `OFF` | Also build the CPU engine as `_core_v3` (AVX2+FMA) and `_core_v4` (AVX-512) and pick the best at import (`AUTO`: x86-64 non-native builds off macOS). Each is a full extra module. |

## Documentation

The user guide, configuration reference, HPC notes and API reference are in `docs/` (Sphinx, MyST Markdown, pydata-sphinx-theme). The build does not need the compiled extension:

```bash
pip install -r docs/requirements.txt
make -C docs html          # output in docs/_build/html
```

`.readthedocs.yaml` configures the Read the Docs build (warnings are errors).

## Local development with Conda

```bash
bash build_tools/create_env.sh
conda activate "$PWD/.conda/dev"
make test
make bench-smoke
```

This creates a repository-local CPU environment and builds an editable install.
See [build_tools/README.md](build_tools/README.md) for dependency snapshots,
rebuilding, optional torch-sim, and CUDA setup. The
[benchmark suite](bench/README.md) provides deterministic workloads, machine-readable
results, accuracy checks, and revision-to-revision regression comparisons.

## Status

| Area | State |
|---|---|
| Exporter + torch reference executor | 24 architecture variants match mace-torch to ~1e-15 |
| CPU engine (OpenMP + BLAS/Accelerate/OpenBLAS) | Exact mode within 1e-10 eV/atom of mace-torch. Spline mode ~1e-8 eV/atom, ~2e-6 eV/Å. Tested on macOS (Accelerate) and Linux (OpenBLAS + gcc) |
| CUDA engine, fp64 | Compiled with nvcc 12.6 and tested on an A100, and with nvcc 13.3 on an RTX 4080 SUPER: matches the CPU engine to 1e-11 (scaled with output magnitude) and mace-torch within the spline tolerances; deterministic run to run |
| CPU instruction sets (x86-64) | The wheel carries the CPU engine for baseline x86-64, AVX2+FMA and AVX-512 and imports the best one the CPU can run (`TM_ISA` overrides). The baseline is 1.4–1.7× slower than the others, which are within 2–9% of a `-march=native` build |
| CPU engine, fp32 (`precision="fp32"`) | Float32 features, activations, gradients and spline coefficients, with `sgemm`; geometry, ZBL and final energy/force/virial accumulation stay float64. Same tolerances as CUDA fp32 against mace-torch on the tested variants. Built as a second copy of the CPU engine (`turbomace::f32`) |
| CUDA engine, fp32 (`precision="fp32"`) | Float32 features, activations and gradients with cuBLAS Sgemm; geometry and outputs stay float64. Within ~2e-5 eV/atom, ~2e-4 eV/Å of mace-torch on the tested variants |
| ASE calculator, torch-sim model (Verlet skin, batching, autobatchers), torch autograd op, native cell-list neighbour list | Done and tested (torch-sim also on GPU) |
| Batched relaxation (`turbomace.relax`: FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, BFGS, CellAwareBFGS, line searches, conjugate gradients, RFO, trust-region quasi-Newton, GPMin, preconditioned L-BFGS and FIRE; fixed or variable cell; constraints; in-flight refill) | Reaches ASE's and torch-sim's minima in tests (Lennard-Jones, synthetic MACE, MACE-MP-0 against ASE + mace-torch); on an A100 2.7-48x faster than torch-sim driving TurboMACE and about 28x faster than torch-sim with mace-torch (see Performance) |
| Batched MD (`turbomace.md`: velocity Verlet NVE, Langevin BAOAB and Bussi NVT; fixed cell) | NVE matches ASE's `VelocityVerlet` step for step (CPU, CUDA, MACE-OMAT-0); Langevin and Bussi sample the canonical kinetic-energy distribution (CPU tests); NVT averages agree with torch-sim and ASE. On an A100 it is 2–10× faster than torch-sim with the same engine and about 30× faster than torch-sim with mace-torch (see Performance). No NPT yet |
| Charge/spin `embedding_specs`, AttResidual block | Done on CPU and CUDA |
| Metal engine, fp32 (`device="metal"`) | Apple GPUs: model-specialised conv and symmetric-contraction kernels compiled at run time, zero-copy torch `mps` tensors, torch-sim on `mps`, the torch op. Within 2e-5 eV/atom, 2e-4 eV/Å of mace-torch on eleven synthetic variants; deterministic. Synthetic models only so far |
| Geometry and energy precision | CPU/Metal evaluations and checked CUDA paths reject undefined geometry; default CUDA tensor calls stay asynchronous. CPU/CUDA final energies and Metal host-array energies preserve double offsets even with fp32 features; resident MPS outputs remain float32. |
| Several GPUs | `turbomace.MultiGPU`: batches of independent structures split across GPUs (`compute`, `relax`, `md`), 1.9-2.0x on two A100s. `turbomace.dd`: one large system over a 3D grid of GPUs with per-layer exchange of ghost features (NCCL, neighbours only), distributed atoms and MD with migration, for billions of atoms on hundreds of GPUs (tested on two: 31.1M atoms on two A100s); `turbomace.domain` is the simpler slab version |
| Large systems on CUDA | Lifetime-planned buffers, automatic receiver tiling, GPU graph build and engine-owned graphs: MACE-OMAT-0 medium (fp32) runs 12.3M atoms of SrTiO3 on one A100 80 GB (about 375k untiled). Tiled runs are deterministic and agree with untiled ones to rounding; see the compute guide (Large systems) |
| LAMMPS (`pair_style turbomace` and `turbomace/kk`, a plugin) | CUDA, one GPU per rank; native `.tmace` reader (no Python at run time); per-layer ghost-feature exchange (images on the GPU, other ranks by MPI); a KOKKOS device-resident variant. Matches `turbomace.compute` to rounding on 1, 2 and 4 ranks and through MD with rebuilds and migration; 1.7-1.9x the speed of pair_symmetrix and 13x its largest system on A100s (see the LAMMPS guide). No CPU/Metal yet |

Run `pytest -m "not cuda and not slow"` for CPU validation and
`pytest tests/test_cuda.py tests/test_torchsim.py` on a GPU node for CUDA and
adapter validation. Run atomic-energy capture/replay checks in a fresh process:
`TM_GRAPH=1 pytest tests/test_cuda.py -k atomic_energy_output_modes`.
The [28 October follow-up](docs/workflow/validation-2026-10-28.md) passed **885 tests
with 88 skips** in the CUDA environment and **651 with 322 skips** on each CPU ISA
variant (base, v3, v4). GPU-environment skips are Metal/MPS and one optional
`alchemiops` comparison. All 23 CPU and 17 CUDA benchmark cases passed execution
and accuracy checks; the 3% timing gate flagged 8 CPU and 4 CUDA cases on this
shared host. The report records the measurements and remaining qualification.
The earlier 27 October run of 445 tests predates these features and fixes.
`CLAUDE.md` tracks the remaining research and implementation backlog.

## Performance

CPU, MACE-MP-medium, fp64, M1 Max (10 threads), energy + forces + stress:

| Atoms | 64 | 216 | 512 | 1000 |
|---|---|---|---|---|
| Speedup vs mace-torch | 20× | 28× | 30× | 33× |

GPU, MACE-OMAT-0 medium, SrTiO3 supercells, A100-40GB, energy + forces + stress, in atom-steps/s. The reference is the `symmetrix bench` serial figure at the same precision, used as a black box (symmetrix-xl 0.1.1). "torch-sim" is the Verlet-skin MD path; "batched" runs 8 systems per call.

| Atoms | Precision | symmetrix serial | TurboMACE serial (torch-sim) | TurboMACE batched ×8 (torch-sim) |
|---|---|---|---|---|
| 320 | fp64 | 39.6k | 97.0k (2.5×) | 167.1k (4.2×) |
| 320 | fp32 | 54.9k | 115.2k (2.1×) | 240.4k (4.4×) |
| 1080 | fp64 | 59.1k | 148.3k (2.5×) | 178.3k (3.0×) |
| 1080 | fp32 | 107.3k | 202.7k (1.9×) | 280.4k (2.6×) |

CPU, MACE-OMAT-0 medium, SrTiO3 supercells, one Ice Lake node (Xeon 8360Y, OpenMP threads pinned to cores), energy + forces + stress, graph-only (neighbour list excluded; the reference is `symmetrix bench` with its 0.5 Å skin, used as a black box, symmetrix-xl 0.1.1, `capacity` profile, run on the same node). TurboMACE is a `-march=native` build (the AVX2/AVX-512 modules are within 2–9% of it). Median ms per step:

| Threads | Atoms | symmetrix fp64 | TurboMACE fp64 | symmetrix fp32 | TurboMACE fp32 |
|---|---|---|---|---|---|
| 1 | 40 | 80.9 | 48.9 (1.65×) | 55.4 | 31.5 (1.76×) |
| 1 | 320 | 471.5 | 396.6 (1.19×) | 263.6 | 238.1 (1.11×) |
| 4 | 320 | 155.7 | 112.1 (1.39×) | 92.8 | 65.4 (1.42×) |
| 4 | 1080 | 461.0 | 364.3 (1.27×) | 243.5 | 215.7 (1.13×) |
| 16 | 40 | 32.1 | 23.6 (1.36×) | 30.2 | 14.4 (2.10×) |
| 16 | 320 | 60.5 | 45.4 (1.33×) | 45.1 | 26.9 (1.68×) |
| 16 | 1080 | 141.4 | 111.2 (1.27×) | 84.5 | 66.7 (1.27×) |

The per-pair spline grids (#23, `TM_PAIR_GRID`) are a memory and load-time win; the speed gain is at most about 3% (CPU fp32 OMAT-0 1080 atoms 73.3 -> 70.8 ms) and absent on CUDA and on CPU fp64 (independent re-measurement, `archive/PERF_NOTES-2026-10.md`). TurboMACE's fp32 engine is 1.9× faster than its own fp64 one. mace-torch (fp64, same node) takes 1026 ms (1 thread, 40 atoms), 8811 ms (1 thread, 320 atoms), 310 ms (16 threads, 40 atoms) and 2040 ms (16 threads, 320 atoms). One node and one model: treat the ratios as indicative.

Setup (first call: load, spline tables, one energy + forces + stress call; 16 Ice Lake cores, A100): MACE-OMAT-0 medium on 320-atom SrTiO3 takes about 0.53 s on the CPU in fp64 (7.4 s before the November 2026 table-build work) and 3.8 s on CUDA in fp32 (13.4 s; most of the rest is NVRTC specialisation); MACE-OFF23 small/medium on water about 0.10 s / 0.16 s on the CPU. `radial="exact"` skips the tables: its first CPU call is about 0.13 s, at about 1.6x the per-call cost of the tables.

These come from a single GPU model and one test system; treat them as indicative. The bare engine call is another 5-10% faster than the torch-sim path (see `archive/PERF_NOTES-2026-10.md`). `bench/` has the benchmark scripts.

How it gets there on CUDA: each convolution layer and the symmetric contraction are specialised at load time with NVRTC (paths, Clebsch-Gordan entries and component indices become compile-time constants, so accumulators live in registers). Models whose contraction is very large fall back to the generic kernels automatically; the Att block's materialised weights have their own specialised kernels. Attention models (#23): the first attention block's radial MLP depends only on r and the two species, so it is exported as an element-pair spline radial; later blocks run a lean per-edge MLP whose output GEMM writes the convolution weights directly. On a production-sized synthetic attention model (128x0e+128x1o, 1080-atom SrTiO3, A100) a step takes 15.9 ms in fp64 and 12.6 ms in fp32, 1.9x faster than before, with 2.7x less device memory; on 16 Ice Lake cores (625 atoms) 2.5x faster (see `archive/PERF_NOTES-2026-10.md`).

### Batched relaxation and MD (`turbomace.relax`, `turbomace.md`)

<!-- benchmarks:start -->
Batched drivers on one A100-80GB, MACE-OMAT-0 medium, rattled MgO supercells (fp64 / fp32). The first data column is seconds per structure (relaxation: FIRE to 0.02 eV/Å with the cell; MD: per 1000 Langevin steps); the others are how many times longer each tool takes. Single runs on a shared cluster: indicative. Full tables, plots and method: `docs/workflow/performance.md` (generated by `python -m bench.report`).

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
<!-- benchmarks:end -->

### Apple GPU (Metal)

CPU engine for reference, M1 Max, 128-channel synthetic model (`128x0e+128x1o`, l_max 3), ASE calculator, energy + forces + stress, fp32: the Metal backend does 68k atom-steps/s at 512 atoms and 84k at 1728 atoms (7.5 and 20.5 ms/step), against 15.5k and 17.4k for the CPU fp32 engine and 12.9-13.9k and 13.8k for symmetrix-xl 0.1.1 at its best CPU configuration (8 threads; symmetrix has no Metal backend). mace-torch (fp64, CPU) manages about 0.3k and 0.2k. These are from a laptop with other software running (single runs vary by up to 2x), with synthetic weights. `python -m bench.compare_serial` and `python -m bench.compare_batched` reproduce the comparisons with your own model, and `bench/baselines/m1max-metal.json` is the recorded 20-case baseline.

## Building and running on a GPU

On Apple Silicon `pip install -e .` also builds the Metal backend; it needs only the Command Line Tools (shaders are compiled when a model is first used): `tm.load(path, device="metal", precision="fp32")`.

`pip install -e .` builds the CUDA backend when `nvcc` is found. The CUDA build links `libnvrtc` and the CUDA driver library, so they must be available at runtime. On BlueBEAR, `scripts/cluster/env.sh` loads the right modules, `scripts/cluster/build.sh` builds in a venv on top of BEAR's PyTorch, and `test.slurm` / `bench.slurm` run the tests and benchmarks.

## Environment variables

| Variable | Effect |
|---|---|
| `TM_PROFILE=1` | Per-op timings on the CPU engine and CUDA-event timings per op on the GPU engine (and per-stage times of CPU-model dispersion); on for any value except empty or `0`, on both backends |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (use the generic CUDA kernels) or the model-specialised Metal kernels |
| `TM_JIT_WM=0` | CUDA: keep the generic convolution kernels for materialised weights (attention blocks, exact radial MLP) while the spline-weight convolutions stay specialised (A/B) |
| `TM_ATT_MLP=0` | CPU and CUDA: the original attention edge MLP (an [E, K] pre-activation, its copy and [E, K] gradients) instead of the lean one whose output GEMM writes the conv weights directly (A/B; the lean path is 1.4-1.5x faster on attention models and needs 3-4x less workspace) |
| `TM_ATT_OVW=0` | CPU and CUDA: zero the attention conv weights' gradient and add into it, instead of letting the conv's receiver pass write it (A/B; identical results) |
| `TM_ATT_PAIR=0` | Exporter: keep the per-edge `edge_mlp` op for the first attention block instead of exporting its radial MLP (a function of r and the two species there) as an element-pair spline radial (A/B; set when calling `export_model`) |
| `TM_REX=0` | CPU, exact radial MLP: evaluate the MLP per edge inside each consumer (the old path) instead of materialising the weights and dW/dr of every edge once per call with batched GEMMs (A/B) |
| `TM_REX_MB=n` | CPU, exact radial MLP: largest materialised weights + dW/dr per radial operation in MB (default a quarter of the physical memory); above it the per-edge path is used |
| `TM_REX_DIRECT=0` | CUDA, exact radial MLP: the previous layer kernels (last layer through the scratch and `k_rex_out`, per-group basis input) instead of the last GEMM writing straight into the weights (A/B) |
| `TM_TABLE_BATCH=0` | Spline table build (CPU and CUDA hosts): evaluate the radial MLP one distance at a time instead of in batched GEMMs (A/B) |
| `TM_TABLE_LEVEL=0` | Spline table build: search the intervals per segment with one task per segment walking its powers of two (A/B) instead of one task per (segment, element pair) at each power; same tables |
| `TM_TABLE_PAR=0` | Spline table build: zero the host table on one thread before the fill, and on CUDA interleave the device layout serially into a host vector (A/B); default: the fill tasks first-touch the table and the CUDA interleave runs in parallel into the device-typed buffer; same tables |
| `TM_TABLE_SIMD=0` | Spline table build: measure the stored-table error column by column instead of in one vectorised pass per sample point (A/B); same tables and error |
| `TM_TIMING=1` | Metal: a line per call with host, encode, GPU and post-processing times and a dispatch census |
| `TM_FASTMATH=0`, `TM_FUSE=1`, `TM_GPU_FORCES=1`, `TM_RECV_J=n` | Metal tuning switches (strict-rounding shaders, fused conv backward, float32 GPU forces on the array path, receiver chunk count); defaults are the fastest measured. See `docs/workflow/configuration.md` |
| `TM_SYMCON_DFS=0` | CPU and CUDA: per-block symmetric contraction kernels instead of the depth-first walk (A/B; the walk is 4.5x faster on CUDA for correlation 4, neutral for correlation 2-3, and on the CPU 5-8% faster for correlation 3 and 13-37% for correlation 4). |
| `TM_SYMCON_CHUNK=n` | CPU: channels per chunk of the depth-first symmetric contraction (default 32; 4, 8, 16, 32 or 64). With `TM_SYMCON_DFS=0`, `0` selects the whole-row kernels (default) and `n>0` chunked per-block kernels (A/B). |
| `TM_SYMCON_JIT_MAX=n` | CUDA: largest symmetric contraction (walk monomials plus coefficient entries, default 20000) compiled with NVRTC; larger ones use the generic depth-first kernels with a notice. `TM_SYMCON_JIT_PART=n` (default 2000) splits the NVRTC code into parts compiled in parallel. |
| `TM_GRAPH=0/1` | Force CUDA graph replay off/on (default: automatic for systems under 256 atoms) |
| `TM_GRAPH_UPDATE=0` | CUDA: re-instantiate the captured graph after each neighbour-list rebuild instead of updating it in place (`cudaGraphExecUpdate`, about 0.15 ms saved per rebuild; A/B) |
| `TM_PLAN=0` | CUDA and CPU: give every node value its own buffers instead of sharing one arena by lifetime (A/B and debugging; uses about 2.6x more device memory on CUDA, about 3x more value memory on the CPU). Also disables `model.engine.checkpointing` (recompute layer internals in the backward pass: about 1.3x less memory, about 8% slower) and tiling |
| `TM_OVERWRITE=0` | CPU: zero every gradient and accumulate, instead of letting each gradient's first writer overwrite it (A/B; about 1% slower) |
| `TM_CONV_FUSE=0/1` | Conv sender pass (dE/dH) formed in the receiver pass through each edge's reverse edge, when the neighbour list is symmetric and the radial weights do not depend on the edge direction. CPU: on by default (`0` disables). CUDA: off by default (it was not faster), `1` turns it on (A/B) |
| `TM_CONV_CHUNK=n` | CPU: nodes per OpenMP dynamic-schedule chunk in the conv loops (default 4; A/B) |
| `TM_NODE_DIV=0/1` | Density-normalised blocks (MPA-0 style): `0` the previous `node_div`/`edge_sum` kernels (CPU and CUDA); `1` (CUDA) the vectorised kernels without the fused `edge_sum`. Default: vectorised `node_div` with `edge_sum` fused into it on untiled CUDA plans (A/B) |
| `TM_PAIR_GRID=0` | CPU and CUDA: element-pair spline tables (Agnesi/Soft transforms, NonLinear pair inputs) on one grid shared by all pairs instead of a grid per pair (A/B; per-pair grids are 1.7-3.8x smaller, e.g. MACE-OMAT-0 medium on SrTiO3 1742 -> 464 MB in fp64, and build 2-4x faster) |
| `TM_PAIR_DEDUP=0` | CPU, CUDA and Metal: one spline table per unordered element pair even when two pairs have the same covalent-radius sum (Agnesi/Soft transforms; by default such pairs, e.g. O-Zr and O-Hf, share one bit-identical table; A/B) |
| `TM_GRID_STEPS=0`, `TM_PAIR_SEGS=n` | CPU and CUDA per-pair grids: only power-of-two interval counts per segment (A/B); segments per pair grid (default 128; 32 is the shared grid's count) |
| `TM_ZBL_SKIP=0` | CPU and CUDA: evaluate the ZBL repulsion of every edge in full instead of returning before the exponentials beyond the sum of covalent radii (A/B; bit-identical results) |
| `TM_NL_FUSE=0` | CPU and CUDA: keep the NonLinear interaction block's `node_div`, `add` and `gate` as three ops instead of the fused `nl_gate` (A/B; read when a model is loaded) |
| `TM_DEVICE_GRAPH_EDGES=n` | CUDA: build the internal graph on the GPU from `n` edges up (default 262144; `1` forces it, for testing) |
| `TM_EMB_SYSTEM=0` | Joint embedding (charge/spin): evaluate per-atom rows on every call instead of one cached row per system that the CPU/CUDA engine gathers to the atoms (A/B) |
| `TM_INPUT_GRAPH=0` | CUDA: no graph replay for models with a node input (the joint embedding), as before #23 (A/B); by default the input is staged like the positions |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy |
| `TM_ISA=base\|v3\|v4` | Force the CPU instruction-set module: `base` (portable x86-64), `v3` (AVX2+FMA), `v4` (AVX-512). Default: the newest one the CPU supports; an unsupported or missing choice falls back to `base` |
| `OMP_NUM_THREADS` | Number of CPU threads |
| `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Needed to load some mace-torch checkpoints with torch 2.6 or later (the tests and the export CLI set it) |

Note: mace-torch's Chebyshev radial basis has no autograd, so its forces omit the radial term. TurboMACE's forces are the true derivative, checked against finite differences.
