# Installation

TurboMACE is installed from source with pip. The build compiles a C++ extension (scikit-build-core
and nanobind), so you need Python 3.10 or newer, a C++20 compiler, CMake and a BLAS library
(OpenBLAS on Linux; Accelerate on macOS). Install into a virtual environment or a Conda environment.

## With pip

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
pip install .
```

This builds the CPU backend, the CUDA backend if `nvcc` is found, and the Metal backend on macOS.
The base package needs only NumPy (2.0 or newer) and safetensors. Optional extras add the parts that need other
packages:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `export` | torch, mace-torch | `turbomace-export` (converting models) |
| `ase` | ase | the ASE calculator, `compute()` on `ase.Atoms`, `relax`, `md` |
| `torchsim` | torch, torch-sim-atomistic | the torch-sim model |

```bash
pip install '.[export,ase]'            # convert models and use the Python API
pip install '.[ase,torchsim]'          # run with torch-sim as well
```

The batched drivers (`turbomace.relax`, `turbomace.md`) also need PyTorch, which
the `export` and `torchsim` extras install. Use `pip install -e .` instead of `pip install .` if you
want to edit the Python code.

Check what was built and that it works (#556):

```bash
turbomace version          # version, source commit, build options: reads the files, does not import the extension
turbomace doctor           # backends, devices, BLAS and OpenMP, NVRTC cache, and a parity smoke test per backend
turbomace doctor --json    # the same as JSON, for a bug report
```

`turbomace version` prints the commit the extension was built from, whether the tracked files had uncommitted changes
at configure time (`with uncommitted changes`; an edit made after the last CMake configure is not seen), and the build
options (CUDA toolkit and architectures, Metal, HIP, OpenMP, dispersion, the CPU modules, the BLAS it was built
against). It works when `import turbomace` fails, and warns when the extension files disagree with each other or with
the Python sources (a stale build). In an editable install it reads both package directories, the source tree and
the compiled files. `turbomace doctor` also loads the extension, in a subprocess per backend, and
evaluates a small bundled model on each: the CPU in float64 against a stored mace-torch result, and the other backends
and precisions against the CPU float64 result. With HIP installed, the report includes the native runtime
version and every visible AMD device's logical index, name and gfx architecture. Doctor tests `hip:0` in
fp64 and fp32. An accelerator build with no visible device reports a warning. A broken HIP runtime,
failed Metal or HIP device enumeration, or a failed smoke test on a visible device gives exit status 1.
`--no-smoke` still probes the installed runtimes and devices. The wheel installation test runs
`turbomace doctor --require-smoke` so that missing bundled test data fails the build. Both evaluations
of the bundled model must return a finite energy per structure and three finite force components per atom.
`turbomace bench engine --device auto` selects Metal when a device is visible and the requested precision is fp32.
`turbomace bench engine MODEL.tmace` times the engine on a SrTiO3
supercell with a model you give it (`--cells 4` is 320 atoms; use MACE-OMAT-0 medium for numbers comparable with
{doc}`../performance`); it downloads nothing. Add `--reference MODEL.model` to compare the timed outputs with
the corresponding trusted local mace-torch checkpoint (requires the `export` and `ase` extras). The reference
runs once on the CPU in fp64 with the same structure and model head. For a multihead file, `--head NAME`
selects the head for both evaluators. The JSON report records the timed head. The benchmark checks the
dimensions and finiteness of its final energy, forces and virial before reporting. The report gives the absolute energy error
per atom, maximum force and stress component errors, and the limits for the timed precision. A failed parity
check exits with status 1. Add `--check` to `--reference` to make the comparison opt-in: when mace-torch, torch
or ASE cannot be imported, the benchmark prints why the check was skipped (`parity_skipped` in the JSON report) and
exits with status 0 instead of stopping with an error. Without `--reference` and `--check` the output is unchanged.
Use `--json` for machine-readable results.

The older one-liner still works:

```bash
python -c "import turbomace, turbomace._core as c; print(turbomace.__version__, 'CUDA:', c.has_cuda, 'Metal:', c.has_metal)"
```

## NVIDIA GPUs (CUDA)

The CUDA backend is built when `nvcc` is on your `PATH`. You need the full CUDA toolkit (`nvcc`,
cuBLAS and NVRTC) and a host compiler it supports; the runtime libraries that come with PyTorch
wheels are not enough to build. CUDA 12 and 13 both work. Use the same major version as your
PyTorch build, because both provide libraries with the same names.

```bash
TURBOMACE_CUDA=ON pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90"
python -c "import turbomace._core as c; assert c.has_cuda"
```

A CUDA wheel is one wheel for all supported GPUs: cubins for sm_80, 86, 89 and 90 plus compute_90 PTX
(`CMAKE_CUDA_ARCHITECTURES="80-real;86-real;89-real;90"`). GPUs older than sm_80 are not supported:
V100 (sm_70) and T4 (sm_75) will not run.

`TURBOMACE_CUDA=ON` makes the build fail if CUDA is not found instead of silently skipping it.
`80;90` targets A100 and H100 GPUs; without it, CMake builds for the GPU it can see. The CUDA
backend loads the CUDA driver library when TurboMACE is imported, so it must be available at run time
too. `libnvrtc`, which compiles the model-specialised kernels, is loaded when the first one is compiled
(a copy PyTorch already loaded is reused); without it the engine runs its generic kernels, several times
slower, and says so once (`TM_NVRTC_LIBRARY` in {doc}`../reference/configuration`).

The first evaluation of a model on a GPU compiles kernels specialised for that model, which takes a
second or two; later calls are fast. See {doc}`../faq`.

## AMD GPUs (development only)

`TURBOMACE_HIP=ON` builds an experimental, separate `turbomace._hip` extension on Linux with an AMD
HIP-Clang toolchain, hipBLAS and hipCUB. Set explicit `CMAKE_HIP_ARCHITECTURES` values; the build does not choose
a GPU target automatically. After installation, `turbomace version --json` reads the HIP compiler, HIP package
version and compiled gfx targets from the installed binaries, including on machines with no AMD device. The default is `OFF`, and ordinary builds do not discover or link ROCm.

The experimental engine implements generic host-array inference in fp64/fp32 with spline/exact radial
evaluation. Its synthetic-model numerical suite passed on ARCHER2 MI210 (`gfx90a`, wave64, ROCm 6.3.4)
on 11 November 2026. Controlled MI210 host-workflow/table comparisons pass their scoped 3% gates; Radeon/wave32 remains unqualified. `device="hip"` or `"hip:N"`
raises `RuntimeError` if the extension is absent or cannot load. Native Windows HIP builds are unsupported.
See [the development recipe](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md#amd-hip-development). A successful host test
or build is not AMD numerical or performance validation.

## Apple GPUs (Metal)

On macOS the default build includes the Metal backend. It needs only the Xcode Command Line Tools
(the Metal and MetalPerformanceShaders frameworks); shaders are compiled the first time a model is
used. Metal runs in single precision only:

```python
import turbomace as tm

model = tm.load("model.tmace", device="metal", precision="fp32")
```

## Intel Gaudi2 (in development)

On a machine with the Habana driver and SDK (`libSynapse.so`, the headers in `/usr/include/habanalabs/`)
and `tpc-clang` (package `habanalabs-tools`), build the Gaudi2 runtime libraries with the package:

```bash
TURBOMACE_GAUDI=ON pip install .
```

They are installed in `turbomace/gaudi/lib`. The model's TPC kernels are compiled with `tpc-clang` when a
model is loaded and cached (`~/.cache/turbomace/gaudi`, or `TM_GAUDI_KCACHE` / `TM_GAUDI_RCACHE`). See
{doc}`../guide/gaudi`.

## Build options

Pass build options as `-Ccmake.define.<NAME>=<VALUE>`. `TURBOMACE_CUDA`, `TURBOMACE_HIP`,
`TURBOMACE_GAUDI`, `TURBOMACE_OPENMP`, `TURBOMACE_NATIVE` and `TURBOMACE_DISPERSION` also accept an environment
variable of the same name, as in `TURBOMACE_CUDA=OFF pip install .`.

| Option | Values | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` (default), `ON`, `OFF` | Build the CUDA backend |
| `TURBOMACE_HIP` | `OFF` (default), `ON` | Experimental Linux AMD inference; needs explicit gfx targets and ROCm; MI210 synthetic numerics and scoped host-workflow timing qualified; wave32 unqualified |
| `TURBOMACE_OPENMP` | `ON` (default), `OFF` | OpenMP threads on the CPU and for HIP host spline preparation |
| `TURBOMACE_DISPERSION` | `ON` (default), `OFF` | Include D3/D4 dispersion ({doc}`../guide/dispersion`) |
| `TURBOMACE_NATIVE` | `ON`, `OFF` (default) | Compile with `-march=native`, `-mcpu=native` on arm64 (not portable to other machines; no effect with Apple Clang on an M1, which Apple Clang targets by default) |
| `TURBOMACE_GAUDI` | `OFF` (default), `AUTO`, `ON` | Build the Intel Gaudi2 runtime libraries (`TURBOMACE_SYNAPSE_INCLUDE`, `TURBOMACE_SYNAPSE_LIB` locate the SDK) |
| `TURBOMACE_METAL` | `AUTO` (default), `ON`, `OFF` | Build the Metal backend (macOS) |
| `TURBOMACE_LAMMPS_LIB` | `ON` (default), `OFF` | Build the library the LAMMPS plugin links ({doc}`../guide/lammps`) |

On x86-64 Linux the CPU code is built for several instruction sets (baseline, AVX2 and AVX-512),
and the best one your CPU supports is chosen at import time; {doc}`../performance` gives the time of each module
on the Xeons measured.

## Conda development environment

For development on Linux or Apple Silicon, a script creates a repository-local Conda environment
(`.conda/dev`) with Python, compilers, OpenBLAS, a CPU build of PyTorch and a tested mace-torch, and
installs TurboMACE into it in editable mode:

```bash
bash build_tools/create_env.sh        # or: make dev
conda activate "$PWD/.conda/dev"
make test                             # CPU tests
make build                            # rebuild after changing C++ code
```

See `build_tools/README.md` in the repository for the details and for CUDA development builds.

## HPC clusters

On a cluster, PyTorch, CUDA and BLAS usually come from the module system rather than pip. The
repository has scripts for the University of Birmingham's BlueBEAR cluster that you can adapt:

```bash
source scripts/cluster/env.sh         # load the modules
bash scripts/cluster/build.sh         # build CPU + CUDA into .venv-cluster
```

{doc}`../guide/hpc` covers building and running under Slurm.

## Next steps

Convert a model and run your first calculation in the {doc}`quickstart`.
