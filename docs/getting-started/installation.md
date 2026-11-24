# Installation

TurboMACE is installed from source with pip. Use an isolated Python environment and choose the
backend for the machine where you will run calculations. A `.tmace` model can be exported on a
different machine; exporting needs mace-torch, but loading an existing program does not.

## Requirements

- Python 3.10 or newer, with development headers.
- A C++20 compiler and CMake 3.24 or newer. pip installs the Python build tools
  (scikit-build-core and nanobind) in an isolated build environment.
- BLAS development libraries and CBLAS headers on Linux, normally OpenBLAS; macOS uses Accelerate.
- OpenMP for multithreaded CPU execution. A build without OpenMP runs the CPU engine on one thread.

The supported development recipes below target Linux and Apple Silicon macOS. On Windows, use a
Linux environment such as WSL for these recipes; there is no documented native Windows build.
The shell examples use Bash. If you need compilers and BLAS installed into the environment for you,
start with the [Conda development environment](#conda-development-environment).

## With pip

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
python -m pip install .
```

This builds the CPU backend, the CUDA backend if `nvcc` is found, and the Metal backend on macOS.
The base package needs only NumPy 2.0 or newer and safetensors. Optional extras add the parts that need other
packages:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `export` | torch, mace-torch | `turbomace-export` (converting models) |
| `ase` | ase | the ASE calculator, `compute()` on `ase.Atoms`, and structure/analysis tools |
| `torchsim` | torch, torch-sim-atomistic | the torch-sim model |
| `symmetry` | moyopy | optional space-group identification and result labels |
| `test` | pytest, ase, vesin, torch, mace-torch | repository tests and the synthetic benchmark fixtures |

```bash
python -m pip install '.[export,ase]'   # export, ASE, relaxation and MD
python -m pip install '.[ase,torchsim]' # add the torch-sim interface
```

The simulation drivers (`Relaxation`, `MD` and `pimd`) and the displacement workflows
(`Vibrations`, `Phonons`) need both ASE and PyTorch. The `ase` extra alone does not install PyTorch;
use `export,ase` above, or install a suitable PyTorch build separately. On a cluster, retain the
module-provided PyTorch instead of replacing it with a pip wheel.

Use `python -m pip install -e .` for an editable installation. Python edits then take effect
immediately; C++ edits still require a rebuild. To force a CPU build even when CUDA is installed:

```bash
TURBOMACE_CUDA=OFF python -m pip install '.[export,ase]'
```

On macOS this still includes Metal. Add `-Ccmake.define.TURBOMACE_METAL=OFF` if you also want to omit it.

Check what was built:

```bash
python -c "import turbomace, turbomace._core as c; print(turbomace.__version__, 'CUDA:', c.has_cuda, 'Metal:', c.has_metal)"
```

## NVIDIA GPUs (CUDA)

The CUDA backend is built when `nvcc` is on your `PATH`. You need the full CUDA toolkit (`nvcc`,
cuBLAS and NVRTC) and a host compiler it supports; the runtime libraries that come with PyTorch
wheels are not enough to build. CUDA 12 and 13 both work. Use the same major version as your
PyTorch build, because both provide libraries with the same names.

```bash
TURBOMACE_CUDA=ON python -m pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90"
python -c "import turbomace._core as c; assert c.has_cuda"
```

`TURBOMACE_CUDA=ON` makes the build fail if CUDA is not found instead of silently skipping it.
`80;90` targets A100 and H100 GPUs; without it, CMake builds for the GPU it can see. The CUDA
backend loads `libnvrtc` and the CUDA driver library when TurboMACE is imported, so both must be
available at run time too.

The first CUDA evaluation can build spline tables and compile specialised kernels. Startup cost
depends on the model, host thread count and kernel cache; warm up before measuring throughput.
See {doc}`../performance` and {doc}`../faq`.

## AMD GPUs (experimental HIP)

`TURBOMACE_HIP=ON` builds an experimental, separate `turbomace._hip` extension on Linux with an AMD
HIP-Clang toolchain, hipBLAS and hipCUB. Set explicit `CMAKE_HIP_ARCHITECTURES` values; the build does not choose
a GPU target automatically. The default is `OFF`, and ordinary builds do not discover or link ROCm.

The engine supports host-array and ROCm tensor inference in fp64/fp32, with exact or spline radial
evaluation. MI210 (`gfx90a`, wave64) has scoped numerical and performance qualification;
Radeon/wave32 remains unqualified. Batched MD, relaxation and distributed execution are not enabled
on HIP. Consult {doc}`../guide/hip` for supported workflows and validation limits.

Use the [HIP development recipe](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md#amd-hip-development)
to build and verify the extension. Resident tensors additionally need a compatible ROCm PyTorch
installation; host-array inference does not. `device="hip"` or `"hip:N"` raises an error if the
extension is absent or cannot load. Native Windows HIP builds are unsupported.

## Apple GPUs (Metal)

On macOS the default build includes the Metal backend. It needs only the Xcode Command Line Tools
(the Metal and MetalPerformanceShaders frameworks); shaders are compiled the first time a model is
used. Metal runs in single precision only:

```python
import turbomace as tm

model = tm.load("model.tmace", device="metal", precision="fp32")
```

## Build options

Pass build options as `-Ccmake.define.<NAME>=<VALUE>`. `TURBOMACE_CUDA`, `TURBOMACE_HIP`,
`TURBOMACE_OPENMP`, `TURBOMACE_NATIVE` and `TURBOMACE_DISPERSION` also accept an environment
variable of the same name, as in `TURBOMACE_CUDA=OFF python -m pip install .`.

| Option | Values | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` (default), `ON`, `OFF` | Build the CUDA backend |
| `TURBOMACE_HIP` | `OFF` (default), `ON` | Experimental Linux AMD inference; needs explicit gfx targets and ROCm; MI210 synthetic numerics and scoped host-workflow timing qualified; wave32 unqualified |
| `TURBOMACE_OPENMP` | `ON` (default), `OFF` | OpenMP threads on the CPU and for HIP host spline preparation |
| `TURBOMACE_DISPERSION` | `ON` (default), `OFF` | Include D3/D4 dispersion ({doc}`../guide/dispersion`) |
| `TURBOMACE_NATIVE` | `ON`, `OFF` (default) | Compile with `-march=native` (`-mcpu=native` on arm64); machine-specific and not portable; Apple Clang already targets the M1 by default |
| `TURBOMACE_METAL` | `AUTO` (default), `ON`, `OFF` | Build the Metal backend (macOS) |
| `TURBOMACE_PROFILE_CONV` | `OFF` (default), `ON` | Diagnostic CPU convolution substage timings; adds overhead, so exclude these builds from performance gates |
| `TURBOMACE_ISA_VARIANTS` | `AUTO` (default), `ON`, `OFF` | Build additional x86-64 CPU modules when the compiler supports them |
| `TURBOMACE_LAMMPS_LIB` | `ON` (default), `OFF` | Build the LAMMPS support library on non-macOS platforms; the plugin is a separate build ({doc}`../guide/lammps`) |
| `TURBOMACE_LAMMPS_MARCH` | CPU architecture, or empty (default) | Optional `-march` target for the LAMMPS library's CPU engine |

On x86-64 Linux, portable builds can include baseline, AVX2 and AVX-512 modules. The best supported
module is selected at import time; `TURBOMACE_NATIVE=ON` disables automatic variant builds.
See {doc}`../reference/configuration` for runtime settings such as `TM_ISA`, and
{doc}`../performance` for measurements of the modules on specific CPUs.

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

See the [development build guide](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md)
for exact environment snapshots, rebuilds, CUDA/HIP recipes and benchmark build provenance.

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
