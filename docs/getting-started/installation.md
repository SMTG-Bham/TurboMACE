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
The base package needs only NumPy and safetensors. Optional extras add the parts that need other
packages:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `export` | torch, mace-torch | `turbomace-export` (converting models) |
| `ase` | ase | the ASE calculator, `compute()` on `ase.Atoms`, `relax`, `md`, `search` |
| `torchsim` | torch, torch-sim-atomistic | the torch-sim model |

```bash
pip install '.[export,ase]'            # convert models and use the Python API
pip install '.[ase,torchsim]'          # run with torch-sim as well
```

The batched drivers (`turbomace.relax`, `turbomace.md`, `turbomace.search`) also need PyTorch, which
the `export` and `torchsim` extras install. Use `pip install -e .` instead of `pip install .` if you
want to edit the Python code.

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
TURBOMACE_CUDA=ON pip install . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90"
python -c "import turbomace._core as c; assert c.has_cuda"
```

`TURBOMACE_CUDA=ON` makes the build fail if CUDA is not found instead of silently skipping it.
`80;90` targets A100 and H100 GPUs; without it, CMake builds for the GPU it can see. The CUDA
backend loads `libnvrtc` and the CUDA driver library when TurboMACE is imported, so both must be
available at run time too.

The first evaluation of a model on a GPU compiles kernels specialised for that model, which takes a
second or two; later calls are fast. See {doc}`../faq`.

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

Pass build options as `-Ccmake.define.<NAME>=<VALUE>`. The first five also accept an environment
variable of the same name, as in `TURBOMACE_CUDA=OFF pip install .`.

| Option | Values | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` (default), `ON`, `OFF` | Build the CUDA backend |
| `TURBOMACE_OPENMP` | `ON` (default), `OFF` | OpenMP threads on the CPU |
| `TURBOMACE_DISPERSION` | `ON` (default), `OFF` | Include D3/D4 dispersion ({doc}`../guide/dispersion`) |
| `TURBOMACE_NATIVE` | `ON`, `OFF` (default) | Compile with `-march=native` (not portable to other machines) |
| `TURBOMACE_GAUDI` | `OFF` (default), `AUTO`, `ON` | Build the Intel Gaudi2 runtime libraries (`TURBOMACE_SYNAPSE_INCLUDE`, `TURBOMACE_SYNAPSE_LIB` locate the SDK) |
| `TURBOMACE_METAL` | `AUTO` (default), `ON`, `OFF` | Build the Metal backend (macOS) |
| `TURBOMACE_LAMMPS_LIB` | `ON` (default), `OFF` | Build the library the LAMMPS plugin links ({doc}`../guide/lammps`) |

On x86-64 Linux the CPU code is built for several instruction sets (baseline, AVX2 and AVX-512),
and the fastest one your CPU supports is chosen at import time, so a portable build is not much
slower than a native one.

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
