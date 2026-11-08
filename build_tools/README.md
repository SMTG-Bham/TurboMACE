# Conda development builds

Run these commands from the repository root on Linux or Apple Silicon macOS. Install
[Miniforge](https://github.com/conda-forge/miniforge) or an existing Conda distribution
first. A C++20 compiler, CMake, Ninja, Python 3.12 and OpenBLAS are supplied by Conda;
no administrator installation is needed on Linux. macOS additionally needs Xcode
Command Line Tools (including its SDK), and uses Apple's Accelerate for BLAS. On macOS the
build also includes the Metal backend (`TURBOMACE_METAL`, on by default), which needs only
the Metal and MetalPerformanceShaders frameworks from the SDK; shaders are compiled at run time.
The pinned PyTorch release does not provide Intel macOS wheels. See the
[Conda SDK requirements](https://docs.conda.io/projects/conda-build/en/stable/resources/compiler-tools.html#macos-sdk)
and [PyTorch platform notice](https://github.com/pytorch/pytorch/issues/114602).

```bash
bash build_tools/create_env.sh       # alternatively: make dev
conda activate "$PWD/.conda/dev"
make test
make bench-smoke
```

The environment is local to `.conda/dev/`, ignored by Git, and the package is
installed editable. Python edits take effect immediately; rebuild C++ changes with
`bash build_tools/build.sh` or `make build`. A custom prefix can be passed to
`create_env.sh`; set `ENV_PREFIX=/absolute/path` for the Make targets. Re-running
the installer reuses an existing Conda environment and reinstalls Python
dependencies and the extension. It does not update an existing Conda solve.
Build directories are keyed by environment prefix and compiler/flag selections
so separate environments cannot reuse cached dependency paths. If you replace
a compiler or toolkit in place, remove its old `build/dev-*` directory before
rebuilding.

The build script also records compiler settings, compiler versions and BLAS/OpenMP
library hashes under `build/provenance/`, keyed by the installed extension's hash.
The benchmark comparator requires this record so unrelated build caches cannot
be mistaken for the active build. If you build with pip directly, select a build
directory explicitly and record it immediately after the installation:

```bash
TURBOMACE_CUDA=OFF python -m pip install --no-build-isolation -e . -Cbuild-dir=build/manual
python build_tools/record_build.py --build-dir build/manual
```

The default is a portable Release CPU build (`TURBOMACE_CUDA=OFF`,
`TURBOMACE_NATIVE=OFF`), even if `nvcc` is on PATH. PyTorch 2.8.0 comes from its
CPU wheel index, and MACE's public model API is pinned to 0.3.16. Build parallelism
defaults to four jobs; set `CMAKE_BUILD_PARALLEL_LEVEL` to change it. CPU benchmark
workers set their own OpenMP and BLAS thread counts before loading numerical
libraries. `make test` uses one thread to avoid oversubscription on small fixtures.

For optional torch-sim integration:

```bash
python -m pip install 'torch-sim-atomistic==0.5.0'
python -m pytest -q tests/interfaces/test_torchsim.py
make snapshot
```

## Reproducing an environment

`environment.yml` and `requirements-dev.txt` are maintainable input specifications,
not exact cross-platform locks. Every setup records the resolved environment under
`build/dev-environment/`. The checked-in `locks/linux-64-cpu/` snapshot records the
validated Linux CPU environment, including the optional torch-sim integration.
Conda explicit files are platform-specific and
contain package URLs with MD5 checksums; pip requirements pin all pip-managed
versions, with the PyTorch CPU/CUDA/ROCm wheel index when needed. They do not pin
pip wheel hashes.
The editable repository itself is excluded: use the commit recorded in your
benchmark report.

To recreate the checked-in snapshot in a **new prefix** on Linux x86-64:

```bash
conda create --yes --prefix "$PWD/.conda/replay" \
  --file build_tools/locks/linux-64-cpu/conda-explicit.txt
conda activate "$PWD/.conda/replay"
python -m pip install -r build_tools/locks/linux-64-cpu/requirements.txt
bash build_tools/build.sh
python -m pip check
```

Record dependency changes with `make snapshot`; commit a reviewed new platform
snapshot deliberately. On other platforms, solve the portable specification and
retain that platform's snapshot alongside benchmark results. Keep both JSON
benchmark reports and dependency snapshots when comparing revisions.

## CUDA development

The CPU setup needs no GPU. A CUDA build additionally needs a working NVIDIA
driver, CUDA development toolkit (including `nvcc`, cuBLAS and NVRTC), and a host
compiler supported by that toolkit. PyTorch wheels include runtime libraries, not
the complete build toolkit. Use a separate environment/build for CUDA and select
the toolkit, host compiler and PyTorch wheel for the target machine; see
[PyTorch's versioned installation commands](https://pytorch.org/get-started/previous-versions/).
For example, after activating an appropriate CUDA environment:

```bash
# Example for a CUDA 12.6 toolkit with a compatible host compiler:
python -m pip install --force-reinstall 'torch==2.8.0' \
  --index-url https://download.pytorch.org/whl/cu126
TURBOMACE_CUDA=ON TURBOMACE_CUDA_ARCH='80;90' bash build_tools/build.sh
python -c 'import turbomace._core as c; assert c.has_cuda'
python -m pytest -q -m cuda tests/backends/cuda/test_cuda.py
python -m bench.suite run --config bench/configs/cuda.json --output bench/results/cuda.json
python build_tools/snapshot.py --output build/cuda-environment
```

`80;90` targets A100/H100; choose your device's compute capability. With no
explicit architecture, CMake uses the visible native GPU. Do not use the default
Conda compiler with an older CUDA toolkit unless NVIDIA lists it as supported.
Set `CXX`/`CUDAHOSTCXX` before the first CUDA build to select a compatible compiler.
Changing compilers requires a fresh build directory. The existing
`scripts/cluster/` scripts remain available for BlueBEAR module installations.

CUDA 13 works the same way (checked with nvcc 13.3, GCC 15.3 and `torch==2.9.1`
from the `cu130` index on an RTX 4080 SUPER). Keep the toolkit's major version
equal to the PyTorch wheel's: both provide `libcudart.so.13`, `libcublas.so.13`
and `libnvrtc.so.13`, and the loader keeps whichever copy loads first, so
importing `torch` first runs TurboMACE on the wheel's libraries and importing
`turbomace` first runs PyTorch on the toolkit's. The CUDA tests give identical
results either way. A virtual environment layered on the CPU Conda environment is
not activated as Conda, so pass the Conda prefix and OpenBLAS headers yourself:

```bash
.conda/dev/bin/python -m venv --system-site-packages .conda/cuda13
.conda/cuda13/bin/python -m pip install 'torch==2.9.1' \
  --index-url https://download.pytorch.org/whl/cu130
CONDA_PREFIX=$PWD/.conda/cuda13 PATH=$PWD/.conda/cuda13/bin:$PWD/.conda/dev/bin:$PATH \
  CMAKE_PREFIX_PATH=$PWD/.conda/dev CXXFLAGS="-I$PWD/.conda/dev/include" \
  CC=gcc-15 CXX=g++-15 CUDAHOSTCXX=g++-15 CUDACXX=/usr/local/cuda-13.3/bin/nvcc \
  TURBOMACE_CUDA=ON TURBOMACE_CUDA_ARCH=89 bash build_tools/build.sh
```

The extension has no run path to PyTorch's bundled CUDA libraries. When the
toolkit's libraries are not on the loader path (a CUDA 12 build in a `cu126`
environment on a machine with CUDA 13 installed, say), `import turbomace` fails
with a missing `libcublas.so.12` unless `torch` is imported first.

Set `TURBOMACE_NATIVE=ON` only for machine-specific experiments and record it with
the results. Avoid comparing portable and native builds as if their flags match.
See [the benchmark guide](../bench/README.md) for cases, scopes and comparisons.

## PLUMED and the path-integral reference environment

`turbomace.pimd.PlumedBias` needs PLUMED's Python binding and a PLUMED kernel library. The tested release is
PLUMED 2.10.2. Do not install conda-forge's `plumed` package into `.conda/dev`: it switches that environment's
OpenBLAS and OpenMP runtime to LLVM's. Build the kernel with the system compiler (libgomp, the runtime
TurboMACE links) and install the binding with `pip --no-deps` instead:

```bash
PYTHON=$PWD/.conda/dev/bin/python bash build_tools/install_plumed.sh   # kernel in .conda/plumed
export PLUMED_KERNEL=$PWD/.conda/plumed/lib/libplumedKernel.so
```

The script downloads `plumed-src-2.10.2.tgz` from the PLUMED GitHub release and checks its SHA-256. It builds
without MPI and installs the 2.10 Python binding (`plumed==2.10.0` on PyPI), which loads the kernel named by
`PLUMED_KERNEL` at run time. Without a kernel the PLUMED tests skip.

i-PI and pymbar are reference oracles only: they are used as black boxes in tests and are never imported by
TurboMACE. Keep them in a venv layered on the development environment:

```bash
.conda/dev/bin/python -m venv --system-site-packages .conda/ref
.conda/ref/bin/pip install ipi pymbar     # tested: ipi 3.3.1, pymbar 4.0.3
.conda/ref/bin/pip install -r docs/requirements.txt pyflakes   # optional: docs build, lint
TM_IPI=$PWD/.conda/ref/bin/i-pi TM_PIMD_MODEL=~/.cache/mace/MACE-OFF23_small.tmace \
    .conda/dev/bin/python -m pytest -q -m slow tests/pimd/test_pimd_ipi.py
```
