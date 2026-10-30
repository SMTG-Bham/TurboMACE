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
python -m pytest -q tests/test_torchsim.py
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
python -m pytest -q -m cuda tests/test_cuda.py
python -m bench.suite run --config bench/configs/cuda.json --output bench/results/cuda.json
python build_tools/snapshot.py --output build/cuda-environment
```

`80;90` targets A100/H100; choose your device's compute capability. With no
explicit architecture, CMake uses the visible native GPU. Do not use the default
Conda compiler with an older CUDA toolkit unless NVIDIA lists it as supported.
Set `CXX`/`CUDAHOSTCXX` before the first CUDA build to select a compatible compiler.
Changing compilers requires a fresh build directory. The existing
`scripts/cluster/` scripts remain available for BlueBEAR module installations.

Set `TURBOMACE_NATIVE=ON` only for machine-specific experiments and record it with
the results. Avoid comparing portable and native builds as if their flags match.
See [the benchmark guide](../bench/README.md) for cases, scopes and comparisons.
