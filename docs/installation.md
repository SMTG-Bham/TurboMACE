# Installation

TurboMACE requires Python 3.10 or newer and a C++ compiler with CMake; the build uses scikit-build-core and nanobind. Create an isolated environment before installing it.

## Development installation

Clone the repository, activate your environment, and install the package in editable mode:

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
pip install -e .
```

This builds the C++ backend, the CUDA backend when `nvcc` is found, and the Metal backend on macOS. The runtime dependencies are NumPy and safetensors. Optional extras add the front ends:

```bash
pip install -e '.[export]'      # torch and mace-torch: needed by turbomace-export
pip install -e '.[ase]'         # ase: the ASE calculator
pip install -e '.[torchsim]'    # torch and torch-sim-atomistic: the torch-sim model
pip install -e '.[test]'        # everything the test suite needs
```

The base installation can read and write `.tmace` files without installing PyTorch or the export extra.

## Build options

Set build options with `-Ccmake.define.<NAME>=<VALUE>`. `TURBOMACE_CUDA`, `TURBOMACE_DISPERSION`, `TURBOMACE_OPENMP` and `TURBOMACE_NATIVE` also accept environment variables of the same name:

| Variable | Values | Effect |
| --- | --- | --- |
| `TURBOMACE_CUDA` | `AUTO` (default), `ON`, `OFF` | Build the CUDA backend. `AUTO` builds it when `nvcc` is found. |
| `TURBOMACE_DISPERSION` | `ON` (default), `OFF` | Include native D3/D4 dispersion in CUDA builds; corrections are applied only when requested at model load. |
| `TURBOMACE_METAL` | `AUTO` (default), `ON`, `OFF` | Build the Metal backend (Apple GPUs). `AUTO` builds it on macOS; `ON` fails on other systems. |
| `TURBOMACE_OPENMP` | `ON` (default), `OFF` | OpenMP threading on the CPU backend. |
| `TURBOMACE_NATIVE` | `ON`, `OFF` (default) | Compile with `-march=native`. Use for local experiments only. |

```bash
TURBOMACE_CUDA=OFF pip install -e .
```

You can also pass `-Ccmake.define.<NAME>=<VALUE>` to `pip install`. Check what you built:

```bash
python -c "import turbomace._core as c; print('CUDA:', c.has_cuda, 'Metal:', c.has_metal, c.metal_devices(), 'threads:', c.num_threads())"
```

## Conda CPU workflow

For development on Linux or Apple Silicon, `build_tools/` creates a repository-local CPU environment (`.conda/dev`, ignored by Git) with Python 3.12, OpenBLAS, a CPU build of PyTorch and mace-torch pinned to a tested version:

```bash
bash build_tools/create_env.sh       # or: make dev
conda activate "$PWD/.conda/dev"
make test
make bench-smoke
```

| Target | Effect |
| --- | --- |
| `make dev` | Create the Conda CPU development environment |
| `make build` | Rebuild the editable native extension after C++ changes |
| `make test` | Run the CPU tests without foundation-model downloads (one thread) |
| `make bench-smoke` | Validate the benchmark pipeline |
| `make bench-cpu` | Run the broader CPU benchmark suite |
| `make snapshot` | Record the exact dependencies in `build/dev-environment` |

Python edits take effect immediately; rebuild C++ changes with `make build`. This build is a portable Release CPU build (`TURBOMACE_CUDA=OFF`, `TURBOMACE_NATIVE=OFF`) even if `nvcc` is on your `PATH`. See `build_tools/README.md` in the repository for dependency snapshots, optional torch-sim and CUDA setup.

:::{note}
If you build with plain `pip install -e .` and want to compare benchmark reports afterwards, record the build with `python build_tools/record_build.py --build-dir <dir>`. See {doc}`workflow/performance`.
:::

## Metal (Apple GPUs)

On macOS the default build includes the Metal backend. It needs the Metal and MetalPerformanceShaders frameworks that ship with the Command Line Tools, not the offline Metal compiler or a full Xcode: the shaders are compiled when a Metal model is first used. Check it with `python -c 'import turbomace._core as c; print(c.has_metal, c.metal_devices())'` and load with `tm.load(path, device="metal", precision="fp32")` (fp32 is the only precision: Apple GPUs have no float64). `pip install -e . -Ccmake.define.TURBOMACE_METAL=OFF` skips it. The macOS link needs the weak `openblas_set_num_threads` symbol allowed, which the build sets.

## CUDA runtime libraries

The CUDA build links `libnvrtc` and the CUDA driver library (`libcuda`), so both must be available at import time, not just at build time. A build needs the full CUDA toolkit (`nvcc`, cuBLAS, NVRTC) and a host compiler the toolkit supports; PyTorch wheels ship runtime libraries only. CUDA 12 and CUDA 13 toolkits both work. Use the same major version as your PyTorch wheel (for example CUDA 13.x with a `cu130` wheel): both provide libraries with the same names, and the process uses whichever copy loads first. Select the GPU architecture with `TURBOMACE_CUDA_ARCH` when using `build_tools/build.sh`:

```bash
TURBOMACE_CUDA=ON TURBOMACE_CUDA_ARCH='80;90' bash build_tools/build.sh
python -c 'import turbomace._core as c; assert c.has_cuda'
```

`80;90` targets A100 and H100. With no explicit architecture, CMake uses the visible native GPU. The first call on a CUDA model compiles its NVRTC kernels, which costs a second or two; see {doc}`faq`.

## BlueBEAR

On BlueBEAR, PyTorch, CUDA and OpenBLAS come from BEAR Apps modules rather than pip. The supplied scripts set this up:

```bash
source scripts/cluster/env.sh        # loads the BEAR Apps modules
bash scripts/cluster/build.sh        # builds CPU + CUDA (sm_80, sm_90) in .venv-cluster
```

See {doc}`workflow/hpc` for running tests and benchmarks on GPU nodes.

## Verify the installation

```bash
turbomace-export --help
python -c "import turbomace; print(turbomace.__version__)"
```

## Documentation build

The documentation build does not need the compiled extension: autodoc mocks it.

```bash
python -m pip install -r docs/requirements.txt
make -C docs html
```

The generated site is written to `docs/_build/html/index.html`.
