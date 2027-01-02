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
The extension and its host mesh, D3/D4 and FourierD3 libraries use the build
machine's CPU instructions. LAMMPS keeps its own CPU target. Building both
with this option compiles separate host libraries for LAMMPS.
A native build may have a single `_core` module named `base` that uses AVX2
and FMA. Check `extension.cpu_compile_features` in `turbomace doctor --json`
for the selected module's vector features. These describe the compilation
target. The `cpu` section describes what the current host supports.
See [the benchmark guide](../bench/README.md) for cases, scopes and comparisons.
Run `python build_tools/cuda_inventory.py` at the repository root to index
CUDA constructs. The [SYCL feasibility study](../bench/baselines/sycl-receiver-2026-12-26.md)
describes the receiver and graph checks for
[#126](https://github.com/SMTG-Bham/TurboMACE/issues/126).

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
`PLUMED_KERNEL` at run time. Without a kernel the PLUMED tests skip. `PLUMED_OPES=1` adds PLUMED's OPES module
(`OPES_METAD`, `OPES_EXPANDED`, ..., usable through passthrough inputs), `PLUMED_SYMFUNC=1` adds its symmetry
functions (`Q4`, `Q6`, ..., for the `Steinhardt` CV oracle in `tests/md/test_cv_steinhardt.py`), and `PLUMED_MPI=1`
builds with the MPI compilers (`MPICXX`, `MPICC`).

### Optional native PLUMED context (#852)

`PlumedBias(..., backend="native")` drives each PLUMED context from C++ (`turbomace._plumed_native`), so a
step's PLUMED calls cost one Python call per structure instead of about a dozen. It uses the same kernel, input files
and outputs as the Python binding. The extension links PLUMED's wrapper (`libplumedWrapper.a`), which loads the
kernel at run time. Default builds leave it out. Build it against the PLUMED prefix that `install_plumed.sh` made:

```bash
cmake -S . -B build/plumed-native -DPython_EXECUTABLE="$(which python)" -DTURBOMACE_CUDA=OFF \
    -DTURBOMACE_PLUMED_ROOT="$PWD/.conda/plumed" -Dnanobind_DIR="$(python -m nanobind --cmake_dir)"
cmake --build build/plumed-native --target _plumed_native
cmake --install build/plumed-native --component plumed --prefix "$PWD/python"   # beside the editable package
```

The module depends only on the Python version, so one build serves the CPU and CUDA environments. For a
non-editable install, pass `-Ccmake.define.TURBOMACE_PLUMED_ROOT=/path/to/plumed` to pip. `backend="auto"` uses
the extension when it is installed and the Python binding otherwise.

i-PI and pymbar are reference oracles only: they are used as black boxes in tests and are never imported by
TurboMACE. Keep them in a venv layered on the development environment:

```bash
.conda/dev/bin/python -m venv --system-site-packages .conda/ref
.conda/ref/bin/pip install ipi pymbar     # tested: ipi 3.3.1, pymbar 4.0.3
.conda/ref/bin/pip install -r docs/requirements.txt pyflakes   # optional: docs build, lint
TM_IPI=$PWD/.conda/ref/bin/i-pi TM_PIMD_MODEL=~/.cache/mace/MACE-OFF23_small.tmace \
    .conda/dev/bin/python -m pytest -q -m slow tests/pimd/test_pimd_ipi.py
```

## AMD HIP development

`TURBOMACE_HIP=ON` builds a separate, experimental `_hip` module on Linux with `HipEngine`/`HipEngineF32`. The
default is `OFF`: ordinary builds neither discover nor link ROCm. The [HIP guide](https://turbomace.readthedocs.io/en/latest/guide/hip.html)
lists what runs on HIP and on which hardware; [#198](https://github.com/SMTG-Bham/TurboMACE/issues/198) tracks the open work, and its
[acceptance matrix](https://github.com/SMTG-Bham/TurboMACE/issues/198#issuecomment-7550411445) is to be followed before claiming hardware support.

`hip_transpile.py` generates the HIP sources from this repository's generic CUDA operators and planner. Checked
source anchors reject unreviewed structural changes. It strips NVIDIA PTX, JIT and graph replay, and selects the
block-based convolution sender to avoid divergent warp barriers. Generated inputs are hashed in
`hip-generated/source-manifest.json`. Both feature precisions keep float64 geometry and outputs and reuse host
spline preparation.

On a Linux system with an AMD HIP-Clang SDK, hipBLAS and hipCUB, build with an explicit target list (adapt it to
the installed SDK and host BLAS; the verified ARCHER2 recipe follows):

```bash
CMAKE_PREFIX_PATH=/opt/rocm TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON \
  python -m pip install --no-build-isolation -e . \
  -Cbuild-dir=build/hip \
  -Ccmake.define.CMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -Ccmake.define.CMAKE_HIP_ARCHITECTURES="gfx90a;gfx1100"
python -c 'from turbomace import _hip; print(_hip.build_info()); assert _hip.has_inference'
```

These targets compile wave64 and wave32 code; they are not a claim of support for those devices. CMake's HIP
language takes the Clang compiler, not `hipcc`. Native Windows is rejected. HIPRTC is only needed for the opt-in
runtime compilation. Spline preparation is ordinary C++ built with the host compiler and its OpenMP runtime, so GNU
builds use the same libgomp as `_core`; `OMP_NUM_THREADS` controls table construction. Compiler changes can alter
coefficient rounding, so check import order and resolved runtime libraries after changing compilers or BLAS. See
the [ROCm CMake guidance](https://rocm.docs.amd.com/en/docs-6.4.1/conceptual/cmake-packages.html).

Host dispersion with HIP needs `TURBOMACE_DISPERSION=ON` in the CPU extension: the correction runs on the host
after HIP output readback, and construction fails when that support is missing.

Hardware-independent checks, after building the ordinary CPU extension:

```bash
TURBOMACE_CUDA=OFF TURBOMACE_HIP=OFF python -m pip install --no-build-isolation -e . \
  -Cbuild-dir=build/hip-host
python -m pytest -q tests/native tests/backends/hip
```

Before `_core` is built, the resource and discovery stand-ins and loader-only cases need only pytest, CMake and a
C++20 compiler:

```bash
python -m pytest -q tests/native/test_hip_native.py tests/native/test_hip_build.py
python -m pytest -q tests/backends/hip/test_hip_availability.py -k loader
```

`tests/native/hip_stub/` is a host stand-in for lifecycle and error tests, not a HIP header check or GPU emulator.
Hardware tests skip when `_hip` or a device is absent, so use `scripts/hip/validate.py` for acceptance: its
preflight rejects missing prerequisites, and it compares the GPU with CPU and mace-torch.

Resident tensors need ROCm PyTorch with the same HIP major and minor runtime as `_hip`. Initialise PyTorch before
the native engine, and never route its `cuda:N` pointers to the NVIDIA helpers in `_core`. The host-only route
loads without PyTorch.

### Build and check a Linux HIP wheel

The CI profile uses a portable CPU build, both LAMMPS libraries, dispersion
and an explicit target list. Use a clean checkout so that the embedded
commit and dirty flag identify the source. A build from a source archive
reports an unknown commit. Retain the archive checksum in that case.
Keep the wheel, its SHA-256 digest and the contents of `build/provenance/`
together with the CMake cache and the generated source manifest.

```bash
export ROCM_PATH=/opt/rocm-6.3.4
export CMAKE_PREFIX_PATH="$ROCM_PATH" LD_LIBRARY_PATH="$ROCM_PATH/lib"
export TURBOMACE_HIP=ON TURBOMACE_CUDA=OFF TURBOMACE_NATIVE=OFF TURBOMACE_DISPERSION=ON
mkdir -p build
dest=$(mktemp -d build/hip-wheel.XXXXXX)
python3.12 -m venv "$dest/builder"
builder="$dest/builder/bin/python"
"$builder" -m pip install 'scikit-build-core>=0.10,<0.12' 'nanobind>=2.4,<3' numpy safetensors
"$builder" -m pip wheel --no-deps --no-build-isolation . -w "$dest" -Cbuild-dir="$dest/cmake" \
    -Ccmake.define.CMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
    -Ccmake.define.CMAKE_HIP_ARCHITECTURES='gfx90a;gfx1100' -Ccmake.define.TURBOMACE_ISA_VARIANTS=OFF
"$builder" build_tools/inspect_hip_wheel.py "$dest"/*.whl --system-libraries --targets gfx90a gfx1100 --output "$dest/images.json"
"$builder" -m pip install --no-deps "$dest"/*.whl
"$builder" build_tools/record_build.py --build-dir "$dest/cmake"
(cd "$dest" && sha256sum *.whl images.json > SHA256SUMS && sha256sum --check SHA256SUMS)
python3.12 -m venv "$dest/runtime"
runtime="$dest/runtime/bin/python"
"$runtime" -m pip install "$dest"/*.whl
"$runtime" -m pip check
"$runtime" -I build_tools/check_hip_wheel.py --targets gfx90a gfx1100 --wheel "$dest"/*.whl
```

Set `ROCM_PATH` to your installation and adjust all three target lists together.
Before installation, `inspect_hip_wheel.py` uses the LLVM tools under
`$ROCM_PATH/llvm/bin` to inspect the linked wheel. Keep `images.json` with the
wheel and checksums. It records direct dependencies, required host symbol
versions, and hashes of the libraries and GPU code objects. For this build,
`--system-libraries` checks all four shared libraries for embedded search paths
and requires each dependency to be named without a directory. This keeps
the builder's ROCm and BLAS directories out of the wheel. Omit the flag to
inspect a site-specific build with its own search paths.

A linked HIP section contains multiple offload bundles. The audit requires every bundle
in both GPU libraries to contain each requested target exactly once and
checks the architecture of the ELF inside each entry. A single listing of
the whole section with `clang-offload-bundler` can miss later bundles.

This check covers the CI profile with concrete targets such as `gfx90a`,
uncompressed HIP v4 bundles and shared host libraries. Generic targets,
feature suffixes and other bundle formats are outside its scope. Check
runtime dependencies, loadability and hardware support separately.
Keep the same Python ABI and compatible glibc, C++ runtime, OpenMP and
BLAS libraries on the destination host. This Linux wheel uses system
libraries. In particular, the AMD extension and the HIP LAMMPS library
need the corresponding HIP runtime and hipBLAS along with their ROCm
dependencies. Keep the runtime's architecture-specific BLAS data installed.
For the ROCm 6.3.4 build the direct GPU dependencies are
`libamdhip64.so.6` and `libhipblas.so.2`. Inspect the resolved paths with
`ldd` on the installed libraries. The CPU extension and CPU LAMMPS library
must load independently of those dependencies.

Different development builds can use the same version number and target list.
Pip can keep an older installation in an existing environment. Pass the
verified wheel to `check_hip_wheel.py --wheel` to compare the installed
`turbomace` and `turbomace_doctor` files byte for byte before import.
An extra Python module or shared library also fails this check. If it
fails, repeat the install in a fresh virtual environment.

Run the last command with
`--cpu-only` on a host without ROCm. Both checks work without PyTorch or
GPU access. Use the [hardware runner](#archer2-mi210-validation) for
numerical qualification including the selected device's kernel image.

| Environment | HIP compiler and targets | Evidence |
| --- | --- | --- |
| Ubuntu 24.04 x86-64, Python 3.12, ROCm 6.3.4 | AMD Clang 18, gfx90a and gfx1100 | [Hosted wheel job](../.github/workflows/hip.yml). Compilation, metadata and isolated imports |
| Debian 13 x86-64, Python 3.12, GCC 14, ROCm 6.3.4 | AMD Clang 18, gfx90a, gfx942 and gfx1100 | [739058e3](https://github.com/SMTG-Bham/TurboMACE/tree/739058e3) installed in a fresh environment. All 174 linked images checked. CPU inference and HIP loading without a GPU |
| ARCHER2 Linux, GNU host compiler, ROCm 6.3.4 | AMD Clang, MI210 gfx90a | [Earlier on-device results and trained-model exceptions](https://github.com/SMTG-Bham/TurboMACE/issues/202). Repeat qualification for each new wheel |

Radeon runtime testing remains open in [#199](https://github.com/SMTG-Bham/TurboMACE/issues/199).
Keep other architectures experimental until tested on those devices.

### Check the wrong-architecture refusal

The following small executables compile the production `check_device` code
once per target. The build script reads each fat binary and requires exactly
one GPU image matching its label. It needs the ROCm compiler and tools.
The executables use the destination host's HIP runtime. Load that runtime
through the site module or set `LD_LIBRARY_PATH` as below. After downloading
the workflow artifact, verify `SHA256SUMS` and restore execute permission on
the probes if needed. To build them locally, use a new output directory.
On a host with a visible MI210, run both
controls against logical device zero in separate processes.

```bash
export ROCM_PATH=/opt/rocm-6.3.4
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash build_tools/hip_image_probes.sh build/hip-images gfx90a gfx1100
build/hip-images/probe-gfx90a gfx90a accept
build/hip-images/probe-gfx1100 gfx90a reject
```

The second argument after each programme name describes the expected
outcome. The first names the actual GPU for both commands. On gfx1100
hardware, use `gfx1100` as the device and reverse the two executables.
Both commands must exit zero. The rejection check requires the specific
missing-image diagnostic naming the device and compiled target. Missing
hardware, a driver error, a signal or accepting the incompatible image
fails the check. The probe queries kernel attributes without launching
work. Run `scripts/hip/validate.py` separately for the installed extension
and numerical checks. The opt-in MI210 job records both probe logs.

### ARCHER2 MI210 validation

Use the direct GNU compiler and explicit CPU LibSci paths below. With GPU modules loaded, the Cray `CC` wrapper
injected `libamdhip64`, `libmpi_gtl_hsa` and MPI LibSci into the CPU `_core`, and loading the CPU module before
PyTorch then broke hipBLAS initialisation. Use a new build directory when changing compiler.

Build inside a GPU-node allocation; the login environment lacks the toolchain. GPU nodes have no outbound network,
so prepare wheels with the documented ROCm/Python container on a login node and install them offline into a `/work`
virtual environment layered on `pytorch/2.9.1-gpu`, using `extend-venv-activate` so module paths survive
activation. The exporter and oracle need mace-torch and e3nn. The module stack's NumPy 2.4.4 is binary-incompatible
with the base environment's pandas 1.5.3, so include `pandas==2.3.3` and `tzdata` in the wheel directory and install
them into the validation environment.
[GPU environment](https://docs.archer2.ac.uk/user-guide/gpu/),
[Python setup and offline wheels](https://docs.archer2.ac.uk/user-guide/machine-learning/).

Keep one allocation alive while builds and tests run as separate steps. ARCHER2 assigns CPUs in proportion to GPUs
and rejects GPU requests that specify `--ntasks` or `--cpus-per-task`:

```bash
export TM_CHECKOUT=/work/.../TurboMACE
mkdir -p "$TM_CHECKOUT/build"
TM_JOB=$(sbatch --parsable --account=<budget> --partition=gpu --qos=gpu-shd \
  --nodes=1 --gpus=1 --time=02:00:00 --export=PATH \
  --chdir="$TM_CHECKOUT" --job-name=tmace-hip-dev \
  --output="$TM_CHECKOUT/build/hip-reservation-%j.log" --wrap='sleep 7200')
# Once the allocation is running, enter it. Reuse this command after a failed step.
srun --jobid="$TM_JOB" --overlap -n 1 --export=PATH \
  --chdir="$TM_CHECKOUT" --pty /bin/bash -l
```

Inside the GPU-node shell, load the modules, activate the environment and build:

```bash
module load PrgEnv-gnu craype-x86-milan craype-accel-amd-gfx90a rocm/6.3.4
module load pytorch/2.9.1-gpu
source /work/.../hip-env/bin/activate
export CXX=g++
: "${CRAY_LIBSCI_PREFIX_DIR:?Load the CPU cray-libsci module}"
export CXXFLAGS="-I${CRAY_LIBSCI_PREFIX_DIR}/include"
export CMAKE_BUILD_PARALLEL_LEVEL=8
export TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON
# CMake's HIP language requires the actual AMD Clang executable, not hipcc.
python -m pip install --no-index --no-build-isolation --no-deps -e . \
  -Cbuild-dir=build/hip-archer2-gnu \
  -Ccmake.define.CMAKE_HIP_COMPILER="$(command -v amdclang++)" \
  -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a \
  -Ccmake.define.BLAS_LIBRARIES="${CRAY_LIBSCI_PREFIX_DIR}/lib/libsci_gnu_mp.so" \
  -Ccmake.define.TURBOMACE_ISA_VARIANTS=OFF \
  -Ccmake.define.TURBOMACE_DISPERSION=OFF \
  -Ccmake.define.TURBOMACE_LAMMPS_LIB=OFF
python scripts/hip/validate.py
```

Install CMake, Ninja, nanobind, scikit-build-core and the package and test dependencies from the wheel directory
first. The recorded run used `/opt/cray/pe/gcc-native/14/bin/g++` and
`CRAY_LIBSCI_PREFIX_DIR=/opt/cray/pe/libsci/25.09.0/GNU/12.3/x86_64`. When done, exit the shell and run
`scancel "$TM_JOB"` on the login node.

For later test runs, submit from the checkout on `/work` (from elsewhere, pass `--chdir` and the script's absolute
path):

```bash
sbatch --account=<budget> --export=ALL,TM_ENV=/work/.../hip-env scripts/archer2/hip_test.slurm
```

The job writes `build/hip-validation/<job-id>`: the pytest log and JUnit XML, and `environment.json` with outcome
counts and a final `passed` or `failed`, including when a runtime, device or oracle is missing. Reusing a directory
starts a new attempt; concurrent jobs need separate directories. Timing acceptance needs a separate exclusive
allocation and the same-hardware 3% gate.

### Continuous integration

The GitHub `HIP qualification` workflow compiles and links a Python 3.12 wheel on Ubuntu 24.04 with ROCm 6.3.4 for
`gfx90a` and `gfx1100`, checks a clean install and CPU isolation, and archives the extension hashes, linked libraries,
generated source manifest, CMake cache, build log and wheel checksum.

To enable hardware checks, register an x64 Linux runner labelled `mi210` with an AMD driver and Docker access to
`/dev/kfd` and `/dev/dri`, then set the repository Actions variable `TURBOMACE_MI210_CI=true`. A push or manual run
on `main` then installs the checked wheel in the pinned ROCm container, verifies a gfx90a device and runs the
numerical matrix, uploading `hip-mi210-results`. The MI210 job requires the
resident and simulation suites on ROCm PyTorch. See the
[additional hardware suites](../docs/guide/hip.md#require-optional-hardware-tests)
for graph, HIPRTC, multi-device and TorchSim checks. Pull requests use the hosted compile job only.
