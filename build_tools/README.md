# Development builds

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

## AMD HIP development

The experimental HIP backend is a separate `turbomace._hip` extension on Linux, enabled only by
`TURBOMACE_HIP=ON`. Ordinary builds do not discover or link ROCm. Both feature precisions use
float64 geometry/outputs and shared host spline preparation.

The [AMD guide](../docs/guide/hip.md) is the user-facing source for supported workflows,
resident stream/buffer contracts and limitations. MI210 (`gfx90a`, wave64) has scoped numerical
and performance qualification; Radeon/wave32 remains unqualified. MD, relaxation and domain
decomposition remain gated on HIP. Synthetic engine parity and one-versus-two-device scaling
do not resolve the trained-model accuracy findings in the
[foundation-model investigation](../archive/reports/hip-foundation-2026-11.md).

Host-array inference does not need ROCm PyTorch. Resident tensors require ROCm PyTorch with the
same HIP major/minor runtime and an extension exposing the current versioned capability flags.
Import and initialise ROCm PyTorch before constructing a resident model. Do not send its
`cuda:N` pointers to NVIDIA helpers in `_core`.

Receiver tiling, kept/replayed tiles, lazy tile lists and checkpoint controls are exposed, but
automatic tiling and checkpointing remain off by default. Host offload is unavailable.
Use the [configuration reference](../docs/reference/configuration.md) for current defaults.
Host D3/D4 additionally requires `TURBOMACE_DISPERSION=ON` in the selected CPU extension;
it runs on the host after HIP readback, without an AMD dispersion kernel.

The build generates an isolated HIP view of the repository's canonical generic CUDA operators.
Checked source anchors reject unreviewed structural changes; generated inputs are hashed in
`hip-generated/source-manifest.json`. NVIDIA PTX, CUDA JIT and CUDA graph replay are excluded from
that generated view. Optional HIP runtime preparation and staged replay are separate experimental
paths; see [runtime preparation](../docs/guide/hip-runtime-preparation.md) for their controls and
pending acceptance gates. Generated inputs are build artifacts, not a separate hand-maintained
implementation.

On a Linux development system with an AMD HIP-Clang SDK, hipBLAS and hipCUB installed,
use an explicit target list. This general recipe must be adapted to the installed
SDK and host BLAS; the verified ARCHER2 recipe follows below:

```bash
CMAKE_PREFIX_PATH=/opt/rocm TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON \
  python -m pip install --no-build-isolation -e . \
  -Cbuild-dir=build/hip \
  -Ccmake.define.CMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -Ccmake.define.CMAKE_HIP_ARCHITECTURES="gfx90a;gfx1100"
python -c 'from turbomace import _hip; print(_hip.build_info()); assert _hip.has_inference'
```

The targets above are examples for compiling wave64 and wave32 code, not a
claim of support for those devices. Select architectures supported by the pinned
SDK and eventual validation hardware. CMake's HIP language takes the Clang
compiler, not the `hipcc` wrapper. Native Windows is rejected explicitly.
HIPRTC is not needed for the default generic path. Spline preparation is an ordinary C++ object compiled with
the host compiler and its OpenMP runtime. GNU builds therefore use the same
libgomp dependency as `_core`, without enabling OpenMP in HIP translation units
or adding libomp. `OMP_NUM_THREADS` controls table construction; disabling
`TURBOMACE_OPENMP`, or building without host OpenMP, keeps it serial. The GNU HIP
device-layout conversion/upload remains unchanged. Check import orders and
resolved runtime libraries after changing compilers or BLAS installations. Compiler
changes can alter coefficient rounding; require thread determinism within each build
and the unchanged numerical oracle gates, while recording cross-compiler differences.
See [ROCm CMake guidance](https://rocm.docs.amd.com/en/docs-6.4.1/conceptual/cmake-packages.html).

The [host-table report](../bench/baselines/hip-host-tables-2026-11/REPORT.md) records the qualified
compiler/runtime setup and cold/warm tradeoffs, including increased host RSS in some faster cases.
Its accepted workers preload the actual Torch-bundled GNU libgomp process-locally. Preserve the
recorded runtime and BLAS provenance when reproducing it; arbitrary import orders or a changed
compiler/runtime need fresh validation.

Hardware-independent checks, after building the ordinary CPU extension:

```bash
TURBOMACE_CUDA=OFF TURBOMACE_HIP=OFF python -m pip install --no-build-isolation -e . \
  -Cbuild-dir=build/hip-host
python -m pytest -q tests/native tests/backends/hip
```

Before `_core` is built, the resource/discovery stand-ins and loader-only cases
can still be checked with pytest, CMake and a C++20 compiler:

```bash
python -m pytest -q tests/native/test_hip_native.py tests/native/test_hip_runtime.py \
  tests/native/test_hip_build.py
python -m pytest -q tests/backends/hip/test_hip_availability.py -k loader
```

`tests/native/hip_stub/` is a host stand-in for lifecycle/error tests. It is not
a HIP header compatibility check or GPU emulator. The tests cover failed growth,
overflow, cleanup under a changed current device, BLAS setup failures, masks and
runtime-discovery errors. Hardware tests skip when `_hip` or a device is absent;
use `scripts/hip/validate.py` for acceptance, because its preflight rejects those
missing prerequisites. That suite compares the actual GPU with CPU and mace-torch,
checks repeated execution, workspace release, optional outputs and derivatives.

After an actual HIP build, record its provenance before benchmarking:

```bash
python build_tools/record_build.py --build-dir build/hip
python -c 'from turbomace import _hip; print(_hip.build_info()); print(_hip.device_count())'
python scripts/hip/validate.py
```

Use the exact build directory that produced the installed extension. No-device compilation,
host stand-ins and skipped hardware tests do not establish numerical or performance support.
The [AMD plan](AMD_PLAN.md) tracks remaining qualification, while the
[integrated MI210 report](../bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md)
and [benchmark guide](../bench/README.md#experimental-hip-measurements) describe retained
evidence and measurement procedures.

### ARCHER2 MI210 validation

The recorded ARCHER2 environment uses MI210 (`gfx90a`, wave64), ROCm 6.3.4,
direct GNU `g++`, Python 3.11 and PyTorch 2.9.1+rocm6.3. Exact compiler, package,
library and device identities belong to each report; use those pins when reproducing a result.
The [controlled host-workflow comparison](../bench/baselines/hip-host-workflows-2026-11/REPORT.md)
and integrated report above describe the validated scope.

Use the direct GNU compiler and explicit CPU LibSci paths below. With GPU modules
loaded, the Cray `CC` wrapper injected `libamdhip64`, `libmpi_gtl_hsa` and MPI
LibSci into the CPU `_core`; loading the CPU module before PyTorch then broke
hipBLAS initialization. The corrected build's `_core` links CPU LibSci, libgomp
and standard libraries, without HIP/MPI. Use a new build directory when changing
compiler so CMake does not reuse the wrapper configuration.

Build inside a GPU-node allocation; the ordinary CPU/login environment does not
provide the same toolchain. GPU nodes lack outbound network access, so prepare Python wheels
using the documented ROCm/Python container on a login node, then install them
offline into a `/work` virtual environment layered on `pytorch/2.9.1-gpu`.
Use `extend-venv-activate` as described by ARCHER2 so its module paths survive
activation. The exporter/oracle also needs mace-torch and e3nn; inference itself
does not depend on ROCm PyTorch.
[GPU environment](https://docs.archer2.ac.uk/user-guide/gpu/),
[Python setup and offline wheels](https://docs.archer2.ac.uk/user-guide/machine-learning/).

This module stack exposes NumPy 2.4.4 alongside the Cray base environment's pandas
1.5.3, whose binary ABI is incompatible with that NumPy and prevents importing
`mace.modules`. Include
`pandas==2.3.3` and `tzdata` in the prepared wheel directory and install them into
the isolated validation environment; leave the module/base environments intact:

```bash
python -m pip install --no-index --find-links=/work/.../wheels pandas==2.3.3 tzdata
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 python -c 'import mace.modules'
```

The acceptance runner checks `mace.modules` at startup so this dependency failure
is reported before the numerical suite runs.

For a development session, keep one allocation alive while builds and tests run
as separate steps. Submit the holding job from the login node, with the checkout
and environment on `/work`. ARCHER2 assigns CPUs in proportion to GPUs and rejects
GPU allocation requests that specify `--ntasks` or `--cpus-per-task`; `-n 1`
below selects the process count for a step within the allocation.

```bash
export TM_CHECKOUT=/work/.../TurboMACE
mkdir -p "$TM_CHECKOUT/build"
TM_JOB=$(sbatch --parsable --account=<budget> --partition=gpu --qos=gpu-shd \
  --nodes=1 --gpus=1 --time=02:00:00 --export=PATH \
  --chdir="$TM_CHECKOUT" --job-name=tmace-hip-dev \
  --output="$TM_CHECKOUT/build/hip-reservation-%j.log" --wrap='sleep 7200')
squeue -j "$TM_JOB"
# Once the allocation is running, enter it. Reuse this command after a failed step.
srun --jobid="$TM_JOB" --overlap -n 1 --export=PATH \
  --chdir="$TM_CHECKOUT" --pty /bin/bash -l
```

Inside that GPU-node shell, load the modules and activate the prepared environment
before building. Run build/test commands as child processes so a failure returns
to this shell without releasing the allocation:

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

The example omits extra CPU ISA modules and host dispersion to reduce compilation time. Set
`-Ccmake.define.TURBOMACE_DISPERSION=ON` when testing HIP host D3/D4, and rebuild the CPU
extension as well as `_hip`. When done,
exit the GPU shell and run `scancel "$TM_JOB"` on the login node to release the
holding allocation immediately.

Install the build dependencies from the prepared wheel directory first: CMake,
Ninja, nanobind and scikit-build-core, plus package/test dependencies. If CMake
cannot find ROCm or host BLAS, use the loaded modules' installation prefixes
for `CMAKE_PREFIX_PATH`/`BLAS_LIBRARIES`; do not substitute a different GPU stack.
The recorded ARCHER2 run used `/opt/cray/pe/gcc-native/14/bin/g++` and
`CRAY_LIBSCI_PREFIX_DIR=/opt/cray/pe/libsci/25.09.0/GNU/12.3/x86_64`.
Build, device discovery and the synthetic-model numerical suite passed.
The controlled comparisons linked above use otherwise idle allocations and matched build/runtime
provenance. Earlier shared-allocation measurements are historical diagnostics, not their timing
reference. See [Performance](../docs/performance.md) for current measurement guidance.

For later test runs, submit from the checkout on `/work`:

```bash
sbatch --account=<budget> --export=ALL,TM_ENV=/work/.../hip-env scripts/archer2/hip_test.slurm
```

When submitting from elsewhere, pass `--chdir=/work/.../TurboMACE` and the absolute
path to `scripts/archer2/hip_test.slurm`; the script preserves Slurm's working
directory.

The GitHub `HIP qualification` workflow compiles and links a Python 3.12 wheel on Ubuntu 24.04 with
ROCm 6.3.4 for `gfx90a` and `gfx1100`. Import checks cover both feature precisions. The workflow
archives the installed extension hashes, linked libraries, generated source manifest, CMake cache,
build log and wheel checksum. The ordinary CPU suite exercises the host contracts.

To enable automatic hardware checks, register an x64 Linux runner labelled `mi210` with a working AMD
driver and Docker access to `/dev/kfd` and `/dev/dri`, then set the repository Actions variable
`TURBOMACE_MI210_CI=true`. A push to `main` or a manual run on `main` then checks the wheel's
checksum, installs that wheel in the pinned ROCm container, verifies the device is gfx90a and runs
the numerical matrix. Pull requests use the hosted compile job. Hardware qualification requires
the `hip-mi210-results` artifact from a completed MI210 job. A local cross-build found a missing
`node_columns` symbol at import and verified the fix. The
[local build record](../bench/baselines/hip-rocm634-compile-2026-11-20/build.json) includes both
precisions' code-object targets and the wheel and runtime library hashes.

The test job records results under `build/hip-validation/<job-id>`. The validator saves pytest's JUnit XML
beside the log and records outcome counts in `environment.json`. It requires the all-variants numerical
comparison to pass in fp32 and fp64 with both exact and spline radial evaluation. Skips for optional capabilities,
such as a second GPU, remain visible in the report.
It uses a shared development allocation; timing acceptance requires a separate
exclusive idle allocation and the same-hardware 3% gate after numerical success.
