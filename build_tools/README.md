# Conda development builds
MI210 validation scope and measured costs: [integrated qualification report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-resident-tiling-dispersion-2026-11/REPORT.md).


The isolated HIP receiver-tiling candidate (#214/#228/#230) is generated from the existing canonical CUDA sources with conservative HIP-only policy defaults and an exception-safe exact-upload publication adaptation. Offline gfx90a SDK 7.16 compilation does not qualify ARCHER ROCm 6.3 execution. Independent host/native fault tests and the MI210 host-array matrix pass; resident-stream safety has separate cached untiled evidence.

Candidate #215 HIP host dispersion requires `TURBOMACE_DISPERSION=ON` in the selected CPU extension as well as a HIP inference build. Its correction uses host float64/OpenMP after HIP output readback; no AMD dispersion kernel or extra HIP target is introduced. Missing compiled support fails at construction. MI210 combined accuracy/performance qualification is recorded in the integrated report.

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

The [Intel GPU feasibility inventory](INTEL_GPU.md) indexes CUDA constructs in the engine and dispersion sources and identifies reusable parts of the HIP port.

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

The HIP backend implements experimental generic inference (#125). `TURBOMACE_HIP=ON`
builds a separate `_hip` module on Linux; the default is `OFF`, with no AMD
dependency discovery or linkage in ordinary builds. The module reports build
and device information and exposes `HipEngine`/`HipEngineF32`. Host `compute`,
Cartesian `compute_graph`, CPU-tensor staging and default ASE evaluation are
implemented. The synthetic-model numerical suite passed on ARCHER2 MI210
(`gfx90a`, wave64, ROCm 6.3.4) on 11 November 2026. Radeon/wave32 execution remains unqualified.
The [controlled MI210 host-workflow comparison](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes its 124-case 3% timing gate.
The [trained-model investigation](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/archive/reports/hip-foundation-2026-11.md) passes the selected
OFF23-small cases but leaves MP-0/OMAT spline and fp32 failures open. Its offline runner requires a trusted
checkpoint, verified SHA256, native HIP hardware and the float64 MACE oracle; it never accepts skipped prerequisites.

The resident cluster requires ROCm Torch with the same HIP major/minor runtime and a rebuilt `_hip`
exporting the versioned capability flags. When ROCm Torch is imported, initialize it before native
engine ownership; do not route its `cuda:N` pointers to `_core` NVIDIA helpers. The qualified host-only
route still loads without Torch. Offline build/host mocks are not resident execution acceptance.
Pointer guards use HIP allocation ranges plus Python logical storage checks; stream/event resources
are device-owned and allocation/record failures retain safe cleanup. See the compute guide for the
caller-stream and direct-control serialization contract.

Host-batched Vibrations is supported on HIP (#235), including both precisions/radial modes,
constraints, rebatching and restart on synthetic MI210 cases. Geometry and ASE analysis stay on
the host; trained-model convergence and Radeon qualification remain open. MD/relaxation stay gated.

Host-batched Phonons is supported on HIP (#236); synthetic carbon-cell MI210 checks cover force
constants, bands, DOS, acoustic correction, rebatching and restart in both precisions/radial modes.
ASE analysis stays on the host and the existing supercell embedding/constraint restrictions remain.
The shared displacement benchmark records throughput and memory; Radeon and trained-model
convergence remain open.

Host batches honour `max_atoms` and retry smaller chunks on native allocation failure (#219).
The optional extension exposes `mem_get_info(index)` as `(free_bytes, total_bytes)` and a typed
`OutOfMemoryError` subclass of `RuntimeError`; rebuild older HIP extensions before using automatic
batching. Device queries restore the caller's selected device. Native memory budgeting is independent
of the PyTorch allocator. See [per-call contracts](../docs/reference/configuration.md#per-call).

The native foundation supplies device-owned grow-only buffers, nonblocking
streams, hipBLAS handles with atomics disabled, float/double GEMM wrappers and
logical-32 shuffles/masks. `hip_transpile.py` builds an isolated HIP view of this
repository's generic CUDA operators and planner; checked source anchors reject
unreviewed structural changes. It strips NVIDIA PTX, JIT and graph replay and
selects the block-based convolution sender to avoid divergent warp barriers.
Generated inputs are hashed in `hip-generated/source-manifest.json`. Both feature
precisions retain float64 geometry/outputs and reuse host spline preparation.
Type-independent graph/parameter definitions moved unchanged to `common/graph.cpp`.
No existing numerical kernel is changed. Tiling/offload remain disabled and their
setters are not exposed. Interaction-layer checkpoint controls are opt-in (#213):
`checkpointing=False`, `auto_checkpoint=0` remain the HIP defaults; `-1` opts into
memory-based selection and `1` forces it for gradient calls. `checkpoint_active`
reports the selected mode. Host-wrapper setters and getters restore the caller's
HIP device, and workspace release refreshes cached automatic decisions. The generic
port retains canonical backward-read declarations and pure replay scheduling; density
forward fusion is disabled during replay. The
[MI210 checkpoint report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-checkpoint-2026-11/REPORT.md) passes native24,
default warm124, pressure4 and profile8 checks; enabled replay cost and arena/total-owned savings
are explicit. Pressure recovery is qualified for typed allocation failures with calibrated bounds
and a 512 MiB runtime reserve, not an HSA process abort at near-zero free memory.
Resident inference/streams/prepared graphs have a separate experimental capability-gated implementation; MI210 qualification is recorded in the integrated report. Distributed workflows remain rejected.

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
HIPRTC is not needed. Spline preparation is an ordinary C++ object compiled with
the host compiler and its OpenMP runtime. GNU builds therefore use the same
libgomp dependency as `_core`, without enabling OpenMP in HIP translation units
or adding libomp. `OMP_NUM_THREADS` controls table construction; disabling
`TURBOMACE_OPENMP`, or building without host OpenMP, keeps it serial. The GNU HIP
device-layout conversion/upload remains unchanged. Check import orders and
resolved runtime libraries after changing compilers or BLAS installations. Compiler
changes can alter coefficient rounding; require thread determinism within each build
and the unchanged numerical oracle gates, while recording cross-compiler differences.
See [ROCm CMake guidance](https://rocm.docs.amd.com/en/docs-6.4.1/conceptual/cmake-packages.html).

The [integrated MI210 report](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-tables-2026-11/REPORT.md) records native54,
cold108/table36/profile36 passes and a fresh 124-case warm 3% gate. Cold first-call medians improve
0.921–94.244%; the worst measured host-RSS increase is 11.687% (+286.234 MiB), paired with an 11.09x
first-call improvement. Accepted workers preload the actual Torch-bundled GNU libgomp process-locally;
this one-runtime audit covers their actual import order, not arbitrary permutations. Keep the recorded
runtime/BLAS provenance when reproducing; do not silently substitute the older timing environment.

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

Local development uses the existing WSL `scanlon` distribution with an isolated
worktree `.venv-hip-host`, GCC 11.4 and CPU-only `_core`; logs and exact commands
are under `build/hip-foundation/`. The existing Anaconda environments remain
unchanged. The original foundation passed 117 host checks; subsequent inference
checks and compiler logs are recorded separately there. An isolated SDK under
`build/hip-toolchain/` supports real compiler checks without installing a driver.
There is no local AMD device; these local checks did not execute GPU inference. Follow
the acceptance matrix in [AMD_PLAN.md](AMD_PLAN.md) before claiming hardware support.

The full `gfx90a` extension has compiled, linked and imported locally with the
isolated ROCm SDK package 10.1.0 (AMD Clang 24, HIP build/runtime version 71626385).
The full `gfx1100` extension also compiled and linked; its device images contain
wave32 kernels. Neither result includes AMD device execution.
The native/host/Python contract checks passed: 205 tests, with 29 hardware/optional
checks skipped. The benchmark routing/provenance checks passed separately (118
passed, one optional oracle check skipped); two later native-output cases also
skipped for lack of hardware. Real CUDA 12.3 compiled both graph precision
variants, and the extracted CPU graph helper passed linkage/ordering checks.
Runtime discovery reported zero devices. The CPU extension has no
HIP dependencies. These records describe the local compiler environment; the
separate native ARCHER2 build is recorded below.

### ARCHER2 MI210 validation

On 11 November 2026, ARCHER2 MI210 (`gfx90a`, wave64) passed all 30 native HIP
acceptance tests (66 unrelated tests deselected). The suite covers all 24 synthetic
model variants/all heads in fp64/fp32 and exact/spline modes, optional outputs/ASE,
force/stress finite differences, deterministic repeats/workspace release and
empty/invalid graphs. The environment used ROCm 6.3.4 (HIP compile/runtime
60342134), direct GCC 14 `g++`, CMake 4.4.4, nanobind 3.1.0, Python 3.11.7,
PyTorch 2.9.1+rocm6.3 and mace-torch 0.3.16. Radeon/wave32 execution remains unqualified.
The later [controlled host-workflow comparison](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-host-workflows-2026-11/REPORT.md)
passes its 124-case MI210 timing gate.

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

The first build omits extra CPU ISA modules to reduce compilation time. When done,
exit the GPU shell and run `scancel "$TM_JOB"` on the login node to release the
holding allocation immediately.

Install the build dependencies from the prepared wheel directory first: CMake,
Ninja, nanobind and scikit-build-core, plus package/test dependencies. If CMake
cannot find ROCm or host BLAS, use the loaded modules' installation prefixes
for `CMAKE_PREFIX_PATH`/`BLAS_LIBRARIES`; do not substitute a different GPU stack.
The recorded ARCHER2 run used `/opt/cray/pe/gcc-native/14/bin/g++` and
`CRAY_LIBSCI_PREFIX_DIR=/opt/cray/pe/libsci/25.09.0/GNU/12.3/x86_64`.
Build, device discovery and the synthetic-model numerical suite passed.
Initial shared-allocation graph benchmarks passed accuracy/repeat checks in all
four precision/radial combinations; [the performance page](../docs/performance.md#initial-mi210-measurements)
records those initial measurements and memory scope. The later controlled comparison linked above
passes the 3% gate; shared-allocation timings are not used as its reference.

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
[local build record](https://github.com/SMTG-Bham/TurboMACE-data-store/blob/main/bench/baselines/hip-rocm634-compile-2026-11-20/build.json) includes both
precisions' code-object targets and the wheel and runtime library hashes.

The test job records results under `build/hip-validation/<job-id>`. The validator saves pytest's JUnit XML
beside the log and records outcome counts in `environment.json`. It requires the all-variants numerical
comparison to pass in fp32 and fp64 with both exact and spline radial evaluation. Skips for optional capabilities,
such as a second GPU, remain visible in the report.
Reusing an output directory starts a new attempt and clears its previous pytest log and XML. The JSON records
`running` before preflight and ends in `passed` or `failed`, including when a required runtime, device or oracle
is missing. Concurrent jobs need separate output directories.
It uses a shared development allocation; timing acceptance requires a separate
exclusive idle allocation and the same-hardware 3% gate after numerical success.
