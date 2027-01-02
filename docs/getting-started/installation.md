# Installation

Install TurboMACE from PyPI with Python 3.10–3.14. The `export` extra installs everything needed for the [first calculation](quickstart.md).

```bash
pip install "turbomace[export]"
```

On Linux with an NVIDIA GPU, the same command installs the CUDA engine: it uses the CUDA 13 libraries of PyPI's default PyTorch, and needs an NVIDIA driver for CUDA 13 (580 or newer). If your PyTorch is a CUDA 12 build (for example from `https://download.pytorch.org/whl/cu126`), add the CUDA 12 engine, the `turbomace-cuda12` package:

```bash
pip install "turbomace[export,cuda12]"
```

Then run `turbomace doctor` to list the available devices and run a calculation with a bundled test model. Use `turbomace version` to inspect the compiled options even when the extension fails to load.

The `export` extra installs PyTorch's default build if PyTorch is missing, which on Linux is a CUDA build of several GB. For a CPU-only build, a particular CUDA version or your cluster's own PyTorch, install it first by following the [PyTorch instructions](https://pytorch.org/get-started/locally/), for example `pip install "torch>=2.3,<2.16" --index-url https://download.pytorch.org/whl/cpu`.

PyTorch 2.16 removed the TorchScript loader that MACE checkpoints need.
The `export` and `test` extras select PyTorch 2.3 through 2.15. If your
simulation uses a newer PyTorch, install `turbomace[export]` in a separate
environment, run `turbomace-export` there, then load the `.tmace` file in
your simulation environment. Inference from that file does not need TorchScript.

## What the PyPI wheels include

| Platform | Backends |
| --- | --- |
| Linux x86_64 (glibc 2.28 or newer) | CPU, and NVIDIA CUDA 13 on compute capability 8.0 or newer (A100, A10, L4, L40, RTX 30 and 40 series, H100). CUDA needs an NVIDIA driver for CUDA 13 (580 or newer) and a CUDA 13 build of PyTorch, PyPI's default on Linux; with a CUDA 12 PyTorch, the `cuda12` extra adds the CUDA 12 engine. Otherwise the wheel runs on the CPU. The LAMMPS library in the wheel is CPU-only. |
| macOS on Apple Silicon (macOS 15 or newer) | CPU and Apple Metal. Select Metal at load time with `device="metal", precision="fp32"`. |

For older NVIDIA drivers, LAMMPS on the GPU, or AMD HIP, [build from source](#build-from-source). On other platforms, such as Linux on ARM or Intel macOS, pip compiles the source distribution instead, which needs the toolchain described below.

## Install only the interfaces you use

The base installation (`pip install turbomace`) includes NumPy, safetensors and ASE. Add `export` to convert checkpoints, `torchsim` to run torch-sim, `symmetry` for space-group identification, and `cuda12` (Linux x86_64) for the CUDA 12 engine. The torch-sim versions supported by the extra require Python 3.12 or newer. The built-in MD and relaxation drivers also require PyTorch. For a converted model, you can install PyTorch without installing mace-torch.

## Build from source

Build from source for AMD HIP or to change compile options. Supported CUDA configurations start at compute capability 8.0. Turing (7.5) has an experimental source build. Older devices such as the V100 (7.0) remain unsupported (#186). You need Linux or macOS with a C++20 compiler, CMake 3.24 or newer and BLAS development libraries. On Linux, GCC 13 is a tested compiler choice. Install OpenBLAS and its CBLAS headers. For example, on Ubuntu 24.04 use `sudo apt install build-essential cmake libopenblas-dev python3-venv python3-dev`. On macOS, install the Xcode Command Line Tools for Accelerate and Metal.

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
pip install ".[export]"
```

Run the device-specific commands below from the cloned repository.

| Device | Build |
| --- | --- |
| CPU | Set `TURBOMACE_CUDA=OFF` to skip CUDA detection on a Linux host with a toolkit installed. |
| NVIDIA CUDA | For compute capability 8.0 or newer, install a full CUDA 12 or 13 toolkit with `nvcc`, cuBLAS and NVRTC, and a compatible host compiler. Use `TURBOMACE_CUDA=ON pip install ".[export]"` to require CUDA. |
| Apple Metal | The macOS build enables Metal when available. Homebrew’s `libomp` enables CPU OpenMP. |
| AMD HIP (experimental) | On a Linux ROCm host with HIP-Clang, hipBLAS and hipCUB, select your GPU architecture explicitly. For MI210 use the command below. Check [AMD workflow support](../guide/hip.md) before choosing a simulation driver. |
| Intel Gaudi2 (in development) | On a host with the Habana driver and SDK (`libSynapse.so`, the headers in `/usr/include/habanalabs/`) and `tpc-clang` (package `habanalabs-tools`), use `TURBOMACE_GAUDI=ON pip install ".[export]"` to build the Gaudi2 runtime libraries into `turbomace/gaudi/lib` (`TURBOMACE_SYNAPSE_INCLUDE`, `TURBOMACE_SYNAPSE_LIB` locate the SDK). The model's TPC kernels are compiled with `tpc-clang` when a model is loaded and cached (`~/.cache/turbomace/gaudi`, or `TM_GAUDI_KCACHE` / `TM_GAUDI_RCACHE`). See the [Gaudi2 guide](../guide/gaudi.md). |

```bash
TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON pip install ".[export]" \
    -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

On a CUDA login node without a GPU, the build covers every supported architecture from SM80 on. To save time, pass the compute-node target, for example `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90"` for A100 and H100.

For experiments on Turing (T4 or GeForce RTX 20 series), use a toolkit that can target SM75 and a compatible driver. The Linux wheels start at SM80. From the repository root run

```bash
TURBOMACE_CUDA=ON pip install ".[export,test]" -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=75
turbomace doctor --require-smoke
python -m pytest -q -m cuda tests/backends/cuda/test_cuda_sm75.py
```

Use `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="75;80"` to target both Turing and A100.
Turing uses cuBLAS for linear maps, including in mixed precision. It lacks TF32,
FP64 tensor cores and asynchronous global-to-shared copies. Linear tuning
overrides cannot enable those instructions on SM75. The device test checks
moving atoms against CPU fp64 with JIT on and off. Accuracy and performance
on real Turing hardware are still pending [#981](https://github.com/SMTG-Bham/TurboMACE/issues/981).

For other toolchains and build flags, see the [developer build recipes](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md) or the [Slurm guide](../guide/hpc.md). The [LAMMPS plugin](../guide/lammps.md) also needs a source build.

To work on TurboMACE itself, follow the [development set-up](https://github.com/SMTG-Bham/TurboMACE/blob/main/CONTRIBUTING.md), which builds an editable extension with `make dev`. The `test` extra installs the dependencies of the test suite.

### Cray LibSci on Linux AArch64

On Isambard 3 (NVIDIA Grace), pip builds from source because there is no Linux AArch64 wheel. The Cray compiler wrapper can link LibSci by default. Threaded LibSci can crash inside an OpenMP region even with one BLAS caller, and serial LibSci can silently return incorrect results with concurrent callers ([#822](https://github.com/SMTG-Bham/TurboMACE/issues/822)).

TurboMACE refuses to create a CPU engine on Linux AArch64 if either `cblas_dgemm` or `cblas_sgemm` resolves to a Cray LibSci shared library. This check leaves x86 systems such as ARCHER2 unchanged. Link against OpenBLAS or preload it before starting Python. Replace the example path with an absolute path on the compute node.

```bash
export LD_PRELOAD="/path/to/libopenblas.so.0${LD_PRELOAD:+:$LD_PRELOAD}"
python run.py
```

On Isambard 3, the copy of OpenBLAS 0.3.34 shipped as `torch/lib/libopenblas.so.0` with PyTorch worked for both Python and [LAMMPS](../guide/lammps.md). Changing thread counts does not switch providers.
