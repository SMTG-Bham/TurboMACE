# Installation

Build from source on Linux or macOS with Python 3.10–3.13 (the tested versions), a C++20 compiler, CMake 3.24 or newer and BLAS development libraries. On Linux, GCC 13 is a tested compiler choice. Install OpenBLAS and its CBLAS headers. For example, on Ubuntu 24.04 use `sudo apt install build-essential cmake libopenblas-dev python3-venv python3-dev`. On macOS, install the Xcode Command Line Tools for Accelerate and Metal.

## Install and check the engine

Run the following from a terminal. The `ase` and `export` extras install everything needed for the [first calculation](quickstart.md).

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[ase,export]"
turbomace doctor
```

`turbomace doctor` lists available devices and runs a calculation with a bundled test model. Use `turbomace version` to inspect the compiled options even when the extension fails to load.

## Build for your device

Run these commands from the cloned repository.

| Device | Build |
| --- | --- |
| CPU | Set `TURBOMACE_CUDA=OFF` to skip CUDA detection on a Linux host with a toolkit installed. |
| NVIDIA CUDA | Use compute capability 8.0 or newer. Install a full CUDA 12 or 13 toolkit with `nvcc`, cuBLAS and NVRTC, and a compatible host compiler. Use `TURBOMACE_CUDA=ON python -m pip install ".[ase,export]"` to require CUDA. |
| Apple Metal | The macOS build enables Metal when available. Homebrew’s `libomp` enables CPU OpenMP. Select Metal at load time with `device="metal", precision="fp32"`. |
| AMD HIP (experimental) | On a Linux ROCm host with HIP-Clang, hipBLAS and hipCUB, select your GPU architecture explicitly. For MI210 use the command below. Check [AMD workflow support](../guide/hip.md) before choosing a simulation driver. |

```bash
TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON python -m pip install ".[ase,export]" \
    -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

On a CUDA login node, pass the compute-node target explicitly, for example `-Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90"` for A100 and H100.

For other toolchains and build flags, see the [developer build recipes](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md) or the [Slurm guide](../guide/hpc.md).

## Install only the interfaces you use

The base installation (`python -m pip install .`) includes NumPy and safetensors. Add `ase` to evaluate ASE structures, `export` to convert checkpoints, `torchsim` to run torch-sim, and `symmetry` for space-group identification. The torch-sim versions supported by the extra require Python 3.12 or newer. The built-in MD and relaxation drivers also require PyTorch. For a converted model, you can install ASE and PyTorch without installing mace-torch.
