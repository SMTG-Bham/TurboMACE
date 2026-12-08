# Installation

Build from source on Linux or macOS with Python 3.10 or newer, a C++20 compiler, CMake and BLAS development libraries. On Linux, install OpenBLAS and its CBLAS headers. On macOS, install the Xcode Command Line Tools for Accelerate and Metal.

## Install and check the engine

In a virtual environment, run the following from a terminal. The `ase` and `export` extras install everything needed for the [first calculation](quickstart.md).

```bash
git clone https://github.com/SMTG-Bham/TurboMACE.git
cd TurboMACE
python -m pip install ".[ase,export]"
turbomace doctor
```

`turbomace doctor` lists available devices and runs a calculation with a bundled test model. Use `turbomace version` to inspect the compiled options even when the extension fails to load.

## Build for your device

Run these commands from the cloned repository.

| Device | Build |
| --- | --- |
| CPU | Set `TURBOMACE_CUDA=OFF` to skip CUDA detection on a Linux host with a toolkit installed. |
| NVIDIA CUDA | Install a full CUDA toolkit with `nvcc`, cuBLAS and NVRTC, and a compatible host compiler. Use `TURBOMACE_CUDA=ON python -m pip install ".[ase,export]"` to require CUDA. |
| Apple Metal | The macOS build enables Metal when available. Select it at load time with `device="metal", precision="fp32"`. |
| AMD HIP (experimental) | On a Linux ROCm host, select your GPU architecture explicitly. For MI210 use the command below. Check [AMD workflow support](../guide/hip.md) before choosing a simulation driver. |

```bash
TURBOMACE_CUDA=OFF TURBOMACE_HIP=ON python -m pip install ".[ase,export]" \
    -Ccmake.define.CMAKE_HIP_ARCHITECTURES=gfx90a
```

For other toolchains and build flags, see the [developer build recipes](https://github.com/SMTG-Bham/TurboMACE/blob/main/build_tools/README.md) or the [Slurm guide](../guide/hpc.md).

## Install only the interfaces you use

The base installation (`python -m pip install .`) includes NumPy and safetensors. Add `ase` to evaluate ASE structures, `export` to convert checkpoints, `torchsim` to run torch-sim, and `symmetry` for space-group identification. The built-in MD and relaxation drivers also require PyTorch. For a converted model, you can install ASE and PyTorch without installing mace-torch.
