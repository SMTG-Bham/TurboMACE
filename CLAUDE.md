# TurboMACE: working notes

TurboMACE is a standalone, fast inference engine for MACE interatomic potentials. It computes energy, forces and stress.

- **Exporter:** converts a mace-torch model into an op program (a `.tmace` file).
- **Engine:** a C++ engine runs that program with hand-written backward passes.
- **Backends:** CPU (OpenMP + BLAS/Accelerate) and CUDA.
- **Front ends:** a Python API, an ASE calculator, a torch-sim model and a torch autograd op.

## Rules (see CONTRIBUTING.md)
- **Speed first** at every stage; correctness against the accuracy targets is the only thing that outranks it. Benchmark and profile every engine change. `TM_PROFILE=1` prints per-op timings.
- **Clean room.**
  - Do not read or copy code from symmetrix, torch-sim internals, cuEquivariance or openEquivariance.
  - mace-torch is allowed only as the export-time API and the numerical oracle in tests.
  - The reference clones live in `../` (fastMACE/).

## Environment (developer Mac, M1 Max)
- **Conda env:** `turbomace` (arm64, Python 3.12, torch 2.14, mace-torch 0.3.16). Use `/opt/anaconda3/envs/turbomace/bin/python`.
- **OpenMP workaround:** torch's bundled `libomp.dylib` was replaced by a symlink to conda's copy. This avoids the "OMP Error #15" crash from two OpenMP runtimes.
- **Build:** `CONDA_PREFIX=/opt/anaconda3/envs/turbomace pip install --no-build-isolation -e . -Cbuild-dir=build/dev`
- **Tests:** `python -m pytest -q -W ignore tests/`. Currently 71 pass; 26 CUDA tests are skipped on the Mac.
- **e3nn with torch>=2.6:** set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. The tests and the CLI already set it.
- **No CUDA on this Mac.** `scripts/check_cuda_syntax.sh` runs a clang host+device semantic check of `cpp/src/cuda/*.cu` against stubs in `scripts/cuda_stub/`. It is NOT an nvcc build.

## Layout
- `python/turbomace/export/mace_export.py`: the exporter. It probes linear maps, CG coefficients and gates, and reads stored U buffers.
- `python/turbomace/reference/executor.py`: torch reference executor for the op program (validation only).
- `python/turbomace/model.py`: program-to-engine lowering and the `TurboMACE` API (`compute`, `compute_graph`, `compute_torch`).
- `python/turbomace/{ase,torchsim,torch_op,neighbors,embedding}.py`: front ends.
- `cpp/src/engine.cpp`: the executor.
  - Nodes are sorted by species.
  - Edges are sorted by receiver (CSR) with a transpose CSR by sender.
  - Reductions are deterministic.
- `cpp/src/cpu/*`: CPU ops. The `*_host.hpp` headers are shared with CUDA for host-side setup.
- `cpp/src/cuda/cuda_engine.cu`: the CUDA backend (all ops in one file).
- `scripts/cluster/`: `build.sh`, `test.slurm`, `bench.slurm` for the GPU cluster.
- `bench/`: `bench_cpu.py`, `bench_torchsim.py`, `bench_gpu.py`.

## Verified so far
- **CPU engine vs mace-torch:** 24 architecture variants pass (see `tests/test_export_reference.py::VARIANTS`).
  - Exact mode: within 1e-10 eV/atom and 1e-9 eV/Å.
  - Spline mode: within about 1e-8 eV/atom and 2e-6 eV/Å on MACE-MP-medium.
- **Speed:** MACE-MP-medium fp64 on CPU is 20–33× faster than mace-torch for 64–1000 atoms, and 24–29× per step in torch-sim NVT.
- **Chebyshev basis:** mace-torch's version has no autograd, so its forces are wrong. Our Chebyshev forces are checked by finite differences instead.

## NEEDS TESTING
1. **The whole CUDA backend has never been compiled with nvcc or run.** On the cluster:
   - `scripts/cluster/build.sh`, then `sbatch scripts/cluster/test.slurm` (runs `tests/test_cuda.py`), then `bench.slurm`.
   - **Expect compile fixes.** Likely issues: CUDA C++20 flags; the OpenMP flags in the `turbomace_cuda` library (`-Xcompiler=${OpenMP_CXX_FLAGS}`); the large per-thread local arrays in `k_symcon_*` (`kMaxStore=1024`); and shared-memory opt-in sizes in `CConv::prepare`.
   - **Check:** CUDA vs CPU agree to 1e-11; results are deterministic run to run; `TorchSimModel` works on `device="cuda"`.
   - **CUDA paths added after the first CUDA pass:** gate op, `edge_mlp` (Att block), `node_input` (embeddings), materialised conv weights (`WSrc`), and the `n_scaled` energy split.
2. **The CI workflows** (`.github/workflows/ci.yml`, `wheels.yml`) have never run. That covers CPU tests on Linux and macOS, the CUDA compile job in the `nvidia/cuda` container, and cibuildwheel (Linux OpenBLAS, macOS libomp).
3. **Linux CPU build** (OpenBLAS + gcc OpenMP) is untested; only macOS + Accelerate has been built.
4. **Real foundation models beyond MACE-MP-0 medium** have not been run. Missing:
   - MP-0 small, MPA-0 (Density + Agnesi + ZBL), OMAT, OFF23;
   - a real multihead model (e.g. MH-1);
   - a real model using embedding_specs (e.g. OMOL) or the NonLinear block.
   - Synthetic models cover these code paths, but trained weights have not been tried.
5. **Large-system and scale tests:**
   - more than 10k atoms on CPU;
   - more than 2^31 flat feature elements on GPU (int64 offsets);
   - spline table memory with many present elements and element-pair-dependent radials (Agnesi/Soft/NonLinear build ordered or unordered pair tables). The default budget is 512 MB; past it, the CPU falls back to the exact MLP and CUDA throws.
6. **AttResidual performance:** it materialises E×K weights plus stored activations, and that has not been benchmarked. Memory could be large.
7. **torch-sim on GPU** with the Verlet skin and autobatching; **NPT/cell filters** with the skin rebuild criterion (the strain bound in `torchsim.py`).

## STILL NEEDS WRITING
1. **Metal backend (Apple GPU).** This can be developed and tested on this M1 Max.
   - Apple GPUs have **no fp64**, so compute must be fp32, with compensated or fp64-emulated accumulation of energy, forces and stress.
   - Plan: metal-cpp kernels mirroring the CUDA ones (threadgroup per atom, thread per channel); MPS GEMMs; the fp32 spline tables reuse directly.
   - Expose it as `device="mps"` with zero-copy torch MPS tensors.
   - Parity tests against the CPU engine with fp32 tolerances (expected 1e-6 to 1e-5 eV/atom), plus benchmarks against the CPU engine and against mace-torch on MPS.
2. **LAMMPS pair style.** Multi-layer message passing needs ghost-atom feature exchange between layers, or a 2×cutoff ghost recompute.
3. **CUDA performance work** (after the CUDA backend is verified):
   - CUDA graphs for fixed-size steps;
   - neighbour-list graph build on device with CUB, instead of the host sort on rebuild;
   - a torch-allocator workspace callback;
   - fusing small kernels;
   - autotuning threads per block;
   - fp32-feature mode (the engine is fp64-only; plan: template on feature type with fp64 accumulation). This matters most on consumer GPUs.
4. **CPU performance ideas:**
   - store only non-leaf monomials in `symcon` (the CUDA version already does);
   - fuse the sender pass of the conv backward into the receiver pass;
   - Verlet-skin reuse for the plain `compute(atoms)` / ASE path (only torch-sim has a skin today).
5. **Native neighbour list:** it is single-threaded and builds every image explicitly (27N points). Parallelise it, and add a device version for GPU.
6. **Smaller gaps:**
   - the exact radial mode on CUDA (CUDA requires splines);
   - mixed heads within one batch;
   - per-atom virials;
   - a C++ `.tmace` reader (needed for LAMMPS);
   - a torch op with second derivatives or weight gradients (training).
