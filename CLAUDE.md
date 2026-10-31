# TurboMACE: working notes

TurboMACE is a standalone, fast inference engine for MACE interatomic potentials. It computes energy, forces and stress.

- **Exporter:** converts a mace-torch model into an op program (a `.tmace` file).
- **Engine:** a C++ engine runs that program with hand-written backward passes.
- **Backends:** CPU (OpenMP + BLAS/Accelerate), CUDA and Metal (fp32 only), in fp64 or fp32 feature precision (`precision="fp64"|"fp32"`). CPU/CUDA and Metal host-array geometry/outputs are float64; resident MPS geometry/outputs are float32. Spline coefficients are double for fp64 CPU/CUDA and float for fp32/Metal.
- **Front ends:** a Python API, an ASE calculator, a torch-sim model and a torch autograd op.

## Rules (see CONTRIBUTING.md)
- **Speed first** at every stage; correctness against the accuracy targets is the only thing that outranks it. Benchmark and profile every engine change. `TM_PROFILE=1` prints per-op timings.
- **3% gate:** a PR that touches the engine reports wall time, atom-steps/s and peak memory, and a regression above 3% must be justified. Check it with `python -m bench.suite compare baseline.json candidate.json` on the same hardware and configuration, on an otherwise idle machine. Shared CI runners check execution and accuracy, not timing.
- **Clean room.**
  - Do not read or copy code from symmetrix, torch-sim internals, cuEquivariance or openEquivariance.
  - mace-torch is allowed only as the export-time API and the numerical oracle in tests.
  - symmetrix and torch-sim may be used as black boxes (public API, benchmark numbers) only.
  - Keep any local clones of those projects outside this repository.
- **Docs:** a change to a backend, option, environment variable, fallback or behaviour contract updates the text in the same change: `README.md` (Options, Status, Environment variables, Performance), `docs/` (`workflow/configuration.md` incl. the fallback table, `compute.md`, `validation.md` contracts and known limits, `faq.md`, `performance.md`, `installation.md`, `index.md`), `PERF_NOTES.md`, `bench/README.md`, this file and `TODO.md`.
- **Git:** do not add AI co-author or "generated with" lines to commits, PRs or issues. A commit that works on a GitHub issue ends its title with `#<issue number>` (one commit per issue where practical).

## Environments

### Developer Mac (M1 Max)
- **Conda env:** `turbomace` (arm64, Python 3.12, torch 2.14, mace-torch 0.3.16). Use `/opt/anaconda3/envs/turbomace/bin/python`.
- **OpenMP workaround:** torch's bundled `libomp.dylib` was replaced by a symlink to conda's copy. This avoids the "OMP Error #15" crash from two OpenMP runtimes.
- **Build:** `CONDA_PREFIX=/opt/anaconda3/envs/turbomace pip install --no-build-isolation -e . -Cbuild-dir=build/dev`
- **No CUDA on the Mac.** `scripts/check_cuda_syntax.sh` runs a clang host+device semantic check of `cpp/src/cuda/*.cu` against stubs in `scripts/cuda_stub/`. It is NOT an nvcc build and cannot catch NVRTC or runtime issues.

### BlueBEAR (Linux, A100)
- **Modules:** `source scripts/cluster/env.sh` (bear-apps 2024a: CUDA 12.6.0, CMake, OpenBLAS, PyTorch 2.7.1 CUDA). Torch, CUDA and OpenBLAS must come from BEAR Apps, not pip. Do not `module purge` without reloading `bear-apps/2024a/live`.
- **Venv:** `.venv-cluster/` (git-ignored) layered on the module PyTorch. mace-torch is installed in it.
- **Build:** `bash scripts/cluster/build.sh` (CPU+CUDA, sm_80). Incremental rebuild: `TURBOMACE_CUDA=ON pip install --no-build-isolation -e . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80 -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" -Cbuild-dir=$PWD/build/cuda`.
- **GPU jobs:** pass your project with `sbatch --account=<project>`; QOS `bbgpu`, one A100 (`--gpus=1`). Login nodes have no GPU. Per-user GPU limits apply.
  - Batch: `sbatch --account=<project> scripts/cluster/test.slurm`, `scripts/cluster/bench.slurm`. The relax and MD scripts (`relax_*.slurm`, `md_gpu.slurm`) also need the Python environment: `sbatch --account=<project> --export=ALL,TM_ENV=<python env> ...` (BlueBEAR does not copy the shell's variables into a job, so pass them with `--export`; see the script headers).
  - Dev loop: reserve once with `sbatch --wrap "sleep 14400"`, then run each step with `srun --jobid=<id> --overlap <script>`. Cancel the reservation when done.
  - Scripts must live on RDS, not node-local `/tmp`, or compute nodes will not see them.
- **Runtime libraries:** the CUDA module needs `libnvrtc` and `libcuda` at import time.
- **Git push from a node without `credential-manager-core`:** `GIT_TERMINAL_PROMPT=0 git -c credential.helper='!gh auth git-credential' push`.

### Conda CPU workflow (Linux or Apple Silicon)
- `make dev` (or `bash build_tools/create_env.sh`) creates `.conda/dev` (Python 3.12, OpenBLAS, torch 2.8 CPU, mace-torch 0.3.16). `make build` rebuilds the extension, `make test` runs the CPU tests on one thread, `make bench-smoke` / `make bench-cpu` run the benchmark matrices, `make snapshot` records the exact dependencies.
- The build is a portable Release CPU build by default (`TURBOMACE_CUDA=OFF`, `TURBOMACE_NATIVE=OFF`). Builds record compiler and BLAS/OpenMP hashes under `build/provenance/`; `bench.suite compare` requires that record. After a plain `pip install -e .`, run `python build_tools/record_build.py --build-dir <dir>`.
- Reports under `bench/results/` and logs under `build/` are git-ignored; archive useful baselines deliberately.

### Both
- **e3nn with torch>=2.6:** set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. The tests and the CLI already set it.
- **Models:** MACE-MP-0 medium is fetched into `~/.cache/mace/` by `mace_mp(model='medium')`. The GPU benchmarks use a MACE-OMAT-0 medium model.

## Commands
- **All CPU tests:** `python -m pytest -q -W ignore tests/ -m "not cuda and not slow"`.
- **CUDA tests (GPU node):** `python -m pytest -q -W ignore tests/test_cuda.py` (CUDA vs CPU engine, fp32 vs mace-torch, determinism, graph replay) and `tests/test_torchsim.py`.
- **One test:** `python -m pytest -q -W ignore tests/test_cuda.py -k <name>`.
- **Benchmarks:** `python -m bench.suite list|run|compare --config bench/configs/<name>.json`. Configs: `smoke` (5 cases), `cpu` (22), `cuda` (15), `torchsim` (7, mixed CPU/GPU), `scaling` (9, heavy CPU). Seeded synthetic models need no download. Compare the same scope (`graph`, `e2e`, `ase`, `torchsim`, `neighbors`), outputs, batch size, device and precision. The older scripts `bench/bench_cpu.py`, `bench_gpu.py`, `bench_torchsim.py` are what `bench.suite` wraps. Profile with `TM_PROFILE=1`.
- **Latest full test counts (28 October follow-up):** CPU-only environment 651 passed/322 skipped under each of `base`, `v3`, `v4`; CUDA environment 885 passed/88 skipped (87 Metal/MPS, one optional alchemiops comparison). Includes slow qualification and a cached checkpoint. See `docs/workflow/validation-2026-10-28.md` for scope, commands and unresolved timing gates. Run the suite under each module too: `TM_ISA=base`, `TM_ISA=v3` (the default picks `v4` on AVX-512 machines).
- **CPU optimisation loop:** reserve an exclusive node on `icelake-shared` (the PyTorch module only exists for Ice Lake and A100 nodes) and run steps with `srun --jobid=<id> --overlap -n 1 -c 16 <script>`. **Always pass `-n 1`**: without it `srun` launches several copies of the command and the benchmarks fight each other. Profile with `TM_PROFILE=1` aggregated over calls; check why a loop is slow with `g++ -O3 -march=native -fopt-info-vec-missed` (fused 8-lane accumulator loops were silently scalar). Compare against symmetrix on the same node, not across jobs.
- **Timing GPU changes:** use event-timed steady-state loops (30+ calls after warm-up). A single first call per process can stall about 10 ms. Nsight counters are not permitted on BlueBEAR (`ERR_NVGPUCTRPERM`); use torch.profiler/CUPTI kernel times or `TM_PROFILE=1`.

## Environment variables
| Variable | Effect |
|---|---|
| `TM_PROFILE=1` | Per-op timings (CPU) and CUDA-event timings per op (GPU). `TM_PROFILE` and `TM_DEBUG` are on unless unset, empty or `0`, on both backends (`env_flag` in `turbomace/env.hpp`) |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (CUDA) / model-specialised kernels (Metal) and use the generic ones |
| `TM_GRAPH=0/1` | Force CUDA graph replay off/on (default: automatic under 256 atoms) |
| `TM_PLAN=0` | CUDA: every node value in its own buffers instead of the lifetime-planned arena (A/B, debugging); also no tiling |
| `TM_DEVICE_GRAPH_EDGES=n` | CUDA: build the internal graph on the GPU from `n` edges up (default 262144; `1` forces it, for testing) |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy (CUDA also: tile choice, tiled layers' kept/replayed values, each gradient's first writer) |
| `TM_TILE_KEEP=0/1` | CUDA: initial `engine.keep_tiles` (0 replay, 1 keep tiled layers' backward reads; default automatic) |
| `TM_RECV_CPT`, `TM_SEND_CPT`, `TM_FWD_CPT` | CUDA: channels per thread in the NVRTC conv receiver/sender/forward kernels (default 2, 2, 1 when C is a multiple of 64; A/B only) |
| `TM_ISA=base\|v3\|v4` | Force the CPU instruction-set module (default: best supported) |

## Layout
- `python/turbomace/export/mace_export.py`: the exporter. It probes linear maps, CG coefficients and gates, and reads stored U buffers.
- `python/turbomace/reference/executor.py`: torch reference executor for the op program (validation only).
- `python/turbomace/model.py`: program-to-engine lowering and the `TurboMACE` API (`compute`, `compute_graph`, `compute_torch`). `precision` picks `Engine`/`EngineF32` (CPU) or `CudaEngine`/`CudaEngineF32` (CUDA). On CUDA, `compute` uses the GPU neighbour list from 128 atoms per call (`_CUDA_NL_MIN_ATOMS`; the GPU path costs ~0.9 ms fixed per call) and chunks under the relax atom budget with OOM back-off.
- `python/turbomace/{ase,torchsim,torch_op,neighbors,embedding}.py`: front ends.
  - `torchsim.py` keeps a Verlet-skin neighbour list, does one device sync per step, and caches the system/species keys. Its strain-aware skin rule lives in `neighbors.skin_reference`/`skin_bound`, shared with the relaxer.
- `python/turbomace/relax/`: batched relaxation without torch-sim (`relax(structures, model, ...)`, see `docs/workflow/relax.md`; open items and how to pick the work up are in `TODO.md`).
  - `cell.py`: log-strain cell variable, fixed-order `expm`, Fréchet derivative.
  - `optimizers.py`: FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, BFGS on packed rows with a per-system live mask.
  - `driver.py`: queue, in-flight refill (`refill="auto"` is a ski-rental rule), one host sync per step.
  - Clean room: written from the papers. torch-sim and ASE are oracles in tests and benchmarks only. Do not read PhaseFinder's `fastrelax.py`, which was written against torch-sim internals.
  - Tests use a duck-typed Lennard-Jones model (`tests/relax_helpers.py`).
- `python/turbomace/md/`: batched molecular dynamics without torch-sim (`md(structures, model, ensemble=...)`, see `docs/workflow/md.md`).
  - `integrators.py`: velocity Verlet, Langevin BAOAB, Bussi stochastic velocity rescaling, Maxwell-Boltzmann initialisation; all per system on packed batches, no host sync.
  - `driver.py`: fixed batches under the atom budget (every structure runs the same steps, so no refill), skin neighbour list with one host sync per step, async log/trajectory copies, non-finite and out-of-memory handling. It imports the budget, OOM and spline-group helpers from `relax/driver.py`.
  - Clean room: written from the papers cited in `integrators.py`; ASE and torch-sim are black-box oracles in tests and benchmarks only (do not read their MD sources).
  - Tests: `tests/test_md.py` (NVE vs ASE `VelocityVerlet`, canonical sampling, batching invariance, skin reuse). Benchmarks: `bench/compare_md.py`, `bench/sweep_md.py`, `scripts/cluster/md_gpu.slurm`; `bench/diagnose_md_thermostat.py` checks thermostat temperatures (a hot mean over the first picosecond of strained starts is relaxation heat, not a thermostat error).
- `cpp/src/engine.cpp`: the executor.
  - Nodes are sorted by species.
  - Edges are sorted by receiver (CSR) with a transpose CSR by sender.
  - Reductions are deterministic.
- `cpp/src/cpu/*`: CPU ops. The `*_host.hpp` headers are shared with CUDA for host-side setup.
- `cpp/src/metal/`: the Metal backend (Apple GPUs). `kernels.hpp` holds the MSL source (compiled at run time with `newLibraryWithSource`, no offline Metal toolchain), `metal_engine.mm` the engine; Python binding in `cpp/bindings/metal_binding.cpp`, tests in `tests/test_metal.py` (marker `metal`).
  - Two entry points: `compute` (host float64 arrays, as above) and `compute_device` (torch MPS tensors in place: buffer handle + storage offset, float32 only; geometry, spline location, dE/dvec, forces and virial are GPU kernels in `kernels.hpp::kDevice`, energies use compensated sums; the spherical-harmonics source is `sph_harm_gen.hpp` converted for MSL by CMake into `build/.../generated/sph_msl.hpp`). `torch.mps.synchronize()` runs before each call. The torch-sim model keeps the neighbour list and skin test on the host in float64.
  - GPU runs the float32 network in one command buffer (generic ports of the CUDA kernels, MPS GEMMs). Float64 on the host (unified memory): edge geometry and spherical harmonics, spline-row location (`loc_idx/loc_t/loc_ih` per edge), energy sums, dE/dvec, forces, virial. Same host-pointer API as the CPU engine.
  - Shader struct mirrors in `metal_engine.mm` must match `kernels.hpp` (4-byte members only). Scalar kernel arguments must have exactly the declared width (`L()` = long, `I()` = int, `F()` = float).
  - Link needs `-U,_openblas_set_num_threads` on macOS (weak symbol in `blas.cpp`); set in `CMakeLists.txt`.
- `cpp/src/cuda/cuda_engine.cu`: the CUDA backend (all ops in one file, about 2800 lines).
  - It is compiled twice: `cuda_engine_f32.cu` defines `TM_REAL float` and includes it, so fp64 lives in namespace `d64` and fp32 in `f32`. A change to one is a change to both; build and test both.
  - Conv layers and the symmetric contraction have NVRTC-generated, model-specialised kernels (`gen_recv_src`, `gen_fwd_kernel`, `gen_send_kernel`, `gen_src`). The generic kernels are the fallback and the reference.
  - CUDA graph capture runs on an engine-owned non-blocking stream; do not capture on the legacy default stream.
  - Node values (data and gradients) live in one arena planned by lifetime (`CudaEngineImpl::plan`, #22). Each op declares the forward data its backward reads (`COp::bwd_reads`); a new op, or a backward that starts reading another value, must update it or the buffer may already be reused. Gradients are zeroed when their lifetime starts (`zero_before`), and every backward must accumulate (`+=`) into input gradients. `tests/test_cuda_memory.py` checks bit identity against `TM_PLAN=0`. `memory_report()` gives device bytes by category (#20).
  - Checkpointing (`engine.checkpointing`, #24): the planner's schedule is a list of events (forward ops, backward start, then per op in reverse an optional replay block and its backward). Segments start at each conv; for the middle segments the ops producing what that segment's backward reads are replayed before it, with a second (replay) data buffer per replayed value and the data pointer switched at the replay and reset at the next forward. Replayed ops must stay pure (no state beyond their outputs and own workspaces).
  - Receiver tiling (#25-#34): a segment that is a conv followed only by row-local ops (`row_local_ops`) can run over tiles of receivers (`tile_rows`, or `auto_tile` when the dry-run plan does not fit). Ops see the graph through `GView` (`E.gv`, receivers `0..N-1` of the view, `n0`, `NH` for graph-sized inputs such as the conv's H, per-tile sender lists); untiled runs use the full view and stay bit-identical. Inside a tiled segment values are tile-local (tile arena, planned by lifetime over one tile's schedule) or proxied (graph-sized, rows copied in and out per irreps block). The backward pass either copies back per tile what the tile's backward reads (`TSeg::keep`, graph-sized `keep_glob` buffers in the node arena, filled by each tile's forward; `keep_tiles`/`choose_keep`: when the dry-run plan with them fits) or replays per tile the ops producing it; the conv sender pass adds into dE/dH from per-tile sender lists (fixed order, no atomics). Tiled plans move row-local ops into the earliest layer holding their inputs (readouts) and edge-only ops (ZBL) into their consumer's layer (`reorder_ops`; untiled plans keep the program order). When every layer is tiled (`geo_tiled`), edge geometry, harmonics, dE/dr and dE/dvec are per tile, forces and the per-atom virial are accumulated per tile, and the receiver array, sender transpose and per-system edge lists are not kept (kernels find an edge's receiver with `csr_row`). New edge-reading kernels or ops must handle the tile view and a missing receiver array.
  - Memory/speed trade-offs (#35), one switch each, no profiles: `lazy_tile_lists` (`lazy_mode`, `choose_lazy`: each tile's sender lists built in the backward pass by `tile_lists`, a CUB sort of the tile's edges and one host sync per tile and pass; kernels read the lists through `gv`), `keep_narrow` (`narrow_keep`: replaying tiled layers keep values up to that width instead of replaying their producers), `recompute_inputs` (the planner recomputes a replaying layer's graph-sized inputs that the pre-conv ops make from graph inputs alone just before the layer's backward: `replay_before[ts.last]`, run at the start of the tiled block; `data_cur` is the buffer a value's data is in now), `regrow_tiles` (when no tile size meets the chooser's margin, the first call records the free memory at its end, `last_free_after`, and the next call regrows the tiles once: `chosen_fallback`, `regrown`). Each must keep results bit-identical at a fixed tile size (`tests/test_cuda_tiling.py`). `node_virial` (default -1: per-system virial sums per tile, `k_tile_sys_virial` into `vir_acc`, when tile lists are lazy; else the per-atom `w_node`). `sender_chunk_rows` (#36, default 0): untiled runs do the conv sender pass per block of receivers with `build_sender_lists` lists (`chunks`, `c_*`); results change at rounding level.
  - Large graphs (>= `TM_DEVICE_GRAPH_EDGES`, 2^18) are built on the device with CUB stable radix sorts in the host build's order (`build_graph_device`); `prepare_graph` makes the engine own a graph with packed image shifts (`ish8`/`ishp`, internal order, no `edge_perm`), and `compute_torch` then takes `sender=receiver=shifts=None` with `cells`; int32 `shifts` with `cells` are image indices formed into vectors by the geometry kernels. `release_workspace` frees the arena and tile buffers (callers do this before large neighbour-list builds).
- **CPU fp32:** every CPU translation unit is compiled twice. `engine.cpp` and `cpu/*.cpp` build the float64 engine in `turbomace`; the `*_f32.cpp` twins define `TM_CPU_F32` first and build the float32 engine in `turbomace::f32` (`precision.hpp`: `TM_PREC_BEGIN/END`). Type-independent code (`Irreps`, `Params`, `Options`, `Graph`, `build_graph_host`, `poly_cutoff`, the activation templates) stays outside those markers and is defined once. Host-side setup (spline tables, radial MLP, ZBL, symcon coefficient tables, weights) is float64 in both builds and is converted on load (`cvt<real>`). BLAS lives in `cpu/blas.cpp` (compiled once, double and float overloads). The Python binding is instantiated per precision from `engine_binding.hpp`. CUDA TUs never define `TM_CPU_F32`, so they still see `real = double`. A change to a CPU op is a change to both builds; build and test both.
- **CPU ISA modules:** the same sources are built as `_core` (baseline x86-64), `_core_v3` (`-march=x86-64-v3`) and `_core_v4` (`-march=x86-64-v4`, 256-bit vectors) when `TURBOMACE_ISA_VARIANTS` is AUTO/ON (x86-64, not native, not macOS). They are separate extension modules, not separate namespaces, because inline functions compiled with different `-march` flags would be merged by the linker and could execute illegal instructions. `python/turbomace/_isa.py` imports the best one the CPU supports (`/proc/cpuinfo` flags; `TM_ISA` overrides); CUDA and the neighbour list always use `_core`. Never add code that is shared between modules through a header-only static/inline definition without checking it lives per module.
- **CPU kernels:** `cpu/simd.hpp` has portable 32-byte vector-extension SIMD (`TM_SIMD_BYTES`). The conv groups CG entries by (M, m1) pair with `T[p] = sum cg*Y`, the channel count is a template constant for C = 128/64/32, and the fused receiver kernels use explicit SIMD. GEMMs go through `blas::gemm_rows` (rows split over the OpenMP threads, OpenBLAS forced single-threaded).
- `scripts/cluster/`: `env.sh`, `build.sh`, `test.slurm`, `bench.slurm` for BlueBEAR.
- `bench/`: the benchmark suite and configs. `PERF_NOTES.md` has profiles, results and what did not work.
  - Published comparison numbers come from archived sets in `bench/baselines/<set>/` (JSONs + `manifest.json`) through `python -m bench.report`, which writes `docs/_generated/benchmarks.md`, `docs/_static/benchmarks/*.svg` and the README block between the `benchmarks:start`/`end` markers. Do not edit those by hand; `--check` verifies them.
- `build_tools/`: Conda environment, build and provenance scripts. `Makefile`: the targets above.

## Verified so far
- **CPU engine vs mace-torch:** 24 architecture variants pass (see `tests/test_export_reference.py::VARIANTS`).
  - Exact mode: within 1e-10 eV/atom and 1e-9 eV/Å.
  - Spline mode: within about 1e-8 eV/atom and 2e-6 eV/Å on MACE-MP-medium.
- **CUDA (nvcc 12.6, A100):** all CUDA and torch-sim GPU tests pass. CUDA agrees with the CPU engine (magnitude-scaled tolerance) and with mace-torch, and results are deterministic run to run. fp32 mode matches mace-torch to about 2e-5 eV/atom and 2e-4 eV/Å (`test_cuda_fp32_matches_mace`).
- **CPU fp32 (`precision="fp32"`):** 16 tests pass (nine model variants against mace-torch at 2e-5 eV/atom, 2e-4 eV/Å, 2e-5 on stress; agreement with the fp64 engine; exact radial mode; determinism), and the CUDA suite still passes with the shared headers changed. Only synthetic models so far; accuracy on real checkpoints and the speed-up are measured separately.
- **Linux CPU build** (OpenBLAS + gcc OpenMP) builds and passes the CPU tests.
- **Speed:**
  - MACE-MP-medium fp64 on CPU: 20–33× faster than mace-torch for 64–1000 atoms.
  - MACE-OMAT medium on one A100, atom-steps/s against the symmetrix serial figure at the same precision: 1.9–2.5× serial and 2.6–4.4× batched ×8 through torch-sim. The README has the table; the numbers are from one GPU model and one system.
- **CPU performance (Ice Lake Xeon 8360Y, native build, MACE-OMAT-0 medium, graph-only):** faster than symmetrix-xl 0.1.1 (same node, fp64 and fp32, 1/4/16 threads, 40-1080 atoms) by 1.11-2.5x. fp32 is 1.9x faster than fp64. The baseline-ISA module is 1.4-1.7x slower than native; AVX2+FMA (`v3`) and AVX-512 (`v4`) are within 2-9% of native, and `v4` is at most about 4% faster than `v3`. The README has the table.
- **Validation history (independent audit, 27 Oct 2026, RTX 4080 SUPER, CUDA 12.4):** 445 tests pass on GPU, both benchmark matrices pass their execution and accuracy gates, and the `k_conv_fwd` race (below) is fixed. The audit's timing comparison against older reports flagged 9 of 15 CUDA and 2 of 22 CPU cases above 3%, but it ran on a shared, busy host and is not evidence either way; use a controlled `bench.suite compare`.
- **Metal vs symmetrix-xl 0.1.1 (M1 Max, 28 Oct 2026, MACE-style synthetic model 128x0e+128x1o, lmax 3, r_max 5, Si diamond cells with ASE calculators and a 0.5 A skin, energy + forces + stress, fp32, median of 6 steps).** symmetrix has no Metal backend, so its best CPU configuration is the reference: Kokkos-OpenMP with the execution JIT compiled by Homebrew g++-16 (Apple clang cannot compile the JIT source), `OMP_PROC_BIND=spread OMP_PLACES=threads`, 8 threads (4: 7.7k, 10: 10.6k atom-steps/s). 512 atoms: symmetrix 12.9-13.9k, TurboMACE CPU fp32 15.5k, TurboMACE Metal 20.3k atom-steps/s. 1728 atoms: symmetrix 13.8k, TurboMACE CPU 17.4k, Metal 18.0k. After the symmetric-contraction tiling and fast-math specialised kernels, Metal reaches 26.6k (512) and 33.9k (1728) atom-steps/s, so 2.0x and 2.5x symmetrix; after the float4 table layout, hoisted loads and the depth-first symmetric contraction 42.6k and about 50k (3.3x and 3.6x). Symmetrix without JIT (`streamed_edges="non-compiled"`) is 2.8k at 8 threads and serial non-Kokkos about 0.5k. Reproduce: build symmetrix-xl in a venv with `SYMMETRIX_KOKKOS=ON`, conda-forge gfortran on PATH, `CXXFLAGS="-include shim"` for the missing `std::assoc_legendre` of libc++, and a `symmetrix` symlink in the sdist root for an include path; set `CXX=g++-16` at run time.
- **Chebyshev basis:** mace-torch's version has no autograd, so its forces are wrong. Our Chebyshev forces are checked by finite differences instead.

## NEEDS TESTING
1. **The CI workflows** (`.github/workflows/ci.yml`, `wheels.yml`) have never run. That covers CPU tests on Linux and macOS, the CUDA compile job in the `nvidia/cuda` container, and cibuildwheel (Linux OpenBLAS, macOS libomp).
2. **Real foundation models beyond MACE-MP-0 medium and OMAT medium** have not been run. Missing:
   - MP-0 small, MPA-0 (Density + Agnesi + ZBL), OFF23;
   - a real multihead model (e.g. MH-1);
   - a real model using embedding_specs (e.g. OMOL) or the NonLinear block.
   - Synthetic models cover these code paths, but trained weights have not been tried.
3. **Large-system and scale tests:**
   - ~~more than 10k atoms on CPU~~ (done: 27k atoms on CPU fp64/fp32 and Metal in `tests/test_scale.py`, 64k checked by hand: energy per atom of a perfect crystal is size independent to 1e-13 on CPU fp64 and 2e-9 on Metal, 2 s for 64k atoms on CPU, 0.4 s on Metal, 4.6 GB and 1 GB resident);
   - more than 2^31 flat feature elements on GPU (int64 offsets);
   - spline table memory with many present elements and element-pair-dependent radials (Agnesi/Soft/NonLinear build ordered or unordered pair tables). The default budget is 512 MB; past it, the CPU falls back to the exact MLP and CUDA/Metal throw.
4. **AttResidual performance:** it materialises E×K weights plus stored activations, and that has not been benchmarked. Memory could be large.
5. **torch-sim on GPU in long runs:** autobatching with the Verlet skin, and NPT/cell filters. The neighbour list is reused under a changing cell with the rule `2u + eps (r_max + skin) < skin` (`u` = displacement relative to the affinely deformed reference positions, `eps` = ||C0^-1 (C - C0)||); it is rigorous for every pair not in the list (the old bound based on stored image shifts was not). Long-run pressure bias across rebuilds is not qualified (see `docs/workflow/validation.md`). The same rule is `SkinGraphBuilder` on the ASE path; change them together and keep the mutation-checked adversarial tests (`tests/test_skin_neighbors.py`, `tests/test_torchsim.py`).
6. **NVRTC fallback paths:** a fresh-process regression runs the generic kernels (`TM_JIT=0 TM_GRAPH=0`) for fp32 `corr4`/`residual` and fp64 `corr4`/`att`. The automatic fallback for very large monomial sets (`cuda_engine.cu`, `gen_src`) is still not exercised.

## Validation gotchas and contracts
- **Sanitizer coverage (2026-10-28, A100, CUDA 12.6, compute-sanitizer 2024.4, small test systems):** `sbatch scripts/cluster/racecheck.slurm` runs the tool over both paths. On the NVRTC-specialised path (the default) racecheck reports 0 hazards for fp64 and fp32 `corr4`, `residual` and the attention variants (specialised symmetric contraction), with and without CUDA-graph replay; synccheck and memcheck report 0 errors on fp64 `corr4`. The specialised forward and sender kernels use no shared memory (registers only) and the receiver kernel uses shared memory with block-wide reductions, so racecheck is meaningful for the receiver and the generic kernels. Not covered: large systems (sanitizer runs are too slow), the Att-block materialised-weight path beyond the `att` test, and multi-GPU.
- **Run the generic CUDA path too.** A fresh process with `TM_JIT=0 TM_GRAPH=0` exposed a race in `k_conv_fwd`: warps could overwrite the single-buffered input features and weights for the next edge while others still read the previous one (fp32 `corr4` error 0.0055 eV/atom). The default JIT path hid it. A block barrier after consumption fixed it. After any conv-kernel change, run the CUDA tests on both paths and run `compute-sanitizer --tool racecheck` on fp32 `corr4`, fp64 `corr4` and fp64 `att`.
- **Behaviour contracts** (these raise now; do not loosen them silently):
  - `precision` other than `"fp64"`/`"fp32"`, an unsupported `device` or `radial`;
  - `radial=` / `spline_tol=` on the ASE calculator or the torch-sim model that conflict with an already loaded model (they used to be silently ignored; `as_model` in `model.py` is the single rule);
  - coincident atoms, including periodic images, in native neighbour builders and checked engine evaluations (exact zero displacement from the original positions, not after wrapping); CUDA `compute_torch` needs `check_geometry=True` or an explicit engine check for a synchronous error;
  - a missing `atoms.info` model feature with no default (it used to be filled with 0);
  - `create_graph=True` / Hessians (higher-order autograd is unsupported);
  - invalid public tensor/array metadata (device, dtype, layout, shapes) before array access, and invalid spline options; graph index contents and cross-system edges are checked natively on graph rebuild before cached graph state is mutated. The low-level CUDA pointer API still trusts its buffer metadata.
- **Fallbacks must warn.** Any path that silently takes a slower fallback (spline tables over budget, generic CUDA kernels, a lower ISA module) records a notice in the engine (`Engine::notify` / `CudaEngineImpl::notify`) which `TurboMACE._flush_notices` emits once as a `TurboMACEWarning` (`TurboMACE.notices`). Add a notice, a test in `tests/test_fallback_warnings.py` and a row in `docs/workflow/configuration.md` when you add a fallback. Choices the user made (`radial="exact"`, `TM_JIT=0`) do not warn.
- **Cache keys:** ASE results are invalidated when charge/spin or other embedding features change. Callers must advance the graph version when topology, species or system mappings change. The low-level CUDA pointer API is a trusted interface.
- **Per-atom energies** are available from `compute()`, the ASE `energies` property and the CUDA `compute_torch` path.
- **Spline options:** changing the radial mode or options on a prepared engine now rebuilds the tables (before, a prepared CPU engine kept the old spline tables, about 1.8e-6 eV/Å off).

## Qualification set (issue #7)
`tests/qualification/` holds the named set with fixed criteria (parity, finite-difference consistency, smoothness scans, invariances, rejection, dynamics; baselines in `bench/baselines/`). Use `qual.check(item, case, achieved, tol)` so the margin lands in `build/qualification/results.md`. Run it after any engine change; see `docs/workflow/validation.md`. CUDA-versus-CPU parity is relative (1e-9) because the AVX CPU modules sum in a different order from CUDA.

The [28 October follow-up](docs/workflow/validation-2026-10-28.md) records stored-spline,
offset and geometry fixes, allocation-failure injection, the checkpoint bond scan,
2000-step CPU Berendsen NPT list agreement, and eight independent paired CPU
Langevin replicas. The 23 CPU/17 CUDA benchmark cases pass accuracy/execution;
8 CPU/4 CUDA timings exceed the 3% gate on the shared desktop host. Retain these
correctness fixes, but obtain controlled measurements before performance sign-off.

## Qualification backlog (27 Oct 2026 audits)
Correctness and qualification first, then performance experiments. The original audit files were folded into this section.
1. **E16, spline continuity after storage.** FP64 CPU/CUDA coefficients now remain double; FP32/Metal retain float. Refinement checks quarter/midpoints; `spline_error` samples stored polynomial values/derivatives after rounding in double arithmetic, excluding backend evaluation roundoff. Unmet interval-cap and stored-error targets warn. Native tests check both sides of knots. FP32 rounding and non-C2/Hessian convergence remain open; do not interpret the diagnostic as a global energy/force bound.
2. **E17, undefined geometry.** CPU/Metal evaluations and CUDA `compute_graph` now reject invalid geometry on each call, including isolated nonfinite positions and unrepresentable distances. CUDA `compute_torch` keeps its asynchronous default: use `check_geometry=True`, or call the engine checker before another evaluation, for synchronized recoverable errors. Native CUDA neighbor validation covers empty-cell inputs too. Unchecked pointer APIs still require valid buffers and topology/version management.
3. **E18, checkpoint cutoff screening.** Some synthetic source models (nonlinear, nonlinear_mixed, attention) already jump at the cutoff in original MACE; that is source-model behaviour, not a conversion error. Run bond scans (dimers and crowded bonds) through mace-torch, CPU exact, spline and GPU for each real checkpoint, tracking energy, force, work consistency and topology changes.
4. **Allocation failure:** a CUDA out-of-memory error (`cuda_detail::OutOfMemory`: `cudaMalloc` or cuBLAS) resets the engine's graph, graph version and prepared tables and leaves it usable, which the OOM back-off in `relax`/`md`/`compute` relies on; other CUDA runtime failures invalidate the engine and require reload; capture cleanup, constructor resources and NVRTC module/program ownership are exception-safe. Tests inject `cudaMalloc` failure after capture: out of memory leaves the same engine correct, another error code rejects reuse until a fresh engine is loaded (`tests/test_cuda_resources.py`). Transactional recovery from other runtime failures remains unsupported. Caller arithmetic can still overflow before `ensure`. Very large valid image enumerations need resource-admission limits; partial-PBC native cells still need a fully invertible cell.
5. **fp32 total energies with large atomic offsets:** CPU/CUDA now assemble final energies in double, independently of float feature storage; Metal host outputs preserve double offsets too. Regression tests compare offset changes, node/system energies and unchanged derivatives. Resident MPS outputs remain float32 and cannot preserve sub-ULP interaction changes; compensated total sums need not equal sums of already-rounded node outputs.
6. **Before trusting accelerated simulations:** E19 phonon/Hessian convergence with displacement sweeps (cubic Hermite is not generally C2); E20 pressure bias across neighbour rebuild cycles (needed before NPT); E21 ensemble distributions and effective samples per second, not mean temperature or short NVE runs.
7. **Numerical controls worth keeping in the qualification suite:** independent-system translation, rotation, permutation and batch-splitting tests. Translating by 1e9 Å moves exact forces about 3e-8 eV/Å (conditioning from subtracting large coordinates, not broken invariance); compare wrapped coordinates plus image counters for long trajectories.

### Research experiments (unscheduled)
- **E22 two channels per CUDA thread** (reuse spline location, spherical harmonics and CG-times-harmonic terms across channel u and u+32). Already on the CUDA list below. Compare 1, 2 and (if registers allow) 4 channels per thread, collecting registers, spills, occupancy and L2/DRAM traffic. Keep it only for at least 5% complete-call gain beyond noise, otherwise retain the existing path.
- **E23 exact edge-aligned SO(2) convolution** (Passaro and Zitnick, ICML 2023). It is algebraically equivalent to the full convolution only if every angular component, path and learned weight is kept; truncating orders or changing the radial network/nonlinearity changes the model. Low-order, channelwise specialised kernels may beat it. Build a one-operator reference prototype first.
- **Exploratory:** E24 Wigner-6j recoupling eligibility, E25 grid contractions (SCALE-CG assumes fixed CP rank), E26 shared geometry for committees and calibrated uncertainty, E27 heat current and seeded reverse passes, E28 multiple time stepping with an exact residual split, E29 explicit long-range capability (charge-conditioned local MACE is not an electrostatic model).
- Require any improvement to show up in the complete declared workload at the same numerical budget, including memory and repeated-timing uncertainty.

## STILL NEEDS WRITING
1. **Metal backend, remaining work.** Done: `device="metal"` (fp32), model-specialised conv/symcon kernels (`specialise.hpp`, compiled with fast math: pure multiply-adds, so the compiler fuses FMAs; `TM_FASTMATH=0` turns it off), conv backward as separate receiver and sender passes (a fused variant that stores dE/dh per edge in the receiver pass, `TM_FUSE=1`, is 25-40% slower now that spline rows are float4: the extra accumulators in the receiver kernel cost more than the sender pass they save), symmetric contraction tiled 8 atoms x 32 channels with the coefficient table staged in threadgroup memory (the table is shared by all atoms of an element, so reloading it per atom was bandwidth bound), zero-copy torch MPS tensors (`compute_device`, float32), `TorchSimModel` and `torch_op.energy` on `mps`. `TM_TIMING=1` prints host/encode/GPU/post times per call, `TM_PROFILE=1` per-op GPU times (with the conv receiver/sender split), `TM_DEBUG=1` the pipeline limits (max threads per group is a register-pressure indicator).
   - Also done: spline rows are stored interleaved (`[column][4 coefficients]`) so one float4 load fetches a column (the receiver pass was bound by table loads: 24 ms -> about 10 ms, forward conv 6.5 -> 1.1 ms); the receiver kernel loads its node's dE/dout once instead of per edge; the symmetric contraction walks the monomial forest depth-first (a stored monomial's value and gradient are live only during its subtree, instead of ~150 live values per thread; the host permutes the coefficient table into the walk order, `coef_jit`). `TM_RECV_J` overrides the receiver chunk count (debugging).
   - Measured (M1 Max, 128-channel synthetic model, ASE calculator, quiet machine): 7.5 ms/step at 512 atoms (68k atom-steps/s) and 20.5 ms at 1728 atoms (84k). History at 1728 atoms: 81-96 ms (generic kernels), 51 ms (tiling, fast math), 32-36 ms (float4 rows, depth-first symmetric contraction), 20.5 ms (unfused conv backward without the dE/dh accumulators). The receiver pass is ALU/latency bound (86 CG entries per thread-edge in layer 2, but removing the dE/dh accumulators took 8 ms off the step), not table bound any more. GPU time is almost the whole step; timings on this Mac vary by 2x when other processes are busy: alternate variants and take minima (`TM_TIMING=1` prints GPU busy time per call; `TM_PROFILE=1` per-op times; `TM_DEBUG=1` pipeline register-pressure limits, conv/symcon sizes and the dispatch census).
   - Small systems are dispatch bound: a 64-atom step is about 3 ms for 80 dispatches (48 MPS GEMMs, the rest kernels). All gradient buffers live in one arena (one clear per backward pass instead of 31).
   - Tried and not kept: a simdgroup-matrix GEMM inside the compute encoder instead of MPS (20% slower than MPS for these shapes; the ~70 GEMMs cost about 4.6 ms of 26 ms GPU time, mostly launch/serialisation, so only a grouped multi-path GEMM could still help); forces and virial on the GPU for the host-array path (`TM_GPU_FORCES=1`, kept as an option: no measurable gain at 512-14k atoms because host post-processing is 2-5 ms, and it gives up float64 accumulation). Scaling: about 20 ms per 1000 atoms (45-50k atom-steps/s) from 1.7k to 14k atoms.
   - Not done / ideas: a grouped multi-path GEMM (the custom in-encoder GEMM was tried twice and is not faster than MPS); a comparison with mace-torch on MPS; moving the per-edge T[M,m1] sums out of the per-channel receiver loop to cut its ALU work.
   - Benchmarks: `bench/configs/metal.json` (20 cases, `device: metal`, fp32; `scope: mps` for resident MPS tensors, torch-sim on `mps`) and `bench/baselines/m1max-metal.json`.
   - torch-sim's `validate_model_outputs` fails on MPS inside torch-sim itself (`allclose` on int64 under a float64 default dtype), not in our model.
   - Metal fallback notices: tested for the symmetric contraction beyond the specialisation limits (`tests/test_fallback_warnings.py`, a 16-component correlation-4 model); the conv compile-failure notice has no trigger to test.
2. **LAMMPS pair style.** Multi-layer message passing needs ghost-atom feature exchange between layers, or a 2×cutoff ghost recompute.
3. **Remaining CUDA performance ideas** (each worth single-digit percent; see `PERF_NOTES.md`):
   - batch the roughly 70 small cuBLAS GEMM launches (about 0.9 ms at 1080 atoms);
   - a per-edge gH buffer so the conv sender pass becomes a plain sum (needs a size guard);
   - two channels per thread in the conv kernels;
   - neighbour-list graph build on device with CUB, instead of the host sort on rebuild;
   - a torch-allocator workspace callback;
   - make `libnvrtc` an optional `dlopen` dependency, falling back to the generic kernels.
4. **CPU performance ideas** (the conv is 55-80% of the step; spline evaluation about 20%, bound by L2 bandwidth reading ~20 KB of coefficients per edge):
   - block several edges per node so the accumulator rows are loaded and stored once per block (fwd/sender loops are load/store bound);
   - cheaper spline evaluation (fewer bytes per column); a cache of the weights does not pay at one thread;
   - store only non-leaf monomials in `symcon` (the CUDA version already does); `bwd symcon` is about 8%;
   - Verlet-skin reuse for the plain `compute(atoms)` path (ASE and torch-sim already reuse skin lists).
   - Tried and rejected: 512-bit vectors (auto-vectorised or explicit: slower on Ice Lake), the `T[M,m1]` staging as a conv speed-up (only 12% fewer vector ops on CPU, pairs ~ triples), removing table reads (saved 5-12%).
5. **Neighbour list:** the native list is chunked over OpenMP threads and returns numpy arrays; the GPU cell list is `turbomace.neighbors.cuda_neighbor_list` (`cpp/src/cuda/cuda_neighbors.cu`, warp per atom, deterministic order; torch-sim signature, ASE `neighbor_backend="cuda"`). It is the `TorchSimModel` default on CUDA models. Not done: graph building (sort/CSR) on the device.
6. **Smaller gaps:**
   - the exact radial mode on CUDA (CUDA requires splines);
   - mixed heads within one batch;
   - per-atom virials;
   - a C++ `.tmace` reader (needed for LAMMPS);
   - a torch op with second derivatives or weight gradients (training).
