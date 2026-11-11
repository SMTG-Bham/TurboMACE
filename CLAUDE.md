| `TM_ENERGY_FUSE=0` | CUDA: the node-energy op (`CEnergy`) as one forward kernel (`k_energy_fwd`: the scaled readouts' sum, `k_energy_final` and the further `k_energy_add` terms per node) and one backward kernel (`k_energy_bwd`: every input's `y += a x`) instead of memset + one `k_axpy` per input + `k_energy_final` + `k_energy_add`s and one `k_axpy` per input (9 launches of 1.4-1.8 us at 64 atoms); same per-element arithmetic, bit-identical. OMAT-0 medium A100 call: Si 64 fp32 -1.3%, SrTiO3 135 -0.7%; the synthetic 1000-atom bench model -1.0%. The residual add's backward stays two `k_axpy`: fusing it made the NVRTC symcon kernels 8-36% slower at 1000 atoms fp32 (+4.5% per call, cause not found). `0` the separate launches (A/B, round small-md-2; the integers 1 and 2 select the forward or the backward half only) |
| `TM_ZBL_BLOCK=0/1` | CUDA: ZBL pair repulsion (`CZbl`, `k_zbl` / `k_zbl_blk` in `cuda_radial.cu`). Default: graphs up to 4096 nodes run one block of 128 threads per node (`k_zbl_blk`: thread t evaluates the node's edges t, t + 128, ... at once; the forward adds the values in the order of the warp kernel through shared memory, the backward writes each edge's gradient once). A ZBL evaluation is ~2 us of double-precision exp/pow, so the warp-per-node kernel's 3-4 serial rounds, each as slow as its slowest lane, took 18 us per call at 135 atoms (`k_zbl_blk`: 7 us). OMAT-0 medium A100 call: SrTiO3 135 fp32 -2.9% (fp64 -1.9%), Si 64 -0.3%. `0` the warp-per-node kernel, `1` the block kernel at any size. Bit-identical (`tests/backends/cuda/test_cuda_small_kernels.py`; A/B, round small-md-2) |
| `TM_MD_PLAN_SAFETY=f` | `turbomace.md` speculative chunks: the factor of `_plan_chunk` (a chunk stops where the bound's extrapolated growth times `f` reaches the skin; default 1.0 up to 256 atoms per batch, else 1.5). A chunk cut short costs a host synchronisation (~0.1 ms of idle GPU), an undone step a whole engine call; fp32 A100 Si 64 -2.7% and SrTiO3 135 -0.9% per MD step (fp64 -2.1% / -0.6%, 8 x 60 atoms 0), trajectories bit-identical (A/B, small-md-2) |
| `TM_ZBL_BLOCK=0/1` | CUDA: ZBL pair repulsion (`CZbl`, `k_zbl` / `k_zbl_blk` in `cuda_radial.cu`). Default: up to 4096 nodes one block of 128 threads per node (`k_zbl_blk`: thread t evaluates the node's edges t, t + 128, ... at once; the forward adds the values in the order of the warp kernel through shared memory, the backward writes each edge's gradient once), because a ZBL evaluation is ~2 us of double-precision exp/pow and the warp-per-node kernel's 3-4 serial rounds took 18 us per call at 135 atoms (SrTiO3 135 fp32 call -3.9% with `TM_ENERGY_FUSE`, ZBL alone -3.0%; `k_zbl_blk` 7 us); `0` the warp-per-node kernel, `1` the block kernel at any size. Bit-identical (`test_cuda_small_kernels.py`; A/B, small-md-2) |
| `TM_ENERGY_FUSE=0` | CUDA: the node-energy op (`CEnergy`) and the residual add's backward (`CAdd`) as one launch each (`k_energy_fwd`: the readouts' sum, `k_energy_final` and the further `k_energy_add` terms per node; `k_energy_bwd`: every input's `y += a x`) instead of memset + one `k_axpy` per input + `k_energy_final` + `k_energy_add`s forward and one `k_axpy` per input backward (~9 launches of 1.4-1.8 us at 64 atoms: call -1.1%); same per-element arithmetic, bit-identical (A/B, small-md-2) |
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
- **Docs:** a change to a backend, option, environment variable, fallback or behaviour contract updates the text in the same change: `README.md` (Features, Status, Performance), `docs/` (`getting-started/installation.md`, the `guide/` page of the feature, `reference/configuration.md` with its fallback table, environment variables and build options, `accuracy.md` contracts and known limits, `performance.md`, `faq.md`, `index.md`), `bench/README.md`, `CHANGELOG.md`, `TODO.md` and this file. Dated reports and the performance notebook up to early November 2026 (`archive/PERF_NOTES-2026-10.md`) live in `archive/`.
- **Git:** a commit that works on a GitHub issue ends its title with `#<issue number>` (one commit per issue where practical).

## Environments

### Developer Mac (M1 Max)
- **Conda env:** `turbomace` (arm64, Python 3.12, torch 2.14, mace-torch 0.3.16). Use `/opt/anaconda3/envs/turbomace/bin/python`.
- **OpenMP workaround:** torch's bundled `libomp.dylib` was replaced by a symlink to conda's copy. This avoids the "OMP Error #15" crash from two OpenMP runtimes.
- **Build:** `CONDA_PREFIX=/opt/anaconda3/envs/turbomace pip install --no-build-isolation -e . -Cbuild-dir=build/dev`
- **No CUDA on the Mac.** `scripts/check_cuda_syntax.sh` runs a clang host+device semantic check of `cpp/src/cuda/*.cu` against stubs in `scripts/cuda_stub/`. It is NOT an nvcc build and cannot catch NVRTC or runtime issues.

### BlueBEAR (Linux, A100)
BlueBEAR is the University of Birmingham's HPC cluster. Follow HPC computing etiquette there.
- **Login nodes: keep computation low.** Use a login node only for Slurm commands (`sbatch`, `squeue`, `sacct`,
  `scancel`, `sinfo`, `sacctmgr`), reading and editing small files, and light local git.
  - **Nothing there may run longer than 15 minutes.**
  - **Not on a login node:** builds, `pip`, `pytest`, Python scripts, compilers, recursive `grep`/`find` over large
    trees, network git and `gh`.
  - **Polling:** check a job's state at most every 2 minutes, and leave no watcher loops running on a login node.
  - **Why:** the admins suspend processes that use significant login-node resources; this happened to a Claude Code
    session in November 2026.
- **Heavy compute goes to the right queue**, as an `sbatch` script, with several checks batched into one job.
  Explore the options with `sacctmgr show assoc user=$USER format=account,qos` and
  `sacctmgr show qos format=name,maxwall,maxtrespu`. For a typical project account (November 2026):

  | QOS | Time limit | Per-user limit | Use |
  | --- | --- | --- | --- |
  | `bbshort` | 10 min | — | Quick checks (give no `--partition`: it rejects `icelake-shared`) |
  | `bbdefault` | 10 days | 1,344 CPUs, 6 TB | CPU work (`--partition=icelake-shared`) |
  | `bbgpu` | 2 days | 2 GPUs, 36 CPUs | GPU work (`--partition=icelake-gpua100_80-shared`, an A100 80 GB) |
  | `bbondemand` | 10 h | — | Interactive / Open OnDemand |

  Request only the memory a job needs: large requests wait much longer to start.
- **Modules:** `source scripts/cluster/env.sh` (bear-apps 2024a: CUDA 12.6.0, CMake, OpenBLAS, PyTorch 2.7.1
  CUDA). Torch, CUDA and OpenBLAS must come from BEAR Apps, not pip. Do not `module purge` without reloading
  `bear-apps/2024a/live`.
- **Venv:** `.venv-cluster/` (git-ignored) layered on the module PyTorch. mace-torch is installed in it.
- **Build:** `bash scripts/cluster/build.sh` (CPU+CUDA, sm_80). Incremental rebuild:
  `TURBOMACE_CUDA=ON pip install --no-build-isolation -e . -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=80 -Ccmake.define.BLAS_LIBRARIES="$EBROOTOPENBLAS/lib/libopenblas.so" -Cbuild-dir=$PWD/build/cuda`.
- **GPU jobs:** pass your project with `sbatch --account=<project>`; QOS `bbgpu`, one A100 (`--gpus=1`). Login
  nodes have no GPU. Per-user GPU limits apply.
  - Batch: `sbatch --account=<project> scripts/cluster/test.slurm`, `scripts/cluster/bench.slurm`. The relax
    and MD scripts (`relax_*.slurm`, `md_gpu.slurm`) also need the Python environment:
    `sbatch --account=<project> --export=ALL,TM_ENV=<python env> ...` (BlueBEAR does not copy the shell's
    variables into a job, so pass them with `--export`; see the script headers).
  - Merged-main gate (#122): `sbatch --account=<project> --qos=bbgpu [--export=ALL,BASE=<ref>,STAGES="..."]
    scripts/cluster/merged_gate.slurm` from the checkout to test: build, `-m cuda` suite, generic kernels
    (`TM_JIT=0 TM_GRAPH=0`), q1 parity, md/relax/constraints/search/torch-sim, `large` (slow
    `tests/relax/test_relax_large.py`: relax with FIRE/L-BFGS and NpT at 2.16M atoms, the drivers' automatic
    counts-only graph against stored edges bit for bit; 80 GB GPU, ~5 min), compute-sanitizer (racecheck fp32+fp64
    `corr4`/`att`, graph replay, memcheck, generic path, `k_lin_tc`/`k_lin_tc2`, multi-node symcon, pinned host
    buffers), and `bench/configs/cuda.json` against `BASE` (default
    `origin/main`) built in `build/gate-base` and run in the same job with this checkout's harness, then
    `bench.suite compare` (3% gate). Logs under `build/gate/<job>/`; exit 1 if any stage failed.
  - Dev loop: reserve once with `sbatch --wrap "sleep 14400"`, then run each step with
    `srun --jobid=<id> --overlap <script>`. Cancel the reservation when done.
  - Scripts must live on RDS, not node-local `/tmp`, or compute nodes will not see them.
- **Runtime libraries:** the CUDA module needs `libnvrtc` and `libcuda` at import time.
- **Git push from a node without `credential-manager-core`:** `GIT_TERMINAL_PROMPT=0 git -c credential.helper='!gh auth git-credential' push`.

### Conda CPU workflow (Linux or Apple Silicon)
- `make dev` (or `bash build_tools/create_env.sh`) creates `.conda/dev` (Python 3.12, OpenBLAS, torch 2.8 CPU,
  mace-torch 0.3.16). `make build` rebuilds the extension, `make test` runs the CPU tests on one thread,
  `make bench-smoke` / `make bench-cpu` run the benchmark matrices, `make snapshot` records the exact
  dependencies.
- The build is a portable Release CPU build by default (`TURBOMACE_CUDA=OFF`, `TURBOMACE_NATIVE=OFF`). Builds
  record compiler and BLAS/OpenMP hashes under `build/provenance/`; `bench.suite compare` requires that
  record. After a plain `pip install -e .`, run `python build_tools/record_build.py --build-dir <dir>`.
  `compare` ignores what differs between jobs or builds without changing speed (`suite._comparable_provenance`: the extension hashes, which cores a job got (their number is compared), the kernel patch level, the CMake file hash and build-package versions); the compiler flags, compiler and BLAS versions, driver, GPU and CPU model, packages and environment must match, and so must the runner (`bench/suite.py`: edit it only before taking the baseline). Before this, every pair of GPU jobs was "incomparable" over `cpu_affinity`.
- Reports under `bench/results/` and logs under `build/` are git-ignored; archive useful baselines
  deliberately.

### Workstation (Linux, RTX 4080 SUPER)
- **CUDA env:** `.conda/cuda13`, a venv layered on `.conda/dev` (`--system-site-packages`) with torch 2.9.1+cu130, built with the system CUDA 13.3 (`/usr/local/cuda-13.3`), g++-15 and sm_89. Rebuild with the command in `build_tools/README.md` (CUDA development); it needs `CXXFLAGS=-I.conda/dev/include` for `cblas.h` because the venv is not Conda-activated.
- The older `.conda/cuda` (torch 2.8.0+cu126) lost its toolkit when Ubuntu's nvcc 12.4 and g++-13 were removed. On 2 November it was rebuilt once for a CUDA 12.6 A/B with a borrowed nvcc 12.6 and the headers from the cu12 pip wheels, so it cannot be rebuilt reproducibly and imports only after `torch`. Use `.conda/cuda13`.
- **2 November 2026:** the full suite passes (1217 passed, 122 skipped) once `test_receiver_tiling[fp32-agnesi_zbl]` uses the `path/fp32|agnesi_zbl` override (5e-6). Under the earlier 2e-6 it failed at 2.16e-6. That value is bit-identical on CUDA 12.6 and 13.3, and it comes from cuBLAS picking other GEMM kernels for tiles on this GPU, not from tiling error; `docs/accuracy.md` has the measurements.

### ASU Sol, Gaudi2 nodes (branch `gaudi2`; roadmap GitHub #150, items #151-#179)
- Inside a `gaudi` allocation: `source scripts/cluster/sol_gaudi_env.sh` per shell (env `.conda/dev`, Habana logs and the
  kernel/recipe caches on scratch, prints the card), then `bash bench/gaudi/build.sh` (runtime + glue into `build/gaudi`)
  or `TURBOMACE_GAUDI=ON bash build_tools/build.sh` (also installs them into the package; the newest copy is used).
  `module load mamba` fails on these nodes. Tests: `python -m pytest tests/backends/gaudi` (marker `gaudi`).
  Timings: `python bench/gaudi/ef_steps.py`, `python -m bench.suite run --config bench/configs/gaudi2.json`.
- Design notes and measurements: `archive/reports/gaudi.md`, ideas `archive/reports/gaudi-ideas.md`, user guide
  `docs/guide/gaudi.md`. Sources: `python/turbomace/gaudi/` (GaudiModel, kernel generators), `cpp/src/gaudi/`
  (Synapse runtime, glue).
- Hardware lessons: TPC loop bodies above ~2800 bundles run 7-12x slower; never free a device buffer queued work may
  still use; recipes are per shape and kernel scalars are baked in; ctypes silently passes extra arguments to a stale
  runtime `.so` (rebuild after checkout); bump the recipe-cache salt (`tmg-rcache-N` in runtime.cpp) when the glue,
  `BenchParams` or node attributes change. A process serves one card (`device="hpu:N"`, `TM_GAUDI_CARD`).
- Debugging switches: `TM_GAUDI_POISON` / `TM_GAUDI_POISON_ONLY` (fill new buffers), `TM_GAUDI_RCACHE_LOG=1`.

### Both
- **e3nn with torch>=2.6:** set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. The tests and the CLI already set it.
- **Models:** MACE-MP-0 medium is fetched into `~/.cache/mace/` by `mace_mp(model='medium')`. The GPU benchmarks use a MACE-OMAT-0 medium model.

## Commands
- **Audit contracts (30 October):** `species_of` and `elements=` require integer atomic numbers in `[0, 118]` supported by the model. MD/relax batch limits are positive integers or `None`; relaxation additionally rejects non-finite thresholds/pressure and non-integer steps. `Program.add_tensor` owns a copy and preserves existing names after loading. CPU fp32 benchmarks run normally; reports record selected CPU ISA/extension plus `TM_ISA`/`TM_PLAN`, so regenerate older comparison baselines.
- **All CPU tests:** `python -m pytest -q -W ignore tests/ -m "not cuda and not slow and not gaudi"` (`make test` runs the same on one thread).
- **CUDA tests (GPU node):** `python -m pytest -q -W ignore -m cuda tests/`; the core file is `tests/backends/cuda/test_cuda.py` (CUDA vs CPU engine, fp32 vs mace-torch, determinism, graph replay), torch-sim is `tests/interfaces/test_torchsim.py`.
- **One test:** `python -m pytest -q -W ignore tests/backends/cuda/test_cuda.py -k <name>`.
- **Benchmarks:** `python -m bench.suite list|run|compare --config bench/configs/<name>.json`. Configs: `smoke` (5 cases), `cpu` (22), `cuda` (15), `torchsim` (7, mixed CPU/GPU), `scaling` (9, heavy CPU). Seeded synthetic models need no download. Compare the same scope (`graph`, `e2e`, `ase`, `torchsim`, `neighbors`), outputs, batch size, device and precision. The older scripts `bench/bench_cpu.py`, `bench_gpu.py`, `bench_torchsim.py` are what `bench.suite` wraps. Profile with `TM_PROFILE=1`.
- **Test counts after merging ls_dev and removing duplicated parity tests (1 November, A100 node):** CPU (`-m "not cuda and not slow"`) 828 passed / 89 skipped in 4.0 min; CUDA (`-m cuda`, includes the 2-GPU multi-GPU tests) 317 passed in 18.6 min; `tests/parity/test_mace_off.py` 2 passed with `TM_MACE_OFF_DIR`. Parity of every model variant with the CPU engine and mace-torch lives only in `tests/qualification/test_q1_parity.py`.
- **Latest full test counts (28 October follow-up):** CPU-only environment 651 passed/322 skipped under each of `base`, `v3`, `v4`; CUDA environment 885 passed/88 skipped (87 Metal/MPS, one optional alchemiops comparison). Includes slow qualification and a cached checkpoint. See `archive/reports/validation-2026-10-28.md` for scope, commands and unresolved timing gates. Run the suite under each module too: `TM_ISA=base`, `TM_ISA=v3` (the default picks `v4` on AVX-512 machines).
- **11 November 2026 (`gaudi2` after merging `ls_dev`, Sol gaudi001, one thread, 49 min):** CPU 2288 passed, 20 failed. The 20 are the bit-for-bit golden trajectories in `tests/md/test_ensembles_golden.py`; they fail on pristine `ls_dev` on that node too (platform-dependent, not a regression).
- **CPU optimisation loop:** reserve an exclusive node on `icelake-shared` (the PyTorch module only exists for Ice Lake and A100 nodes) and run steps with `srun --jobid=<id> --overlap -n 1 -c 16 <script>`. **Always pass `-n 1`**: without it `srun` launches several copies of the command and the benchmarks fight each other. Profile with `TM_PROFILE=1` aggregated over calls; check why a loop is slow with `g++ -O3 -march=native -fopt-info-vec-missed` (fused 8-lane accumulator loops were silently scalar). Compare against symmetrix on the same node, not across jobs.
- **Timing GPU changes:** use event-timed steady-state loops (30+ calls after warm-up). A single first call per process can stall about 10 ms. Nsight counters are not permitted on BlueBEAR (`ERR_NVGPUCTRPERM`); use torch.profiler/CUPTI kernel times or `TM_PROFILE=1`.

## Environment variables
| Variable | Effect |
|---|---|
| `TM_PROFILE=1` | Per-op timings (CPU) and CUDA-event timings per op (GPU); CUDA also a `cuda host:` line splitting the host time before the forward pass into graph build, choosers (with op preparation), tiles and sender lists, and plan (with the arena allocation); per-stage times of the host (CPU) dispersion. `TM_PROFILE` and `TM_DEBUG` are on unless unset, empty or `0`, on both backends (`env_flag` in `turbomace/env.hpp`) |
| `TM_JIT=0` | Disable the NVRTC-specialised kernels (CUDA) / model-specialised kernels (Metal) and use the generic ones |
| `TM_KERNEL_CACHE=dir\|0` | CUDA: on-disk cache of the NVRTC cubins (`cuda_kernel_cache.hpp`, in front of `compile_nvrtc`); default `$XDG_CACHE_HOME/turbomace/kernels`, else `~/.cache/turbomace/kernels`; `0` disables. One file per cubin named by the SHA-256 of (format version, NVRTC version, program name and source, header name and source, every option incl. the architecture); header with payload size and SHA-256; written to a unique temporary name and renamed (safe for concurrent processes, MPI ranks, Symcon's parallel parts); any read error or checksum mismatch is a miss, a cached cubin that `cuModuleLoadData` rejects is recompiled once and overwritten (`compile_and_load`); never fails the engine. Bump `kernel_cache::kFormat` if the file layout or key derivation changes. `TM_PROFILE` prints one `nvrtc` line per program (hit or compiled, ms); tests `tests/backends/cuda/test_cuda_kernel_cache.py` (`_core._kernel_cache_stats/_key/_dir`) |
| `TM_NVRTC_THREADS=n` | CUDA: threads compiling the NVRTC programs (default min(8, cores)). `compute` queues every program of the model (`COp::prefetch_jit`: conv layers' `jit_src`, the symmetric-contraction parts from `part_sources`) in `NvrtcPrefetch` (`cuda_compile.hpp`: largest first, priority classes) at the start of the first call, before the spline tables; `compile_nvrtc` takes a finished (or running) program of the same owner engine, cache key and cache directory instead of compiling (`take`; unclaimed entries are dropped when the first preparation ends). The multi-node symcon kernels (`TM_SYMCON_ATOMS`, from `TM_SYMCON_ATOMS_N` nodes; 4-6 times the source of the one-node set, 7-9 s of NVRTC each when cold) are not part of the first preparation: a call of that size queues them at lower priority, runs the one-node kernels (same bits) and `poll_jit` (every call, outside capture) loads them when finished (`multi_state`; every entry on disk: taken at once, so a warm cache does not depend on timing; `stale_graph` on adoption; the second large call starts it, the first only when every entry is on disk). A compile running at process exit crashes or spins in libnvrtc (its statics go first): `NvrtcPrefetch::drain` runs from a Python `atexit` hook (`turbomace._drain_nvrtc`, `_core._nvrtc_drain`) and from the last live `CudaEngineImpl`'s destructor, so such a process waits for the compile at exit. `0`/`1`: the old order, all compiled in `prepare` one op after the other (A/B). `TM_PROFILE` prints `mark <monotonic s> ...` lines (Python `time.monotonic()` clock) for the phases of the first call and per NVRTC program (`prof_mark` in `env.hpp`). Tests: `test_cuda_kernel_cache.py` (`test_prefetched_compiles_give_the_same_cache_and_bits`, `test_multi_node_kernels_are_compiled_late_and_agree`) |
| `TM_JIT_WM=0` | CUDA: generic conv kernels for materialised weights (Att block, exact radial MLP) only (A/B) |
| `TM_ATT_MLP=0` | CPU and CUDA: original attention edge MLP (E x K pre-activation, copy and gradients) instead of the lean path (output GEMM into R, mask on the last hidden layer; #23 att, A/B) |
| `TM_ATT_OVW=0` | CPU and CUDA: zero dE/dR of the attention conv weights and add, instead of the conv receiver pass writing it (#23 att, A/B, bit-identical) |
| `TM_ATT_PAIR=0` | Exporter: keep `edge_mlp` for the first attention block instead of the element-pair radial (#23 att, A/B) |
| `TM_REX=0` | CPU, exact radial MLP: evaluate the MLP per edge inside each consumer (the old path) instead of materialising the weights and dW/dr of every edge once per call with batched GEMMs (A/B) |
| `TM_REX_MB=n` | CPU, exact radial MLP: largest materialised weights + dW/dr per radial operation in MB (default a quarter of the physical memory); above it the per-edge path is used |
| `TM_REX_DIRECT=0` | CUDA, exact radial MLP: the previous layer kernels (last layer through the scratch and `k_rex_out`, per-group basis input) instead of the last GEMM writing straight into the weights (A/B) |
| `TM_TABLE_BATCH=0` | Spline table build (CPU and CUDA hosts): evaluate the radial MLP one distance at a time instead of in batched GEMMs (A/B) |
| `TM_TABLE_LEVEL=0` | Spline table build: search the intervals per segment with one task per segment walking its powers of two (A/B) instead of one task per (segment, element pair) at each power; same tables |
| `TM_TABLE_PAR=0` | Spline table build: zero the host table on one thread before the fill, and on CUDA interleave the device layout serially into a host vector (A/B); default: the fill tasks first-touch the table and the CUDA interleave runs in parallel into the device-typed buffer; same tables |
| `TM_TABLE_SIMD=0` | Spline table build: measure the stored-table error column by column instead of in one vectorised pass per sample point (A/B); same tables and error |
| `TM_GRAPH=0/1` | Force CUDA graph replay off/on (default: automatic under `TM_GRAPH_MAX` atoms) |
| `TM_GRAPH_MAX=n` | CUDA: atoms below which graph replay is automatic (default 1280, was 256; W3: the second call of a graph version captures, so MD/relax with a skin list replay, `compute()` with a new list every call never captures; `256` for the old rule, A/B) |
| `TM_MD_SYNC=n` | `turbomace.md`: most steps between host syncs (speculative chunks, undone and replayed when a check fails; bit-identical trajectories for any n; default 16 on CUDA, 1 on the CPU; read per `md` call; W4; the chunk is capped by the free device memory, `md/driver.py::_snapshot_cap`: a quarter of it over 72 B per atom for the per-step copies of pos/vel/forces and the step graphs' ring (16.1M atoms: no chunks); a chunk that still runs out of memory is retried with half the steps, no requeue) |
| `TM_MD_GRAPH=0` | CUDA `turbomace.md`: speculative chunks replay the integrator halves of the steps as CUDA graphs (`md/_stepgraph.py`: static state buffer with a snapshot ring, device step counter, generator registered with the graphs; Langevin/Bussi/Berendsen/NVE at a fixed cell without constraints, components marked `graph_safe`; bit-identical to `0`, the eager chunk; round 6) |
| `TM_MD_GRAPH_SINGLE=0` | CUDA `turbomace.md` with step graphs: single steps (first step, after an undone chunk or short plan, rebuild steps) replay the graphs too and rebuild in place from the graph's positions (`driver.py`, `k == 1 and sg_on` branch); `0` = eager single step; bit-identical (round 7) |
| `TM_MD_FUSED=0` | CUDA `turbomace.md` step graphs (`md/_stepgraph.py`): the integrator halves as the fused kernels of `cuda_md.cu` (`k_md_pre`: snapshot into the ring, half kick, drift, Langevin noise from the torch generator's draw, centre-of-mass removal, second drift, skin bound and non-finite probe, one block per system and the last block to finish reduces the bound; `k_md_post`: second half kick and the step counter) instead of ~35 torch kernels; used for plain velocity Verlet (`NVE`), Langevin with torch noise, and the half of `Bussi`/`Berendsen` that has no thermostat (the pre half; post stays torch there); systems up to 1280 atoms, no constraints or `com_mask`. Every rounding is that of the torch kernel it replaces (addcmul is `fma(alpha, t1 t2, v)`, `add(alpha)` an fma, separate roundings elsewhere, the centre-of-mass sum sequential in row order like `segment_reduce`), so trajectories are bit-identical to `0` (the probe is 0 or NaN instead of `sum E + sum F`; the skin bound can differ in the last bit from `torch.linalg.vector_norm`, which only matters within one ulp of the skin); A/B (small-cells round) |
| `TM_MD_REBUILD_CACHE=0` | fixed-cell `turbomace.md`: `build_graph(cache=...)` keeps the search's host preparation (`neighbors._cuda_nl_search(prep=...)`) and `skin_reference(cache=...)` per batch; `0` repeats them; bit-identical (round 7) |
| `TM_NL_PREP=0` | CUDA neighbour search (`neighbors._cuda_nl_search`) and `skin_reference`: per-system `np.linalg.det/inv` loop and one host read per decision (A/B). Default: stacked LAPACK calls (same per-matrix results, edges bit-identical) and one synchronisation for the periodic/singular flags (W4 round 8; ~2.5 ms less host time per relaxation rebuild at ~100 systems) |
| `TM_STATIC_IO=0` | CUDA: `compute_torch(out=...)` sets the engine's `set_static_io`: its captured graph (`compute()`, `sio`, key `gio`) uses the caller's position/output/cell buffers directly instead of the staging copies; only with owned graphs without node inputs; `0` = staged; bit-identical (round 7) |
| `TM_TAIL_SMALL=0/1` | CUDA: forces (warp per node) and virial partials in one launch `k_forces_virial_small` up to 1280 atoms (`1` any size; rounding-level differences from `k_forces`; round 6) |
| `TM_PY_GRAPH=0` | CUDA: no CUDA-graph replay of the Python per-step functions decorated with `turbomace._graphed.graphed` (the relaxation L-BFGS step, unconstrained `ExpCell`/`FrechetCell` geometry and gradients; A/B; L-BFGS bit-identical, the padded cell algebra to rounding; W4) |
| `TM_PY_GRAPH_PAD=0` | CUDA relaxation: graphs captured per exact batch shape instead of padded to `_graphed.bucket` sizes (rows `ROW_STEPS` = 2 buckets per octave, systems 1; padding rows in one never-live extra system, padded systems neutral; A/B; L-BFGS bit-identical, cell algebra to rounding (batch-size-dependent 3x3 reductions); W4 round 3) |
| `TM_REFILL_FAST=0` | `turbomace.relax`: the earlier refill path (immediate harvest with ASE objects, index tensors built from one host copy each and for the discarded new batch too, cell stiffness scale always). Default: `_stash` gathers the finished systems and copies them to pinned memory without waiting (`_flush` builds the results at the end of `_run`), `_Batch._finish_packed` makes every index tensor from one host copy (system, rows, local, the `Segments` perm/offsets, cell blocks), `Optimizer.uses_cell_scale` (`CellAwareBFGS`) gates `stiffness_scale`, constraints build only when present; the new batch of a merge is built with `finish=False`; same bits (A/B; round `refill-auto`) |
| `TM_REFILL_RULE=timed` | `turbomace.relax` `refill="auto"`: decide from measured step and refill times (the earlier rule; batches differ between runs on CUDA). Default: modelled costs `driver._REFILL_MODEL` (`(a, b, refill, rebuild)` seconds per (kind, precision); waste per step `(a + b n) r / n + b (dead - r)`, refill when waste >= refill (+ rebuild when none is due), no clock; `TM_REFILL_COST=r,b` ms overrides the last two) so runs repeat (A/B) |
| `TM_DET_SUM=0` | CUDA: per-system sums of the relax optimisers, MD integrators/thermostats/barostats and constraints with `index_add_` (atomics; runs not reproducible) instead of `turbomace._segsum.Segments` (stable argsort per plan, `torch.segment_reduce` over each group's contiguous rows, multi-column values as `k * n` segments of the transpose; fixed order, no host sync, graph-capturable); A/B only. The CPU always uses `index_add_` (unchanged bits) |
| `TM_SYMCON_DFS=0` | CPU and CUDA: per-block symmetric contraction kernels with every stored monomial live instead of the depth-first walk of the union monomial forest (#23, A/B) |
| `TM_SYMCON_CHUNK=n` | CPU: channels per chunk of the depth-first symcon walk (default 32, else the widest of 16/8/4 dividing C; 4-64); with `TM_SYMCON_DFS=0`, `n>0` selects the chunked per-block kernels (not faster) and `0` the whole-row ones (A/B) |
| `TM_SYMCON_TASKS=n` | CPU: small-N schedule of the symmetric contraction (`symcon_split_tasks`, `symcon_node_grain`, `tm_dyn_grain` in `parallel.hpp`): below n nodes per thread (default 8) the depth-first walk runs (node, channel chunk) tasks (one task loop, one call site of the walk: a second call site cost GCC's called-once inlining, 8-15% of symcon at 1 thread), and every symcon node loop's dynamic grain is about four chunks per thread, at most 16 nodes; `0` = whole nodes, grain 16 (A/B, bit-identical; an unparsable or negative value keeps 8). OMAT-0 medium SrTiO3 40 atoms t16 fp32/fp64 -11/-18% per call, 320 -3.6/-1.6% |
| `TM_SYMCON_JIT_MAX=n`, `TM_SYMCON_JIT_PART=n` | CUDA: largest depth-first walk (monomials plus coefficient entries, default 20000) given NVRTC kernels, beyond it the generic walk kernels; lines per NVRTC part kernel (default 2000, parts compiled in parallel) |
| `TM_GRAPH_UPDATE=0` | CUDA: re-instantiate the captured graph on a new key instead of `cudaGraphExecUpdate` in place (#23, A/B; `stale_graph` keeps the executable for the update, `drop_graph` destroys it) |
| `TM_PLAN=0` | CUDA and CPU: every node value in its own buffers instead of the lifetime-planned arena (A/B, debugging); on CUDA also no tiling |
| `TM_OVERWRITE=0` | CPU: zero every gradient and accumulate into it, instead of letting a gradient's first writer overwrite it (#23, A/B; ~1% slower) |
| `TM_CONV_FUSE=0/1` | Conv dE/dH formed in the receiver pass through reverse edges when the list is symmetric and the radial weights direction-independent (#23 residual). CPU: default on, 0 off. CUDA: opt-in (`1`; not faster than opt-base on any model measured), untiled NVRTC path, device symmetry check per graph epoch (`graph_epoch`, `symf`) |
| `TM_CONV_CHUNK=n` | CPU: forces n nodes per dynamic-schedule chunk in the conv node loops. Default (`conv_chunk(N)`): N / (16 threads) clamped to 1-4 (was a fixed 16, then 4; #23 residual: 16 -> 4 5-7% faster at 1080 atoms and 16 threads). Adaptive (`cpu-opt-conv-chunk`, job 61368967): SrTiO3 OMAT-0 40 atoms 16-27% faster at 8 and 16 threads, 135 atoms 9-10%, 320 atoms 1-4%; large graphs keep 4, since a fixed 1 was 1-3.5% slower on a 10k-atom MACE-OFF23 water box. Bit-identical |
| `TM_CONV_SIMD=0` | CPU: the previous conv backward kernels (auto-vectorised sender loops, groups of 4+ pairs through a scratch row; two horizontal sums per receiver dot product) instead of `send_group<NP>` (explicit SIMD, one pass per input component for 1-8 pairs) and one horizontal sum per pair in `recv_group` (`cpu-opt-conv-recv`; A/B, rounding-level differences). SrTiO3 OMAT-0 medium: fp64 -3.0 to -4.4% per call at 320-10985 atoms (1 and 16 threads), fp32 -1 to -2% |
| `TM_LIN_TASKS=0` | CPU, more than one thread: `LinearOp` (linear and elem_linear) as before: output zero-filled on one thread (`row_segments`), then one `gemm_rows` per path and element range (rows split only from 128). Default: `LinearOp::make_tasks` cuts every written block (forward: output blocks, zero/bias tasks for blocks without a path; backward: dE/dx blocks with a path) per element range into row chunks of at least 16 rows (about three tasks per thread, by path cost), cached per (N, NA, elem_ptr, threads) in `tl_`, and runs them in one `schedule(dynamic, 1)` region; a forward task zeroes its rows and adds every path with beta 1, a backward task keeps the first-writer beta 0. Agrees with `0` to rounding: bit-identical on SrTiO3 40/320 atoms at 1 and 16 threads, v4/v3/base (OpenBLAS 0.3.27), but 135 and 1080 atoms at 16 threads differ in the last fp32 bits (5e-12 eV/atom, job 61366781); deterministic at a fixed thread count; 8-row chunks changed bits more often and were no faster. One thread always takes the old loop. Test: `tests/backends/cpu/test_cpu_linear_tasks.py` (4 threads, default vs `0`, periodic and halo cases, rounding-level tolerance, not equality). SrTiO3 OMAT-0 medium, 16 Ice Lake cores, job 61346580: fp32 40/135/320/1080/10985 atoms -24/-22/-9/-5/-3%, fp64 -22/-21/-10/-6/-3% (A1, `cpu-opt-linear-threads`) |
| `TM_NODE_DIV=0/1` | `node_div` (density blocks): `0` the previous kernels (CPU and CUDA; CPU `edge_sum` re-evaluates d/dr in its backward instead of keeping it from the forward); `1` CUDA vectorised kernels without the fused `edge_sum`; default (unset/2) also fuses rho's `edge_sum` forward (untiled, no checkpointing) and backward (untiled) into `node_div` on CUDA (#23 density, A/B) |
| `TM_PAIR_GRID=0` | CPU and CUDA: element-pair spline tables on one shared grid instead of a grid per pair (`RadialOp::per_pair`, `pseg_*`; #23 pairrep, A/B). `TM_GRID_STEPS=0`: power-of-two interval counts only; `TM_PAIR_SEGS=n`: segments per pair grid (default 128). Metal always uses the shared grid |
| `TM_PAIR_DEDUP=0` | One spline table per unordered element pair; by default pairs with equal `radii[s] + radii[t]` share one (bit-identical; `RadialOp::prepare_tables`, #23 pairrep, A/B). Pair-input (NonLinear) tables are never shared. |
| `TM_ZBL_SKIP=0` | CPU and CUDA: full ZBL evaluation of every edge instead of returning beyond the covalent radii (A/B, bit-identical) |
| `TM_NL_FUSE=0` | CPU and CUDA: no `nl_gate` fusion of the NonLinear block's `node_div -> add -> gate` (`tmace::fuse_nl_gate` in `tmace_reader.cpp`, also used by `lowering.fuse_nl_gate`; read at load; #23, A/B) |
| `TM_EMB_SYSTEM=0` | Joint embedding with per-system features only: per-atom rows from `joint_embedding` on every call instead of `graph_embedding`'s cached `[S, D]` rows gathered by the engine (`set_input(..., per_system=True)` / `set_input_ptr(..., per_system=True)`, `node_input` reads `g.system`) (#23, A/B) |
| `TM_INPUT_GRAPH=0` | CUDA: no graph replay with node inputs (the old rule); by default `compute` stages each input into `st_in` and the captured graph reads it there (#23, A/B) |
| `TM_DEVICE_GRAPH_EDGES=n` | CUDA: build the internal graph on the GPU from `n` edges up (default 4096, was 262144: with the kept scratch the device build is faster from about 60 atoms; `1` forces it, a huge value the host build, for testing) |
| `TM_GRAPH_SCRATCH=0` | CUDA: the device graph build allocates and frees its scratch (sort keys, CUB temporaries, counts) per build and synchronises after the transpose and per-system edge lists, as before, instead of keeping it in engine-owned grow-only buffers (`DGraph::scr`, `GS`/`graph_scratch` in `cuda_graph.cu`) for graphs up to 2^19 nodes and edges (W3, A/B; larger graphs always allocate per build to keep the build peak, W1) |
| `TM_DEBUG=1` | Print spline table sizes, conv path counts, shared-memory sizes and occupancy (CUDA also: tile choice, tiled layers' kept/replayed values, each gradient's first writer) |
| `TM_TILE_KEEP=0/1` | CUDA: initial `engine.keep_tiles` (0 replay, 1 keep tiled layers' backward reads; default automatic) |
| `TM_AUTO_CKPT=0/1` | CUDA: initial `engine.auto_checkpoint` (0 never, 1 every untiled call with gradients checkpoints; default automatic: an untiled call whose plan does not fit checkpoints, W1) |
| `TM_H_OFFLOAD=0/1` | CUDA: initial `engine.host_offload` (0 never, 1 every tiled call with gradients keeps its tiled layers' conv inputs in pinned host memory for their backward; default automatic: only when no tile size fits without it) |
| `TM_H_PREFETCH=0` | CUDA, host offload: fetch each tile's missing rows on the compute stream right before it computes (the serial fetch) instead of preparing tile t+1's lists, edges and slots before tile t and copying its rows on `h_stream` beside it (read when the engine is made; A/B, bit-identical) |
| `TM_H_COPY_BLOCKS=n` | CUDA, host offload prefetch: blocks of the row copy beside the compute (default 16; an SM waiting on PCIe reads also slows the compute kernels on it: 216 blocks hid almost nothing, 8-16 hid the copy at 1M atoms; tuning only) |
| `TM_RECV_CPT`, `TM_SEND_CPT`, `TM_FWD_CPT` | CUDA: channels per thread in the NVRTC conv receiver/sender/forward kernels (default 2, 2, 1 when C is a multiple of 64, except the fp64 receiver under `TM_CONV_SPLIT` auto: 1 (`recv_cpt`); 3, 3, 3 when C is a multiple of 96 but not 64, e.g. MACE-OFF23 small; else 1; 1, 2 or 3 force a value where C allows it; A/B only) |
| `TM_CONV_SPLIT=0/1` | CUDA: NVRTC conv passes as one kernel per path group (`CConv::path_groups`: by output l, the sender by input block when there are several, LPT-balanced by CG entries into `TM_CONV_SPLIT_K` groups, default 2; `grp`/`gk`/`split_on`, W3). Default auto, fp64 only: the sender pass split from `TM_CONV_SPLIT_MIN` (4096) rows of the call or tile (`TM_CONV_SPLIT_REGS`, default 0, restricts it to kernels with at least that many registers) and the receiver at one channel per thread where the default is two (`recv_cpt`); OMAT-0/MPA-0/OFF23 medium 4-7% faster from 10k atoms, OFF23 small 2-3%. Split receivers lost (to CPT 1, and on OFF23 small's CPT 3 by 24%), and fp32 builds none (slower in every pass). `0`: the previous kernels (one per pass, receiver CPT 2); `1` splits the passes in `TM_CONV_SPLIT_PASSES` (default `frs`) in both precisions (A/B). Forward split is bit-identical, the sender too when it has several input blocks, the receiver adds gY/gr per group (rounding). `TM_DEBUG` prints registers per conv kernel |
| `TM_CONV_GHBUF=0/1` | CUDA: per-edge dE/dH rows for the conv sender pass (W3 round 4; `CudaEngineImpl::gh_*`, `choose_ghbuf` in `cuda_plan.cu`, the `conv_recv_gh_jit[_wm]` NVRTC receiver variant (`gen_recv_src(..., gh)`: per edge and channel `acc[m1] = sum_paths w sum_M c(m1,M) g_M` from the receiver's registers, stored to `gh_edge[e][nci * C]`; past-cutoff edges store zeros) and `k_conv_gh_sum` (block per sender, the rows of its edges in sender-list order, float4/double2)). Default auto (`gh_mode` -1): calls with gradients, no checkpointing, from `TM_CONV_GHBUF_MIN` rows (default 0), when the plan plus `gh_rows * gh_cols` fits under the 15% margin: untiled (`gh_rows` = Ne, `choose_checkpoint`'s estimate; else receiver blocks of `gh_chunk` rows, the largest power of two from 2^20 to 4096 that fits with 36 B/edge for the block lists, run through `chunks` like `sender_chunk_rows`, whose `build_sender_lists(..., transpose)` now stable-sorts `send_edges32` by block with one 16-bit radix pass, same lists, instead of the segmented sort that took 124 ms for two 14M-edge blocks; each block's receiver pass (`gn0`) then its sums) or tiled (`gh_rows` = `tile_max_edges`, `tiled_need`; when a tile's rows do not fit, blocks of `gh_chunk` receivers inside each tile, R = rows/2 down to 2048 with 64 B/tile edge of scratch (`gs_*`, `gh_sub_build` in `cuda_graph.cu`: the tile's sender-sorted list stable-sorted by block, per tile and layer, one host sync; 1M fp64 5.25 -> 4.47 s; `TM_CONV_GHBUF_SUB=R` forces it) unless the tile size was a fallback/grown (`chosen_fallback`); decided in compute after the tile/checkpoint/keep/lazy/geo choices (which never count it; every chooser counts `gh_edge` as reclaimable) and freed before the arena when not used; a tile's rows sit at the buffer's row 0 (pointer shifted by `row_ptr_h[n0]` rows). Only the unsplit JIT receiver (not `TM_CONV_FUSE`, split receivers, `TM_JIT=0`). OMAT-0 medium 9-17% faster per call from 135 atoms to 1M (fp32; fp64 to 400k, its 1M tiles do not fit the rows), 2M tiled fp32 13%; `0` the sender kernels, `1` forced (tests: `test_cuda_conv_ghbuf.py`). Results change at rounding level (sum order). The room every chooser sees is one sum (`CudaEngineImpl::room_held`: arena and tile buffers, geometry, per-atom forces and virial, offload buffers, tile lists and their scratch, transposes, block lists, gH scratch; the untiled gH chooser also the graph arrays), so the choices are the same on every call (TM_DEBUG prints `room[...]` and `choices:` lines) (`memory_report()["conv_gh_room"]`). |
| `TM_FWD_J=1\|2\|4`, `TM_FWD_JW=n` | CUDA: J warps per (node, slab) in the NVRTC conv forward (`CConv::fwd_split`, W3 round 4 small systems): each takes every J-th edge of the node, partial sums added in warp order through shared memory (`tm_fwd_red`, one `__syncthreads`, J divides the block's 4 warps); J doubles up to 4 while the whole graph's (node, slab) warps times 2J stay within `TM_FWD_JW` per SM (default fp32 40, fp64 32), chosen from `E.g.N` so tiles/replays use the same J; J = 1 is bit-identical to the old kernel, J > 1 rounds differently. OMAT-0 medium A100: 64-135 atoms -9 to -11% per call in both precisions, 8x60 fp32 -5%; `TM_FWD_J` forces J (A/B) |
| `TM_TILE_HOST=0/1`, `TM_TILE_HOST_MB=n`, `TM_TILE_HOST_FRAC=f` | CUDA: host keep of replaying tiled layers (W2 round 5; `hk_mode`, `choose_hkeep` and the pinned buffer in `cuda_offload.cu`, the planner part in `plan`: `TSeg::hkeep`/`hk_skip`/`hk_off`). A layer whose replay includes its conv keeps the outputs of the replayed ops that read the conv output (the linear after it; not wider than the conv output) as `keep` values bound to a device ring of two tiles (`keep_glob` sized `2 * tr * width`, slot `cur_tile & 1`, `tile_bind`); after each tile's forward its rows go to pinned host memory (`hk_host`, `hk_at`: the copied tiles' blocks back to back, `hk_rowoff` rows times `hk_wtot`, value at `nt * hk_off`) on `hk_stream`; in the backward tile t + 1's rows come back on it while tile t computes (events `hk_ev`: D2H done per slot, H2D done per slot, slot free after the tile's backward, fork) and copied tiles skip the replayed ops in `hk_skip` (conv, linear); tiles not copied (`hk_sel` from `hk_select`: an even spread of `hk_frac_run` of the tiles, each taken while the copied rows stay within `hk_cap` bytes) replay everything into the ring. Default automatic: tiled with gradients, a replaying conv, no host offload, no halo, dry-run plan with the rings within `choose_keep`'s reserve; budget `TM_TILE_HOST_MB` (MiB) or a quarter of `host_available()` plus what the host keep holds, capped by the safety floor (4 GiB or a tenth of that stays free); fraction = budget / all tiles' bytes, off under 0.25; `TM_TILE_HOST_FRAC` and `TM_TILE_HOST=1` (fraction 1) skip the budget, not the floor; TM_DEBUG prints budget, floor, fraction and the reason; never under stream capture (`hk_run`). Pinned memory: `posix_memalign` + parallel first touch + `cudaHostRegister` (5x faster than `cudaHostAlloc`), above 4 GiB on a background thread (`hk_thread`, `hk_state`, adopted by `hk_join`; calls replay until ready; failures not retried, `hk_fail_n`); `0` off, `1` forced (allocated at once). Bit-identical at a fixed tile size (`test_host_keep_is_bit_identical`); `memory_report()` `tile_host_keep_pinned`, `tile_host_keep_tiles`. OMAT-0 medium fp32 10.0M atoms 31.4 -> 26.1 s per call |
| `TM_LIN_SMALL=0/1`, `TM_LIN_SMALL_N=n`, `TM_LIN_SMALL_CTA=n`, `TM_LIN_SMALL_RM=2/4`, `TM_LIN_SMALL_KCD=1/2` | CUDA: small-row linear kernel (`k_lin_small<KS, KCD, RM>` in `cuda_node_ops.cu`, `CLinear::run_small`, W3 round 5): one launch per linear/elem_linear and pass covering every block, element range and path (segments = output block x element range, terms = paths, passed by value as a `__grid_constant__` `lsm::Args`, split into several launches past 24 segments/48 terms), a CTA per (16 RM / KS) x 32 output tile summing all its paths in registers, operands staged through registers into shared memory with the next chunk loaded during the current one; fp32 FMAs (RM x 4 per thread, RM 4 by default: A rows read as float4 along k; `TM_LIN_SMALL_RM=2` the earlier 2 x 4), fp64 DMMA `mma.sync.m8n8k4.f64`; KS (1, 2, 4) k groups add partials in group order, KS the largest keeping the full graph's CTAs within `TM_LIN_SMALL_CTA` (2, was 8) per SM, from `E.g.N` (one wave of CTAs: a CTA lives ~4 us of load latency); the K chunk is 512/KCD bytes (KCD 2: 64 fp32 / 32 fp64 values, half the registers and shared memory; fp32 RM 4 needs it); `RM=2 KCD=1 CTA=8` is the pre-round-7 shape bit for bit; when even KS 4 leaves the CTAs under half the target, fp32 takes the 2-row tile (tiny channel counts); backward reads W transposed in the loader (no W^T copy) and adds into dE/dx unless `ovw(0)`; bias and unwritten blocks handled in the kernel. Used when every multiplicity is a multiple of the 16-byte vector width, pointers are 16-byte aligned, and `E.g.N <= TM_LIN_SMALL_N` (default 1280 fp32, 512 fp64; chosen from the graph so tiles/replays agree). OMAT-0 medium A100 GPU time per call: fp32 64/135 atoms -32/-30%, 480/512 -10/-6%, 1080 -0.4% (2560 +6% forced), fp64 64/135 -10%, 320 -4%, 480 0% (512 +3%, 1080 +3% forced). Round 7 (`lin-64`, tile retune; before -> after per call): fp32 Si 64 0.420 -> 0.404 ms, SrTiO3 135 0.848 -> 0.816, 1080 3.160 -> 3.003; fp64 64 0.570 -> 0.548, 135 1.165 -> 1.128, 8 x 60 (480, now the kernel) 2.783 -> 2.759, 1080 (cuBLAS) unchanged. `0` cuBLAS (bit-identical to before), `1` forced (tests: `test_cuda_lin_small.py`). Results change at rounding level |
| `TM_LIN_TC=0/1`, `TM_LIN_TC_CHAIN=1/2/4` | CUDA fp32: linear and element-dependent linear layers of graphs above `TM_LIN_SMALL_N` atoms (and `1`: any size) run as one launch per layer and pass (every block, element and path, the segments of the small-row kernel) on the TF32 tensor cores with 3xTF32 compensation (`k_lin_tc` in `cuda_node_ops.cu`; each operand is split into a TF32 high part and a TF32 remainder and a product is `hi*hi + hi*lo + lo*hi`), instead of one cuBLAS fp32 GEMM per path. Needs channel counts that are multiples of 4 and 16-byte aligned buffers (the small-row kernel's rule). On an A100, MACE-OMAT-0 medium fp32, 102k atoms: GEMM time 31.5 -> 25.4 ms (call -3.3%); fp32 error against the fp64 engine 1e-7 -> 9e-7 eV/atom, forces unchanged (4e-6 eV/A). The tensor cores truncate when they accumulate, so each k8 step is summed in a fresh fragment and added with a rounded fp32 add; `TM_LIN_TC_CHAIN` sets how many k8 steps share a fragment (default 1; 2 and 4 are no faster and 2-5x less accurate in energy). `0`: cuBLAS (bit-identical to before). No effect in fp64. Results change at rounding level; each output depends only on its own row, so tiles and replays agree bit for bit. |
| `TM_LIN_TC2=0/1`, `TM_LIN_TC2_N=n` | CUDA fp32: the tensor-core linear (`TM_LIN_TC`) as `k_lin_tc2` (`cuda_node_ops.cu`, nonconv-2 round): 128 x 64 output tiles, 8 warps of 32 x 32 (two CTAs per SM, 128 registers, 55 KB dynamic shared memory), a two-stage `cp.async` pipeline, the TF32 split in integer arithmetic (`(bits + 0x1000) & ~0x1fff` is `cvt.rna.tf32` for every finite value; the conversion unit is not used) and the three MMAs of a k8 step issued breadth first over the warp's eight 16 x 8 tiles with a non-`volatile` MMA, so the dependent lo*hi, hi*lo, hi*hi chains of different tiles interleave. The same arithmetic as the 64 x 64 `k_lin_tc`, bit for bit (every output is one sum in the same order). MACE-OMAT-0 medium fp32 at 102k atoms: linear GEMM time 25.6 -> 23.5 ms per call. `0`: the 64 x 64 kernel (also used with `TM_LIN_TC_CHAIN` 2 or 4); `1` forced; `TM_LIN_TC2_N=n`: use it from `n` nodes up (default 0 = whenever the tensor-core path runs). |
| `TM_SYMCON_ATOMS=n`, `TM_SYMCON_ATOMS_BWD=n`, `TM_SYMCON_ATOMS_N=n` | CUDA: nodes per thread of the NVRTC depth-first symmetric-contraction kernels, forward and backward (1-8; defaults 4 both in fp32, 4 forward and 2 backward in fp64; the 4-node fp64 backward spills registers, 8.1 -> 18.5 ms at 102k). The one-node kernel issues one coefficient load per FMA; a thread of R consecutive nodes loads each coefficient once for R multiply-adds (nodes of another element than the first run alone afterwards, past the end are not stored), the same arithmetic per node, so the same bits. Used from `TM_SYMCON_ATOMS_N` nodes (default 8192; below it the grid of the multi-node kernel would not fill the GPU, and both kernel sets are compiled). 102k atoms: symcon 8.0 -> 6.9 ms per call in fp32, 13.6 -> 12.6 in fp64. `1`: one node per thread as before. |
| `TM_SORTED_OFFSETS=0` | CUDA: the device graph build counts the CSR offsets of its sorted keys (receivers, senders, species, systems) with `k_count` (atomics on the equal keys of a sorted array, 8 ms per call at 102k atoms) instead of `k_sorted_offsets`, one thread per index writing the offsets between its predecessor's key and its own (A/B, bit-identical). |
| `TM_TILE_GROW=0` | CUDA: keep the tile size the 15% margin allows instead of growing tiles it held under 32k rows within half the headroom above 2 GiB, and again from the free memory measured after the first call (`grow_tiles`, `choose_tile_rows`; read when the engine is made; A/B, W2) |
| `TM_HK_SYNC=0` | CUDA, host keep: prepare large pinned buffers (above 4 GiB) on a background thread, calls replay until it is ready (the earlier rule). Default: allocated at once (`hk_ensure_host`), so the first call keeps. 10.0M atoms fp32 first call 32.9 -> 30.8 s, second call 29.2 -> 27.9 s (the second call re-planned with a larger arena after the buffer was adopted: plan 1.45 s); W2 close-out (A/B) |
| `TM_H_ALLOC=1` | CUDA, host offload: the pinned buffer from `cudaHostAlloc` (the earlier rule) instead of `posix_memalign` + parallel first touch + `cudaHostRegister(Mapped)` (`hk_pinned_alloc`; `h_host_reg`, `h_release_pinned`). 24.1M atoms fp32 first call 119 -> 89.9 s with this and the next row (A/B) |
| `TM_TILE_RESERVE_GB=x` | CUDA: reserve kept free by the first-call tile growth near the limit (`choose_tile_rows`, default 1, was 2: the estimate was 0.3 GiB off the measured free memory at 24.1M atoms, and the 2 GiB kept the first call at 16k-row tiles; the growth takes half of what is left above the reserve; A/B) |
| `TM_NL_RELEASE=1` | CUDA `compute()` and the MD/relax rebuilds from 2^20 atoms: always release the engine's workspace before a neighbour-list build (the old rule) instead of only when the list (64 bytes per edge, estimated from the last graph) does not fit beside it (`model._release_for_list`; A/B, W2) |
| `TM_MD_EMPTY_CACHE=0` | `md`/`relax` rebuilds from 2^20 atoms: keep torch's cached neighbour-search blocks after the engine takes the graph (default: `empty_cache()` as `compute()` does; the cache starved the tiled plan of host keep, 10M atoms 33.6 -> 30.9 s per step; A/B) |
| `TM_MD_REGEN=0/1` | `md`/`relax` rebuilds from 2^20 atoms: pass the search's cell list so tiled plans regenerate edges, and (from 2^21 atoms, or `1` always) build a counts-only graph (`_driver_graph._counts_only`, `prepare_graph_counts`: no edge arrays, the engine regenerates every tile's edges); `0` never. Default: from 2^21 atoms counts-only, from 2^20 as `compute()` decides (`_counts_graph`), below stored edges. 10M atoms fp32 per step 30.83 -> 28.99 s; MD at 20.1M atoms runs (stored edges fail at 16M); beyond about 22M atoms the skin list exceeds int32 edges (clear error) (W1 close-out) |
| `TM_OPT_RELEASE=0` | `relax` from 2^20 atoms on CUDA: keep the engine workspace when the optimiser takes its first step on a batch (`_driver_graph._release_for_optimizer`, called by `relax/driver.py::_run` once per batch and by `_advance` when `opt.step` runs out of memory, which then repeats the (pure) step). The engine sizes its arena to what is free (15% margin) while the L-BFGS graph capture needs several vectors times the history: 2.1M atoms fp32 ran out of memory at the first step, stored edges and counts-only alike (A/B, merged-verify) |
| `TM_ENGINE_RESERVE=0` | `relax`/`md` from 2^20 atoms on CUDA (#114): no engine reservation. Default: `_driver_graph.EngineReserve` sets `engine.reserve_external` (C++ `set_reserve_external`, `CudaEngineImpl::reserve_ext`, subtracted in `room_held`, so by every chooser, and in the regrow from measured free memory; a change resets the chooser keys and the plan) before each evaluation to the driver's expected need less what torch's pool has grown since the batch started, so what the optimiser already holds is not counted twice; it drops to 0 after the first optimiser step (one re-plan) and when `relax`/`md` returns. relax: `optimizer_work_bytes` from the optimiser's state tags (6 + 4 per `row` + 10 m per `hist_row` row vectors of 24 B per row, a dense Hessian x3; measured at 2.16M atoms: L-BFGS m=20 ~400 vectors, FIRE 8, FIRE2 6), and the first step no longer releases the workspace (`RelaxStats.workspace_releases` counts fallback releases: 0 at 4.0M fp32 and 2.1M fp64, 8-10% faster). `0`: the release of `TM_OPT_RELEASE` as before (A/B) |
| `TM_MD_RESERVE_STEPS=n` | `md` from 2^20 atoms on CUDA: reserve room for speculative chunks of n steps (72 B per atom and step; `_snapshot_cap` may use it, less 512 MiB). Default 0: at 15.9M atoms fp32, 4 steps gave chunks of 4 but the run was ~10% slower and the first skin rebuild ran out of memory even after the retry (#114) |
| `TM_COUNTS_GRAPH=0/1` | CUDA `compute()` from 2^20 atoms with regenerated edges: counts-only graph (`prepare_graph_counts`, `build_graph_counts_device`, `DGraph::counts_only`). The search's count pass (`counts`, int64 per atom in input order = receiver degree of the symmetric list; `batched_neighbor_list(..., counts_only=True)` skips the fill pass and returns Nones, the degrees and `n_edges` in the `cells` dict) gives `row_ptr = prefix(counts[node_perm])`; senders and image shifts exist only per tile (`tile_edges`, regenerated from the cell list) or, when a plan is not fully tiled (`regen_want` false, `plan()` finds a graph-sized reader, or `h_senders` needs distinct-sender counts), in full after `materialise_edges` (row ranges of 2^22 edges, `k_mat_pack` into `ishp`/`ish8`/`ish32`). `regen_want` is also true for a counts-only graph under automatic `regen_edges`. Python `TurboMACE._counts_graph` decides: `1` always, `0` never, default when the last call was tiled without the host offload (`memory_report()["tile_rows_active"]`, `host_offload_active`, size within 2x) or the stored path's 36 B/edge would not fit (callable of the edge count, evaluated after the count pass); `_release_for_list(..., per_atom=300)` keeps the arena beside the search. `memory_report()` `graph_counts_only`, `regen_active`. `check_geometry` reports flag 32 (regenerated degree != row_ptr). Bit-identical to the stored graph of the same plan (`test_counts_graph_matches_stored_regen`); MD/relax rebuilds use it too (`TM_MD_REGEN`). 10.0M atoms fp32 29.36 -> 27.80 s |
| `TM_NL_BYTES_PER_EDGE=n` | CUDA: bytes per edge assumed for the next neighbour list in `_release_for_list` (default 64) |
| `TM_SPLINE_PLANES=0` | CUDA fp64: interleaved spline rows `[n_out][4]` instead of the default two planes per row (`[n_out]` (a, b) pairs, then `[n_out]` (c, d) pairs; `DeviceSpline::cstride`/`cdoff`, filled in `cuda_radial.cu`; W3, A/B, bit-identical). Every device consumer of a spline table must read it through `DeviceSpline::coef/val/der` |
| `TM_CONV_LOC=0` | CUDA: the NVRTC conv passes locate each edge's spline row themselves (`DeviceSpline::locate`) instead of reading the per-edge location buffer (W3; A/B, bit-identical). Default: `k_conv_loc` (`CConv::loc_run`, one warp per receiver of the view, `DeviceSpline::locate_q`) writes the row index (int32, -1 beyond the cutoff) and (t, 1/h) in the feature precision of every edge of the view into `E.loc_q`/`E.loc_t` (12 B/edge fp32, 20 B fp64; indexed by global edge id, based at the view's first edge) before the forward pass and once before the receiver and sender passes; one buffer for all convs, graph-sized untiled and tile-sized tiled (`conv_loc_prepare` before the plan; `conv_loc_bytes` in the untiled estimates and `tiled_need`, `loc_held` in the choosers' held bytes; `memory_report()["conv_spline_loc"]`); a view larger than the buffer, materialised weights or the generic kernels locate in the kernel. OMAT-0/MPA-0 medium 4-5% per call from 10k to 1M atoms |
| `TM_ISA=base\|v3\|v4` | Force the CPU instruction-set module (default: best supported) |

## Layout
- `python/turbomace/export/mace_export.py`: the exporter. It probes linear maps, CG coefficients and gates, and reads stored U buffers.
- `python/turbomace/reference/executor.py`: torch reference executor for the op program (validation only).
- `python/turbomace/lowering.py`: Python wrappers of the native lowering (`lower`, `fuse_nl_gate`,
  `ACT_CODES`, `RESERVED`); the lowering itself is in `cpp/src/common/tmace_reader.cpp`.
- `python/turbomace/{_validation,_batching}.py`: argument checks shared by the constructors and drivers, and
  the batch handling (atom budget, element groups, OOM halving) shared by the md and relax drivers.
- `python/turbomace/_graphed.py` (W4): `@graphed` replays a pure tensor function as a CUDA graph per call signature
  (first call runs it and captures it on a per-thread side stream into a shared pool, later calls copy inputs, replay,
  clone outputs; same kernels, same bits; CPU tensors, autograd and nested captures run directly; `TM_PY_GRAPH=0`).
  Used by the L-BFGS step (`optimizers._layout_call`: the pure `_lbfgs_core` on a plain `Layout`; distributed
  layouts run it directly) and by unconstrained `ExpCell`/`FrechetCell` `geometry`/`gradients` (`filters._exp_geometry`,
  `_exp_forces`: the per-system expm, cell and Frechet gradient; a strain mask/constraint runs eagerly, its projection
  builds tensors from host data). L-BFGS keeps its history newest first (slot 0 is this step's pair; no head on the
  optimiser), the same arithmetic as the old rotating head. Shapes change at every refill, so on CUDA the calls are
  padded to `bucket` sizes (`pad0`, `padding_on`; L-BFGS: padding rows form one extra never-live system, `_padded_call`;
  cell algebra: identity cells, zero strain, unit scale) and the outputs cut back; 256 relaxations capture ~20 graphs
  instead of ~115 (round 3, `TM_PY_GRAPH_PAD=0` for A/B). FIRE graphing was tried and not kept, nor was pipelining the
  relaxation step (see TODO).
- `python/turbomace/_segsum.py`: `Segments`, the per-system (per-group) sums of the relax optimisers (`Layout.ssum`),
  precon, MD (`integrators.system_sum`, `MDState.sum`/`segments`) and constraints (`index_add_`). CUDA `index_add_` uses
  float64 atomics whose order varies, so identical runs diverged (256-structure L-BFGS/ExpCell: up to 1842 eV in a
  structure, 100+ structures differing, job 61206655; MD 1e-7 A after 400 steps). On CUDA a plan orders the rows by group
  (stable argsort, or none for a sorted index; the relax driver builds it on the host, `Layout.plan_from_host`; the
  graphed L-BFGS core gets it as graph inputs, `_plan_args`, `Layout.padded_plan`) and `torch.segment_reduce` (unsafe,
  offsets) reduces each group in a fixed order (cub segmented reduce for 1-D; multi-column values above 32768 rows are
  transposed into `k n` segments, since the multi-column kernel loops one thread per group and column); no host sync,
  graph-capturable, a group's sum depends only on its rows (bit-identical alone or batched for groups of ordinary size;
  1-D groups of ~1M rows depend on alignment). The CPU keeps `index_add_` (bit for bit; goldens unchanged).
  `TM_DET_SUM=0` restores the atomics (A/B). `bonds.py` keeps `index_add_` (indices unique within each call).
- `python/turbomace/_cuda_io.py` (W4 e2e-small): `CudaIO`, the packed host transfers of host-array CUDA calls (`compute`, `compute_graph`, the ASE calculator): one pinned staging buffer and one host-to-device copy per call, one persistent device output buffer (`compute_torch(out=)`) and one copy back, buffers kept per model (`TurboMACE._io()`), `TM_PACKED_IO=0` for the per-array path. `compute()` passes host cells/flags to the search, caches its host preparation by (cells, flags, counts) and, for up to 4096 atoms, uses the one-block search (`k_nl_prep_small` + `k_nl_scan` in `cuda_neighbors.cu`, `TM_NL_FUSE_SMALL=0` for the torch chain; bit-identical edges). `TurboMACE._compute_skin_cuda` (ASE calculator, CUDA, `skin > 0`, no dispersion/node energies): `SkinGraphBuilder.topology` gives int32 arrays, `prepare_graph` once per version, then positions + cell staged per call with static IO. Tests: `tests/backends/cuda/test_cuda_host_io.py`.
- `python/turbomace/model.py`: the `TurboMACE` API (`compute`, `compute_graph`, `compute_torch`), `as_model`,
  `default_spline_budget`. `precision` picks `Engine`/`EngineF32` (CPU) or `CudaEngine`/`CudaEngineF32`
  (CUDA). On CUDA, `compute` uses the GPU neighbour list from 128 atoms per call (`_CUDA_NL_MIN_ATOMS`; the
  GPU path costs ~0.9 ms fixed per call) and chunks under the relax atom budget with OOM back-off. From 2^20 atoms it releases the engine's workspace before the GPU neighbour list only when the list (`_LIST_BYTES_PER_EDGE` = 64 per edge, from the last graph) would not fit beside it (`_release_for_list`, also used by the MD/relax rebuilds; W2: 2.0M atoms 6.88 -> 5.40 s per call, since the arena is no longer reallocated every call).
- `python/turbomace/{ase,torchsim,torch_op,neighbors,embedding}.py`: front ends.
  - `torchsim.py` keeps a Verlet-skin neighbour list, does one device sync per step, and caches the system/species keys. Its strain-aware skin rule lives in `neighbors.skin_reference`/`skin_bound`, shared with the relaxer.
- `python/turbomace/multi_gpu.py`: `MultiGPU` (#37), one model per CUDA device; `compute`/`relax`/`md` split a batch by atom count (`split_by_work`) and run each device's share in a thread (the engine releases the GIL); MD passes global `structure_ids` so initial velocities follow the structure. Tests: `tests/backends/cuda/test_multi_gpu.py` (needs 2 GPUs); benchmark `bench/multi_gpu.py`. `md(..., domains=)` and `relax(..., domains=)` (#44) run one structure over several GPUs through `domain_decomposition`.
- `python/turbomace/domain_decomposition/` (#39, replaces the two-process slab version of #38): one structure over a 3D grid of ranks. Engine side: `CudaEngine.set_halo` (send/recv row lists per peer in input order, Python-owned buffers, a callback that moves them); `halo_exchange` runs before every conv after the first (ghost rows of its input filled) and after that layer's backward (ghost-row gradients returned, added per peer in order, zeroed); ghost rows get no energy seed (`k_fill_owned`); no CUDA-graph capture while a halo is set. `grid.py` (3D grid over the periodic cell, `directions` = the up to 26 neighbour offsets across split axes, image shifts; axes with one domain stay periodic locally), `comm.py` (`Comm.exchange`: one segment per direction, posted in direction order on both sides so messages pair without tags, self copies local; NCCL `batch_isend_irecv`, or gloo staged through the host so more ranks than GPUs can be tested), `system.py` (`DistributedAtoms`: per-rank ids/positions/velocities/numbers/masses/image counters, built from a unit cell or a replicated structure; `_hash_normal` draws id-based noise), `driver.py` (`DomainSystem`: ghosts, neighbour list with `receiver_limit` so ghosts get no edges, engine halo installed for each compute call only; `md` with rebuild and migration past half the skin; `checkpoint`/`restart`: one file per rank under `step<n>/`, `latest` moved after every rank has written, restart on any grid reads only overlapping saved domains; `first_step` keeps Langevin noise as in an unbroken run), `io.py` (`convert`: a structure file streamed once, chunk by chunk, into spatial blocks in the checkpoint layout, read per rank with `restart`; `read_gro`/`read_pdb` with vectorised fixed-width parsing and GROMACS element rules), checkpoints and blocks are per-part directories of `.npy` arrays plus `meta.json`, `traj.py` (one append-only trajectory file per rank, frame records with ids; a restart cuts frames after its step; `read_frames` gathers by id), `md.py` (`run_md`, the domain MD loop) and `relax.py` (distributed log-strain relaxation). The per-layer exchange runs in column chunks through `halo_buffer_mb` buffers. Tests: `tests/domain_decomposition/` (DomainSystem against one GPU, grids, GRO/PDB to blocks, `md`/`relax` with `domains=`, `run_md` contracts on CPU). Launch: `scripts/cluster/dd_md.slurm` (checkpoints and resumes).
- `lammps/` (#40): `pair_style turbomace` as a LAMMPS plugin (`turbomaceplugin.so`, `plugin load`; user guide `docs/guide/lammps.md`). It reads `.tmace` files natively (`cpp/src/common/tmace_reader.cpp`, no Python at run time) and drives the engine through the C table `cpp/include/turbomace/lammps_api.h` (`cpp/bindings/lammps_api.cpp`, linked as `libturbomace_lammps.so`, CMake `TURBOMACE_LAMMPS_LIB`). `pair_turbomace.cpp` runs the CUDA engine (one GPU per MPI rank) or the CPU engine; `pair_turbomace_kokkos.cpp` is the KOKKOS version. Ghost atoms use the engine halo with LAMMPS `forward_comm`/`reverse_comm`; the virial is the engine's edge virial. Build: `scripts/lammps/fetch_headers.sh` (release headers, outside the repo), `lammps/CMakeLists.txt`; BlueBEAR `scripts/cluster/build_lammps_plugin.sh` and `scripts/cluster/lammps_env.sh`. Tests: `tests/interfaces/test_lammps.py` (`TM_LAMMPS_PLUGIN`, `TM_LAMMPS_RUN`). Not available: Metal, per-atom virials, models with per-atom input features.
- `python/turbomace/relax/`: batched relaxation without torch-sim (`relax(structures, model, ...)`, see `docs/guide/relax.md`; open items and how to pick the work up are in `TODO.md`).
  - `cell.py`: log-strain cell variable, fixed-order `expm`, Fréchet derivative.
  - `filters.py`: cell filters `NoCell`, `ExpCell(pressure, mask, hydrostatic_strain, constant_volume)` (wraps
    `cell.py`; owns the cell rows' geometry, gradient with the pressure, constraint projections and clamped
    update); `FrechetCell` (`ExpCell` plus `cell_factor`), `UnitCell` (linear `F`, exact `(W + pV) F^-T`,
    Tadmor et al. 1999) and `StrainCell` (symmetric strain, `relax_positions = False`: the driver zeroes atom
    steps and drops atom forces from convergence), #45; `CellFilter` is the base for new filters
    (`supports_domains`: only NoCell/ExpCell/FrechetCell run with `domains=`, the others raise
    NotImplementedError). Tests: `tests/relax/test_relax_filters.py`.
    `CellFilter.stiffness_scale(ref_cell, n_atoms)` (default `None`; #45) is the factor between a stiffness
    tensor and the Hessian in the filter's cell variable (`ExpCell` implements it), read by `CellAwareBFGS`
    from `Layout.cell_sys/cell_dense/cell_scale`.
  - `optimizers.py`: FIRE, FIRE 2.0 (`abc=True`: ABC-FIRE; Algorithm 2 and Table 1 of Guenole et al. 2020
    since #45), L-BFGS, BFGS, CellAwareBFGS (#45: elastic prior on the cell block, seeded in place from
    `Layout.cell_sys`/`cell_dense`/`cell_scale` built from host data by `Layout.cell_index`, so no host sync;
    scale from `CellFilter.stiffness_scale`) on packed rows with a per-system live mask; validated
    constructors (`params`), `repr`, `to_dict`/`Optimizer.from_dict` (class registry); the driver runs
    `optimizer.fresh()` (a deep copy: L-BFGS keeps a history head), so one object can drive concurrent runs.
    `make_optimizer`/`OPTIMIZERS` remain as an internal name registry (benchmarks).
  - `optimizers.MDMin` (quick-min) and `linesearch.py` (#45): `LBFGSLineSearch`, `BFGSLineSearch` on
    `LineSearchOptimizer` (strong-Wolfe Alg. 3.5/3.6 of Nocedal and Wright as a per-system state machine: each
    driver step evaluates one trial point; `needs_energy` optimisers get `step(..., energy=)`, the filter's
    `objective` E or E + pV; `steps` counts evaluations; at the step limit mid line search the driver moves
    the system back to the line's best evaluated point via the generic `Optimizer.retreat` hook (default None)
    and evaluates once more, uncounted; per-system L-BFGS history head). Domains: allowed (dense ones gathered
    by `tags`), not yet run on GPUs. Tests: `tests/relax/test_relax_linesearch.py` (ASE black box; run with
    `OMP_NUM_THREADS=1` on a shared node: ASE's FrechetCellFilter scipy calls are 20x slower under thread
    contention).
  - Remaining #45 optimisers (item 13): `ConjugateGradient` (`linesearch.py`, Polak-Ribiere+ on the
    `LineSearchOptimizer` base; the base's `direction_chosen` hook records the direction actually taken; first
    trial by N&W eq. 3.60; ASE's `SciPyFminCG`; `SciPyFminBFGS` ~ `BFGSLineSearch`), `GradientDescent`
    (`optimizers.py`, torch-sim's `gradient_descent`, `cell_lr` on the cell rows via `cell_row_mask`),
    `hessian.py`: `RFO` (augmented-Hessian lowest eigenvector) and `TrustRegionQuasiNewton` (N&W Alg. 4.1/4.3
    from `eigh` of the BFGS Hessian `B`, eq. 6.19; rejected trials restart from the last accepted point,
    `retreat` back to it; the stand-in for ASE's `GoodOldQuasiNewton`), both dense `B` per system (tag
    `"dense"`, padded with `alpha I`), `gpmin.py`: `GPMin` (Garijo del Rio et al. 2019, squared-exponential GP
    with gradient observations, prior = max energy, batched inner L-BFGS on the posterior mean with fixed
    iterations, `hist_*` observation slots with a per-system head; kernel `(M(3n+1))^2`, 1 GiB budget per
    step). None run with `domains=` (not in `DOMAIN_OPTIMIZERS`). Batch invariance: exact for all but GPMin
    (1e-10 eV: the batched Cholesky rounds differently with the batch's padding). Tests:
    `tests/relax/test_relax_more_optimizers.py`.
  - `precon.py` (#45): `PreconLBFGS`, `PreconFIRE` with the `Exp` preconditioner (Packwood et al. JCP 144,
    164109 (2016)): per-system metric graph rebuilt from each system's own reference geometry
    (`p_ref`/`p_rcell`, kept through refills, so batch-invariant), `mu`/`mu_c` from a probe evaluation (eq.
    14), Armijo line search (Appendix A), direct (per-system `splu`, host) or batched CG (device) solve. They
    set `uses_context = True`: the driver passes `step(..., ctx=StepContext(...))` (geometry and the objective
    `E` or `E + pV`). Not over domains (`NotImplementedError`). Tests: `tests/relax/test_relax_precon.py`.
  - `driver.py`: queue, in-flight refill (`refill="auto"` is a ski-rental rule on modelled costs, so it repeats; `TM_REFILL_RULE=timed` measures), one host sync per step. Its
    `Layout` gets its sum plan from the host rows. A refill stashes the finished systems (`_stash`: device gathers copied to pinned memory,
    results built by `_flush` when the run ends; the OOM path still harvests at once with `_harvest`) and merges with host-built indices
    (`_merge(..., idx)`). The automatic atom budget (`_memory._BYTES_PER_ATOM`: 3.0e5 fp32, 1.2e6 fp64 per atom, measured 0.205 / ~0.85 MB) also sizes `compute()` chunks.
  - Clean room: written from the papers. torch-sim and ASE are oracles in tests and benchmarks only. Do not
    read PhaseFinder's `fastrelax.py`, which was written against torch-sim internals.
  - Tests use a duck-typed Lennard-Jones model (`tests/support/relax_helpers.py`).
- `python/turbomace/constraints/` (#45; `base` registry and packing, `atoms`, `bonds`, `internals`,
  `symmetry`, `ase` conversion, `batch`): constraints for `md(..., constraints=)` and
  `relax(..., constraints=)` (default `"auto"`: each structure's ASE `atoms.constraints` via `todict()`,
  unknown ones raise; a list for all or a list per structure, split by `MultiGPU`). Classes (`Constraint`
  registry, `params`, `bind(atoms)` per-structure data, `pack` into a batched `_Packed` with
  `add_forces`/`project`/`adjust_positions`/`cell`): `FixAtoms`, `FixCartesian`, `FixedLine`, `FixedPlane`,
  `FixCom`, `FixBondLengths` (SHAKE/RATTLE by colours, convergence checked every 4 sweeps), `Hookean`,
  `ExternalForce`, `FixSymmetry` (relax only; own `find_symmetry`, no spglib), `FixInternals` (#45 item 15:
  bonds, angles, dihedrals, bond combinations in ASE's argument layout; generalised SHAKE/RATTLE on analytic
  gradients `_ic_bond/_ic_angle/_ic_dihedral` (dihedral: Blondel-Karplus), gradients summed per (constraint,
  atom) key, constraints coloured so no atom repeats in a colour, dihedral residuals wrapped;
  `internal_coordinate` measures as it does; fixed cell only; ASE's `FixInternals` converts; tests
  `tests/constraints/test_constraints_internals.py`; batches agree with single runs to the solver tolerance,
  since a batch sweeps until every system converges). `BatchConstraints` (metric `w`: inverse masses in MD,
  ones in relax) alternates the projections when several classes are present. MD hooks are generic in
  `MDStepper` (`_drift` + position correction with the velocity impulse, `constrain_forces` after each
  evaluation, velocity projection after the second kick and after any stage with components);
  `MDState.com_mask` turns `fix_com` off for anchored structures; dof = 3n - removed (- 3 with fix_com).
  Relax: forces projected before the convergence test, steps adjusted, `FixSymmetry` symmetrises the cell
  gradient and step. Not implemented (raise `NotImplementedError`): constraints with a barostat or `domains`,
  `FixSymmetry` in MD, and anything but `FixAtoms`/`FixCom`/`FixSymmetry` with a variable cell. Tests:
  `tests/constraints/test_constraints.py`.
- `python/turbomace/search/` (#45): global search over many walkers, one per structure
  (`search(structures, model, BasinHopping(...) | MinimaHopping(...), steps, seed)`, also exported from
  `turbomace.relax`; see `docs/guide/relax.md`). `base.py`: `GlobalSearch` (extension point: `params`,
  per-walker `state_tags`/`init_state`, `propose` (batched trial minima through `Walkers.relax`/`Walkers.md`),
  `decide`), the `search` driver (per-walker `default_rng([seed, walker_id])`, distinct-minima archives by
  energy plus sorted-distance fingerprint, history of accepted minima, `SearchResult`, `LOG_DTYPE`).
  `basin.py`: Wales and Doye 1997 (Metropolis on eq. 2, uniform displacement, step adapted to 0.5 acceptance,
  optional container; `from_minimum` False = displace the unrelaxed X). `minima.py`: Goedecker 2004 (NVE
  escape stopped at the `mdmin`-th potential-energy minimum, run in `md_chunk` batched `md` calls; beta/alpha
  feedback). `domains=` raises `NotImplementedError`. Tests: `tests/search/test_search.py` (LJ7/LJ13 in
  reduced units, `tests/support/search_helpers.py`; ASE `BasinHopping` as black-box oracle).
- `python/turbomace/md/`: batched molecular dynamics without torch-sim
  (`md(structures, model, ensemble=NVT(Langevin(friction=0.01)))`, see `docs/guide/md.md`). Since #48
  ensembles are objects (no strings; `friction`, `tau`, `pressure`, `compressibility`, `tau_p`, `barostat` are
  the classes' arguments).
  - `component.py`: `Stage` (`PRE_STEP`, `AFTER_KICK`, `MID`, `POST_STEP`), `Component` base (`stages`,
    `params`, `needs_virial`, `varies_cell`, `state_tags` "sys"/"atom"/"step" with `init_state`; "step" is
    per-atom scratch inside one step (migrates with atoms, not checkpointed or requeued; #45 G-JF),
    `apply(state, stage)`, `to_dict`/`from_dict` by class-name registry), `Thermostat`, `Barostat`. Components
    keep no run state on `self` (MultiGPU threads share them).
  - `thermostats.py`: `Langevin(friction)` (MID), `Bussi(tau)`, `Berendsen(tau)` (POST_STEP),
    `NoseHooverChain(tau, chain_length, n_respa, n_yoshida)` (#45: PRE_STEP and POST_STEP half steps of the
    chain, MKT 1992 / MTTK 1996 Trotter + Suzuki-Yoshida; per-system `xi`, `p_xi` `(S, M)` state).
    `Component.energy(state)` (per-system extended energy, default `None`) feeds the log field `conserved` (=
    potential + kinetic + components' energies) in both drivers (`MDStepper.extended_energy`). Tests:
    `tests/md/test_md_nhc.py`. `barostats.py`: `CRescale(pressure, compressibility, tau, anisotropic)`
    (POST_STEP, after the thermostat). `ensembles.py`: `NVE`, `NVT(thermostat)`, `NPT(thermostat, barostat)`
    (validates types and periodicity), `ensemble_from_dict`.
  - `mtk.py` (#45): `IsotropicMTK`, `MTK` (full cell, symmetric `p_g`, system rotated back to the input
    orientation after each MID cell update) and `MaskedMTK(mask)` (Shinohara 2026: only orthogonal cell axes
    fluctuate), Martyna-Tobias-Klein with the Tuckerman et al. 2006 factorisation: chain + `p_g` kick +
    velocity friction at PRE_STEP, `x, h <- x, h exp(v_g dt)` at MID, mirror at POST_STEP (`inner = True`:
    before the thermostat); the barostat's Nose-Hoover chain is `_chain.py` (the chain propagator shared with
    `NoseHooverChain`). Protocol addition: `Component.inner`.
  - Also (#45, `thermostats.py`/`barostats.py`): `Andersen(collision_frequency)` (POST_STEP; per-atom
    collisions with probability `1 - exp(-nu dt)`, under `fix_com` a momentum-conserving heat-bath update,
    `integrators.andersen_collide`; hash streams `2^20 + 2 seed (+1)`) and
    `BerendsenBarostat(pressure, compressibility, tau, mode)` (isotropic/orthorhombic/anisotropic weak
    coupling, coordinates and cell only, equilibration). Tests: `tests/md/test_md_andersen_berendsen.py`.
  - Also (#45) `melchionna.py` (#45): `MelchionnaThermostat(tau)` (single Nose-Hoover, PRE_STEP+POST_STEP,
    state `zeta`, `xi`) and `Melchionna(pressure, compressibility, tau, mask)` (Hoover-type barostat,
    upper-triangular strain rate `eta` in the frame of the input cell (`triangular_frame`), PRE_STEP/POST_STEP
    half steps with momentum scaling `exp(-eta dt/2)`, MID: positions (about the origin: MCH's COM form up to
    a uniform translation, so the skin rule sees no displacement) and cell by `exp(eta dt)`; mass
    `W = V0 tau^2/compressibility`); their `energy(state)` is the terms of the logged `conserved`. `MDStepper`
    runs PRE_STEP in the reverse of POST_STEP's order (inner components first at POST_STEP, then ensemble
    order), so PRE/POST pairs are symmetric; the domain driver treats `CellRejected` from `before_forces` too.
    Tests: `tests/md/test_md_melchionna.py` (ASE `MelchionnaNPT` as oracle).
  - Also (#45) `GJF(friction)` (AFTER_KICK sets the drift velocity, POST_STEP adds the stored correction;
    Gronbech-Jensen and Farago 2013, #45). `VECLangevin(friction)` (#45 item 8, ASE's non-BAOAB `Langevin`):
    Vanden-Eijnden and Ciccotti 2006 in the same AFTER_KICK/POST_STEP pattern, second normal `eta` on its own
    hash stream `integrators.vec_stream` (`1 << 21` + seed); against ASE's `Langevin` at 0 K the positions
    differ by `(gamma h)^2 h v/8` per step (third order, both second-order schemes;
    `tests/md/test_md_vec.py`). `contour.py` (#45 item 8): `ContourExploration` (Waters and Rondinelli 2021,
    Algorithm 1; a `Component` acting at AFTER_KICK (sets `vel = dr/dt`, so the drift is the contour step) and
    POST_STEP (restores it); per-atom state `dir`, `n_old`, `t_old`; first step `maxstep/4`, our choice;
    single device only, needs `st.energy`) in its own ensemble `Contour(explorer)` (`ensemble_from_dict` knows
    it); tests `tests/md/test_md_contour.py` (harmonic hyperspheres, LJ contour, potentiostat, batching).
    `barostats.py`: `CRescale(pressure, compressibility, tau, anisotropic)` (POST_STEP, after the thermostat),
    `LangevinPiston(pressure, compressibility, tau, friction, anisotropic)` (G-JF piston on V or the three
    cell lengths, AFTER_KICK moves cell and positions by eq. 32 of Gronbech-Jensen and Farago 2014, POST_STEP
    the piston's second half kick; per-system state `mass`, `vel`; force uses N kT/V, not 2K; tests
    `tests/md/test_md_gjf.py`).
  - `stepper.py`: `MDStepper` (the one velocity-Verlet skeleton: stages, drift split only when a component
    acts at MID) and `MDState` (`sum` per system, `kinetic`, `kinetic_tensor`, `remove_com_velocity`,
    `set_cell`, `cached`); `driver._Batch` and `domain_decomposition.md._DomainState` (sums allreduced, cell
    through `dom.set_cell`, per-atom state migrating with `_migrate` extra) are its two states. Golden
    trajectories of the string API (`tests/fixtures/ensembles_golden`, `tests/md/test_ensembles_golden.py`)
    pin the single-device numerics bit for bit.
  - `integrators.py`: velocity Verlet, Langevin BAOAB, Bussi stochastic velocity rescaling, Maxwell-Boltzmann
    initialisation; all per system on packed batches, no host sync.
  - `driver.py`: fixed batches under the atom budget (every structure runs the same steps, so no refill), skin
    neighbour list, async log/trajectory copies, non-finite and out-of-memory handling. Host syncs (W4,
    `TM_MD_SYNC`, default 16 on CUDA, 1 on the CPU): speculative chunks of up to k steps run without a sync, keeping
    the largest skin bound and a non-finite probe (`energy.sum() + forces.sum()`) on the device, and sync once after
    the last step's skin bound; a chunk with a rebuild or a non-finite value is undone (`undo`: x0/v0/c0/cs0 plus
    the outputs, volume, generator state and queued logs) and replayed one sync per step (on CUDA the integrator halves run as CUDA graphs, `_stepgraph.StepGraph`, `TM_MD_GRAPH`; single steps replay them too, `TM_MD_GRAPH_SINGLE`; the halves are the fused kernels `k_md_pre`/`k_md_post` of `cuda_md.cu` for NVE, Langevin and the pre half of Bussi/Berendsen up to 1280 atoms per system, `TM_MD_FUSED`), so trajectories are bit
    for bit those of `TM_MD_SYNC=1` (`tests/md/test_md_sync.py` forces it on the CPU over the golden cases; the CUDA
    twin is in `tests/md/test_md.py`). `_plan_chunk` sizes k from the skin margin and the bound's growth since the
    last rebuild and sync (x1.5). Constraints, `skin=0` and callbacks between logs force shorter chunks or k = 1.
    On CUDA the virial of periodic systems is requested every step so the engine's captured graph keeps one key
    (switching it at log steps re-captured the graph). With a fixed cell `skin_bound(..., fixed_cell=True)` caches
    the affine reference positions and strain term in the list's `ref` (same bits). The budget, OOM and spline-group helpers it shares with the relax driver are in `_batching.py`.
  - Clean room: written from the papers cited in `integrators.py`; ASE and torch-sim are black-box oracles in
    tests and benchmarks only (do not read their MD sources).
  - Tests: `tests/md/test_md.py` (NVE vs ASE `VelocityVerlet`, canonical sampling, batching invariance, skin
    reuse).
  - NpT (#41): `CRescale(anisotropic=True)` is Del Tatto et al. 2022 (`integrators.crescale_mu_aniso`:
    symmetric mu from the pressure tensor `(2 K_tensor - W)/V`, noise matrix stream `2 seed + 5` keys
    `3 sid + row`; cell -> cell mu, x -> x mu, v -> v mu^-1, then `integrators.unrotate` rotates everything
    (cell, positions, velocities, forces) back to the input cell's orientation by the polar decomposition of
    `C_ref^-1 C`). `NPT(Langevin()|Bussi(), CRescale())`, isotropic stochastic cell rescaling (Bernetti and
    Bussi 2020, eq. 5, Euler scheme: after the velocity Verlet step, `integrators.crescale_deps` on ln V with
    `P_int = (2K - tr W)/(3V)`, positions and cell scale by `exp(deps/3)`, velocities by `exp(-deps/3)`, no
    force recomputation; virial every step; noise stream `2 seed + 5` with `noise="hash"`); the engine-owned
    graph takes the new `cells` each call, the other path recomputes image shifts from the kept integer
    images; `skin_bound` handles the strain. Units: `CRescale` `pressure` GPa, `compressibility` 1/GPa, `tau`
    fs (relax's `ExpCell(pressure)` is eV/A^3). `LOG_DTYPE` has `volume`. Test: `tests/md/test_md_npt.py` (+
    slow OMAT mean pressure with `TM_OMAT_TMACE`).
  - Many GPUs (#44): `md(..., domains=)` and `relax(..., domains=)` dispatch to `domain_decomposition/md.py` /
    `domain_decomposition/relax.py` for one structure over a `torch.distributed` job (`DomainSystem`,
    `_migrate(dom, extra)` carries optimiser rows). MD runs the single path's `MDStepper` on a `_DomainState`
    with global reductions (rounding-level differences from the pre-#48 domain loop, which summed in another
    order); noise `"hash"` (`integrators.hashed_normals`: `domain_decomposition.system._hash_normal` keyed
    `(structure id << 32) + atom index` and step; Langevin stream `2 seed + 2`, Bussi chi-square `2 seed + 3`
    over the components `3 i + c >= 3 n - (dof - 1)`, R1 `2 seed + 4`), also available on one GPU
    (`md(..., noise="hash")`), so runs agree to rounding. Relax: the optimisers unchanged through
    `domain_decomposition.relax.DistLayout` (`ssum`/`smax` allreduced) on positions in the starting frame `s`
    (migrating with their atoms), the variable cell's three log-strain rows on rank 0 (step broadcast;
    `Grid.set_cell`/`DomainSystem.set_cell` follow it), BFGS gathered by atom id with rank 0's step (within
    `BFGS_BUDGET`). The domains rebuild by `domain_decomposition.md.SkinRule` (strain-aware). `md(...,
    domains=)` also takes `checkpoint_dir`/`checkpoint_interval` (resumes automatically from `latest`, grid
    from the saved meta; `ensemble.json` in each step directory holds `ensemble.to_dict()` and per-system
    component state, `turbomace.md.checkpoint_ensemble(dir)` reads it, resuming with another ensemble warns),
    `trajectory_dir` (per-rank files) and `balance`; `_redistribute`/`rebalance` carry `extra` per-atom state.
    Test: `tests/domain_decomposition/test_md_relax_domains.py` (8 gloo ranks on 2 GPUs vs one GPU).
    Benchmarks: `bench/compare_md.py`, `bench/sweep_md.py`, `scripts/cluster/md_gpu.slurm`;
    `bench/diagnose_md_thermostat.py` checks thermostat temperatures (a hot mean over the first picosecond of
    strained starts is relaxation heat, not a thermostat error).
- `cpp/src/common/engine.cpp`: the executor (`common/` also holds `engine_f32.cpp`, `neighbors.cpp` and
  `tmace_reader.cpp`). Domain halo (#40, the CPU twin of `CudaEngine::set_halo`, used by the
  LAMMPS CPU path):
  `Engine::set_halo(send_off, send_rows, recv_off, recv_rows, max_cols, callback(reverse, cols, send, recv))`
  with engine-owned host buffers, rows in input order mapped to internal order after each graph build
  (`halo_map`); exchanges before/after the ops `halo_values` names, ghost rows get no energy seed; with a halo
  the graph sorts nodes by (ghost, species) (`elem_ptr` then has 2 n_el ranges, range r = element r % n_el)
  and `Graph::NA` (the rows row-local ops loop over; strides stay `N`, `row_segments` gives per-block spans)
  drops to the owned rows from the first conv on: linear/elem_linear, add, act, gate, symcon, edge_sum,
  node_div, zbl and energy honour it (ghost energies 0), conv keeps N (its sender pass reaches ghost senders);
  `TM_SKIP_GHOSTS=0` disables it; Python `Engine.set_halo` (NumPy views need an owner capsule, or nanobind
  hands Python copies); test `tests/backends/cpu/test_cpu_halo.py` (periodic images as explicit ghosts, CPU
  only).
  - Nodes are sorted by species.
  - Edges are sorted by receiver (CSR) with a transpose CSR by sender.
  - Reductions are deterministic.
- `cpp/src/cpu/*`: CPU ops. The `*_host.hpp` headers are shared with CUDA for host-side setup.
- `cpp/src/metal/`: the Metal backend (Apple GPUs). `kernels.hpp` holds the MSL source (compiled at run time with `newLibraryWithSource`, no offline Metal toolchain), `metal_engine.mm` the engine; Python binding in `cpp/bindings/metal_binding.cpp`, tests in `tests/backends/metal/` (marker `metal`).
  - Two entry points: `compute` (host float64 arrays, as above) and `compute_device` (torch MPS tensors in place: buffer handle + storage offset, float32 only; geometry, spline location, dE/dvec, forces and virial are GPU kernels in `kernels.hpp::kDevice`, energies use compensated sums; the spherical-harmonics source is `sph_harm_gen.hpp` converted for MSL by CMake into `build/.../generated/sph_msl.hpp`). `torch.mps.synchronize()` runs before each call. The torch-sim model keeps the neighbour list and skin test on the host in float64.
  - GPU runs the float32 network in one command buffer (generic ports of the CUDA kernels, MPS GEMMs). Float64 on the host (unified memory): edge geometry and spherical harmonics, spline-row location (`loc_idx/loc_t/loc_ih` per edge), energy sums, dE/dvec, forces, virial. Same host-pointer API as the CPU engine.
  - Shader struct mirrors in `metal_engine.mm` must match `kernels.hpp` (4-byte members only). Scalar kernel arguments must have exactly the declared width (`L()` = long, `I()` = int, `F()` = float).
  - Link needs `-U,_openblas_set_num_threads` on macOS (weak symbol in `blas.cpp`); set in `CMakeLists.txt`.
- `cpp/src/cuda/`: the CUDA backend, one translation unit per stage sharing the private header
  `cuda_engine_impl.cuh` (`CudaEngineImpl`, `COp`, helpers used by several stages): `cuda_engine.cu` (public
  API, compute, CUDA-graph replay), `cuda_plan.cu` (arena planning, checkpointing, tiling choices),
  `cuda_graph.cu` (device graph build, tiles and sender lists, edge regeneration, halo, per-tile geometry),
  `cuda_node_ops.cu` (embedding, linear, activations, gates, energy), `cuda_radial.cu` (radial functions,
  edge_sum/node_div, ZBL, attention edge MLP), `cuda_conv.cu`, `cuda_symcon.cu`; `cuda_neighbors.cu` is the
  neighbour search. Device helpers used by more than one stage are `__forceinline__` in
  `cuda_kernels_common.cuh`; kernels stay `static` in their file (no relocatable device code).
  - Each stage file is compiled twice: its `*_f32.cu` twin defines `TM_REAL float` and includes it, so fp64
    lives in namespace `d64` and fp32 in `f32`. A change to one is a change to both; build and test both.
  - Conv layers and the symmetric contraction have NVRTC-generated, model-specialised kernels (`gen_recv_src`,
    `gen_fwd_kernel`, `gen_send_kernel`, `gen_src`). The generic kernels are the fallback and the reference.
    Each conv kernel has a `_wm` variant for materialised weights (`WSrc`: the Att block's edge_mlp output
    with `gWm`, or the exact radial MLP with `dWm` = dW/dr), compiled into its own module when first needed
    (#23; `TM_JIT_WM=0` for A/B). The Att conv's receiver pass writes `gWm` instead of adding when the conv is
    that edge value's only reader and its paths cover every column (`CConv::gw_full`, `DValue::grad_overwrite`
    set per call: untiled, no checkpointing, no halo; the gradient is then not zeroed; CPU twin
    `ConvOp::may_overwrite(2)`; `TM_ATT_OVW=0`).
  - Attention edge MLP (`CEdgeMlp`, CPU `EdgeMlpOp`, #23 att): the lean path (`TM_ATT_MLP=0` for the original)
    runs the output layer's GEMM straight into R and applies the output mask (0 past r_max, cut(r) without
    `apply_cutoff`) to the last hidden activation's rows (`k_mlp_act_fused`), and the backward starts from P =
    dE/dR W_out^T (`k_mlp_gact_last` also adds dcut <P, act(z)> to dE/dr), so no [E, K] pre-activation, copy
    or gradient exists; hidden activations share one buffer `Hb`, which holds dE/dz in the backward. The
    exporter turns a first attention block that reads the bare species embedding into an element-pair radial
    (`Exporter.att_species_down`: `linear_down` of each element's embedding row as `src`/`tgt` pair inputs of
    a radial group; `TM_ATT_PAIR=0` keeps edge_mlp), so only later attention layers run edge_mlp.
  - Exact radial MLP (#23): `radial="exact"` and the over-budget fallback (with the CPU's notice) run
    `CRadial::forward`: forward mode in r on a `[2 chunk, w]` activation (values, then d/dr; one GEMM per
    layer) in chunks of edges through the engine's shared `rex_scratch` (two activations within 1 GiB;
    `TM_REX_CHUNK` forces the chunk for tests), materialising `CudaRadial::Wm`/`dWm` `[E, n_out]` for the conv
    (`WSrc`) and `edge_sum`; `radial_exact` keeps the plan's edge geometry graph-sized. Wm/dWm are graph-sized
    whatever the tiles: `rex_need`/`rex_held` add them to the tile planner (`tiled_need`, the untiled
    estimate, the held bytes of every chooser), and compute throws `OutOfMemory` naming
    spline_tol/spline_mem_budget up front when they cannot fit (15 KB/edge fp32, 30 KB/edge fp64 on OMAT-0
    medium). Tests: `tests/backends/cuda/test_cuda_exact_radial.py` (every variant against CPU exact in fp64,
    mace-torch in fp32, fallback notice, tiles, graph replay).
  - CUDA graph capture runs on an engine-owned non-blocking stream; do not capture on the legacy default
    stream.
  - Node values (data and gradients) live in one arena planned by lifetime (`CudaEngineImpl::plan`, #22). Each
    op declares the forward data its backward reads (`COp::bwd_reads`); a new op, or a backward that starts
    reading another value, must update it or the buffer may already be reused. Gradients are zeroed when their
    lifetime starts (`zero_before`), and every backward must accumulate (`+=`) into input gradients.
    `tests/backends/cuda/test_cuda_memory.py` checks bit identity against `TM_PLAN=0`. `memory_report()` gives
    device bytes by category (#20).
  - Checkpointing (`engine.checkpointing`, #24): the planner's schedule is a list of events (forward ops,
    backward start, then per op in reverse an optional replay block and its backward). Segments start at each
    conv; for the middle segments the ops producing what that segment's backward reads are replayed before it,
    with a second (replay) data buffer per replayed value and the data pointer switched at the replay and
    reset at the next forward. Replayed ops must stay pure (no state beyond their outputs and own workspaces).
    `auto_checkpoint` (W1, `ckpt_mode`, `choose_checkpoint`): an untiled call with gradients whose plan does not
    fit (choose_tile_rows's estimate and 15% margin) sets `checkpoint` for that call; `ckpt_user` is what
    `checkpointing` set, `checkpoint` what the current call uses (`checkpoint_active`); OMAT-0 medium untiled fp32
    70.4 -> 54.0 KB/atom.
  - Receiver tiling (#25-#34): a segment that is a conv followed only by row-local ops (`row_local_ops`) can
    run over tiles of receivers (`tile_rows`, or `auto_tile` when the dry-run plan does not fit). Ops see the
    graph through `GView` (`E.gv`, receivers `0..N-1` of the view, `n0`, `NH` for graph-sized inputs such as
    the conv's H, per-tile sender lists); untiled runs use the full view and stay bit-identical. Inside a
    tiled segment values are tile-local (tile arena, planned by lifetime over one tile's schedule) or proxied
    (graph-sized, rows copied in and out per irreps block). The backward pass either keeps what the tile's
    backward reads (`TSeg::keep`, graph-sized `keep_glob` buffers in the node arena laid out tile by tile,
    tile rows at `n0 * width` in the tile's block layout, bound in place by `tile_bind` so no copies and no
    tile-arena slots; `keep_tiles`/`choose_keep`: when the dry-run plan with them fits) or replays per tile
    the ops producing it (replaying layers keep their conv consumer's output in pinned host memory when it has room,
    `TM_TILE_HOST`, so most tiles skip the conv in the replay); the conv sender pass adds into dE/dH from per-tile sender lists (fixed order, no
    atomics). Tiled plans move row-local ops into the earliest layer holding their inputs (readouts) and
    edge-only ops (ZBL) into their consumer's layer (`reorder_ops`; untiled plans keep the program order).
    When every layer is tiled (`geo_tiled`), edge geometry, harmonics, dE/dr and dE/dvec are per tile, forces
    and the per-atom virial are accumulated per tile, and the receiver array, sender transpose and per-system
    edge lists are not kept (kernels find an edge's receiver with `csr_row`). New edge-reading kernels or ops
    must handle the tile view and a missing receiver array.
  - Memory/speed trade-offs (#35), one switch each, no profiles: `lazy_tile_lists` (`lazy_mode`,
    `choose_lazy`: each tile's sender lists built in the backward pass by `tile_lists`, a CUB sort of the
    tile's edges and one host sync per tile and pass; kernels read the lists through `gv`), `keep_narrow`
    (`narrow_keep`: replaying tiled layers keep values up to that width instead of replaying their producers),
    `recompute_inputs` (the planner recomputes a replaying layer's graph-sized inputs that the pre-conv ops
    make from graph inputs alone just before the layer's backward: `replay_before[ts.last]`, run at the start
    of the tiled block; `data_cur` is the buffer a value's data is in now), `regrow_tiles` (when no tile size
    meets the chooser's margin, the first call records the free memory at its end, `last_free_after`, and the
    next call regrows the tiles once: `chosen_fallback`, `regrown`; a fallback choice stands while Ne stays within
    0.1% of the Ne it was made for, so jittered calls and MD steps reach the regrow). Each must keep results bit-identical at a
    fixed tile size (`tests/backends/cuda/test_cuda_tiling.py`). `tf32` (default off: `cublasSetMathMode` TF32
    on the engine's handle; float32 GEMMs 11-15% faster on MACE-OFF23, energies 1e-5 to 7e-5 eV/atom and
    forces up to 3e-3 eV/A off; no effect in float64). `tile_geometry` (default -1,
    `geo_mode`/`choose_geo`/`geo_off`: after `choose_keep`, when tile lists are kept and the dry-run plan with
    graph-sized geometry and harmonics fits, `plan` sets `y_tiled` and `geo_tiled` off, so geometry is
    computed once per call instead of per tile and layer; 0 forces graph-sized, 1 the per-tile behaviour;
    tests that compare other switches bit for bit pin it). `node_virial` (default -1: per-system virial sums
    per tile, `k_tile_sys_virial` into `vir_acc`, when tile lists are lazy; else the per-atom `w_node`).
    `regen_edges` (default -1: when tile lists are lazy; `compute()` passes the cell list from 1M atoms): with
    the CUDA neighbour search's cell list (`set_cell_list`, filled by `batched_neighbor_list(..., cells=)`),
    fully tiled plans drop `g.sender` and the packed shifts after planning, and `tile_edges` rebuilds each
    tile's: one warp per receiver scans its own neighbourhood, tests each candidate exactly as the sender's
    warp did (mirrored bin wrap, `nl_pair_r2` with explicit rounding, shared with `cuda_neighbors.cu`) and
    keys it (sender, lane, offset); a segmented sort restores the stored order. `TM_REGEN_CHECK=1` compares
    every tile with the stored graph before dropping it. The engine keeps the search's int64 indices as int32
    (`cl_sys`, `cl_bin`, `cl_order`, `cl_bstart`) and not the unwrapped positions (W1). Fully tiled plans add forces
    straight into the caller's array at `node_perm` rows (`f_perm`) when one is given; `f_int` and `k_scatter3`
    only without it. `sender_chunk_rows` (#36, default 0): untiled runs do
    the conv sender pass per block of receivers with `build_sender_lists` lists (`chunks`, `c_*`); results
    change at rounding level.
  - Host offload (`engine.host_offload`, `h_mode`, `TM_H_OFFLOAD`, `cuda_offload.cu`; W1 follow-up): with
    `h_offload` (automatic: `choose_tile_rows` found no tile size under its margin, `choose_offload` for fixed tile
    rows, and `h_host_room` sees room in host memory, MemAvailable and the cgroup limits; 1 forces it on tiled
    calls with gradients), `plan` puts in `h_list` every tiled layer's conv input that nothing but that conv reads
    after the forward pass (`h_candidate`; `recompute_inputs` then does not recompute it): its device buffer ends
    after its last forward reader, `h_store` copies it on `h_stream` (beside the forward pass, joined after that
    reader) to pinned mapped host memory (`h_host`, `h_ensure_host`; no room or a failed allocation re-plans
    without, i.e. out of memory as before), and in the layer's backward `h_tile` fetches each tile's senders' rows
    (zero-copy reads, 16-byte words) into a device row cache (`h_cache_glob`, in the arena for that block only,
    `h_cap` rows: 4x the most distinct senders of a tile, at least 2x those of a 32k-row tile, counted per graph
    by `h_senders`; it fits in the arena's backward headroom, the arena peaks in the forward). Slots stay filled across
    tiles (`h_slot`/`h_owner`/`h_stamp`, free slots taken first in first out from `h_head`), so each row crosses
    PCIe about once per species block of tiles (3.0 rows per graph row on SrTiO3). The conv's replayed forward
    and receiver pass read H there through senders remapped to slots and the slots' species (`CConv::h_in`,
    `h_bound`); the sender pass is unchanged, so results are bit-identical at a fixed tile size
    (`test_host_offload_is_bit_identical`, `test_host_offload_capacity_configuration`). In the offload branch the
    chooser also counts the graph arrays a fully tiled plan frees before it allocates (`drop`). `tiled_need`'s
    fully tiled term counts the per-atom force buffer only without a caller's force array (`est_f_given`, set by
    compute) and the per-atom virial only when the tiles will not sum per system (`est_wnode_free`: set by
    `choose_tile_rows`' `need_at` when S <= 64 and `choose_lazy` for those rows says lazy; its room only shrinks
    before compute asks it again); before, 96 B/atom (2.2 GiB at 24M atoms) were counted and never allocated. The
    node arena is placed by `detail::place_lifetimes_best` from 1 GiB (the smallest of first fit in four orders;
    TM_DEBUG prints which; below 1 GiB first fit by size, since small graphs re-plan every call). Not with a domain
    halo. `host_offload_active`; `memory_report()` `host_offload_pinned` (host bytes) and `host_offload_cache`.
    OMAT-0 medium fp32: arena 4.57 -> 3.07 KB/atom at the limit, 2.5 KB/atom of pinned host memory, 7-8% slower
    at a fixed tile size with the serial fetch (~24 GB/s on the compute stream).
    Prefetch (`h_prefetch`, `TM_H_PREFETCH=0` for the serial fetch, read at engine construction): `h_prepare(t+1)`
    runs before tile t computes: tile t+1's regenerated edges (`tile_edges(t, b)`) and lazy sender lists
    (`tile_lists(t, b, snd)`) go into the second tile buffer set (`tile_snd1`/`tile_sh1`, `ts_*1`, `ts_n[b]`, b =
    tile & 1; kept lists need nothing), the compute stream waits for tile t's copy (`h_pev[t & 1]`), then
    `h_assign` marks/assigns tile t+1's misses with `keep_from = t` (slots stamped by tile t stay taken; the cache
    holds both tiles' senders since `h_cap` >= 4 tiles' senders, guarded) and `k_hc_copy` (one warp per miss over
    `h_mrow`/`h_flist`, 16 blocks (`TM_H_COPY_BLOCKS`; a block per SM over all SMs made the kernels sharing those SMs as much slower as the copy took, so nothing was gained), miss count read on the device) runs on `h_stream` (highest priority, `h_make_stream`). `h_bind(t)`
    (after `tile_view`) binds set t & 1 (`bind_lists`, `cur_tile_sh` for `tile_geom`), waits for its copy and
    remaps. Same host syncs per tile (tile_lists' one); the first tile's copy is not overlapped. 12.0M atoms with
    8192-row tiles: +0.9% over no offload instead of +7.9%.
  - `build_graph_device` sorts the edges in CUB's double-buffer mode and frees the sort's inputs before the
    senders are allocated: 16 instead of 32 bytes per edge at its peak (the same stable sort), which with the
    caller's neighbour list (20 bytes per edge) set the largest graph that could be prepared (W1 follow-up).
  - Graphs from `TM_DEVICE_GRAPH_EDGES` (4096) edges are built on the device with CUB stable radix sorts in the
    host build's order (`build_graph_device`); `prepare_graph` makes the engine own a graph with packed image
    shifts (`ish8`/`ishp`, internal order, no `edge_perm`), and `compute_torch` then takes
    `sender=receiver=shifts=None` with `cells`; int32 `shifts` with `cells` are image indices formed into
    vectors by the geometry kernels. `release_workspace` frees the arena and tile buffers (callers do this
    before large neighbour-list builds).
- **CPU fp32:** every CPU translation unit is compiled twice. `common/engine.cpp` and `cpu/*.cpp` build the float64
  engine in `turbomace`; the `*_f32.cpp` twins define `TM_CPU_F32` first and build the float32 engine in
  `turbomace::f32` (`precision.hpp`: `TM_PREC_BEGIN/END`). Type-independent code (`Irreps`, `Params`,
  `Options`, `Graph`, `build_graph_host`, `poly_cutoff`, the activation templates) stays outside those markers
  and is defined once. Host-side setup (spline tables, radial MLP, ZBL, symcon coefficient tables, weights) is
  float64 in both builds and is converted on load (`cvt<real>`). BLAS lives in `cpu/blas.cpp` (compiled once,
  double and float overloads). The Python binding is instantiated per precision from `engine_binding.hpp`.
  CUDA TUs never define `TM_CPU_F32`, so they still see `real = double`. A change to a CPU op is a change to
  both builds; build and test both.
- **CPU ISA modules:** the same sources are built as `_core` (baseline x86-64), `_core_v3`
  (`-march=x86-64-v3`) and `_core_v4` (`-march=x86-64-v4`, 256-bit vectors) when `TURBOMACE_ISA_VARIANTS` is
  AUTO/ON (x86-64, not native, not macOS). They are separate extension modules, not separate namespaces,
  because inline functions compiled with different `-march` flags would be merged by the linker and could
  execute illegal instructions. `python/turbomace/_isa.py` imports the best one the CPU supports
  (`/proc/cpuinfo` flags; `TM_ISA` overrides); CUDA and the neighbour list always use `_core`. Never add code
  that is shared between modules through a header-only static/inline definition without checking it lives per
  module.
- **CPU kernels:** `cpu/simd.hpp` has portable 32-byte vector-extension SIMD (`TM_SIMD_BYTES`). The conv
  groups CG entries by (M, m1) pair with `T[p] = sum cg*Y`, the channel count is a template constant for C =
  128/64/32, and the fused receiver kernels use explicit SIMD. GEMMs go through `blas::gemm_rows` (rows split
  over the OpenMP threads, OpenBLAS forced single-threaded).
- `tests/`: folders mirror the package (`md`, `relax`, `constraints`, `search`, `domain_decomposition`,
  `dispersion`, `backends/{cpu,cuda,metal}`, `native`, `parity`, `export`, `interfaces`, `bench`,
  `qualification`); shared helpers and cases (`helpers`, `model_cases`, `relax_helpers`, ...) in
  `tests/support/`. pytest runs with `--import-mode=importlib`, so test file names may repeat across folders.
- `scripts/cluster/`: `env.sh`, `build.sh`, `test.slurm`, `bench.slurm` for BlueBEAR.
- `bench/`: the benchmark suite and configs. `bench/plan/` keeps the plan-2026-11 harness (`common.py`,
  `drv.py`, `kernels.py`, `records.py`; environment scripts in `scripts/cluster/envs/`), its reports are in
  `bench/baselines/plan-2026-11/`. `archive/PERF_NOTES-2026-10.md` has the profiles, results and what did not
  work up to early November 2026. The same-hardware competitor matrix (9 Nov) adds `capacity.py` (capacity bisection),
  `probe.py`, `compete_drv.py` (MD and mixed relaxation against torch-sim) and `compete_report.py` (tables); its records
  and manifest are in `bench/baselines/compete-2026-11/`, environments `cueq13.sh` and `sx012.sh` in `scripts/cluster/envs/`.
- `archive/`: frozen experiment output, one-off drivers and old reports (index in `archive/README.md`). Do not
  edit or extend it; new results go to `bench/baselines/<set>/`.
  - Published comparison numbers come from archived sets in `bench/baselines/<set>/` (JSONs + `manifest.json`)
    through `python -m bench.report`, which writes `docs/_generated/benchmarks.md`,
    `docs/_static/benchmarks/*.svg` and the README block between the `benchmarks:start`/`end` markers. Do not
    edit those by hand; `--check` verifies them.
- `build_tools/`: Conda environment, build and provenance scripts. `Makefile`: the targets above.

## Verified so far
- **CPU engine vs mace-torch:** 24 architecture variants pass (see `tests/support/model_cases.py::VARIANTS`).
  - Exact mode: within 1e-10 eV/atom and 1e-9 eV/Å.
  - Spline mode: within about 1e-8 eV/atom and 2e-6 eV/Å on MACE-MP-medium.
- **CUDA (nvcc 12.6, A100):** all CUDA and torch-sim GPU tests pass. CUDA agrees with the CPU engine (magnitude-scaled tolerance) and with mace-torch, and results are deterministic run to run. fp32 mode matches mace-torch to about 2e-5 eV/atom and 2e-4 eV/Å (`tests/qualification/test_q1_parity.py::test_cuda_fp64_against_cpu_and_fp32_against_mace`, which with `test_cpu_against_mace` is the parity test of every variant; the unit files no longer repeat it).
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
   - MP-0 small, MPA-0 (Density + Agnesi + ZBL);
   - (done: MACE-OFF23 small and medium against mace-torch in `tests/parity/test_mace_off.py`, water box, periodic organics with H C N O S F P Cl, a cluster: fp64 CPU/CUDA within 2e-11 eV/atom and 2.6e-7 eV/A, CUDA fp32 within 7e-8 eV/atom and 1.8e-6 eV/A; run with `TM_MACE_OFF_DIR` pointing at the checkpoints);
   - a real multihead model (e.g. MH-1);
   - a real model using embedding_specs (e.g. OMOL) or the NonLinear block.
   - Synthetic models cover these code paths, but trained weights have not been tried.
3. **Large-system and scale tests:**
   - ~~more than 10k atoms on CPU~~ (done: 27k atoms on CPU fp64/fp32 and Metal, now `tests/backends/test_large_supercells.py`, 64k checked by hand: energy per atom of a perfect crystal is size independent to 1e-13 on CPU fp64 and 2e-9 on Metal, 2 s for 64k atoms on CPU, 0.4 s on Metal, 4.6 GB and 1 GB resident);
   - more than 2^31 flat feature elements on GPU (int64 offsets);
   - spline table memory with many present elements and element-pair-dependent radials (Agnesi/Soft/NonLinear build ordered or unordered pair tables). The default budget is per device (`model.default_spline_budget`: CUDA 1/16 of GPU memory in [512 MiB, 4 GiB], CPU 2 GiB, Metal 512 MiB; `load(..., spline_mem_budget=)`, #21); past it, the CPU falls back to the exact MLP and CUDA/Metal throw.
4. **AttResidual performance:** it materialises E×K weights plus stored activations, and that has not been benchmarked. Memory could be large.
5. **torch-sim on GPU in long runs:** autobatching with the Verlet skin, and NPT/cell filters. The neighbour list is reused under a changing cell with the rule `2u + eps (r_max + skin) < skin` (`u` = displacement relative to the affinely deformed reference positions, `eps` = ||C0^-1 (C - C0)||); it is rigorous for every pair not in the list (the old bound based on stored image shifts was not). Long-run pressure bias across rebuilds is not qualified (see `docs/accuracy.md`). The same rule is `SkinGraphBuilder` on the ASE path; change them together and keep the mutation-checked adversarial tests (`tests/interfaces/test_skin_neighbors.py`, `tests/interfaces/test_torchsim.py`).
6. **NVRTC fallback paths:** a fresh-process regression runs the generic kernels (`TM_JIT=0 TM_GRAPH=0`) for fp32 `corr4`/`residual` and fp64 `corr4`/`att`. The automatic fallback for very large monomial sets (`cuda_engine.cu`, `gen_src`) is still not exercised.

## Validation gotchas and contracts
- **Sanitizer coverage (2026-10-28, A100, CUDA 12.6, compute-sanitizer 2024.4, small test systems):**
  `sbatch scripts/cluster/racecheck.slurm` runs the tool over both paths. On the NVRTC-specialised path (the
  default) racecheck reports 0 hazards for fp64 and fp32 `corr4`, `residual` and the attention variants
  (specialised symmetric contraction), with and without CUDA-graph replay; synccheck and memcheck report 0
  errors on fp64 `corr4`. The specialised forward and sender kernels use no shared memory (registers only) and
  the receiver kernel uses shared memory with block-wide reductions, so racecheck is meaningful for the
  receiver and the generic kernels. The `_wm` NVRTC conv variants for materialised weights and the exact
  radial MLP kernels (#23, 2 November): racecheck 0 hazards on fp32/fp64 `att` (q1 parity) and fp64 exact
  `corr4`/`density`; memcheck 0 errors on fp64 exact `att`/`agnesi_zbl`/`nonlinear_mixed` and `att_mixed`
  (`TM_GRAPH=0`). 11 November (#122, job 61439995): racecheck and memcheck 0 on `k_lin_tc`/`k_lin_tc2` (forced,
  untiled and 16-row tiles), the multi-node symcon kernels (`TM_SYMCON_ATOMS` 3/4 from 0 nodes, fp64/fp32) and the
  pinned host buffers of host offload and host keep; `merged_gate.slurm`'s sanitizer stage runs all of these. A test
  that runs its configurations in child processes is not instrumented by compute-sanitizer (the summary is the
  parent's alone): run the child program in the checked process, as the gate's `sanc` does. Not covered: large
  systems (sanitizer runs are too slow) and multi-GPU.
- **Run the generic CUDA path too.** A fresh process with `TM_JIT=0 TM_GRAPH=0` exposed a race in
  `k_conv_fwd`: warps could overwrite the single-buffered input features and weights for the next edge while
  others still read the previous one (fp32 `corr4` error 0.0055 eV/atom). The default JIT path hid it. A block
  barrier after consumption fixed it. After any conv-kernel change, run the CUDA tests on both paths and run
  `compute-sanitizer --tool racecheck` on fp32 `corr4`, fp64 `corr4` and fp64 `att`. The selector
  `-k "fp32_against_mace and corr4"` (and `... and att`) in `racecheck.slurm` and the merged-main job covers all three:
  it matches `test_cuda_fp64_against_cpu_and_fp32_against_mace[<variant>]`, which runs the CUDA fp64 engine before
  fp32 (#122).
- **CUDA build on a CPU node:** a CUDA build links `libcuda.so.1`, so `turbomace` does not import where there is no
  driver; `tests/conftest.py` then stops the session with one line (`pytest_sessionstart`) instead of 93 collection
  errors. Run the CPU suite there with the toolkit's stub on the library path (`$EBROOTCUDA/lib64/stubs`,
  `CUDA_STUB_DIR` in `relax_cpu.slurm`) or with a CPU build (#122).
- **Behaviour contracts** (these raise now; do not loosen them silently):
  - `precision` other than `"fp64"`/`"fp32"`, an unsupported `device` or `radial`;
  - `radial=` / `spline_tol=` on the ASE calculator or the torch-sim model that conflict with an already loaded model (they used to be silently ignored; `as_model` in `model.py` is the single rule);
  - coincident atoms, including periodic images, in native neighbour builders and checked engine evaluations (exact zero displacement from the original positions, not after wrapping); CUDA `compute_torch` needs `check_geometry=True` or an explicit engine check for a synchronous error;
  - a missing `atoms.info` model feature with no default (it used to be filled with 0);
  - `create_graph=True` / Hessians (higher-order autograd is unsupported);
  - invalid public tensor/array metadata (device, dtype, layout, shapes) before array access, and invalid spline options; graph index contents and cross-system edges are checked natively on graph rebuild before cached graph state is mutated. The low-level CUDA pointer API still trusts its buffer metadata.
- **Fallbacks must warn.** Any path that silently takes a slower fallback (spline tables over budget, generic CUDA kernels, a lower ISA module) records a notice in the engine (`Engine::notify` / `CudaEngineImpl::notify`) which `TurboMACE._flush_notices` emits once as a `TurboMACEWarning` (`TurboMACE.notices`). Add a notice, a test in `tests/backends/test_fallback_warnings.py` and a row in the fallback table of `docs/reference/configuration.md` when you add a fallback. Choices the user made (`radial="exact"`, `TM_JIT=0`) do not warn.
- **Cache keys:** ASE results are invalidated when charge/spin or other embedding features change. Callers must advance the graph version when topology, species or system mappings change. The low-level CUDA pointer API is a trusted interface.
- **Per-atom energies** are available from `compute()`, the ASE `energies` property and the CUDA `compute_torch` path.
- **Spline options:** changing the radial mode or options on a prepared engine now rebuilds the tables (before, a prepared CPU engine kept the old spline tables, about 1.8e-6 eV/Å off).

## Qualification set (issue #7)
`tests/qualification/` holds the named set with fixed criteria (parity, finite-difference consistency, smoothness scans, invariances, rejection, dynamics; baselines in `bench/baselines/`). Use `qual.check(item, case, achieved, tol)` so the margin lands in `build/qualification/results.md`. Run it after any engine change; see `docs/accuracy.md`. CUDA-versus-CPU parity is relative (1e-9) because the AVX CPU modules sum in a different order from CUDA.

The [28 October follow-up](archive/reports/validation-2026-10-28.md) records stored-spline,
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
4. **Allocation failure:** a CUDA out-of-memory error (`cuda_detail::OutOfMemory`: `cudaMalloc` or cuBLAS) resets the engine's graph, graph version and prepared tables and leaves it usable, which the OOM back-off in `relax`/`md`/`compute` relies on; other CUDA runtime failures invalidate the engine and require reload; capture cleanup, constructor resources and NVRTC module/program ownership are exception-safe. Tests inject `cudaMalloc` failure after capture: out of memory leaves the same engine correct, another error code rejects reuse until a fresh engine is loaded (`tests/backends/cuda/test_cuda_resources.py`). Transactional recovery from other runtime failures remains unsupported. Caller arithmetic can still overflow before `ensure`. Very large valid image enumerations need resource-admission limits; partial-PBC native cells still need a fully invertible cell.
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
   - Metal fallback notices: tested for the symmetric contraction beyond the specialisation limits (`tests/backends/test_fallback_warnings.py`, a 16-component correlation-4 model); the conv compile-failure notice has no trigger to test.
2. **LAMMPS pair style (#40)** (`lammps/`, `docs/guide/lammps.md`): CUDA and CPU pair styles, a KOKKOS version and a native `.tmace` reader are done. Not done: Metal, per-atom virials, models with per-atom input features.
3. **Remaining CUDA performance ideas** (each worth single-digit percent; see `archive/PERF_NOTES-2026-10.md`):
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
5. **Neighbour list:** the native list is chunked over OpenMP threads and returns numpy arrays; the GPU cell list is `turbomace.neighbors.cuda_neighbor_list` (`cpp/src/cuda/cuda_neighbors.cu`, warp per atom, deterministic order; torch-sim signature, ASE `neighbor_backend="cuda"`). It is the `TorchSimModel` default on CUDA models. Large graphs are built on the device (`build_graph_device`, see the CUDA notes above).
6. **Smaller gaps:**
   - the exact radial mode on CUDA (CUDA requires splines);
   - mixed heads within one batch;
   - per-atom virials;
   - a torch op with second derivatives or weight gradients (training).
