# TODO: what is still needed to publish TurboMACE

Status reconciled for the 29 October 2026 merge. `CLAUDE.md` ("NEEDS TESTING", "Qualification backlog", "STILL NEEDS WRITING")
has the detail behind most items; this list is the order to work through them in.

## Blocking any release
- [ ] Fix GitHub Actions billing so CI can start (jobs currently fail in 2-4 s: "recent account payments have
      failed or your spending limit needs to be increased"), then get `ci.yml` green: CPU tests on Linux and
      macOS, the `nvidia/cuda` compile job.
- [ ] Add a top-level MIT `LICENSE` file and complete the package metadata: authors, project URLs, classifiers,
      keywords. Preserve the native dispersion licences and third-party notices; `pyproject.toml` now declares
      `MIT AND LGPL-3.0-or-later AND Apache-2.0`.
- [ ] Run the CUDA suite and the CUDA benchmark matrix on the A100 against the merged `main`;
      `bench/baselines/a100-cuda.json` is the reference. The later RTX 4080 SUPER runs, including dispersion,
      are recorded in `docs/workflow/validation-2026-10-28.md` and `docs/workflow/dispersion-validation.md`.
- [ ] Run `wheels.yml` (cibuildwheel) and install the wheels into clean Linux and macOS environments; check the
      macOS wheel with and without a Metal device (Metal is built by default on macOS).
- [ ] Tag a first release (0.1.0) and write a changelog.

## Needed to back the accuracy and speed claims
- [ ] Run real trained models, not only synthetic ones: MACE-MP-0 small, OFF23, a
      real multihead model, a real embedding-spec model (OMOL) or NonLinear block. Check accuracy against
      mace-torch and speed on CPU, CUDA and Metal. (MPA-0 medium: `tests/test_mace_mpa.py` on CPU/CUDA with
      `TM_MPA0_MODEL`, #23 density, PERF_NOTES; not yet on Metal.)
- [ ] Density blocks (#23 density follow-up, proposals in PERF_NOTES): fold `node_div` into its consumer
      (the symmetric contraction's load of A, or the first layer's skip `elem_linear`) and `edge_sum`'s forward
      into the conv forward; batch the first plain block's 12 per-element skip GEMMs; Metal: port the
      vectorised/fused `node_div`.
- [ ] Run the qualification set (`tests/qualification/`) on Metal and additional real checkpoints; the
      28 October follow-up includes cached MACE-MP-0 medium parity and bond scans.
- [ ] Re-run the batched-driver comparisons (`relax_sweep.slurm`, `relax_gpu.slurm`, `md_gpu.slurm`) on an idle node
      with repeats (median and spread), archive them as a new set in `bench/baselines/` and regenerate the published
      tables with `python -m bench.report`. Warm the other tools' engines too (their times now include one spline-table
      build). The current set (`a100-relax-md-2026-10`) is single runs on a shared cluster.
- [ ] Re-record the benchmark baselines on idle, controlled hardware: the M1 Max baseline
      (`bench/baselines/m1max-metal.json`) was taken on a busy laptop (up to 2x run-to-run variation) and the
      Ice Lake CPU baseline on a shared node. Use repeats and report spread.
- [ ] Redo the symmetrix-xl comparison on one machine with matched threads and precision, ideally with a CUDA
      comparison on the A100 (symmetrix has no Metal backend); keep the setup notes in `bench/README.md` current.
- [ ] Run `bench/compare_serial.py` and `bench/compare_batched.py` with a real checkpoint (e.g. MACE-MP-0 medium) on
      CPU, CUDA and Metal; archive the JSON next to the baselines.
- [x] Benchmark the AttResidual block (#23 att: PERF_NOTES "Kernel optimisation: att"; lean edge MLP, first block splined).
- [ ] Attention conv weights: alias dE/dR with R (run the conv's sender pass before the receiver pass, which then
      writes dE/dR over the weight it has just read): one [E, K] buffer less, about 10 KB/edge in fp64 (#23 att follow-up).
- [ ] CPU attention edge MLP: vectorisable activations (polynomial exp for SiLU instead of scalar `std::exp` behind a
      per-element switch); measure on the reserved cores first (#23 att follow-up).
- [ ] Attention conv: compute R per edge chunk inside the conv (last edge-MLP GEMM fused into the materialised-weight
      conv) so neither R nor dE/dR is materialised (#23 att follow-up).
- [ ] Lean attention edge MLP and the first-block element-pair radial on Metal (`MEdgeMlp`: MPS GEMM straight into R,
      mask on the last hidden layer; the exporter change already applies) (#23 att, Mac follow-up).

## Large systems on CUDA (#19, branch `cuda-tiling`)
- [ ] Regression tests in `tests/` for tiled runs (tiled vs untiled across variants, NVRTC and `TM_JIT=0`, determinism), the GPU graph build (`TM_DEVICE_GRAPH_EDGES=1` bit identity), `prepare_graph` / `None` edges, int32 image shifts and auto tiling; today these checks are scripts outside the repository.
- [ ] Speed of tiled runs (#34): the replayed layer forward costs about 25% at 400k atoms and small tiles up to +80%. Ideas: tiles that are spatially compact across species (fewer, denser per-tile sender lists, smaller tile lists), keeping the replayed values when memory allows, fewer launches per tile (CUDA graphs per tile shape).
- [ ] Conv backward is 61% of an untiled call (receiver pass 37%, sender pass 25%). A warp-per-edge receiver pass was tried and was slower (599 vs 472 ms at 400k atoms); see PERF_NOTES.md.
- [ ] Multi-system batches with tiling are covered by the variant checks only on small systems; check per-system virials of large tiled batches.

## Known correctness gaps (`CLAUDE.md`, "Qualification backlog")
- [x] 30 October audit: validate atomic numbers and element preselection; preserve program weights when adding tensors; reject invalid MD/relax batch controls; guard exact CUDA allocations against byte-count overflow. CPU fp32 benchmarks and CPU ISA/arena-setting provenance are covered by regressions.
- [x] E16 for FP64 CPU/CUDA: retain double spline coefficients and measure sampled error after storage.
- [ ] E16 remaining: the FP32/Metal rounding floor and phonon/Hessian convergence for non-C2 splines.
- [x] E17: reject undefined geometry on every entry point: CPU engines and Metal (host and zero-copy) done.
- [x] E17 on CUDA: `compute_graph` checks automatically; `compute_torch` remains asynchronous by default,
      with `check_geometry=True` or an explicit engine check before the next evaluation for recoverable errors.
- [ ] E18: bond scans (dimers, crowded bonds) per real checkpoint through mace-torch, CPU, spline and GPU.
- [x] CUDA runtime failures invalidate the engine and require reload (out of memory resets it and stays usable); capture and resource cleanup
      are exception-safe and allocation-failure injection is tested.
- [ ] Transactional whole-engine allocation-failure recovery; resource limits for very large image enumerations.
- [x] fp32 total energies with large atomic offsets: CPU/CUDA and Metal host outputs preserve double offsets.
      Resident MPS outputs remain float32 and cannot preserve sub-ULP changes at large total energies.
- [ ] E19 and E21 before trusting accelerated simulations: phonon/Hessian convergence, ensemble distributions and
      effective samples per second (E20, the pressure across neighbour rebuilds, is done for turbomace.md's NpT).
- [x] Scale test above 10k atoms on CPU and Metal (27k atoms in `tests/test_scale.py`, 64k checked).
- [ ] Scale tests still open: more than 2^31 flat feature elements on GPU (CUDA). Spline-table memory with many
      elements and pair-dependent radials is measured (#23 pairrep, PERF_NOTES): per-pair grids (`TM_PAIR_GRID`) cut
      MACE-OMAT-0 medium with 7 elements from 8131 to 2045 MiB (fp64; fp32 half); with 8 elements
      ((Sr,Ba,Ca)(Ti,Zr,Hf,Nb)O3) 2621 MiB, 1979 MiB with shared tables for equal radii sums (`TM_PAIR_DEDUP`), just inside
      the 2 GiB CPU budget (it fell back to the exact MLP before); 9-10 elements in fp64 will exceed it again. Open: the same per-pair grids on Metal (`kernels.hpp` k_locate,
      `metal_engine.mm` fill_sploc, which keep the shared grid). MACE-MPA-0 medium with 8 elements needs 1593 MiB in
      fp64 (4431 before; 2109 without `TM_PAIR_DEDUP`). Decide whether the default CPU budget should rise to 4 GiB; for `apply_cutoff=False` models one table in the
      transformed distance would serve every pair.
- [ ] torch-sim on GPU in long runs: autobatching with the Verlet skin, NPT and cell filters.

## Metal backend follow-ups
- [ ] Layer-2 conv receiver pass is ALU/latency bound: move the per-edge T[M,m1] sums out of the per-channel loop.
- [ ] Grouped multi-path GEMM (a custom in-encoder GEMM was no faster than MPS).
- [ ] Compare against mace-torch on MPS (mace-torch currently cannot run on the Apple GPU: its model casts
      energies to float64).
- [ ] torch-sim's own `validate_model_outputs` fails on MPS inside torch-sim (int64 `allclose` under a float64
      default dtype); report upstream or work around.
- [ ] A test for the conv compile-failure fallback notice (no trigger exists yet).
- [ ] Exact radial MLP on Metal (#23 F1, Mac follow-up; CUDA done): fp32 per-edge MLP kernel (value and d/dr),
      `use_wm=1` conv with a dW/dr buffer, fallback with a notice past the budget instead of `fail(...)`
      (`metal_engine.mm`), drop the guard in `model.py`; test against CPU fp32 exact.
- [ ] Model-specialised Metal conv kernels for materialised weights (#23 O1, Mac follow-up; CUDA done, 1.2-1.3x on
      attention models): `gen_conv_src` reading `Wm[e*K+col]` and writing `gWm` in the receiver pass; time it.
- [ ] D3/D4 dispersion on Metal models (Mac follow-up to #23): the host float64 contexts
      (`_core.HostDispersionContext`, `cpp/dispersion/src/host`) already build on macOS without CUDA; the
      Metal host-array path (`compute`) can add them after `engine.compute` exactly as the CPU path in
      `model.py` (`_add_host_dispersion`) does, in float64. Resident MPS tensors (`compute_device`) would need a
      copy to the host or a float32 GPU port. Lift the `ValueError` in `TurboMACE.__init__`, test against
      `tests/test_dispersion_cpu.py`'s references on the M1 Max and document it in `docs/workflow/dispersion.md`.
- [ ] Per-system joint-embedding rows on Metal (Mac follow-up to the #23 embedding work; CPU/CUDA done): Metal
      models still evaluate per-atom rows in numpy and upload `[N, D]` doubles on every call. Give
      `MetalEngine::set_input` a `per_system` flag and gather `inputs[id][system[j]]` in `MNodeInput` (host
      memory, the graph's internal `system`), then drop the `not self.is_metal` guard of `_hx_per_system` in
      `model.py`; `tests/test_embedding_engine.py` shows the checks to port.

## Features and scope
- [x] D3(BJ)/D4 dispersion with ATM and EEQ on CPU models (#23): host OpenMP float64 contexts in every CPU ISA
      module, checked against the pinned simple-dftd3/dftd4 fixtures and the CUDA contexts.
- [ ] Host dispersion performance (#23 follow-up): ATM is ~0.1 us per triangle and thread (D4+ATM on 320-atom
      SrTiO3 is ~23 s on one core); a SIMD inner triangle loop (vector cube root), a per-atom-pair C6 cache
      for moderate N, and MINRES with a matrix-free or packed EEQ for large D4 systems (the host uses dense LU,
      capped at half the physical memory via `TM_EEQ_MAX_BYTES`, with a warning above 10,000 atoms).
- [x] LAMMPS pair style (#40): `lammps/` plugin, CUDA, per-layer ghost exchange (images on the GPU, other
      ranks by MPI), native `.tmace` reader in `libturbomace_lammps.so` (no Python), KOKKOS device-resident
      `turbomace/kk` (docs/workflow/lammps.md). Both paths are wanted: LAMMPS and `turbomace.dd`.
- [x] LAMMPS on CPUs (`device cpu`, CPU engine halo) and GPU-aware MPI exchange (`gpu_aware`, `turbomace/kk`
      `gpu/aware on`; OpenMPI needs `pml ucx`).
- [ ] LAMMPS follow-ups: Metal engine (needs a halo exchange there), per-atom virials, a 2-node scaling run.
- [x] Barostats and NpT MD (#41): isotropic and anisotropic (full-cell) stochastic cell rescaling in
      `turbomace.md`, on one GPU and with `domains` (cell, grid and domains follow); average pressure, volume
      fluctuations and the E20 pressure across rebuilds checked (docs/workflow/md.md).
- [ ] Bond constraints (SHAKE/RATTLE) and hydrogen mass repartitioning for 2-5 fs steps (#42), across domain
      boundaries in `turbomace.dd`. Single-device batched RATTLE (`FixBondLengths`) and the other constraints
      (`FixAtoms`, `FixCom`, lines, planes, restraints, `FixSymmetry` for relax, `FixInternals`) are in
      `turbomace.constraints` (#45); still missing: constraints with `domains` (per-atom ones could follow their
      atoms by id; bonds need both atoms on a rank or a cross-rank solver), with a barostat (molecular scaling of
      rigid molecules), `FixSymmetry` in MD and `FixInternals` with a variable cell.
- [ ] #45 leftovers after the remaining items (VECLangevin, ContourExploration, ConjugateGradient, GradientDescent,
      RFO, TrustRegionQuasiNewton, GPMin, FixInternals): model composition and long-range electrostatics (item 16) and
      swap Monte Carlo (item 17) are not started; GPMin's marginal-likelihood hyperparameter update (eq. 15) is not
      implemented; the new optimisers and `ContourExploration` do not run with `domains=`; the iterative constraint
      solvers check convergence once per batch, so batches agree with single runs only to their tolerance.
- [x] `turbomace.dd` load balancing by work (#43): cut planes per axis weighted by edges or measured time
      (`DomainSystem.rebalance`, `imbalance`, `md(balance=)`). Still a tensor-product grid: work that varies
      along two axes at once (a sphere in water) balances only per slab; a staggered grid or recursive
      bisection would need neighbour lists of more than 26 domains.
- [x] Multi-GPU through `turbomace.md` / `turbomace.relax` (#44): `domains=` runs one structure over a
      `torch.distributed` job with `turbomace.dd` (NVE, Langevin, Bussi; FIRE, FIRE 2.0, ABC-FIRE, L-BFGS at
      fixed cell), counter-based noise (`noise="hash"`) so runs agree with one GPU to rounding.
- [x] `domains=` follow-ups: NpT (isotropic stochastic cell rescaling, also on one GPU), variable-cell relax,
      BFGS (gathered, within the dense budget), checkpoints with automatic resume, per-rank trajectories and load
      balancing through `md(...)`.
- [x] Exact radial mode on CUDA (#23): `radial="exact"` and the over-budget fallback with a notice, fp64 and fp32;
      NVRTC conv kernels for materialised weights (Att block and exact radial, 1.2-1.7x); chunked forward scratch,
      per-edge weights in the tile planner and an up-front out-of-memory error when they cannot fit.
- [ ] Mixed heads in one batch; per-atom virials.
- [x] `TurboMACE.compute` for many structures on CUDA: GPU neighbour list from 128 atoms per call, chunks under
      the automatic atom budget with out-of-memory back-off, any iterable of `ase.Atoms` (`PERF_NOTES.md`,
      "TurboMACE.compute on many structures"). Open: the ~0.9 ms fixed cost per call of the GPU path, which sets
      the 128-atom threshold.
- [ ] Remaining CUDA and CPU performance ideas in `CLAUDE.md` and `PERF_NOTES.md`.
- [x] NonLinear interaction block (#23 kernel optimisation): `nl_gate` fuses node_div -> add -> gate and narrows
      `linear_res` to the blocks it writes (CPU and CUDA, `TM_NL_FUSE=0` A/B; CUDA 5-8%, CPU 2-7% faster).
- [ ] NonLinear block follow-ups (`PERF_NOTES.md`, "Kernel optimisation: nonlinear"): `nl_gate` on Metal (Mac
      session; Metal currently keeps the three ops); apply the gate inside the A-operand load of the following
      `linear_2` GEMM so the 2048-wide gate output is never stored (residual-owned GEMM path); drop `edge_sum`
      when the block's `beta` is exactly 0 (untrained models only).
- [x] #23 readout (November): fused CUDA readout kernel tried and reverted (no gain, readouts < 2% of the CUDA call and 0.1% on CPU); CUDA graph replay above 256 atoms gives nothing (limit kept); kept `cudaGraphExecUpdate` on neighbour-list rebuilds under graph replay (`TM_GRAPH_UPDATE`, 0.13-0.19 ms per rebuild). Open: a fused readout on Metal (dispatch-bound small systems, no graph replay), Mac session.
- [x] #23 CPU parity with CUDA: engine-owned graph (`prepare_graph`, int32 image shifts with cells) used by md/relax on CPU, `release_workspace`/`memory_report`, lifetime-planned value arena (3x less value memory), first-writer gradient overwrite (~1%), CPU fp32 against mace-torch on all 24 variants (spline and exact). Tried and not kept: non-leaf-only symcon and node-blocked symcon (slower). Not done: the same API on Metal.
- [x] #23 follow-up, residual kernels: CPU conv sender pass fused into the receiver pass through reverse edges (`TM_CONV_FUSE`, symmetric lists and direction-independent radial weights, 3-4% faster complete call); CUDA variant in the NVRTC receiver kernel, opt-in only (`TM_CONV_FUSE=1`, not faster on any model). CPU conv node-loop chunk 16 -> 4 (`TM_CONV_CHUNK`, 5-7%); together OMAT-0 1080 atoms CPU fp32 80.0 -> 72.1 ms, fp64 130.2 -> 115.4 ms. Tried and reverted: CPU software prefetch of the next edge's spline row and node rows (`TM_CONV_PF`, 5-8% slower; spline-row-only not measured), CPU edge-blocked conv forward (`TM_FWD_EB`, slower at 16 threads), CUDA grouped small-GEMM kernel (`TM_GLINEAR`, slower than cuBLAS). See PERF_NOTES.md "Kernel optimisation: residual".
- [x] #23 corr follow-up: depth-first union-walk symmetric contraction on CUDA (4.5x faster for correlation 4, neutral for correlation 3) and CPU (channel chunks, 5-13% faster); NVRTC fallback for large monomial sets tested. Open: the union walk on Metal; on CUDA, the stored-monomial kernels for L=0-only outputs (MACE-OFF23 small: walk symcon 0.17 vs 0.12 ms, +1.3% of the call). Slower and reverted: `TM_SYMCON_NB` (CUDA rows per thread), `TM_SYMCON_NODES=2` (CPU rows per walk).
- [ ] Batched relaxation (`turbomace.relax`; user docs `docs/workflow/relax.md`, results `PERF_NOTES.md`):
  - Done: FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, BFGS; fixed and variable cell; in-flight refill with a cost model
    (`refill="auto"` within 1.1% of the best fixed policy); batching never slower than serial (A100 and CPU), so
    `serial_atoms` is opt-in; element groups when spline tables exceed the budget; A100 benchmarks against torch-sim,
    mace-torch and ASE (strained set and MgO size sweep); CPU suite and GPU tests pass.
  - Design, for picking it up: the cell is a log-strain `L` (`F = expm(L)`, cell `C0 F^T`, positions `s F^T`), its
    gradient from the virial and the Frechet derivative of `expm` (`relax/cell.py`, fixed-order series, no host
    branches); optimisers work on packed atom + cell rows with a per-system live mask and float64 state
    (`relax/optimizers.py`); the driver (`relax/driver.py`) does one host sync per step (a status tensor: rebuild flag,
    live atoms), keeps a host queue, refills by the ski-rental cost model `_StepModel` (`t(n) = a + b n` fitted
    online), and backs off on CUDA out-of-memory. Neighbour lists are TurboMACE's own (`batched_neighbor_list`) with
    the strain-aware skin rule shared with `TorchSimModel` and `SkinGraphBuilder` (change them together).
  - Clean room: written from the papers in the module docstrings; torch-sim and ASE are black-box oracles in tests
    and benchmarks only; do not read PhaseFinder's `fastrelax.py` (written against torch-sim internals).
  - AIRSS-set benchmark: `python -m bench.compare_relax --set airss --airss-dir <directory of AIRSS .cell starts>
    --device gpu --precision fp32` (then fp64, then `--tools turbomace --refill eager,auto,0.5`).
  - Calibrate `_BYTES_PER_ATOM` (the CUDA per-atom memory estimate behind the automatic `max_atoms`).
  - Metal check (`device="metal"`, fp32).
  - Known simplifications, to revisit if a benchmark points at them: neighbour lists are rebuilt for the whole batch
    on a refill (not spliced per system); FIRE 2.0 does not re-evaluate forces after its half step back.
  - Flaky: `tests/qualification/test_q1_parity.py::test_cpu_against_mace[residual-exact-tols0]` failed once in the full
    CPU suite (forces 2.4e-9 against 1.5e-9) and passes alone at 1 and 4 threads: order or state from an earlier test.
  - Jobs (BlueBEAR scripts, any Slurm cluster with the module lines adapted): `sbatch --account=<project>
    --export=ALL,TM_ENV=<python env>[,CUDA_STUB_DIR=<dir>] scripts/cluster/<script>`, where `TM_ENV` has torch, ase,
    mace-torch, torch-sim and this TurboMACE (pass it with `--export`: BlueBEAR does not copy the shell's variables
    into a job). `relax_cpu.slurm` (CPU suite; `CUDA_STUB_DIR` on CPU nodes for a CUDA build), `relax_gpu.slurm`
    (rebuilds the editable install, GPU tests, strained-set benchmark), `relax_sweep.slurm` (size, policy, queue and
    mixed sweeps; `STAGES=` selects), `relax_sweep_cpu.slurm`, `md_gpu.slurm` (`MD_STAGES=`). Logs go to
    `build/jobs/`, JSON to `bench/results/`; publish through `bench/baselines/` and `python -m bench.report`.

- [ ] Batched MD (`turbomace.md`, NVE / Langevin / Bussi at fixed cell):
  - [x] A100 benchmark against torch-sim and ASE (jobs 59752850, 59798317; `PERF_NOTES.md`): 2-10x faster than
    torch-sim with the same engine, about 30x faster than torch-sim with mace-torch.
  - [x] Bussi's 318.6 K over the second 0.5 ps of the strained-set benchmark: the cells are still releasing energy
    (`bench/diagnose_md_thermostat.py`); after 4 ps, or with `tau` 20 fs, it is 300-301 K. The full ensemble
    qualification (E21: distributions, effective samples per second) is still open.
  - Then decide whether to deprecate `turbomace.torchsim` (torch-sim kept only as a benchmark reference).
  - [x] NPT (stochastic cell rescaling, isotropic and anisotropic; #41).
  - Move the shared batching helpers of `relax/driver.py` and `md/driver.py` into one module.
  - Metal check.

## Documentation and housekeeping
- [x] Metal and the comparison benchmarks are documented: `README.md`, `docs/` (installation, configuration,
      compute, torch-sim, torch op, performance, validation, faq, index, API), `PERF_NOTES.md`, `bench/README.md`.
- [ ] Get the docs build warning-free with `-W`: in a bare venv with `docs/requirements.txt`, autodoc reports 4
      warnings (`turbomace.neighbors` and `turbomace.ase` fail to import; the same on the commit before the Metal
      docs). Check the Read the Docs environment and `docs/conf.py` mocks.
- [ ] Add `CITATION.cff` and a short statement of how the engine was developed independently of symmetrix and the
      other reference code (clean room, see `CLAUDE.md`).
- [ ] Decide the paper or preprint scope: engine design, accuracy qualification, benchmarks on named hardware,
      comparison with mace-torch and symmetrix-xl.
- [ ] ASE calculator, joint-embedding models: read the features from `atoms.info` once per step instead of four
      times (two `check_state`, the state copy in `calculate`, `_compute_built`); ~0.065 ms per step together,
      ~2.5% of a 64-atom CUDA step (#23 embedding follow-up, `build/emb/aseprof.py`).

- Spline table build (radial, #23 follow-up): first call on MACE-OMAT-0 medium is now about 0.53 s on the CPU
  (search 277 ms, fill 162 ms). Next: reuse the knots of n for 2n in the interval search (about 40% of its MLP
  rows); on CUDA, evaluate the table MLP on the GPU with the exact-path kernels and write the interleaved
  coefficients on the device. A predicted power-of-two search gave no gain (reverted, see PERF_NOTES "Kernel
  optimisation: radial").
- CUDA exact radial (#23 follow-up): fuse the last radial layer into the conv `_wm` kernels so Wm/dWm are not
  materialised (2 GB per call in fp64 on MACE-OMAT-0 medium 6^3); needs the att/residual kernel owners.
