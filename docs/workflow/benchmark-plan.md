# Benchmark plan: capacity, speed and scaling against other packages

Draft plan for the comprehensive benchmark set (paper and README). Nothing here has been run as a set yet; the
"Exists" column says what the repository already has (`bench.suite` configs, `bench/compare_*.py`, `bench/bench_gpu.py`,
`bench/multi_gpu.py`, `bench/memory_breakdown.py`, `bench/sweep_*.py`, `bench.report`) and what has to be written.

## Protocol (applies to every row)

- **Same model, same graph, same outputs.** Every package evaluates the same checkpoint (converted by the package's own
  tool where needed) on the same structures, with energy + forces + stress, the same precision, and the same neighbour
  graph for graph-only rows. Before any timing, each package's energy, forces and stress are compared with mace-torch fp64;
  a package that misses the fidelity gate is reported with its error, not silently timed.
- **Scopes are never mixed in one plot:** `graph` (engine on a prepared graph), `e2e` (neighbour list included), `ase`,
  `torchsim`, `md` / `relax` (driver). See `bench/README.md`.
- **Default model and system:** MACE-OMAT-0 medium on SrTiO3 (`feedback_benchmark_with_omat`); other models are added
  for architecture-specific rows. Shared-engine claims need most models (OFF23 small/medium, OMAT-0, MPA-0, MP-0).
- **Primary metric: atom-steps/s** (atoms x calls or steps per second, summed over the batch; per GPU or per core where a
  row scales), higher is better, so rows and packages are comparable across sizes. ms/call is kept as the secondary latency
  metric (and for the 3% gate in CLAUDE.md, which already uses atom-steps/s). Capacity (atoms, bytes/atom), kernels (us, TFLOP/s,
  edges/s), setup and fidelity rows keep their own metrics.
- **Statistics:** warm-up, then at least 15 samples (CUDA event-timed, synchronised), median and min/max per round, rounds
  alternating between packages, fresh process per package and round, thread affinity count printed. Peak memory from the
  device allocator (CUDA) and `ru_maxrss` (CPU), recorded with the measurement limits.
- **Clean room (CLAUDE.md):** symmetrix, torch-sim and cuEquivariance are used as black boxes only
  (installed packages, public API, published numbers); their sources are never read, and any clone stays outside this
  repository. Kernel rows K1/K2 call the packages' public operators on shapes taken from an exported MACE program.
- **Unsupported is reported, not hidden.** If a package cannot run a model (or a feature such as density normalisation,
  charge/spin embeddings or attention blocks), that cell is marked `unsupported` in the table and left blank in the plot with a
  marker; it is never dropped silently and never replaced by a different model.
- **Only packages that run the same MACE checkpoint end to end are benchmarked.** Kernel-only libraries that cannot
  (OpenEquivariance and FlashTP, as far as is known) are not included anywhere, kernel rows included; they can be added if they gain MACE support.
- **Provenance:** result JSON, config, git revision, environment snapshot, driver/CUDA version, GPU clocks, node; one
  `manifest.json` per result set (`bench/baselines/README.md`).
- **Capacity rule:** a package's "largest system" is the largest size that completes without OOM for energy + forces +
  stress, found by bisection with the package's own best memory settings; Symmetrix-XL is run in both of its profiles.

## Packages compared

| Key | Package | Notes |
|---|---|---|
| `tm` | TurboMACE (this repo) | CPU fp64/fp32 (ISA base/v3/v4), CUDA fp64/fp32 (untiled, tiled), Metal fp32 |
| `mt` | mace-torch (e3nn) | reference for fidelity; CPU and CUDA |
| `mt-cueq` | mace-torch + cuEquivariance | `enable_cueq`; CUDA only |
| `sx-cap`, `sx-thr` | Symmetrix-XL 0.1.1, capacity profile and throughput profile | both profiles in every row where Symmetrix is shown; models via `symmetrix_extract_mace` |
| `sx0` | symmetrix (original) | CPU/GPU, where it supports the model |
| `lmp-mliap` | LAMMPS ML-IAP (Kokkos) with MACE | multi-GPU and MD rows |
| `ts-mt`, `ts-tm` | torch-sim with mace-torch / with TurboMACE | driver rows |
| `ase-mt`, `ase-tm` | ASE calculators | driver rows |
| `ref-*` | Allegro / NequIP / DeePMD / chemtrain-deploy | different models: published numbers cited, not re-run; only in the scaling-context row S6 |

## Table 1: benchmarks

Hardware (decided): **A100-80** (A100-SXM4-80GB; the single-GPU speed, capacity and kernel rows, and the driver rows),
**A100-40** (the GPU scaling rows S2-S6: multi-GPU strong/weak scaling, LAMMPS MPI, batch-count scaling), **IceLake**
(Xeon 8360Y, 1-64 threads), **M1Max** (Metal). The capacity rows C1-C3 are run on both A100 sizes, because the
largest system scales with device memory. B200/H100 are not planned. The current reservation has two A100-80; the
A100-40 scaling runs need a separate allocation with enough GPUs (to be sized when S2-S4 are scheduled).

| ID | Benchmark | Question | Swept | Metrics | Packages | Hardware | Exists | New work |
|---|---|---|---|---|---|---|---|---|
| **Speed** | | | | | | | | |
| P1 | Single-call latency vs size | Cost of one call as the system grows | 8 to 10^7 atoms (graph and e2e); models OFF23 s/m, OMAT-0, MPA-0, MP-0; fp64/fp32 | atom-steps/s (ms/call secondary) | tm, mt, mt-cueq, sx-cap, sx-thr | A100, IceLake, M1Max | partial (`cuda.json`, `cpu.json`, `scaling.json`, `compare_serial.py`) | extend sizes, add packages, one report |
| P2 | Batched throughput | Many structures per call | batch 1 to 1024 of 8/64/216/512-atom systems | atom-steps/s total, structures/s | tm, mt, mt-cueq, sx-thr, ts-mt, ts-tm | A100, IceLake | partial (`compare_batched.py`) | batch sweep to OOM; mixed-size batches |
| P3 | Output cost | What forces/stress cost over energy | e / ef / efs; per model | atom-steps/s, ratio to energy-only | tm, mt, mt-cueq, sx-* | A100, IceLake | `cuda.json` outputs cases | cross-package |
| P4 | Precision | Speed and error of fp32 vs fp64 | fp64, fp32 (tm), TF32/BF16 (mt-cueq where available) | atom-steps/s, max abs error vs mt fp64 | tm, mt, mt-cueq, sx-* | A100, IceLake | partial | error-vs-speed table |
| P5 | Architecture sweep | Does the speed-up hold across MACE variants | residual, density (MPA), att, corr 2/3/4, nonlinear, Agnesi/Soft+ZBL, multihead, OMOL embedding, 32/128/256 channels | atom-steps/s, speed-up vs mt | tm, mt, mt-cueq | A100, IceLake | `exports` + `bench_gpu.py` | one synthetic config per variant, speed-up bar chart |
| P6 | Periodicity / cell shape | Molecule, bulk, slab, triclinic, protein-water | structure kind at ~1k and ~100k atoms | atom-steps/s | tm, mt, mt-cueq, sx-* | A100, IceLake | `cpu.json` triclinic | slab, protein-water, molecule at scale |
| **Capacity** | | | | | | | | |
| C1 | Largest system on one device | Atoms that fit | model, fp32/fp64, device memory 16/40/80 GB | max atoms (bisection) | tm (untiled, tiled), mt, mt-cueq, sx-cap, sx-thr | A100 40/80, M1Max, IceLake (host RAM) | partial (paper table, `memory_breakdown.py`) | automatic bisection, all packages |
| C2 | Memory per atom | Where the bytes go | model, size; breakdown: values, grads, tables, graph | bytes/atom by category, peak | tm, mt, mt-cueq, sx-* | A100, IceLake | `memory_breakdown.py` | cross-package peaks |
| C3 | Speed near the limit | Cost of tiling and fallbacks | 50-100% of max atoms; tile size, recompute | atom-steps/s vs fill fraction | tm (tiled), sx-cap | A100 80 | partial (paper appendix) | sweep + fill-fraction plot |
| C4 | Table / spline memory | Memory and speed of radial tables | spline tol 1e-5 to 1e-10; 3 vs 8 elements; per-pair grids; exact MLP fallback | MB, ms/call, first-call time, error | tm (exact vs spline) | A100, IceLake | partial (PERF_NOTES) | tolerance sweep, element-count sweep |
| **Scaling** | | | | | | | | |
| S1 | CPU strong scaling | Threads on a fixed system | 1 to 64 threads; ISA base/v3/v4; 1k/10k/100k atoms | atom-steps/s, speed-up, efficiency | tm, mt, sx0, sx-thr | IceLake | partial | thread sweep, all packages |
| S2 | Multi-GPU strong scaling (domain decomposition) | One system across GPUs | 1-8 GPUs; 1M/10M/100M atoms | atom-steps/s (total and per GPU), efficiency, comm. share | tm (dd, NCCL), lmp-mliap, sx-* (if multi-GPU) | A100-40 x N | `multi_gpu.py`, `turbomace.dd` | all packages, comm. breakdown |
| S3 | Multi-GPU weak scaling | Constant atoms per GPU | 1-N GPUs at 1M-10M atoms/GPU | atom-steps/s per GPU, efficiency | tm, lmp-mliap | A100-40 x N | partial | extend; ghost-exchange cost |
| S4 | LAMMPS MPI scaling | Pair-style over ranks/nodes | ranks 1-N (CPU), GPUs (GPU-aware MPI) | atom-steps/s (per core, per GPU) | tm (pair style), lmp-mliap | IceLake cluster, A100-40 x N | partial (`lammps.md`) | cross-package, CPU+GPU |
| S5 | Batch-count scaling | Structures per device vs per second | 1 to 10^4 structures at 64-512 atoms (single GPU, many GPUs) | atom-steps/s, structures/s | tm (relax/md batched), ts-mt, ts-tm | A100, A100-40 x N | partial (`sweep_*.py`) | multi-GPU batch scaling |
| S6 | Scale context | Where TurboMACE sits at very large N | 10^6 to 10^9 atoms (projected from S2/S3) | atom-steps/s per GPU | tm; cited: DeePMD, Allegro, SevenNet | A100-40 x N | no | projection with stated assumptions |
| **Drivers** | | | | | | | | |
| D1 | MD throughput | Steps/s including neighbour work | NVE, NVT (Langevin, Bussi), NpT; 1k-1M atoms; skin 0 vs 0.5; dt | atom-steps/s (incl. neighbour work), steps/s, ns/day, rebuild fraction | tm md/dd, ts-mt, ts-tm, ase-mt, lmp-mliap | A100, A100-40 x N | partial (`compare_md.py`, `sweep_md.py`) | LAMMPS, NpT, ns/day |
| D2 | MD cost breakdown | Where a step goes | model, size; neighbour / model / integrator / host sync | % of step | tm, ts-mt | A100 | `diagnose_*.py` | tidy + all sizes |
| D3 | Relaxation | Time and calls to converge | 100-10,000 structures (Matbench-like); LBFGS/FIRE/FIRE2/BFGS; fmax 0.01-0.05; cell on/off | wall, calls/structure, steps/s, converged % | tm relax, ts-mt, ts-tm, ase-mt | A100 | partial (`compare_relax.py`) | large sets, optimiser sweep |
| D4 | Batching policy | Batched vs serial, refill | mixed-size queue, refill policy | wall, GPU utilisation | tm, ts-mt | A100 | partial (`a100-relax-md-2026-10`) | already published; refresh |
| D5 | Interface overhead | Calculator layers cost | graph vs e2e vs ase vs torch-sim | µs overhead/call vs size | tm, ts-tm, ase-tm, mt | A100, IceLake | `bench_torchsim.py`, suite scopes | table across sizes |
| **Setup** | | | | | | | | |
| U1 | Load / first call | Cost before the first useful call | model, device; export, table build, NVRTC, graph capture | s to first call, MB | tm, mt, mt-cueq, sx-* | A100, IceLake | partial | cross-package, cold vs warm cache |
| U2 | Dispersion | MACE + D3/D4 cost | size; pair vs ATM | ms/call, overhead % | tm (native), simple-dftd3, torch-dftd | A100 | `bench_dispersion.py` | cross-package |
| **Kernels** | | | | | | | | |
| K1 | Convolution (tensor product) fwd+bwd | Edge convolution kernel | l_max 1-4, channels 32-256, edges 10^4-10^7, fp32/fp64 | µs, TFLOP/s, % of roofline | tm (specialised), mt (e3nn), mt-cueq | A100 | no | standalone kernel driver on exported MACE shapes |
| K2 | Symmetric contraction fwd+bwd | Correlation kernel | corr 2/3/4, l_max 1-3, channels 32-256, nodes 10^3-10^6 | µs, TFLOP/s | tm (DFS walk), mt, mt-cueq | A100, IceLake | no (corr work in `opt-corr`) | standalone driver |
| K3 | Radial | MLP vs splines | exact MLP vs spline tol 1e-5..1e-10; basis 8-16; edges 10^5-10^8 | edges/s, table build s, MB, error | tm (exact, spline), mt (MLP) | A100, IceLake | partial | micro driver |
| K4 | Linear / element-linear | Channel mixing GEMMs | channels, elements 1-89, nodes | µs, % of peak | tm (grouped), mt, mt-cueq | A100, IceLake | no | micro driver |
| K5 | Density (node_div, edge_sum) | MPA-0 density block | channels, edges | µs | tm, mt | A100, IceLake | partial (`opt-density`) | micro driver |
| K6 | Nonlinear / attention / readout / embedding | Architecture-specific kernels | att (heads, MLP width), nonlinear gate, multihead readout, OMOL embedding | µs, graph-replay gain | tm, mt | A100, IceLake | partial (opt reports) | micro driver, same shapes as mt |
| K7 | Pair terms | ZBL and Agnesi/Soft pair repulsion | elements 3/8; edges | µs, table MB | tm, mt | A100, IceLake | partial (`opt-pairrep`) | micro driver |
| K8 | Neighbour list | Graph construction | atoms 10^3-10^8; skin; PBC, triclinic; builds/s | ms, rebuild frequency | tm (native cell list, GPU), vesin, matscipy, ase, torch-sim | A100, IceLake | `bench_neighbors.py` | add GPU lists and large N |
| K9 | ISA / backend | CPU instruction-set levels | base / v3 / v4; fp32/fp64 | ms, speed-up | tm | IceLake | partial | already published; refresh |
| **Fidelity and ablations** | | | | | | | | |
| F1 | Accuracy vs speed Pareto | Cost of approximations | spline tol, fp32 vs fp64, tiling, graph reuse | max abs error vs mt fp64 against ms/call | tm, mt-cueq (TF32/BF16), sx-* | A100, IceLake | partial (paper fidelity table) | single Pareto set |
| F2 | NVE energy drift | Dynamics-level fidelity | fp32 vs fp64, spline tol; 10^5 steps | drift eV/atom/ps | tm, mt | A100 | no | new long runs |
| F3 | Optimisation ablations | What each optimisation buys | one `TM_*` switch off at a time (TM_PLAN, TM_NL_FUSE, TM_ATT_PAIR, TM_SYMCON_DFS, ...) | ms, speed-up | tm | A100, IceLake | partial (PERF_NOTES) | systematic switch sweep |
| F4 | Run-to-run noise | Measurement quality | 20 repeats, fresh process; bimodal clocks | CV %, bimodality | tm | A100 | no | sets the claim threshold (the density review saw 6.6 / 7.2 ms modes) |

## Table 2: expected plots

Each plot is generated by `bench.report --set <dir>` from the result JSON (no hand-copied numbers).

| Plot | From | Type | X | Y | Series | Shows |
|---|---|---|---|---|---|---|
| Fig. P1a | P1 | line, log-log | atoms | atom-steps/s | packages, one panel per device | speed against size and the crossover with other packages |
| Fig. P1b | P1 | line | atoms | ms/call (latency) | packages | per-atom cost flattening (launch-bound to compute-bound) |
| Fig. P1c | P1 | bar | model (OFF23 s/m, OMAT-0, MPA-0, MP-0) | speed-up vs mace-torch | packages | speed-up per foundation model |
| Fig. P2 | P2 | line | structures per batch | atom-steps/s | packages; panels by system size | batching benefit and saturation |
| Fig. P3 | P3 | grouped bar | package | atom-steps/s | e / ef / efs | cost of forces and stress |
| Fig. P4 | P4, F1 | scatter (Pareto) | ms/call | max abs error (log) | package x precision/tolerance | accuracy against speed |
| Fig. P5 | P5 | bar | architecture variant | speed-up vs mace-torch | tm, mt-cueq | uniformity across MACE variants |
| Fig. P6 | P6 | grouped bar | structure kind | atom-steps/s | packages | molecule/bulk/slab/protein-water |
| Fig. C1 | C1 | grouped bar (log y) | package (sx both profiles) x device memory | largest atoms | model | capacity comparison |
| Fig. C2 | C2 | stacked bar | package | bytes/atom | values / grads / tables / graph | where memory goes |
| Fig. C3 | C3 | line | fraction of max atoms | atom-steps/s (normalised) | untiled, tiled, sx-cap | cost of tiling near the limit |
| Fig. C4 | C4 | two-panel line | spline tolerance | MB and ms/call, first-call s | element count; exact fallback line | table memory and speed trade-off |
| Fig. S1 | S1 | line, log-log + ideal | threads | speed-up (and efficiency) | packages; sizes | CPU strong scaling |
| Fig. S2 | S2 | line, log-log + ideal | GPUs | atom-steps/s per GPU, efficiency | system size; packages | multi-GPU strong scaling |
| Fig. S3 | S3 | line | GPUs | weak-scaling efficiency | atoms per GPU | multi-GPU weak scaling and comm. share |
| Fig. S4 | S4 | line | MPI ranks / GPUs | atom-steps/s per core / per GPU | tm pair style, lmp-mliap | LAMMPS scaling |
| Fig. S5 | S5 | line | structures | atom-steps/s | tm, ts-mt, ts-tm; 1 vs many GPUs | high-throughput scaling |
| Fig. S6 | S6 | scatter, log-log | atoms | atom-steps/s per device | TurboMACE (measured, projected), cited codes | context at 10^6 to 10^9 atoms |
| Fig. D1 | D1 | line | atoms | atom-steps/s (steps/s, ns/day secondary) | ensembles; packages | MD throughput |
| Fig. D2 | D2 | stacked bar | system size | % of step | neighbour / model / integrator / sync | MD cost breakdown |
| Fig. D3 | D3 | bar + line | optimiser / structure set size | wall time; calls/structure | packages | relaxation time and calls |
| Fig. D4 | D4 | timeline / bar | policy | wall, GPU utilisation | batched, serial, refill | batching policy |
| Fig. D5 | D5 | stacked bar | size | µs per call | engine / neighbours / interface layer | overhead of ASE and torch-sim |
| Fig. U1 | U1 | bar (log) | package | s to first call | load / tables / compile / first call | setup cost |
| Fig. U2 | U2 | grouped bar | size | ms/call, overhead % | MACE alone / +D3 / +D4 (pair, ATM) | dispersion overhead |
| Fig. K1 | K1 | line | edges (panels l_max, channels) | TFLOP/s or µs | tm, mt, mt-cueq | convolution kernel against baselines |
| Fig. K2 | K2 | line | nodes (panels corr order) | µs fwd, bwd | tm, mt, mt-cueq | symmetric-contraction kernel |
| Fig. K3 | K3 | line | edges | edges/s | exact MLP, spline tolerances | radial evaluation and table-build cost |
| Fig. K4-K7 | K4-K7 | bar | kernel | µs (and speed-up vs mace-torch) | tm, mt | linear, density, nonlinear/att/readout/embedding, pair terms |
| Fig. K8 | K8 | line | atoms | ms per build | native, vesin, matscipy, ase, torch-sim | neighbour-list comparison |
| Fig. K9 | K9 | bar | ISA level | ms/call | fp64, fp32 | CPU instruction-set levels |
| Fig. F2 | F2 | line | ps | energy drift | fp32, fp64, spline tol | NVE drift |
| Fig. F3 | F3 | bar | switch off | slowdown vs default | model | what each optimisation buys |
| Fig. F4 | F4 | box / violin | package x case | ms/call | repeats | measurement noise; sets the 3% gate |
| Roofline | K1, K2, K4 | roofline | arithmetic intensity | TFLOP/s | kernels, per device | how close kernels are to the hardware limits |

## What still needs building

1. **Common harness** that drives every package from one config (model, structures, outputs, precision), checks fidelity
   against mace-torch fp64 first, and writes one result schema. Today `compare_common.py` covers mace-torch, symmetrix-xl and
   torch-sim; cuEquivariance, LAMMPS ML-IAP and the capacity bisection are not wired in.
2. **Kernel micro-driver** that extracts the real kernel shapes from an exported MACE program and times each kernel standalone
   in every implementation (rows K1-K7).
3. **Capacity bisection** shared by all packages (C1, C3).
4. **Multi-GPU and LAMMPS runs** (S2-S4) on A100-40 nodes with more than two GPUs; the current reservation has two A100-80.
5. **Report generator** extension in `bench.report` for the new plot types (roofline, scaling with ideal lines, Pareto).
6. **NVE drift runs** (F2) and the noise study (F4).

## Open questions

- Which MLIP-agnostic baselines to include in S6 beyond cited numbers.
- Whether OpenEquivariance and FlashTP can run the same MACE checkpoint end to end; if not they are excluded (decided), if so they are added to the model-level rows.
- Which packages support which models (MPA-0 density, OMOL embeddings, attention): this fills the `unsupported` cells and has to be checked first.
