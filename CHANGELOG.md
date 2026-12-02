# Changelog

Unreleased updates:

- Gaudi2 device-resident loops above `DGEO_MAX_EDGES` (#168): `md_nve`, `md_nvt` and `relax_fire` no longer refuse
  skin lists too large for the device geometry (or `device_geometry` off). On this host-geometry path u and v stay on
  the card, each force step forms the live edges on the host from x0 + u, and the asynchronous rebuild groups the next
  list on a thread (`GaudiModel.group_skin_list`, no model state written) that is installed at the swap. Rebuild steps
  on gaudi002 (one card, NVE 300 K, 0.5 Å skin): 2,916 atoms +57–62 ms in line against ≤ 2.4 ms swapped; 10,976
  +214–242 ms against +0–3 ms (two at +17–19); 97,556 +583–717 ms against +1–54 ms (mean step 486 → 468 ms). One or
  two steps per build run slower in their host preparation; the cause is open (not CPU contention or the GIL switch
  interval). At 97k the swap step frees the previous list, about 28 ms: those arrays were allocated on the thread and
  glibc maps them outside the heap. Host-geometry runs follow device-geometry runs to 1e-4 Å over 60
  steps and repeat bit for bit; models with host terms (ZBL, density) now raise for this reason instead.
- Gaudi2 runtime: the threaded host phases (neighbour list, graph preparation, live edges, sender sort) run on
  persistent workers, one set per calling thread, instead of starting new threads on every call (#168;
  `TM_GAUDI_POOL=0` or `Runtime.thread_pool(False)` for the old behaviour). Each start mapped a stack under the
  address-space lock, so while a skin list was built on the rebuild thread the main thread's starts queued behind
  its page faults. Per calling thread, so a step never waits for the rebuild thread's workers. A body's exception now
  reaches the caller instead of ending the process. gaudi002, one process, alternating blocks: at 10,976 atoms the
  slowest overlapped host preparation 83–91 → 32–38 ms and the idle one 5.2–5.4 → 3.5–3.8 ms; at 97,556 atoms the
  host preparation of every step 42 → 26 ms (median step 415 → 400 ms). The overlapped excess at 97k stays (about
  85 ms per build). About half of it is the build holding the GIL, 12–15 ms about three times per build with
  `tune_host_malloc` on: NumPy work in the skin-list build, and frees of temporaries that glibc mapped outside the heap
  at the end of the grouping. The rest is not identified. 3% gate in the same process: ASE skin path 864 atoms 1.000, 10,976 atoms 0.981,
  `compute` 8 × 864 atoms 0.996. `bench/gaudi/build.sh` builds the runtime as C++20, as CMake does (it failed with
  Sol's g++ 11 since #405).
- Gaudi2 `md_nve` takes a batch of structures (#168, step 4): one block-diagonal skin list of each structure's own
  list and cell, rebuilt together, with one log per structure. It follows each structure run alone to 1e-7 Å on both
  geometry paths. Per step against the sum of separate runs: 8 × 108 atoms 7.0 against 10.4 ms, 32 × 108 atoms 16.9
  against 41.1 ms, 8 × 864 atoms 33.3 against 39.4 ms. `md_nvt` takes a batch too, with Langevin and Bussi, and
  follows `MD(..., noise="hash")` on the same list: noise keyed by structure index and atom, centre-of-mass removal per
  structure, Bussi's factor per structure through a kick kernel that reads one factor per atom row (2e-7 Å over 40
  steps).
- Gaudi2 `relax_fire` takes a batch of structures (#168, step 4): FIRE state per structure and a live mask (each stops
  on its own at `fmax`, at `steps` or on non-finite values; its u is then frozen), one result per structure. Each
  takes the steps of its run alone (positions within 6e-6 Å). Rattled 108-atom cells to 0.05 eV/Å: 8 in 0.26 s
  against 0.45 s one at a time, 32 in 0.84 against 1.76 s.
- Gaudi2 after the 2 December merge of `main` (#151): `TurboMACECalculator` takes a loaded `GaudiModel` again
  (`resolve_potential`, #475, now accepts it as `as_model` does; 17 Gaudi tests raised `TypeError`), and
  `GaudiModel._compute_built` takes the `features` the calculator passes. Gaudi stresses follow #552: any cell with a
  positive volume has one (a molecule in a box), as on the engines; `MultiHPU.compute` stresses of such structures
  differed from the CPU engine by up to 1.3e-4.
- MACELES models (#544) under `domains=` (CUDA, fully periodic structures): the latent Ewald op sums the structure
  factors of each rank's own atoms, and they are all-reduced over the ranks as for the polar models (#427). Two ranks
  match one GPU to fp64 rounding in energy, forces and stress.
- MACELES models (#544) in LAMMPS: `pair_style turbomace maceles.tmace` on CUDA and on the CPU, with no extra keyword.
  The latent Ewald op takes the polar models' routes: in a periodic box on CUDA each rank sums the structure factors of
  its own atoms and MPI adds them up, so any number of ranks runs it; open boxes and the CPU engine run on one rank
  with the ghosts folded onto their owners. Energies, per-atom energies, forces and the pressure equal `compute` to
  fp64 rounding on one and two ranks. Refused by name: slabs, the `charge`, `spin` and `efield` keywords, the KOKKOS
  style, the Metal engine and per-atom virials. The LAMMPS API is version 13 (`tm_model_info` gains `les`); other
  models' LAMMPS and `compute` results are bit-identical.
- MACELES particle mesh for large periodic cells (#544), opt-in: `TM_LES_MESH=n` (read at `load`) evaluates the
  `lr_les` sum of every fully periodic structure of at least `n` atoms by smooth particle-mesh Ewald on the CPU and
  CUDA engines (TurboMACE's own FFT on the CPU, cuFFT on CUDA): the same reciprocal vectors and Gaussian as the direct
  sum, with `|S(k)|^2` interpolated by B-splines of order `TM_LES_MESH_ORDER` (default 10) on a mesh
  `TM_LES_MESH_OVERSAMPLE` (default 2) times the sphere's span. Energy, forces, stress, `dE/dq` and `les_node_energy`
  are the exact derivatives of the mesh energy; the error against the direct sum falls geometrically with both
  settings (defaults: 5e-8 in energy, 2e-7 in forces on random charges; about 1e-9 in energy, 5e-8 in stress with a model's
  charges). Synthetic MACELES, one call with forces and stress, fp64: on an A100 the mesh is faster from between
  4,096 and 10,648 atoms (97,336
  atoms: 52 ms against 394 ms; 216,000 atoms: 113 against 1,830 ms); on 16 Ice Lake threads it is faster at every
  size from 1,000 atoms (10,648 atoms: 72 against 528 ms; 97,336 atoms: 0.70 against 91 s). Unset, every path is
  unchanged bit for bit (MACELES, polar and FourierD3 on CPU and CUDA, fp64 and fp32). The FFT of the native
  FourierD3 moved to `cpp/src/mesh/` and is shared.
- MACELES models (#544) in `TorchSimModel`, path-integral MD and `Committee`. torch-sim passes each system's cell and
  periodic flags to the latent Ewald op and returns `latent_charges` and `les_energy` (`les_node_energy` with
  `per_atom_energies`); PIMD evaluates every bead as its own MACELES system; a committee of MACELES models averages the
  latent charges and the long-range energy (with `_comm` and `_var`), and its ASE calculator returns the mean latent
  charges as `charges`. Each matches `compute` to fp64 rounding on CPU and CUDA, also when the cell changes without a
  neighbour-list rebuild. Other models' paths are unchanged.
- Alchemical mixing on the CUDA engine (#546): `turbomace.alchemical.Alchemical` takes a CUDA model in float64 or
  float32. The CUDA engine gains the CPU engine's `set_alchemical_weights(node_w, edge_w)`, `alchemical` and
  `alchemical_edge_grad(out)` (host arrays). Weighted calls run untiled, without CUDA-graph replay, on a graph from the
  caller's edge arrays; new kernels weight the harmonics, the learned densities, the ZBL terms and the energy sum, and
  form dE/dweight. Without weights every CUDA path is unchanged (bit for bit).
- macOS test suite (#480): `compute(atom_virial=True)` per-atom virials are exactly symmetric again on the CPU (arm64
  builds contracted the two orders of each off-diagonal product to FMA differently) and on CUDA (nvcc does the same);
  Metal already formed each pair once. A cell holding a NaN is reported as a nonfinite cell determinant again on
  arm64, where OpenBLAS's `det` returned 0.0 for it and the neighbour list called it singular. On macOS the CPU
  engine gives a structure the same values batched or alone to rounding only (Accelerate rounds a matrix-product row
  with the number of rows; clang contracts to FMA), so the batch-independence tests compare to rounding there
  (`tests/support/tolerances.py`) and docs/accuracy.md says so; the stored D3 bits are compared exactly on x86-64
  only. The CPU suite on an M1 Max then fails only for the environment's old torch-sim.
- Alchemical mixing with attention blocks (#546): `AlchemicalReference` and the native `Alchemical` accept
  `RealAgnosticAttResidualInteractionBlock`, in either layer, with the first block's edge network folded into the
  radial functions or not. The edge fraction multiplies the block's message weights after its edge network (where
  mace-torch applies its cutoff); the network reads each state's own sender and receiver features. The native engine
  needed no change, so default paths are unchanged.
- Alchemical mixing on the native CPU engine (#546): `turbomace.alchemical.Alchemical(model, atoms,
  reference_element=..., candidates=...)` evaluates the compositional states of `AlchemicalReference` with a loaded
  float64 CPU model, shared or per-site fractions, fraction updates on the prepared graph, and `dE_dlambda`. The
  engine gains `set_alchemical_weights(node_w, edge_w)` and `alchemical_edge_grad(out)`: an edge weight scales the
  edge's harmonics (so its messages), its learned densities and its ZBL term; a node weight its energy. Without
  weights every path is unchanged (bit for bit). CUDA and fp32 are refused so far.
- Native FourierD3 (#551), opt-in: `load(..., dispersion=FourierD3("pbe"))` (and every driver that forwards
  `dispersion=`) adds the reciprocal-space D3(BJ) of arXiv:2607.15103 for fully periodic systems through native
  kernels instead of real-space D3; `pair_style turbomace ... fourier_d3 S6 S8 A1 A2` does the same in LAMMPS, and
  `FourierD3(..., backend="native")` evaluates it standalone. Host (OpenMP, with a built-in mixed-radix FFT) and CUDA
  (cuFFT) kernels: cell-list coordination numbers, B-spline spreading, the reciprocal sum with the transform tabulated
  per cell, gather, and analytic forces and strain derivative. They match the torch `FourierD3` (still the default of
  its `compute`) within the exact-mode accuracy targets. Real-space `Dispersion` stays the default everywhere, and
  default paths are unchanged. CUDA builds now link cuFFT. `TM_FD3_PROFILE=1` times the CUDA stages. Energy, forces
  and stress per call against real-space D3 with a reused neighbour list (15 Å / 31.7 Å): A100 fp64, Cu 1,372 atoms
  0.26 ms against 0.46 / 1.1 ms and 256,000 atoms 16 ms against 63 / 189 ms; 16 Ice Lake threads, Cu 256,000 atoms
  324 ms against 4.0 / 7.3 s. Native is faster at every size from 10^3 atoms in the four systems measured, narrowest
  on the A100 against 15 Å (NaCl 4,096 atoms: 0.50 against 0.66 ms).
- Polar models in LAMMPS on Metal (#554, which added the path without a Mac to run it): `pair_style turbomace ...
  device metal` with MACE-POLAR models now runs in the tests, in periodic, slab and open boxes with and without
  `efield`, on one rank (M1 Max). Against `turbomace.compute` on Metal, energies, per-atom energies, forces and the
  periodic pressure agree within 4x the fp32 error of Metal and the CPU engine against the CPU in fp64 (the synthetic
  polar model's energies reach 3.6e3 eV/atom, where that error is 1e-6 to 1e-5 relative). No code change was needed.
- Metal: `node_div` (density blocks, MACE-MPA-0 and OMAT-0) as on CUDA (#497): float4 kernels with the block table as
  a kernel argument (`TM_NODE_DIV=1`), and by default rho's `edge_sum` forward and backward fused into `node_div`'s
  when rho has no other reader and there is no halo (4 fewer dispatches per call on the two-layer test model).
  `TM_NODE_DIV=0` keeps the scalar kernels. Energies are bit-identical, forces agree to rounding (OMAT-0 medium,
  64 Si atoms: 5e-8 eV/A), and the fused path is bit-identical to `TM_NODE_DIV=1`. Speed on an M1 Max, OMAT-0
  medium fp32, interleaved processes (5 rounds of 20 calls): -1.3% at 1728 atoms, -0.4% at 4096, within noise at 64
  and 512; node_div is a small part of a call.
- `turbomace-export model.pt` and `export_model_file` convert a standalone scripted metatomic archive of a metatrain
  `experimental.mace` model, without its training checkpoint (#548). The MACE backbone is rebuilt with mace-torch from
  the irreps, flags and radial settings kept in the archive, loaded with its weights and checked against the scripted
  backbone; the archive's scaler and composition model give the energy scale and element baselines. The program
  equals the one converted from the `.ckpt`, including pretrained multihead backbones and ZBL. Other metatomic models,
  extra heads or inputs, non-composition additive models and units other than eV and angstrom are refused by name.
- MACELES models run on the CPU and CUDA engines (#544): `load` no longer raises. A native `lr_les` op evaluates the
  latent Ewald energy of the per-atom charges (a direct sum over the reciprocal vectors of the inclusive sphere
  `|k| <= 2 pi / dl` for a periodic structure, the erf pair sum for an open one, float64 in both precisions) and its
  backward pass returns dE/dq into the charge readouts besides the position and strain derivatives. `compute` returns
  `latent_charges`, `les_energy` and, with `node_energy=True`, `les_node_energy`; the ASE calculator returns the
  latent charges as `charges`; MD and relaxation run these models. The engines match the reference evaluation to
  1e-10 eV/atom in energy and 1e-9 eV/A in forces on the test cells and the pinned `les` rows. Slabs raise `ValueError`;
  Metal, HIP, torch-sim, PIMD, committees, domains and LAMMPS refuse MACELES models by name. Large cells: see the
  opt-in particle mesh below.
- `turbomace bench engine MODEL.tmace --reference CHECKPOINT --check` runs the mace-torch parity check as an opt-in and
  skips it with the reason (exit status 0) when mace-torch, torch or ASE cannot be imported. The CUDA wheel
  architecture list is `80-real;86-real;89-real;90` (one wheel, sm_80 and newer; V100 and T4 are not supported),
  and PyPI publishing stays on hold (#556).

- LAMMPS on the CPU (#513): the ghost atoms that are periodic images of a rank's own atoms are folded onto their
  owners (the bond keeps its vector as a shift, refreshed every step), so one rank runs the bare engine's periodic
  structure with no ghost rows and no halo, and several ranks keep only the other ranks' ghosts as rows. On an Ice
  Lake node (MACE-OMAT-0 medium, SrTiO3, 16 cores) a step is 9.6-10.3% shorter at 1080 atoms and 3.8-4.4% at
  10985 on one rank, 1.8-4.7% on two and 0.7-1.8% on four; one rank now reaches 93-97% of the bare engine (was
  83-92%). `TM_LAMMPS_FOLD=0` keeps the old path. This also removes the image-row copies at one rank, so direct
  copies for image peers were not built (they were 0.8-2% of a step on main).
- Measured: `pair_style turbomace ... device cpu` on two Ice Lake nodes (#513) runs 87,880 atoms 1.92 times as fast
  as one node (96%) and 10,985 atoms 1.80-1.84 times (90-92%); weak scaling at 43,940 atoms per node is 96%. One
  rank per socket was the fastest layout tried. Records in the data store, `bench/baselines/lammps-cpu-513-2026-11/`.
- Measured: `pair_style turbomace ... device cuda` on two A100 nodes, one GPU each, with the exchanges through host
  memory (#513) runs 552,960 atoms 1.93 times as fast as one GPU (96.5%) and 87,880 atoms 1.77 times (88.5%); weak
  scaling at 276,480 atoms per GPU is 94%. Records in the data store, `bench/baselines/lammps-cpu-513-2026-11/`.
- `libturbomace_lammps` on x86-64 Linux comes with `libturbomace_lammps_v3.so` and `_v4.so`, its CPU engines built
  for x86-64-v3 and -v4; it loads the newest one the CPU runs at the first CPU load (`TM_ISA` forces one) and the
  pair style names it in its start-up line. The default build is now as fast as a `TURBOMACE_LAMMPS_MARCH=x86-64-v4`
  one (the portable build alone took 1.75-1.95 times as long on Ice Lake). Measurements in the data store,
  `bench/baselines/lammps-cpu-513-2026-11/`.
- The CPU symmetric contraction's depth-first walk keeps its scratch rows and chunk-major coefficient table on 64-byte
  lines in the AVX modules, so W-channel vectors no longer split cache lines (#505). On an Ice Lake socket the symcon
  backward is 1-9% faster on v3 and v4, the forward up to 15%, and a whole call up to 2.6% on a corr4 model and
  0.2-1.0% on OMAT-0, with the same bits. `TM_SYMCON_ALIGN=0` restores the previous addresses. Re-measuring the dE/dX
  accumulation with compile-time diagnostics puts its cost at 22-33% of the symcon backward, not the 63-74% #574's
  runtime switch reported.
- `turbomace bench <name>` runs every benchmark of a source checkout by name: `turbomace bench --list` lists 23 speed
  benchmarks, 7 physics studies and 3 tools, and `turbomace bench <name> --help` shows that driver's own options. Several
  drivers share a name with a selector flag (`md --sweep`, `relax --sweep`, `dispersion --host`, `polar --outputs|--cpu`,
  `phonons --sweep`, `pimd --multi-gpu|--dispersion`, `domain --capacity|--check`, `pimd-adiabatic --cost`), `suite` takes
  config names (`turbomace bench suite run --config cpu`) and `suite hip`, and `smoke` is the five-case pipeline check.
  New: `cold-start` (fresh-process import, model load, first and second call), `ase` (per-call overhead of the
  ASE calculator against `compute()` and the bare engine on small cells), `export` (`turbomace-export` time and output size),
  `lammps` (`pair_style turbomace` NVE atom-steps/s per variant and rank count) and `neighbors --device cpu` (the native
  list against ASE, vesin and matscipy, edge sets checked). The registry is `python/turbomace_doctor/benchmarks.py`; `python -m bench.<module>` still works. **Breaking:** the
  engine timing is now `turbomace bench engine MODEL.tmace` (the bare `turbomace bench MODEL.tmace` exits with a hint).
  Retired from `bench/`: the ad hoc `bench_cpu.py`, `bench_gpu.py`, `bench_torchsim.py` and `scripts/cluster/bench.slurm`
  (the suite configs cover them), and, archived in TurboMACE-data-store under `archive/bench-retired-2026-11/`, the answered
  `diagnose_compute.py`/`diagnose_relax_gap.py` (`relax_gpu.slurm` no longer runs it), the plan-2026-11 `drv.py`,
  `kernels.py`, `compete_drv.py` and `sx_extract.sh`, and the Sulis domain-decomposition probes, plots and Slurm scripts.
- CUDA phonon displacement sweeps on an A100-SXM4-80GB repeat the Metal supercell sweep (Si at 16–512 atoms, Si and
  MgO at 216 atoms with four checkpoints, CO₂ with OFF23 small at 12–324 atoms) and time native batches against serial
  ASE with per-process device-memory peaks (`bench/baselines/phonon-sweep-cuda-supercells-2026-11-30/`, #487). CUDA
  fp32 follows the CPU and Metal floor, with the same best steps. The native–ASE difference is fp32 summation order:
  on CUDA the ASE calculator's GPU-built, skinned neighbour list and native batching each reorder the sums (with
  `neighbor_backend="native", skin=0` the calculator matches native exactly); on Metal it is batching of 216-atom
  cells. The vibrations guide no longer calls the cause open.
- Benchmark results, measurement records, `archive/` and `bench/paper_figs/` (1,513 files, about 40 MB) moved to
  [TurboMACE-data-store](https://github.com/SMTG-Bham/TurboMACE-data-store) at the same paths, copied byte for byte
  from main `21a1165f`. Every `bench/baselines/...` or `archive/...` path in this changelog and in code comments now
  refers to the data store. The sets the docs tables are generated from and the Sulis domain-decomposition records
  that tests read stay here, in `tests/fixtures/benchmarks/`; drivers that write result sets default to a data-store
  clone beside the checkout (`TM_DATA_STORE`).
- The CPU `lr_feat` and `lr_energy` ops (also run by Metal) check the block layout of their irreps when they are
  added: two spin channels of l = 0..l_max, one copy per block for the multipoles and one per GTO width for the
  features (`lr_energy`: one channel). A program with another layout raised no error and read and wrote out of
  bounds (#478); it now gets a `RuntimeError` naming the layout found and the one expected.
- The CUDA `lr_feat` and `lr_energy` ops check the same irreps layout (the check now lives in `polar_common.hpp`).
  The polar parameter reader shared by CPU and CUDA refuses `multipoles_l` or `field_l` above 1 before reading
  anything sized by l, and parameter arrays of other sizes than the exporter writes (`si_feat`, `si_energy`, `rs_l0`,
  `rs_l1`, `rs_tau`, `ext_matrix`, `norms`). The ops index them without bounds checks, and the CUDA constants are
  fixed arrays (#478). CUDA is checked with clang only (no nvcc here).
- MACE-POLAR-1-S on Metal (#478): `test_mace_polar_1` runs on Metal and passes under the CPU fp32 limits (#638's
  convolution check, which now sizes the kernel that runs, lets its 512-channel l <= 3 layer load; before, it was
  refused with "the receiver kernel exceeds the threadgroup memory"). The polar guide gives its GPU waits: 6 per
  energy call and 6 + 6 with forces and stress (9 and 9 + 7 in program order), and its timing at 64-1000 atoms:
  the same as before #628 within noise, with the host polar groups about 1% of a call.
- Metal: no more NaN from large MPS GEMM results near 2 GiB-aligned GPU addresses (#508). On macOS 27.2 (M1 Max),
  `MPSMatrixMultiplication` writes NaN into about 4 MiB of a large result (58 MiB and more in our tests) in the 8 MiB
  below such an address when the result covers it, whatever the inputs; reproduced outside TurboMACE. A 1728-atom
  attention model hit it when its 121 MB edge-MLP activations landed there, which happened for the first engine built
  after a large residual-model call: NaN energy and forces. The engine now computes such results into a scratch
  buffer away from those addresses and copies them in (the same MPS kernel, so the same bits; `TM_TIMING` counts these
  as `MPS gemm via scratch`) (`tests/backends/metal/test_metal_mps_guard.py`).
- Metal phonon displacement sweeps on 16–512 atom Si and MgO supercells with four cached checkpoints, and on
  12–324 atom CO₂ with OFF23 small, recorded in `docs/guide/vibrations.md` and
  `bench/baselines/phonon-sweep-metal-supercells-2026-11-29/` (#487). The fp32 error per force-constant element does
  not grow with the cell, but the acoustic sum rule collects it in the on-site blocks. For Si the largest error
  therefore rises from 5.3e-3 to 2.5e-2 eV/Å² at 0.00005 Å, and the best step (by the largest element or band error)
  moves from 0.002 to 0.005 Å; for CO₂ it stays at 0.002 Å. `bench/phonon_frontends.py` times native batches against
  serial ASE in alternating processes: 1.6–11 times faster on an M1 Max. Phonon sweeps also record the peak physical
  footprint on macOS, which counts Metal buffers; peak RSS barely does.
- Per-atom virials on the Metal engine (#513): `compute(atom_virial=True)`, `compute_graph` / `compute_torch`, the ASE
  calculator's `stresses`, torch-sim's `per_atom_stresses` and LAMMPS `compute stress/atom` with `device metal`, on one
  rank (ghosts folded onto their owners) and on several (the halo path, with or without the ghost skip). Host arrays:
  float64 from the engine's float64 dE/dvec, as the forces; resident `mps` tensors: float32 from the GPU
  (`k_atom_virial`). They match the CPU engine's fp64 values and mace-torch's atomic virials to fp32 rounding
  (5e-5 of the largest value) and sum to the virial (`tests/backends/metal/test_metal_atom_virials.py`,
  `tests/interfaces/test_lammps_metal.py`). Polar models and dispersion corrections still refuse them.
- The Metal engine has `memory_report()` and `release_workspace()`, as the CPU, CUDA and HIP engines (#508). A
  release frees the per-call buffers (values, gradients, edge MLP and exact-radial scratch, halo staging, the cached
  MPS matrices that hold them) and keeps weights, spline tables, kernels and the graph; the next call gives the same
  bits (`tests/backends/metal/test_metal_workspace.py`).
- Metal: per-pair spline grids, as the CPU and CUDA engines (#508; `TM_PAIR_GRID=0` keeps one grid shared by every
  pair). The host locate and the GPU locate of the resident path (`k_locate`) read each pair's own segments. Smaller
  tables, the same time per call: a 128-channel synthetic model with 3 elements, Agnesi transform 148 -> 92 MB
  (first call 366 -> 403 ms), NonLinear block 308 -> 142 MB (1199 -> 720 ms); 64-1728 atoms within the noise
  (GPU time 25.82 against 25.77 ms at 1728 atoms, M1 Max). A larger element set keeps the tables of the pairs it
  has (`TM_TABLE_INCR`). The first attention layer's element-pair radial (the exporter's default) is checked on
  Metal too: 1.4-1.5x faster per call than the per-edge `edge_mlp` at 512-1728 atoms (128 channels).
- Metal polar models wait for the GPU fewer times per call: the engine runs the host-side polar ops in groups
  (#478). Two-step model with the local electron energy: 9 -> 6 waits per energy call and 16 -> 12 with forces,
  4-13% less time per call at 8-512 atoms on an M1 Max (synthetic model); `TM_METAL_POLAR_GROUP=0` keeps the
  program order.
- Qualification runs on ASU Phoenix A100s (27 November), recorded in the guides and `bench/baselines/`:
  - Six-bead PIGLET in liquid water matches 64-bead PILE in the potential but is 2% low in K_cv. The single-bead
    GLE quantum thermostat is 18% low in K (#135).
  - Sixteen contracted D3 beads agree with full D3 in equilibrium at 1.77 times the speed (#137).
  - The centroid-virial pressure costs about 5% per step on an A100 (#524).
  - A 32-water comparison of Suzuki–Chin, Eco, Trotter and TI-reweighted Trotter against 64 beads (#529, #373).
  - `bench/piglet_xml.py` builds PIGLET and quantum-thermostat XML from the GLE4MD library;
    `bench/qt_gle_water.py` compares the quantum thermostat with path integrals.
  - `TM_TORCHSIM_QUAL_MODEL` adds a trained-model torch-sim autobatching qualification on CUDA (#492).
  - Two-GPU PIMD figures corrected to those of the archived job (1.53–1.96 times; #67).
- The shared CUDA-graph cache of the batched drivers (`turbomace._graphed`) captures into a fresh memory pool
  when a device has no cached graph left. Evictions made for another device of a `MultiGPU` run could
  otherwise lead to the same PyTorch allocator assertion as the PIMD step graphs (#67).
- `torch_op.energy` builds second derivatives (`create_graph=True`, Hessians) for CUDA float64 models loaded with
  `radial="exact"`, running the training path on the model's GPU. Before, only CPU models could (#516).
- `bench/pimd_multi_gpu.py` times path-integral walkers on one CUDA device against a `MultiGPU` pool. On two
  A100-PCIE-40GB GPUs, 2–8 water walkers at 32 beads ran 1.53–1.96 times as fast, and the two-device
  regression and restart test passed (#67).
- A torch-sim state gives each system its head as `state.system_extras["head"]` with torch-sim 0.6 or later.
  torch-sim 0.5 (the CI pin) has no per-system extras, so there the head is a plain `state.head`, which its
  autobatchers drop. The error message and the export guide say so, and the tests that need extras skip on
  torch-sim 0.5 (#516).
- `turbomace version` and `turbomace doctor` find the compiled extension and the source tree of an editable
  install in either search order. scikit-build-core keeps both package directories in a set, so about half
  of all `PYTHONHASHSEED` values reported a missing `_core` and no build provenance (#556).
- On CUDA, a path-integral run that drops a failed walker after its half steps were captured as CUDA graphs
  now continues with the other walkers. It used to stop with a PyTorch allocator assertion
  (`use_count > 0`), because the new graphs were captured into the memory pool of the destroyed ones (#67).
- Instanton rates and splittings verify isotope masses and effective model inputs at both endpoints (#143).
  GLE noise remains stable for deterministic and weakly damped modes (#135). Native PIMD umbrella
  restraints use shortest periodic distances in skewed cells (#526).
- FourierD3 rejects a coordination cutoff too small to yield a continuous result (#551). Phonon results
  can compute the directional zone-centre frequencies and modes from Born charges and clamped-ion
  permittivity (#545).
- A100 comparison jobs can run independent benchmark repetitions and preserve the output of interrupted
  repeat sets (#496). HIP qualification replaces stale results at the start of preflight and records setup
  failures in the run report (#199, #206).
- PIMD checkpoints verify the dispersion correction and each walker's model inputs before appending restart
  output (#137). Harmonic mapped averaging matches polar inputs by walker ID (#533). Kinetic tensor
  projections use shortest periodic images in skew cells (#525).
- MACELES export handles legacy unscaled charge readouts and matches the trained MACELES-OFF checkpoint
  on open and periodic water (#544). Alchemical scans support pair-conditioned nonlinear MACE
  interactions (#546). Metatrain checkpoint export supports standard ZBL pair repulsion (#548).
- Doctor probes the HIP runtime and its visible devices (#556). The wheel check requires a completed
  CPU parity test (#482). Controlled benchmarks require measured environment checks (#483), and capacity
  searches advance when consecutive requests round to the same supercell (#495).
- A native fixture qualifies reuse of MD and relaxation objects across batch changes (#484). The
  PolarMACE field-response guide and tests describe how the supplied periodic images affect dipole
  and response values (#545).
- The CPU qualification now covers all six trained MH-1 heads against their separate exports, MP-0 small
  on displaced Si, and MP-0 and OFF23 small across bond cutoffs (#486, #488, #549). Displacement sweeps
  on Si and dry ice quantify the fp32 force-constant errors at small displacements (#487).
- Saved paths yield directional isotope-swap acceptance estimates for fixed and centroid-scaled paths (#528).
  SSCHA supports the harmonic ground-state distribution and zero-point free energy at 0 K (#537).
- Centroid-force export checks the atom count and all three force components before replacing a dataset (#534).
  Phonon sweeps require matching candidate and reference array shapes (#487). The Symmetrix comparison cache
  keys exports by serialized model, element list, extractor and package versions (#496).
- Adaptive QTB can resume before the first noise segment has completed (#532). Instanton rates,
  splittings and bead Hessians reject partially periodic structures and singular periodic cells (#143).
- A trainable reference model can run its first prediction in PyTorch inference mode and then compute
  gradients (#516). Domain rebalancing accepts an exact halo fit and preserves the previous partition
  if a cut array is missing or contains invalid coordinates (#515).
- Capacity probes check energy, forces and stress on every requested call. A timeout, crash or invalid
  result leaves the capacity inconclusive and records the last successful size. Use `--md-steps 100`
  to measure capacity along a continuous velocity-Verlet trajectory (#495). Batched comparisons mark
  agreement unavailable when the selected baseline fails and retain other tools' throughput. They also
  compare stress and use a fresh mace-torch calculator for each benchmark invocation (#496).
- HIP qualification reports identify logical device zero and can require its architecture and feature
  settings before starting the inference suite (#206). The foundation-model checker verifies the shape
  of each oracle and backend output before comparing its values (#202).
- Torch-sim now rebuilds its cached graph after in-place changes to atomic numbers or system membership.
  Live NPT and Fréchet cell-filter checks compare pressure across batch changes against fresh neighbour lists (#492).
- MACELES calibration accounts for wide Gaussian charges. The reference executor returns per-atom total and
  long-range energies with `node_energy=True` and evaluates large periodic phase tables in blocks (#544).
  The CPU alchemical reference supports density-normalised interactions and ZBL pair repulsion for shared and
  site-specific mixtures, with physical-atom forces, stress and fraction derivatives (#546).
- The FourierD3 reference takes a mesh spacing in Å and resolves each cell axis separately. Its optional
  Verlet skin reuses the coordination neighbour list during motion and cell strain. Each atom now deposits
  its factors directly into its element's mesh, reducing temporary storage in multielement cells (#551).
- The CLI and Python exporter convert metatrain MACE training checkpoints for supported scalar-energy models,
  including pretrained backbones, their selected readout, fitted energy scale and per-element composition baselines (#548).
- Saved isotope umbrella windows support time-bounded analysis. Water fractionation reuses the prepared liquid
  and resumes from individual phase and estimator checkpoints. Saved bead-energy evaluation rejects invalid
  chunk sizes and partially periodic structures (#528, #536). Harmonic crystal references require a finite,
  nonsingular periodic cell (#535).
- The thermostat diagnostic reports canonical kinetic-energy deciles and effective sampling rates for kinetic
  and potential energy. Its pooled temperature accounts for the centre-of-mass constraint (#489).
- Metal wheel diagnostics use visible devices. The AMD validation and foundation-model runners select the
  production HIP runtime loader, and the fp64 spline comparison uses matching CPU and HIP coefficient formats
  (#199, #202, #456, #482).
- The LAMMPS pair styles accept `head NAME` for multihead files and use the file's default when omitted.
  Rebuild the plugin with the v10 C library. The native reader retains its existing one-argument entry point (#549).
- ASE's `FieldContributionCalculator` adds a PolarMACE model's field-induced energy, forces and fully periodic
  stress to a zero-field potential (#545). The installed `turbomace bench --reference` command checks the timed
  outputs against a local mace-torch checkpoint. `--head` selects the readout for both evaluators (#556).
- Builds with dispersion disabled retain their provenance marker. HIP wheels record compiler, ROCm version and
  GPU targets, and a CPU-only installation reports a missing HIP extension before initializing ROCm PyTorch
  (#204, #205, #556).
- PIMD sampling uncertainties now apply the finite-series lag weight once. Reanalyse saved energy series before
  comparing uncertainties with older reports. Water examples compare matched-walker contraction errors,
  energy accuracy against two reference bead counts, and Te-PIGS/TRPMD spectra on the same time grid
  (#135, #137, #373, #529, #534).
- MD and relaxation benchmark timings exclude reference-engine warm-up. The drivers honor the head and species
  of an exported model. `bench.repeat_stats` summarizes independent archived runs (#496, #549).
- The qualification tools cover MH-1 head selection, crowded and dimer cutoff scans, and phonon convergence
  against exact-radial finite differences (#486, #487, #488). Metal-specific tests cover convolution compilation
  failure and torch-sim's MPS validator (#510). The Intel feasibility notes include a repeatable CUDA source
  inventory (#126).

Unreleased (#505, #314): faster CPU attention edge MLP (`edge_mlp` op, lean path), the same bits. Profile first (synthetic 128-channel att128 model, SrTiO3, Ice Lake 8360Y, `v4`, an instrumented build; 40, 320 and 1080 atoms, 1 and 16 threads, fp64 and fp32): the edge MLP (8 -> 256 -> 256 -> 256 -> 1280, SiLU) was 65-79% of a call; its GEMMs ran at 61-70 GFLOP/s per core in fp64 and 124-146 in fp32 (level with OpenBLAS), about 15x that at 16 threads, and took three quarters of it; the six SiLU passes took the rest (25% in fp64, 17% in fp32; about 6 ns per fp64 element, throughput-bound: evaluating 2 or 4 vectors per iteration gained nothing), and three of them were the backward evaluating SiLU again. (1) `TM_ATT_FUSE`: each elementwise pass runs as an epilogue of its GEMM on the block of rows the packed kernel has just written (A[sender] + B[receiver] and the activation in the forward; the mask, the derivative scaling and the dot product with the basis derivative in the backward), and the forward stores c act'(z) over the pre-activation z, so the backward evaluates no exponential; `att_mixed`'s last hidden layer keeps z (its cutoff term needs c act(z)); no new buffers; in the baseline module (OpenBLAS GEMMs) the epilogue runs as a pass after the product. `TM_ATT_FUSE=0` keeps the separate passes. (2) `TM_LIN_PREFETCH`: blocks of the packed linear kernel whose packed weights exceed 1 MiB (the edge MLP's 256 x 1280 output layer and its transpose; whether a MACE model's linear layer exceeds it was not checked) prefetch each register tile's output lines for writing before its products; the `[E, 1280]` stores had stalled on cache misses after only 256 products per tile (that layer: fp64 57 -> 62 GFLOP/s, fp32 122 -> 135 at one thread, +13% at 16 threads). Tests: `test_att_fused_mlp_same_bits_cpu` (`att` and `att_mixed` with both layers on `edge_mlp`, fp64 and fp32, `auto`/`v3`/`base` modules, 1 and 16 threads, `TM_ACT_SIMD=0`: energies, forces, virial and node energies the same bits as `TM_ATT_FUSE=0`) and `test_att_wide_mlp_same_bits_cpu` (a 128-channel model whose output layer is above the 1 MiB wide blocks: fused and separate, with and without the prefetch, 1 and 16 threads); att128 at 40 and 320 atoms is byte-identical to main 572d2feb in fp64 and fp32 at 1 and 16 threads (job 63420547). att128 calls (energy, forces, virial), median of 4 interleaved round medians, ms, fresh processes, shared Ice Lake node with 16 cores (job 63417399); the round ranges of main and this change did not overlap except at fp32, one thread, 40 atoms (64.6-69.6 against 60.6-64.7 ms):

  | precision, threads | atoms | main 572d2feb | this change | change | prefetch only (`TM_ATT_FUSE=0`) |
  | --- | --- | --- | --- | --- | --- |
  | fp64, 1 | 40 / 320 / 1080 | 137.2 / 1116.0 / 3791.8 | 125.4 / 1025.9 / 3491.8 | -8.6 / -8.1 / -7.9% | -1.1 / -1.2 / -0.9% |
  | fp64, 16 | 40 / 320 / 1080 | 11.32 / 82.5 / 273.8 | 10.06 / 72.9 / 244.4 | -11.1 / -11.6 / -10.7% | -3.7 / -4.3 / -4.4% |
  | fp32, 1 | 40 / 320 / 1080 | 66.0 / 537.0 / 1838.9 | 60.8 / 510.7 / 1737.9 | -7.9 / -4.9 / -5.5% | -2.4 / -2.1 / -2.1% |
  | fp32, 16 | 40 / 320 / 1080 | 5.41 / 39.83 / 129.9 | 5.09 / 36.31 / 121.6 | -6.0 / -8.8 / -6.4% | -0.9 / -1.6 / -1.7% |

  Left open: the forward SiLU passes (about 12% of the edge MLP in fp64, 8% in fp32) need a cheaper exponential, which changes results at rounding level; the first layer's GEMMs (6 basis columns) use the kernel's 32- or 64-column panels and reach 7-17 GFLOP/s (1.5-3% of the edge MLP).

Unreleased (#505): `polar_gemm` (the packed double-precision GEMM of the fp32 polar precision islands, `TM_POLAR_PACK`) splits its work into tasks of a 16-column block and a group of whole 3-row tiles, about two per thread; before, only the column blocks were tasks, and 128 channels gave 8 of them for 16 threads. Every row is computed by the same tile shape: the same bits (`tests/native/test_cpu_polar_gemm.py` now also runs with OpenMP and compares 2, 3, 4 and 16 threads bit for bit; `test_polar_results_do_not_depend_on_thread_count` passes). `TM_POLAR_ROWS=0` keeps the column blocks only. MACE-POLAR-1-S, fp32, NaCl, 16 threads, Ice Lake, median of 3 interleaved rounds (job 63416894): 128 atoms 34.9 -> 34.0 ms, 432 atoms 98.7 -> 94.8 ms, 1024 atoms 215.7 -> 211.7 ms. OpenBLAS (`TM_POLAR_PACK=0`) is still faster at 1024 atoms (199.4 ms; slower at 128 and 432 atoms: 44.0 and 101.8 ms); choosing it by size would change results at rounding level, so it is left for a maintainer decision. At one thread the packed path runs only up to 9 rows (unchanged).

Unreleased (#545, part B): MACEField models (mace-field's `MACEField`: MACE with a uniform electric field input and one scalar energy `E(R, E)`) run natively on the CPU. The exporter reads the field block between the interaction layers (`field_linear(field_feats(h, E))`, bilinear in the node features and the field) by probing mace-field's public modules and lowers it to a new `field_input` op (the system's `atoms.info["external_field"]`, V/Angstrom) with `dot_uvu`, `scale_uvu` and `linear` ops; hidden features of `0e` and `1o` blocks, one head (other shapes raise `UnsupportedModelError`). The engine keeps the gradient of the field input (`Engine::add_grad_output`, `grad_system_sums`), so `compute` returns `dipole = -dE/dE` from its backward pass, and `compute(response=True)` (part A's finite differences in the field, on the analytic dipole) gives `becs`, `polarizability`, `polarization` and the new dimensionless `susceptibility` (`alpha / (V eps0)`, mace-field's `polarizability`); the ASE calculator stores `dipole`, `becs` and `polarizability`; `turbomace.ase.FieldContributionCalculator` returns the field term relative to zero field (energy, forces, stress) for adding to another calculator. CONTRIBUTING section 2 names mace-field's public API as an allowed export-time source and test oracle (Oskar, 27 Nov). Against mace-field's calculator on the two checkpoints of its tutorial repository (BaTiO3, SiO2; float64, exact radial): energy, forces and stress at zero and at a general field to rounding, the polarisation to 1e-9, the Born charges and susceptibility to the central difference's error. CUDA, HIP and Metal raise `NotImplementedError` at load. `pair_style turbomace ... device cpu efield EX EY EZ` runs them in LAMMPS on any number of ranks (the model is node-local: the ordinary halo, the field at the ghosts too; C table version 11: `field_model` in the model info and `set_field`; `charge` and `spin` and the KOKKOS style are refused). Open: CUDA kernels, and the `MACEField-MH-*` foundation models (l = 2 hidden features: not on this cluster, and downloading them is not approved). New test environment variables `TM_MACEFIELD_OVERLAY` and `TM_MACEFIELD_DIR` (tests only); no runtime `TM_*` switch. Not bit-identical-relevant: models without a field are unchanged.

Unreleased (#544): mace-torch `MACELES` (latent Ewald summation, monopole latent charges) models export, and a slow
pure-torch evaluation runs them: `export_model(maceles)` emits the latent-charge readouts (`les_output_scale` times the
sum over layers) and one `lr_les` op; `turbomace.reference.compute_atoms` returns energy, forces, stress, `latent_charges`
and `les_energy`, equal to mace-torch's on periodic and open structures (batched too) to 1e-9 or better in float64.
The long-range formula (Gaussian-smeared charges: a reciprocal sum over `|k| <= 2 pi / dl` for a periodic cell, a direct
erf sum for an open one) was written from the paper and fitted to the `les` package as a black-box oracle; its Coulomb
constant is measured on the installed `les` at export, and `tests/fixtures/les/kernel.json` pins the oracle's energies
and derivatives. Dipoles, quadrupoles, induced charges and dipoles, Born charges, other `les` options and slabs are
refused by name. The engines, drivers, ASE calculator, torch-sim and LAMMPS do not run MACELES yet: `load` raises
`NotImplementedError` (decision needed, see #544). Nothing changes for other models; no new `TM_*` switch.

Unreleased (#550): the D3M dampings of Smith et al. (2016), `Dispersion(model="d3", damping="zerom" | "bjm")`.
`"zerom"` is D3M(0), the zero damping with the argument `r / (s_r,n R0) + beta R0` (a new `bet` parameter, kernels in
C++ and CUDA); `"bjm"` is the rational damping with the D3M(BJ) parameters (the existing kernel, a new table). Both
bundle b2plyp, b3lyp, b97d, blyp, bp86, lcwpbe, pbe and pbe0. The `beta` convention and the tables come from
simple-dftd3 1.7.0 used as a black-box oracle (installed on the cluster for tests, nothing bundled): pinned energies,
gradients and virials of three geometries for every zero, D3M(0) and D3M(BJ) parameter set, with and without ATM, are
reproduced to 1e-10; the earlier hand-typed zero-damping table was verified against it (all eight functionals equal).
Existing D3(BJ), D4 and zero-damping results are bit-identical; no new `TM_*` switch. This completes the open items of #550.

Unreleased (#550): the pinned simple-dftd3 rows now also hold per-atom energies and a slab (periodic in two directions),
and DFT-D2 has a slab test against the NumPy sum; with these every Done-when item of #550 holds.

Unreleased (#556): the `turbomace` command (package `turbomace_doctor`, which never imports the extension). `turbomace
version` prints the version, the source commit, the dirty flag and the build options of the installed extension; CMake
compiles them into every extension file as a marker string (also `turbomace._core.build_info_json`), so a stale or
broken environment where `import turbomace` fails can still be identified, and mixed or outdated builds are flagged.
`turbomace doctor [--json] [--no-smoke]` lists the backends built and found, CPU instruction-set module, device and
driver, BLAS, OpenMP threads, dispersion, the NVRTC library and kernel-cache directory, and runs a smoke test per backend
(a bundled seeded model, CPU float64 against a stored mace-torch result, the other backends against it), exit code 1 on a
failed check. `turbomace bench MODEL.tmace` times the engine on a SrTiO3 supercell. CUDA wheels, PyPI publishing and a
GPU-wheel installer are not part of this (open on the issue). No `TM_*` switches; the engines are unchanged.

Unreleased (#545). Field response of polar models (part A; MACEField models, part B, are not done). `compute(atoms, response=True)` returns Born effective charges `becs` `(N, 3, 3)` (`dF_{i,b}/dE_a`), `polarizability` (`dmu_a/dE_b`) and `polarization` (`mu/V`, periodic cells, unwrapped positions) by central finite differences in the external field (six more evaluations; step 1e-3 V/A in fp64, 1e-2 in fp32); the ASE calculator returns `becs` and `polarizability`; `VibrationResult.get_ir_intensities(becs)` gives IR intensities. Against mace-torch's autograd through `external_field` to 1e-6 of the magnitudes (synthetic fp64 models, step 2e-5), the BEC sum rule holds to rounding. No `TM_*` switch, no change to the engines. The polarisation branch convention and the non-variational difference between `dF/dE` and `dmu/dr` are in the polar guide.

Unreleased (#554): polar models in LAMMPS `pair_style turbomace` on the CPU and Metal, in open and slab boxes, and with an
external field. New keyword `efield EX EY EZ` (V/Angstrom, as `compute` takes it) for polar models. The box's boundary
flags go to the model as `pbc`: `boundary f f f`, `p p f` and any run with a field run on one rank on CUDA and the CPU
(more ranks raise; CUDA folds the ghosts onto their owners there, the halo path's long-range ops would see the ghost
images as atoms).
The CPU engine runs a polar model on one rank with the ghosts folded onto their owners, so it sees the periodic
structure `compute(atoms)` sees (`tm_fold_graph`, shared with the Metal path, which now takes polar models the same way;
Metal was not run: no Mac here). C table version 9 (`set_polar` takes the field). Energies, per-atom energies, forces and
the periodic pressure equal `turbomace.compute` for each box and field (`tests/interfaces/test_lammps.py`). Per-atom
virials of polar models and more than one rank on CPU, Metal, open and slab boxes stay refused; KOKKOS has no polar
models. No new `TM_*` switches; the paths of models without long-range ops are unchanged.
Unreleased (#551). `turbomace.FourierD3`: reciprocal-space DFT-D3(BJ) for fully periodic cells after Valeeva et al. (arXiv:2607.15103): the C6 reference tensor is decomposed into a low-rank sum of atom-centred factors, and the dispersion lattice sum is evaluated by smooth particle mesh Ewald (or explicit reciprocal vectors) with no real-space cutoff; the coordination numbers use the paper's smooth counting function with a 6 A cutoff, so it is a modified model that matches neither finite-cutoff D3 nor ATM. Energy, forces and stress (torch autograd, CPU or CUDA, float64) converge to an independent real-space lattice sum with the mesh and agree with finite differences; the native D3 reference tables are exposed to Python (`_d3_reference_tables`). Not yet an option of `load(..., dispersion=)`. Measured: no crossover with the native real-space D3 below about 10^5 atoms (A100: 24 ms at 4,000 atoms to 410 ms at 108,000, of which the NumPy graph build is most; real-space D3 1 to 26 ms at a 15 A cutoff); see `docs/guide/dispersion.md`. No `TM_*` switches; D3(BJ) and D4 results are unchanged.

Unreleased (#514, molecular scaling). `CRescale`, `BerendsenBarostat`, `LangevinPiston`, `MTK`, `IsotropicMTK` and
`MaskedMTK` take `molecular=False`. With `molecular=True` the rigid molecules held by `FixBondLengths` or
`FixInternals` scale by their centres of mass (atoms carried rigidly, centre-of-mass velocities rescaled), `N_f` and `N`
count the centres, and the pressure is the molecular one (engine virial plus the intramolecular part of the forces,
kinetic energy of the centres; logged pressure and stress too). Needs bond constraints; refused with `domains=`, fixed
atoms, lines, planes, `FixCom` and `FixSymmetry`; `Melchionna(molecular=True)` raises. Off by default and bit-identical
then (serialisation and `repr` unchanged unless set); no new `TM_*` switch. Anisotropic `LangevinPiston` and masked
`Melchionna` with `FixSymmetry` stay refused by decision.
Unreleased (#514). (1) `MonteCarloBarostat` runs with `FixBondLengths` and `FixInternals` (rigid water, X-H bonds): the
volume move scales the centre of mass of each bonded cluster and carries its atoms rigidly, so the bonds keep their
lengths, and `N` in the acceptance rule counts the clusters plus the free atoms (an ideal gas of rigid dimers samples
the Gamma law of that shape, `tests/md/test_md_montecarlo.py`); not with fixed atoms, lines, planes or `FixCom` in
the same run, and not with `domains=`. Other barostats and runs without bonds are unchanged. (2) `MaskedMTK` works with
`FixSymmetry` when the space group maps every fluctuating cell axis onto a fluctuating one (otherwise `ValueError`);
anisotropic `LangevinPiston` and masked `Melchionna` stay refused. (3) New `TM_DD_CONS_SPARSE=1` (off by default): with
`domains=`, constraints exchange only the rows of the atoms they touch instead of the whole `N x 3` field; the default
path is unchanged. `Constraint.touched` names those atoms. Benchmarks `bench/domain/constraints_dd.py` and
`allreduce_rows.py`. The other #514 items are recorded in the issue.
Unreleased (#511). The CUDA engine builds mace-torch's box around an open structure and runs the molecule-in-box
corrections, as the CPU engine: `pbc_handling="mixed_periodic"` / `"molecule_in_box"` with an open structure, and an
open structure under `pbc` / `slab` without `polar_open_cell="given"`, no longer raise on CUDA. The box is the atoms'
extent plus `2 r_max + 1` along x, y, z, so its k-vectors follow the positions: such a call reads the extent back (3
numbers per system, one stream synchronisation), rebuilds the k-vectors and runs without a CUDA graph (0.005-0.15 ms
more than the same cluster in a given cell equal to that box, 64 to 1728 atoms, A100); calls with periodic structures
only are unchanged (no extra launch, same bits). Refused under a domain decomposition. New kernels: the system moments
of the energy and feature corrections, their backward sums and the box extent. Tests: `tests/parity/test_polar.py`
(CUDA against the CPU engine in fp64 and fp32, moved atoms, batches; MACE-POLAR-1-S, -M and -L against mace-torch, the
slow tests, with `TM_POLAR1{S,M,L}_MODEL`). The fp32 spin tolerance of the shared polar checks is 4 x the charge
tolerance (the spins are differences of two channels; 5.8e-5 measured on the A100). Measured on the A100 with
MACE-POLAR-1-S and not changed: the long-range ops are 16% of an 8000-atom call (143 ms), the charge, dipole and spin
read-back is within 0.3% of a call, and a thread-per-k-vector rewrite of the backward k-space sums, `F + 4` products
per channel and the energy op's phase forces in its forward pass would gain nothing or at most 3.5% (details in the
polar guide). Profile marks of the long-range sums (`TM_PROFILE=1`) and `bench/polar_outputs.py`. No new `TM_*` switch.

Unreleased (#550). Dispersion: DFT-D2 and the D3 zero damping. `Dispersion(model="d2", method="pbe")` is DFT-D2 (Grimme 2006: fixed C6 and R0 per element H to Xe, Fermi damping, no coordination numbers or ATM) and `Dispersion(model="d3", method="pbe", damping="zero")` is D3 with zero damping (Grimme 2010; the ATM term is the same as with BJ), with explicit `parameters=` for both (`s6, d` and `s6, s8, rs6, rs8, s9, alp`) and small functional tables typed from the papers (D2: pbe, blyp, bp86, tpss, b3lyp, b97-d; zero: those and pbe0, revpbe). They run where D3(BJ) runs (CPU, CUDA and the host correction of Metal and HIP) and return energies, forces, the strain derivative and per-atom energies; checked on the CPU against the papers' formulas, finite differences and undamped runs of the same code, and on CUDA against the host. No reference implementation was installed, so nothing is checked against simple-dftd3; the D3M dampings (`zerom`, `bjm`) need their tables and that reference and are not implemented. The default D3(BJ) results are bit-identical (pinned by `tests/fixtures/dispersion/bj_bits_cpu.json`); no `TM_*` switches.

Unreleased (#507): CUDA builds every non-empty graph on the device (`TM_DEVICE_GRAPH_EDGES` defaults to 1; was 256).
A call that rebuilds a graph of 64-250 edges takes 0.385-0.40 ms instead of 0.41-0.43 ms (A100, synthetic model, 2-8
atoms, fp32 and fp64, two rounds; from 12 atoms and 410 edges the device build was already the default). Energies and
forces are bit-identical to the host build (`TM_DEVICE_GRAPH_EDGES=1099511627776` gives the old behaviour).

Unreleased (#516). Second derivatives and training on a GPU. `torch_op.energy` with `create_graph=True` (and Hessians) is evaluated by the training path (`turbomace.training.TrainableProgram`, pure torch, slow) for a CPU float64 model loaded with `radial="exact"` (no dispersion, no polar ops); first derivatives still come from the engine, and every other model keeps the `RuntimeError`, which now says why. `TrainableProgram` and the reference executor run on CUDA tensors (`net.to("cuda", torch.float32)` or float64), checked against the CPU float64 module on an A100 (`tests/backends/cuda/test_cuda_training.py`: energies, forces, weight gradients, Hessian-vector products). A training step on the A100 costs 1.0 to 1.6 times mace-torch's (128 channels, 64 to 256 atoms) and is about 18 times faster than on 16 CPU threads. No `TM_*` switches; the engines and the default paths are unchanged. The native weight-adjoint kernels are not done (design options on the issue).

Unreleased (#511). Polar models return mace-torch's spin outputs: `spins` (each atom's up minus down charge) and
`spin_charge_density` (each spin channel's multipoles, `(N, 2, w)` with `[q, p_y, p_z, p_x]` per channel), from
`compute`, `compute_graph`, `compute_torch` (device tensors on CUDA) and the torch-sim model. The engines keep the
spin-resolved multipoles to the end of the call (`add_output`). Against mace-torch 0.3.17 within the multipole
tolerances of the other polar outputs on CPU and CUDA (`tests/parity/test_polar.py` with the polar oracle). The other
#511 items (GPU timing and tiling, l > 1, MACE-POLAR-1-M/L) are open.

Unreleased (#506). Maintainer decisions on the measured CPU options. (1) The convolution's tiled forward kernel adds
one term at a time (`TM_CONV_TILE=2`) by default in the v3 and v4 x86-64 builds: 0.1-1.4% faster per call than the
order-keeping kernel (`TM_CONV_TILE=1`, #316, Ice Lake 8360Y); energies, forces and stresses change at rounding level
against earlier builds (`TM_CONV_TILE=1` restores them; the base and arm64 builds keep `1`). (2) GCC 14.3 or newer is
the recommended compiler for CPU builds: 4-11% faster per call than GCC 13.3 (#313; `v3`/`v4` differ at rounding
level, `base` is bit-identical); `docs/performance.md` and the HPC guide say so. (3) The trial switch
`TM_CONV_SKIP_EMPTY` (#293) stays out: it was never merged. (4) The fourth fp64 module with 512-bit vectors (#315) is
not done: it needs an AVX-512 machine to build and qualify.

Unreleased (#547). `turbomace.Committee` evaluates several models on the same structures: `compute` returns the
mean, each member's values (`*_comm`) and the population variance (`*_var`) of the energy, forces, stress and per-atom
energies, and the per-atom force deviation `force_dev`, on one neighbour graph built at the largest cutoff (CPU and
CUDA; equal to separate calls to rounding). `turbomace.committee.CommitteeCalculator` is its ASE calculator. `MD` and
`Relaxation` run on the mean; MD logs `force_dev` (the largest per-atom force deviation per structure), and
`max_force_dev` stops a structure above that threshold as failed. The drivers' composite evaluator
(`composition._SumEvaluator`) now builds its per-term views in `_slots`, shared with the committee's. Tests:
`tests/interfaces/test_committee.py`. Not covered: Metal members, polar members, a warning when the threshold stops a
structure at its first step.

Unreleased (#557). Regression checks prompted by Symmetrix-XL 0.2.0's fixes, all passing without engine changes:
parity with mace-torch for non-SiLU readout gates (tanh, sigmoid), `use_last_readout_only=True`, a
`NonLinearBiasReadoutBlock` model (biases kept) and a multihead model with per-layer correlation `[3, 2]` with a
head chosen at export or at load; spline tables of `apply_cutoff=False` models (density blocks too) vanishing at
`r_max` in both precisions; the ASE calculator reused on structures with fewer atoms; frames without edges on the
CPU and CUDA in both precisions and radial modes; CUDA run-to-run determinism of a density-normalised model untiled
and with two tile sizes; skin pairs past `r_max` contributing nothing on CUDA (NonLinear, attention and density
models); and a cell change inside the CUDA skin path's reuse window. `make_model` takes `gate` and
`use_last_readout_only`. Tests: `tests/parity/test_regressions_557.py`,
`tests/backends/cuda/test_cuda_regressions_557.py`. Still open: MACE-MP-0b2-large parity (a real checkpoint), Metal
and HIP edge-free frames and skin pairs.

Unreleased (#549). A multi-head model keeps every head in one `.tmace`, and a head is chosen at load.
`turbomace-export` and `export_model` without `--head`/`head=` now write every head into one file (as `--heads all`;
`--head NAME` still writes one head; `PolarMACE` keeps one head per file). `turbomace.load(path, head=...)` (a name
or an index) reduces the program to the shared backbone and that head's readouts (`turbomace.embedding.select_head`),
on any device, with the bits of the single-head export of that head (CPU and CUDA, fp64 and fp32).
`turbomace.embedding.available_heads(path)` and `model.available_heads` list the heads, `model.head` is the default
head, and the ASE calculator, the torch-sim model and the drivers take `head=` with the other load options. A GPU load
of a multi-head file without `head=` takes the file's default head for every structure, with a `TurboMACEWarning`
naming the heads (`MultiGPU.load(path, head=...)` passes `head` on). The
LAMMPS `head` keyword is not done yet, and `pair_style turbomace` refuses a multi-head file: for LAMMPS, export a
multihead model with `--head NAME`.

Unreleased (#474). The drivers take the same load options as the ASE calculator and the torch-sim model. `MD`,
`Relaxation`, `pimd`, `turbomace.ipi.serve` and `SwapMonteCarlo` accept `device`, `precision`, `radial`,
`spline_tol`, `dispersion`, `elements`, `spline_mem_budget` and `num_threads` for a model given as a `.tmace` path
(before, a path always loaded on the CPU in fp64). With a loaded model an option that differs from its configuration
raises `ValueError`, and with a `SumModel`, `Electrostatics` or `MultiGPU` any load option raises instead of being
ignored. `turbomace.model.LOAD_OPTIONS` names the set.

Unreleased (#552). Cells with an open axis have a stress. `compute`, the ASE calculator, the torch-sim
model and `Electrostatics` return `virial / V_cell` for any cell whose vectors span a positive volume: vacuum-padded
slabs, wires and molecules in a box as well as periodic crystals (before: zero unless periodic in all three
directions). The value does not change under a rigid shift and matches finite differences of the energy under
strain; it differs from mace-torch's, which divides by the volume its neighbour search extends along open axes.
Polar models keep a stress for fully periodic structures only. The relax cell filters accept a slab or a wire when
the `mask` fixes every strain component involving an open axis (at zero pressure, without `hydrostatic_strain` or
`constant_volume`, the open axis along its Cartesian axis), so a slab can relax its in-plane cell. MD barostats still
need fully periodic structures.

Unreleased (#480). A top-level MIT `LICENSE`, a `CITATION.cff` and complete package metadata (SPDX
licence expression, licence files in the wheel, authors, keywords, classifiers). The README states how the
engine was developed independently of symmetrix and the other reference code.

Unreleased (#511): `TorchSimModel` takes `polar_open_cell`, default `"given"`: a polar model exported with `pbc_handling` `"pbc"` or `"slab"` runs an open structure in the state's cell under torch-sim, as mace-torch's torch-sim model does and as TurboMACE's torch-sim adapter did before #511, also on CUDA (where the box raises). `compute` and the ASE calculator keep mace-torch's box, like mace-torch's calculator. A model given as a path is loaded with the choice; a loaded model with another choice is not changed, the adapter wraps a model built from its program with the same settings (a second engine). `"box"` keeps the box, `None` the model's own choice. Other models are unaffected.

Unreleased (#514): variable-cell relaxations (`ExpCell`, `FrechetCell`, `UnitCell`) take every constraint and follow ASE's cell filters (`UnitCellFilter`, `FrechetCellFilter`, ASE 3.29) step for step. Each step first moves every atom with the cell (ASE's `set_cell(..., scale_atoms=True)`), then the constraints act on the rest of the step in Cartesian coordinates from those scaled positions, at the new cell (ASE's `set_positions`); no constraint contributes to the cell force, as in ASE. `FixCartesian`, `FixedLine`, `FixedPlane`, `FixBondLengths`, `FixInternals` and `Hookean` to a point were refused with a variable cell and now run: fixed components, line directions and plane normals stay the same Cartesian vectors while the atom rides the strain, bonds and internal coordinates are restored by SHAKE after the scaling, a point anchor stays put in Cartesian coordinates. `FixAtoms`, `FixCom` and `FixSymmetry` commute with the scaling and keep the reference-frame step, bit-identical to before when no other constraint in the batch needs the Cartesian step (8 relaxations with LBFGS, FIRE and BFGS and every filter compared bit for bit). One deliberate difference from ASE: the virial of `Hookean` between two atoms and of `ExternalForce` stays in the cell force (#559; bit-identical to before), because their energy is part of the one minimised. ASE's cell filters leave it out, and then a relaxation can run away where the restraints matter for the cell: an 8-atom argon cell with a stretched spring and a pulling force diverged in ASE (LBFGS and BFGS with `FrechetCellFilter`) and fails at TurboMACE's volume guard without the virial (LBFGS, FIRE, BFGS), while with it it converges in 16 L-BFGS steps. New switch `TM_RELAX_RESTRAINT_VIRIAL=0` leaves it out, as ASE does, for comparisons. The MD barostats keep the restraint and bond-constraint virials and already constrain after scaling the same way. Refused: `FixBondLengths` and `FixInternals` with `StrainCell` (the atoms follow the cell there, as with ASE's `StrainFilter`, which never applies position constraints), and the Cartesian-step constraints in a variable-cell relaxation with `domains=`. Checked against ASE with the TurboMACE ASE calculator on a synthetic MACE model, one constraint type at a time with equal masses (the restraints with `TM_RELAX_RESTRAINT_VIRIAL=0`): steepest-descent frames agree to 2e-15 Angstrom (`UnitCell`) and 5e-13 (`FrechetCell`) and BFGS frames (`UnitCell`, 20 steps) to 6e-13 for every constraint but `FixInternals`, and BFGS on Lennard-Jones argon reaches ASE's end points (same step counts, 4e-11 Angstrom; one case a step earlier, 6e-5). Differences that remain, as at a fixed cell: unit weights instead of masses for bonds, internal coordinates and `FixCom`'s steps (ASE's steps for equal masses), and ASE's `FixInternals` also projects the whole structure's rigid translations and rotations out of the forces (without that projection its steps agree to 5e-11 Angstrom; with it they differ from the first step). Cost of the Cartesian step, only for batches with such constraints: a deformation gradient and its inverse per system, two `N x 3 x 3` gathers and a few `N x 3` temporaries; Lennard-Jones argon with `ExpCell`/`FrechetCell` and FIRE, Ice Lake 8360Y, 16 threads, five interleaved rounds: 5.65 against 5.03 ms per step with `FixCartesian` instead of `FixAtoms` on the same atoms at 256 atoms (spread under 0.05 ms), 11.85 against 11.02 at 2048 atoms; with a MACE model the step is dominated by the model.

Unreleased (#528). Paired fourth-order isotope estimators share the force calculation on the
original bead paths. A single-site scaled-coordinate substitution also reuses the joint result.
The comparison reports the combined evaluation count and the work shared between the estimators.
The water fractionation example can compare both estimates for one hydrogen per phase with
independent mass integration using `--mass-ti-points`.

Unreleased (#536). Saved-window isotope rates and profiles remain available when a bootstrap
resample loses window overlap. Results count disconnected draws and flag the affected uncertainties.
The malonaldehyde example can sample and resume umbrella windows spanning the reactant basin and
dividing surface. Short MACE-OFF23 runs exercised this workflow at 64 and 96 beads.

Unreleased (PIMD, #47). `isotope_fep(method="both")` evaluates scaled-coordinate and thermodynamic
estimators on shared paths and reports their paired uncertainty and evaluation costs. Crystal Gibbs
grids can be compared per molecule across polymorphs. Water and ice bead sweeps support prepared
periodic structures, checkpoint continuation and two Trotter reference counts. The i-PI benchmark
reports projected wall time to a target kinetic-energy uncertainty.

Unreleased (PIMD, #47). Polar TRPMD retains correct centroid correlations when saving full beads.
Molecular instanton splittings support free rotation at $J=0$. Replica exchange keeps its acceptance
decisions on the device. Saved umbrella windows support heavy-isotope MBAR reweighting and QTST rate
ratios. SSCHA relaxes cell shape and volume. The updated [issue inventory](docs/development/pimd-handover-wip.md)
records independent i-PI and crystal estimator checks, the quantum-bath structural bias, and the
water cost assessment for adiabatic centroid spectra.

Unreleased (#120): the Sulis multi-GPU benchmarks reach 30 A100s over 10 nodes (jobs 2297407-13, 24-26 Nov; records, manifest and notes in `bench/baselines/sulis-dd-2026-11`, tables in `docs/performance.md`). Strong scaling: 6.66M atoms 98.7% on 30 GPUs, 2.03M atoms 93.5% against 12, 345k atoms 45.9% (11-17 ms of halo per step stays exposed between nodes whatever the count). Weak scaling levels off at 85-92% from 12 GPUs. Capacity: 270M atoms on 30 GPUs with host offload and the counts-only graph (9.0M per GPU), 180M tiled. Runs of one structure agree in potential energy on every count from 1 to 30 GPUs to 3.0e-9 eV/atom (`check_energies.py`). The dip of the untiled series at 2 GPUs is the halo overlap's interior/boundary tile cut, which costs 13.6 ms per step on 2 GPUs and nothing on 3 (job 2297806). `bench/domain/dd.py --grid` sets the domain grid; new job scripts `capacity_multi.slurm`, `overlap_ab.slurm`, `grid_ab.slurm` and `offload_speed.slurm`; `plot_scale30.py` and `plot_nodes.py` draw the figures from the records through `dd_records.py`.

Unreleased (#47): equilibrium PIMD adds the Suzuki–Chin action, fitted PIGLET thermostats, fourth-order isotope estimators and generated PLUMED window exchange. Independent walkers can be dispatched across CUDA devices. Polar trajectories, centroid force-matching data, paired RPMD transmission coefficients and instanton splittings extend the dynamics workflows. Fixed-cell crystal calculations add harmonically mapped estimators, anharmonic and quantum free energies, isotropic Gibbs integration and SSCHA. Classical MD gains fitted GLE, QTB and adaptive QTB thermostats. The [issue inventory](docs/development/pimd-handover-wip.md) records the CPU and i-PI checks and outstanding hardware and sampling requirements.

Unreleased (#140): PIMD passes each walker's charge, spin and field to its polar bead systems. Polar trajectories record the bead-averaged total dipole on continuous coordinates across restarts. RPMD and TRPMD results provide a relative infrared spectrum. CPU tests cover a charged periodic cell, an isolated molecule, microbatching and energy conservation.

Unreleased (#499 follow-up): the CUDA tile planner weighs keeping layers against regenerating a counts-only graph's edges in every pass (`TM_KEEP_REGEN`, default on; `0` restores the earlier rule): it prefers a keep mask that still leaves room to materialise the edges once. #499's lean L-BFGS step left the engine 19 GiB more at 2.16M atoms, the planner then kept both layers and regenerated per pass, and the relaxation became 8% slower; it now keeps one layer, replays the other from the host keep and materialises the edges: 5.31 -> 4.76 s per step (-10.4%, two rounds; A100-80, MACE-OMAT-0 medium fp32, job 62935245), below the 4.90 s before #499. `compute()` at 2M, 4M and 10M atoms fp32 and 6.5M fp64 choose the same plans as before (bit-identical results, times within 0.4%, job 62937316). Tables: `bench/baselines/cuda-keep-regen-2026-11-25/`.

Unreleased (#502 follow-up): the GPU-or-host neighbour-list threshold of `compute()` was measured across models and left unchanged. With positions moving every call, MACE-MP-0a small, MP-0 medium, MACE-OMAT-0 medium and MACE-MPA-0 medium all cross between 96 and 128 atoms in fp32 and fp64 (Si 64: host list 6-9% faster; Si 128: GPU list 1-4% faster), so the present rule (GPU list from 128 atoms) sits at the crossover for each, and a model-dependent threshold has nothing to gain; the bench's small synthetic model crosses near 64 atoms. A100-80, job 62932231. Tables and script: `bench/baselines/cuda-nl-model-2026-11-25/`.

Unreleased (#501 follow-up): the fp64 CUDA conv receiver takes one channel per thread only for convs whose input has l >= 1 components; a conv on scalar features keeps two (`TM_RECV_NARROW_L0=1` restores the rule for every conv). The automatic fp64 rule had made MACE-MP-0a/b small (128x0e) 6-8% slower than `TM_CONV_SPLIT=0`; timing its two parts on main showed the one-channel receiver as the whole cost there (the sender split is neutral) and the whole gain on MP-0 medium's l = 1 layer. A100-80, fp64 `compute()` on SrTiO3, two alternated rounds (jobs 62931954, 62935243): MP-0a small -9.2% / -7.2% at 10k / 102k atoms, MP-0b small -5.7% / -7.2%, MP-0 medium -2.1% / -3.6%, MACE-OMAT-0 medium -3.0% / -3.4%, MACE-MPA-0 medium -4.3% / -3.3% (the medium models' first layer, on the scalar embedding, now takes two); energies identical, forces at rounding level. Tables: `bench/baselines/cuda-split-l0-2026-11-25/`.

Unreleased (#500, #499): near the capacity limit the host offload's pinned buffer is registered beside the first call, and the tiles grow into 0.9 of the room instead of half. (1) `TM_H_CHUNKED` (default on; `0`: as before): the buffer (65 GB at 24M atoms) is reserved with `posix_memalign` and zero-filled and registered in 128 MiB chunks on a background thread, as the host keep's progressive preparation; each device-to-host copy is split at the chunk boundaries and waits for its chunks, the backward's row copies for all of it. 24.1M atoms fp32 (MACE-OMAT-0 medium, SrTiO3, A100-80): first call 82.70 / 82.27 -> 80.04 / 80.09 s (-3.1%; the plan stage 4.15 -> 0.51 s), later calls and results unchanged (job 62906347). (2) `TM_TILE_GROW_SHARE` / `TM_TILE_REGROW_SHARE` (default 0.9 each, 0.5 before): 25.44M atoms fp32 runs 8k-row tiles instead of 4k, 89.6 -> 84.6 s per call (-5.7%), first call 96.8 -> 91.1 s (job 62905698); 24.1M, 25.0M fp32 and 13.0M fp64 choose the same tiles as before; the capacity is unchanged (25.89M atoms run three calls, 26.0M is out of memory either way; job 62907109). The first call at 24-25M atoms is now 4.0 s above the steady call at 24.1M (6.5-6.7 s at 25.0-25.44M, measured without the chunked registration; it was 17-20 s, and most of that gap had already closed on main); the rest is the first neighbour list and graph build, the spline tables and the memory choosers. `bench/baselines/cuda-tiled-500-2026-11-24/`.

Unreleased (#500, #501): `room_held` counts the regenerated-edge scratch and the per-atom outputs, which a call allocates after the memory choices and keeps, so every chooser sees the same room on each call (10M atoms fp32: 80 MiB fewer on call 3 than on call 2 before; 1M fp64: 9.6 MiB of the 0.033 GiB call 2 saw less, the rest the caller's torch buffers).

Unreleased (#500): per-system virials of large multi-system tiled batches are tested (`test_many_system_tiled_virials`: 63 and 96 systems in tiles of 7 and 40 rows across system boundaries, the per-system sums and, above 64 systems, the per-atom buffer; against the untiled batch and each system alone).

Unreleased (#500): measured, not built (A100-80, MACE-OMAT-0 medium, SrTiO3; `bench/baselines/cuda-tiled-500-2026-11-24/`). 10.0M atoms fp32 on main runs 23.46 s per call (4.26e5 atom-steps/s against the 4.5e5 target; the device is busy 22.68 s of a call, 4.41e5 if the host took no time); the second call is 0.51 s slower, no longer 1.4 s (a one-off re-plan of the arena and device keep, 0.46 s). A counts-only first call from an edge-count tiling prediction is bounded by forcing it (`TM_COUNTS_GRAPH=1`): first call 26.76 -> 26.31 s (-1.7%), second call -2.0%; the first call's arena and plan stage is 0.65 s (2.4%). The launch gaps at 25.44M atoms (4k-row tiles): all idle time is 2.0 s of 89.2 s (2.2%, profiled), the bound of batching the per-tile list sync or of graph capture. The offload's row copy on SMs: 4 / 16 / 48 blocks 88.5 / 89.4 / 92.8 s per call, so a copy-engine gather is bounded near 1%. The memory choosers take 0.27 s of host time per call at 10M atoms and 1.2 s at 24M (1.2-1.6%). The layout options (layer 2's input H offloaded during layer 1's forward, the skip gradient recomputed per tile): the arena peak falls from 3.01 to 2.61 KB/atom at most, where layer 2's backward sets it, so 13% at best and only with forward-pass row caching; not built. The stored list's 36 B/edge at `prepare_graph` is not on the capacity path: every call near the limit takes the counts-only graph.

Unreleased (#501): `libnvrtc` is an optional run-time dependency of the CUDA backend. The extension no longer links it: `cpp/src/cuda/cuda_nvrtc.hpp` loads it with `dlopen` when the first model-specialised kernel is compiled (`TM_NVRTC_LIBRARY`, else `libnvrtc.so.<CUDA major>`, then `libnvrtc.so`; a copy already loaded, such as PyTorch's, is reused) and binds the eight entry points the engine calls, as the HIPRTC loader does. Without it the conv and symmetric-contraction ops run their generic kernels, the same bits as `TM_JIT=0` (several times slower), and one notice says so; `TM_NVRTC_LIBRARY=none` loads nothing, silently. `turbomace._core._nvrtc_library()` names the library in use. Tests: `test_cuda_nvrtc_optional.py` (no library, a missing path and `TM_JIT=0` give the same bits, tiled and untiled, fp64 and fp32, conv and attention; the extension has no `libnvrtc` in its `NEEDED` entries); the native NVRTC tests inject their stub entry points.

Unreleased (#501): a device-allocator callback for the CUDA engines' buffers. `DeviceBuffer::ensure`/`ensure_exact`, the engine's only `cudaMalloc` sites, take their blocks from a process-wide allocator when one is set; `turbomace.set_cuda_allocator("torch")` (or `TM_CUDA_ALLOCATOR=torch`, applied when the first CUDA model loads) uses PyTorch's caching allocator, so the engines and torch share one pool; `"cuda"` (the default) keeps `cudaMalloc`/`cudaFree`. Each buffer frees its block with the allocator it came from, after synchronising the device as `cudaFree` does. Results are the same bits (`test_cuda_allocator.py`, three-layer model, fp64 and fp32, tiled and untiled).

Unreleased (#501): the remaining large-N kernel ideas, measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, jobs 62872372, 62872373, 62851065; `bench/baselines/cuda-kernels-501-2026-11-24/`). Tried and not kept: a persistent 3xTF32 tensor-core linear with W's column block pre-split into hi/lo B fragments resident in shared memory and A read straight from global memory in a permuted k order (standalone harness `lt.cu`): 1.63M x 128 x 128 2.179 -> 1.973 ms (-9.5%), 102k rows 0.150 -> 0.147 ms; the linears are 11.5-12% of a call (24.8 of 215.8 ms at 102k atoms fp32, 246 of 2046 ms at 1M), so at most 0.2-1.1% of a call. Not built, bound under the 3% gate by the kernel profiles: fp32 harmonics for `k_geom` + `k_dvec` (2.1 ms of 215.8 at 102k, 1.0% even if free), fusing the elementwise kernels (1.0 ms, 0.5%), a lane-count buffer for `k_nl_pairs<true>` (its recount 1.7 ms, 0.8%), a linear fused into its producer or consumer (the A loads are about 17% of a linear, about 2% of a call), keeping the per-tile receiver-block lists for a tile's second layer (4 ms of 2046 at 1M fp32; not taken at 1M fp64, 0.2%), CUDA-graph capture with lazy sender lists (the launch gaps it could remove: 0.3% of a call at 10M atoms, 2.2% at 25.4M). The ~0.1 GiB `room_held` gap and the `k_node_div_*` spline locate are on the #500 and #497 branches. Conv measurements not made before: the automatic fp64 split (`TM_CONV_SPLIT`) is 10-11% faster on MACE-MP-0 medium (102k atoms 431 -> 386 ms) but 6-8% slower on the L0 small models (MP-0b small 206 -> 222 ms, MP-0a small 191 -> 205 ms; follow-up: restrict the automatic rule); one fp32 receiver channel per thread (`TM_RECV_CPT=1`) is +2.7% on MP-0 medium and -1.1 to -1.4% on the small models (the default stays); no published MACE checkpoint uses attention blocks, so none was measured. The stored-monomial symmetric contraction for L=0-only outputs stays unbuilt: its measured bound is 1.3% of a MACE-OFF23 small call.

Unreleased (#497): density blocks on CUDA, measured and not changed. On MACE-MPA-0 medium (A100-80, SrTiO3 1080-10985 atoms, 3 alternated rounds, job 62846662), running the first plain block's per-element skip `elem_linear` in one `k_lin_small` launch in fp64 above 512 nodes (instead of a cuBLAS call per element and path) gave -1.0% at 1080 atoms (forces at rounding level) and -0.1% / +0.4% at 3645 / 10985 atoms; fp32 already runs it in one launch. Removing `node_div` and its fused `edge_sum` altogether (a diagnostic with wrong results) bounds any fold of them into the conv, the symmetric contraction or a linear's epilogue at 1.9-4.5% of the call; a fold keeps the per-node dE/drho reduction and cannot reach cuBLAS's fp64 linears, so it would stay under the 3% gate and was not built. The same bound covers the per-edge spline locate in `k_node_div_*` (#501). Tables, script and the measured patch: `bench/baselines/cuda-density-2026-11-24/`. The Metal port of the vectorised `node_div` remains open.

Unreleased (#498): `TM_ATT_ALIAS=1` (CUDA, attention models, opt-in) writes the attention conv's dE/dR over the edge MLP's output R, so a per-edge `edge_mlp` layer keeps one [edges, weights] buffer instead of two: edge values 17.4 -> 8.8 GB at 10985 atoms of SrTiO3 in fp64 on a 128-channel synthetic attention model (A100-80, job 62846662), the same bits. It applies to untiled calls without checkpointing or a domain halo, on the per-edge dE/dH path (`TM_CONV_GHBUF`) or for a layer with no sender pass; `memory_report()` gives `edge_values_aliased`. It is not the default because the NVRTC receiver pass runs about 3.5x slower writing over the lines it has just read (1.35 -> 4.92 ms at 1080 atoms fp32, the call +17-29%; streaming stores did not help). Computing R per edge chunk inside the conv was not built: the edge MLP's last-layer GEMMs it would replace run near the fp32 peak (0.82 + 0.84 ms at 1080 atoms), and recomputing them in the forward and receiver passes bounds the gain at about 1% of the call. Tables and script: `bench/baselines/cuda-att-alias-2026-11-24/`.

Unreleased (#502): small CUDA systems take fewer launches per call. The engine call of MACE-OMAT-0 medium on an A100-80 goes from 65 to 57 launches: gradients whose first writer is an add, an activation, the energy op or a linear layer are set by that writer instead of zeroed by a launch before it (`TM_ZERO_FOLD`), the per-system energies, the energy gradient's seed and the virial's chunk sums run inside other launches (`TM_TAIL_FOLD`), the width-1 readout linears run on a kernel of their own instead of five cuBLAS launches (`TM_LIN_NARROW`), and ZBL takes its screening lengths from a per-pair table and its backward reads the forward's dV/dr (`TM_ZBL_TABLE`, `TM_ZBL_DV`). All but the narrow readouts are bit-identical (the readouts change at rounding level). Per call against main (median of three alternating rounds, every round the same sign): fp32 Si 64 engine 0.389 -> 0.377 ms (-3.1%), ASE calculator 0.651 -> 0.627 (-3.7%); SrTiO3 135 engine -2.7%, `compute` -2.1%, ASE -2.5%; 320 atoms -1.7 to -1.9%; 1080 atoms -0.8 to -1.1%; fp64 -0.4 to -2.0%. The drivers' searches of batches with a non-periodic axis read the atoms' extent with a multi-block kernel above 4096 atoms (`TM_NL_EXTENT_MB`; same edges): 256 C60 1.11 -> 0.79 ms per search, 64 x 1080-atom clusters 3.26 -> 2.54 ms. Tried or bounded and not kept: choosing the GPU neighbour list of `compute()` for periodic cells by expected edges (with MACE-OMAT-0 medium the GPU list is now faster from about 3000 edges, Si 64 1.10 against 1.20 ms, but with the bench's small 16x0e+16x1o model it is 19% slower at 64 atoms: the crossover depends on the model's cost, so the rule stays at 128 atoms; non-periodic structures still cross near 200 atoms), 32-thread blocks for the symcon kernels at small N (within 1%), a persistent per-layer kernel (a grid-wide sync costs 1.4-1.7 us, the same as a kernel boundary in graph replay, so at most ~3% at one grid shape before the GPU work is moved into it), a cached bin table for non-periodic structures (about 1% of a call; the table follows the atoms' extent), and folding the graph check's synchronisation into large and counts-only graph builds (their per-build `cudaFree`s synchronise anyway; under 1% of the build). The conv sender pass at small N is already the per-edge gH sum (`TM_CONV_GHBUF`: 12 / 30 us at 64 / 135 atoms, against 112 / 212 us before). Bench matrix of the merged gate (job 62879679, against main `71828db5`): engine cases -1.0 to -4.1%. Records: `bench/baselines/cuda-small-n-2026-11-24/` (jobs 62873208-62873210, 62877948, 62879679).

Unreleased (#503): MD step graphs for barostats and stateful components, speculative chunks between Monte-Carlo moves (A100-80, MACE-OMAT-0 medium fp32, SrTiO3, 600 K, 2 fs; `bench/baselines/cuda-md-graphs-2026-11-25/`, jobs 62874742, 62881551, 62891252).
- **Step graphs with a moving cell and with component state** (`TM_MD_GRAPH_NPT=0`, `TM_MD_GRAPH_STATE=0`: the eager chunks as before): the cell, the volume and the components' state join the step graphs' state buffer, so a chunk's snapshot and undo cover them, and the skin bound takes its strain form in the graph. CRescale, the Berendsen barostat and the Langevin piston (isotropic) and Nose-Hoover chains now run on the graphs; trajectories are the same bit for bit (`test_cuda_step_graph_npt_and_state_bit_identical`). Milliseconds per step, 135 / 1080 atoms: Langevin + CRescale 1.161 -> 0.952 (-18.0%) / 3.374 -> 3.224 (-4.5%), Langevin piston 1.331 -> 1.018 (-23.5%) / 3.434 -> 3.283 (-4.4%), Nose-Hoover chain 5.031 -> 1.442 (-71.3%) / 5.220 -> 3.683 (-29.4%), Nose-Hoover + CRescale 5.525 -> 1.549 (-72.0%) / 5.763 -> 3.759 (-34.8%); NVT unchanged (0.873, 3.227).
- **Speculative chunks between `MonteCarloBarostat` moves** (`TM_MD_MC_CHUNKS=0`: one sync per step as before): the move steps run alone and the steps between them in chunks that end before each move, on the step graphs on CUDA. Every 25 steps: 1.247 -> 1.007 ms per step (-19.3%) at 135 atoms, 3.563 -> 3.429 (-3.7%) at 1080; syncs per 2000 steps 2001 -> 563 and 1313; the same trajectory bit for bit.
- **Measured, not changed:** a relaxation refill step is now about 7 ms (stash 0.44, merge 0.6-0.8, search 0.87 ms and the first engine call of the new list, 4.3-4.4 ms against 1.2-1.4 for a replay), with 18-21 refills per 500 steps; the refill-cost model (`TM_REFILL_COST` 2/2 to 16/8 ms) moves FIRE and L-BFGS by at most 1.1%, so its constants stay. Capturing the engine's graph on the first call after a rebuild (`TM_GRAPH_FIRST=1`, patch in the set) costs what running it directly does (3.01 against 3.08 ms; the second call 1.62 -> 1.49 ms), and relaxation throughput moved by 0.5% at most, with batches under `TM_GRAPH_MAX` too: not kept; a new edge count already updates the executable graph in place (`cudaGraphExecUpdate`). Folding the `randn` launch into `k_md_pre` could save at most 1.3-1.5 us per step and merging the post graph with the next pre graph 1.9-2.8 us (0.2-0.5% of a step at 64-1080 atoms): not built. `_BYTES_PER_ATOM` stays: the engine takes 66-70 KB per atom in fp32 and 125-132 KB in fp64 on SrTiO3 (`bench.memory_breakdown`), well inside the constants. Constraints stay off the step graphs: SHAKE and the constraint projections check their convergence on the host every iteration (`constraints/bonds.py`, `constraints/batch.py`), and `_constrain_cell` decides on the host whether a stage moved the cell before it projects, so a constrained step synchronises several times whatever the graphs do.
Unreleased (#499): MD and relaxation drivers above 2M atoms on CUDA (A100-80, MACE-OMAT-0 medium fp32, rattled SrTiO3; `bench/baselines/cuda-large-drivers-2026-11-24/`, jobs 62856706, 62857287, 62876043, 62878600, 62881605, 62886349).
- **L-BFGS history as rings, written in place on large batches** (`TM_LBFGS_LEAN`): the step wrote its whole history again every step and, replayed as a CUDA graph, kept static copies of it, its outputs and their clones. The history is now a ring per system (the step's pair goes into the oldest slot) read newest first by the same two-loop recursion as `LBFGSLineSearch` and `PreconLBFGS`, the same sums in the same order (bit for bit against the shifted history, `test_lbfgs_ring_matches_shifted_history`). From 2^20 rows the ring is written in place and the step runs directly: at 2.16M rows the torch pool grows by 15 row vectors instead of 584 (peak 58.5 instead of 370 with the state; 58-60 instead of 79-83 ms per step), and `optimizer_work_bytes` reserves 2 m + 18 row vectors (`LBFGS.work_vectors`) instead of 414. L-BFGS now relaxes 8.0M atoms at 17.9 s per evaluation (the graphed step failed there in its capture, a PyTorch caching-allocator assertion) and 16.1M atoms at 77.2 s (out of memory before). At 2.17M atoms the engine plans differently with the 19 GiB it gets back (it keeps every layer and regenerates the edges in every pass instead of replaying layer 0 with a host keep): 5.30 instead of 4.90 s per evaluation (+8%), results equal to 3e-11; that choice is the tile planner's (#500). `TM_LBFGS_LEAN=0` keeps the graphed step at every size.
- **The whole relaxation step is repeated after an allocation failure**, not only the optimiser step: the batch fields and the optimiser state are restored, the engine's workspace released and `_advance` taken again (the cell update and the constraints could run out of memory beside a large engine too). Test: `test_out_of_memory_after_the_optimizer_step_repeats_the_whole_step`.
- **Rebuilds release the workspace after one ran out of memory** (`TM_REBUILD_LEARN=0`: the list-size rule alone): at 19.7M atoms fp32 a mid-run skin rebuild kept the engine's workspace (10.2 GiB free against the 7.0 GiB the counts-only search asks for) and the engine call after the search failed with 0.96 GiB free, twice in 8 MD steps, each requeueing the structure (91.2 and 89.8 s per step in two runs). Such a failure now marks the batch size and later rebuilds of that size release first: 80.1-82.2 s per step with one failure in a fresh process, 71.1-71.6 s with none after it. Test: `test_rebuild_releases_after_an_out_of_memory_rebuild`.
- **Measured, no change:** `TM_MD_RESERVE_STEPS=4` no longer starves the 15.9M-atom rebuild (10 steps with 9 rebuilds and 16 steps with 4 rebuilds, no out-of-memory error), and buys nothing (54.3 against 53.3 s per step at skin 0.5: the same two 2-step chunks), so the default stays 0. MD at 16.0M atoms runs speculative chunks of 2 steps without a reservation, 53.3 s per step with its first call and 3 rebuilds (55 s before). Recorded: real-model MD at 22.6M atoms on the counts-only graph, 83.7 s per step over 8 steps with its first call and one rebuild, every step synchronised (1.3 GiB free leaves no chunk); a repeated 19.7M-atom MD rerun in one process gives the same trajectory bit for bit (main's rebuild rule; with the learned release the second run takes fewer rebuilds and agrees to rounding). The first call at 24-25M atoms is engine work and is on the #500 branch.

Unreleased (#507): a CUDA process no longer waits at exit for its background NVRTC compiles. The multi-node symmetric-contraction kernels, which a second call of at least `TM_SYMCON_ATOMS_N` nodes starts compiling in the background (the one-node kernels, with the same bits, run until they are ready), are now compiled by a helper process, `turbomace-nvrtc-helper` (`cpp/src/cuda/nvrtc_helper_main.cpp`, installed beside `_core` and `libturbomace_lammps`; client in `cuda_nvrtc_helper.hpp`). The engine starts it with `posix_spawn` (no fork of a process holding a CUDA context), in its own session, with standard input and output (and standard error, unless `TM_DEBUG`) on `/dev/null`, and hands it a job file in the cache directory: the sources, names, architecture and cache keys, and the path of the libnvrtc the process uses. The helper loads that libnvrtc with `dlopen` (it links no CUDA library and never creates a context), recomputes every key and refuses a mismatch, and writes the cubins through the existing cache code (temporary file and rename, so concurrent readers and writers of one key are safe). The process watches a pipe the helper holds (no file-system access per call while it runs), and on its end checks once that every cubin is on disk and takes them from the cache. Programs a running call needs (everything the first call compiles) stay in the process, so the first call is unchanged. When the helper is off (`TM_NVRTC_HELPER=0`), missing, cannot start, exits without every cubin, or the process is one of several MPI ranks (launcher world-size variables; `TM_NVRTC_HELPER=1` forces it), and with the cache off or `TM_NVRTC_THREADS` 0 or 1, the compile runs on the process's background threads and is waited for at exit, as before. A Slurm job or step that ends stops a helper still running. MACE-OMAT-0 medium, A100 with 16 Ice Lake cores, 40,000 atoms, two calls per process, empty cache, 3 processes each: exit 9.53 s [9.38-9.85] -> 0.57 s [0.55-0.60] in fp32 and 8.16 s [8.09-8.25] -> 0.60 s [0.59-0.61] in fp64 (wall 14.7 -> 4.9 s and 13.3 -> 6.1 s); first call unchanged within noise (fp32 2.04 [1.88-2.46] vs 1.85 [1.79-2.03] s, fp64 2.31 [2.15-2.51] vs 2.50 [2.30-2.50] s); the second call, which starts the helper, 0.086 -> 0.090 s in fp32 (the job file write and spawn), fp64 unchanged; the helper finishes 8.5 s (fp32) and 7.0 s (fp64) after the process; the next process compiles nothing (10 cache hits, as after the in-process path). Same energies and forces bit for bit. `_kernel_cache_stats` counts started helpers (`helpers`); tests in `tests/backends/cuda/test_cuda_kernel_cache.py` (the helper fills the same entries as the in-process path and the next process compiles nothing; fallbacks for a missing helper and MPI ranks; the executable on its own: valid entries, key mismatch refused, bad job files). Documented under `TM_NVRTC_HELPER` in `docs/reference/configuration.md`.

Unreleased (#511): behaviour change: a polar model exported with `pbc_handling` `"pbc"` or `"slab"` now runs an open structure (no periodic flag) in mace-torch's box around its atoms (their extent plus `2 r_max + 1` along x, y and z, a zero or any other given cell ignored), as mace-torch's calculator does, instead of in the cell given with it. The old behaviour is `load(..., polar_open_cell="given")`, which is also mace-torch's torch-sim model's (it takes the state's cell). Measured against mace-torch (synthetic model, a charged six-atom molecule in a 12 A cell, job 62886150): `pbc` 12.12 eV before, 1125.6 eV now and in mace-torch; `slab` 7.62 -> 7.14 eV; a zero cell raised and now gives mace-torch's energy. Nothing else changes: `auto` and `realspace` (open structures in real space), `mixed_periodic` and `molecule_in_box` (already in mace-torch's box), and every structure with a periodic direction (its own cell, as in mace-torch) take the same code path as before. The choice is stored in the program (the long-range ops' `open_cell` attribute; files written before mean `"box"`), so `model.program`, files saved from it and `MultiGPU.load(..., polar_open_cell=...)` keep it. The CPU engine builds the box (forces at a fixed box, the strain derivative straining it with the atoms, as for a molecule in a box) and Metal runs the CPU's polar ops; the reference executor builds it too. CUDA does not: an open structure under `pbc` or `slab` on CUDA, which ran in the given cell before, now raises `ValueError` naming `polar_open_cell="given"`, which gives the CUDA results of before. The CUDA polar geometry cache is no longer marked valid when a system is refused, so repeating a refused call raises again. LAMMPS is unaffected (polar models need a fully periodic box there). Tests in `tests/parity/test_polar.py`: `test_cpu_open_structure_pbc_slab_against_mace` (three synthetic configurations, both handlings, fp64 and fp32: energies, forces, mace-torch's virials, charges and dipoles with the structure's own cell and a zero cell, `compute()`, a batch; `"given"` against mace-torch's periodic twin in the given cell), `test_open_structure_box_finite_differences_and_reference`, `test_polar_open_cell_option` and `test_cuda_open_structure_pbc_slab`.

Unreleased (#511): a polar model's refusal of a slab or wire whose cell spans no volume along its non-periodic directions (ASE's slab cell `[a, b, 0]`) now says what to do. The k-space sum still needs a cell of non-zero volume and TurboMACE still makes up no vacuum length for it (without a 2D Ewald sum the energy depends on that length; mace-torch's calculator puts the length of its box around the atoms there and returns an energy). The CPU and CUDA engines raise `RuntimeError: polar: system 0 has a singular cell (periodic along x, y only; the cell spans no volume along z): ... give each non-periodic direction a cell vector with vacuum beyond the atoms, e.g. in ASE atoms.center(vacuum=10.0, axis=2); ...` (the axes of the case at hand), and the MD driver's warning for such a structure (#490) gives the same advice. Tests: `test_singular_open_cell_says_what_to_do` in `tests/parity/test_polar.py` (slabs and wires; the advice applied gives mace-torch's energy in that cell) and `test_cell_refused_by_the_model_fails_alone` in `tests/md/test_md_runaway.py`.

Unreleased (#507): the NonLinear interaction block's gate is applied while the following linear layer loads its rows, so the gate's 2048-wide output (128 channels, l <= 3) is neither stored nor read back (CPU, packed-weight kernel: the `v3` and `v4` modules, or `TM_LIN_KERNEL=1`). The CPU engine pairs an op with the producer of its first input when nothing else reads that value (no other op, no backward pass, not an output, no halo exchange; `Op::fuse_input`); a linear layer accepts a fused `nl_gate`, which then skips its forward, and the planned arena gives the gate output a gradient buffer but no data buffer and keeps the gate's inputs live until the linear's forward pass. Each task of the linear forms its rows in chunks of whole nodes (whole 6-row tiles, about 24 rows, in L1) with the `nl_gate`'s own arithmetic and multiplies them at once; the kernel's sums do not depend on the row split, so results are the same bits as the stored output (test: fp64 and fp32; base with `TM_LIN_KERNEL=1`, `v3` and `v4` at 4 threads, `v4` also at 1 and 16; periodic and with a domain halo; the stored path is the code before, unchanged; `v3` at 1 and 16 threads checked in the timing runs, base at 1 and 16 not run). `TM_NL_GATE_LOAD=0` (read at load) keeps the stored output. OpenBLAS linear layers (the baseline module's default) keep it too. Ice Lake, synthetic 128-channel NonLinear model (both layers NonLinear), SrTiO3, `nl_gate` forward plus the linear's forward, on and off loaded in one process with alternating blocks of calls (job 62871757): 1080 atoms 16 threads fp64 -0.87 ms (`v4`, -26% of the pair, about 1% of the 71 ms call), NonLinear first layer only -0.57 ms; one thread -3.3 to -3.9 ms (fp64) and -1.5 ms (fp32), 0.3-0.4% of the call; 40 atoms -0.08 to +0.04 ms; slower in two cases, 1080 atoms 16 threads fp32 `v4` +0.08 ms (+0.2% of the call) and fp64 `v3` +0.09 ms. Tasks are cut at whole nodes; cutting them at whole chunks made 40-atom calls on 16 threads slower (fewer tasks). Tests: `test_cpu_gate_in_linear_load_same_bits`, `test_cpu_gate_in_linear_load_needs_the_kernel` in `tests/backends/test_kernel_nonlinear_gate.py`. The CUDA engine is unchanged: its linear layers run cuBLAS (fp64 above 512 nodes) or its own small-row and fp32 tensor-core kernels; the gate could go into the A loads of the latter two only.

Unreleased (#505): the packed-weight kernel of the CPU linear layers (`linear_kernel.hpp`) takes blocks of 96 rows instead of 24 when a call's packed weights exceed 1 MiB, so that weights larger than L2 are read from L3 once per 96 rows. That is the attention edge MLP's 256 x 1280 output layer and its transpose in the backward pass (2.6 MB in fp64, 1.3 MB in fp32); calls with less than 1 MiB of packed weights keep 24 rows (whether every linear layer of a MACE model stays below it was not checked: the limit counts all paths into an output block; the NonLinear model's linear layers ran within the noise, 26.1/20.7 against 26.0/21.2 ms forward/backward at 320 atoms on one thread, on a noisy node). Only the order in which the register tiles are visited changes, so results are the same bits (the native kernel test now covers weights above the limit and every row split). Single core, Ice Lake, fp64 `v4`: 1760 x 256 x 1280 63 -> 71 GFLOP/s and 1760 x 1280 x 256 65 -> 75 (OpenBLAS 70-71); fp32 135 -> 144 and 146 -> 153. Synthetic att128 model, SrTiO3, fp64, one thread, 5-7 interleaved rounds (job 62871757): 40 atoms 109.0 -> 104.0 ms, 320 atoms 857 -> 836 ms, now level with `TM_ATT_GEMM=0` (104.5, 843 ms), which the kernel trailed by 3-6% since #348; fp32 40 atoms 53.7 -> 52.5 ms (spread 8%). Not changed: the baseline module keeps OpenBLAS in fixed row splits (TM_LIN_FIXED, TM_ATT_GEMM=blas), which cost 4.5-5.2% at 40 atoms on one thread there (job 62869455; within the spread on 16 threads); its own kernel cannot replace them on this hardware (no FMA in that build: 7.9 GFLOP/s against 70 GFLOP/s of OpenBLAS's AVX-512 kernels on this node).

Unreleased (#516): `turbomace.training.TrainableProgram` no longer trains the density blocks' constant normalisation `a = b = 1` by default, which goes beyond mace-torch's model: they are not parameters and `to_program()` writes them back unchanged. The new option `train_density_norm=True` makes them parameters. The non-linear blocks' `a`, `b` (mace-torch's `beta`, `alpha`) stay trainable; the two kinds of `node_div` op are told apart from the program (a non-linear block's output feeds the residual `add`).

Unreleased (#505): the CPU convolution's tiled forward kernel (`TM_CONV_TILE`, #316) is faster in the v4 module's fp64 and is now the default of the x86-64 base module in fp64 too, with the same bits as before. (1) In the v4 module (AVX-512) it runs on 64-byte vectors in fp64 (`TM_CONV_TILE_ZMM`, default 1 in fp64, 0 in fp32; an op whose channel count is not a multiple of 16 keeps 32-byte vectors): MACE-OMAT-0 medium, SrTiO3, Ice Lake 8360Y, five interleaved rounds on a shared node: 40, 135 and 320 atoms 2.6-5.7% faster per call than `TM_CONV_TILE_ZMM=0` at 1 and 16 threads (job 62875420; small cells, where the v4 module spends much of its time at the lower AVX-512 clock, included), 1080 atoms 2.6-3.0% (job 62870593, measured with a removed trial switch toggled as well, itself within +-0.5%); identical energies. fp32: 0.7-1.8% faster at 16 threads but 0.4-0.6% slower at one, so off; one 64-byte vector per chunk was no faster than two. (2) The x86-64 base module converts the packed fp64 spline rows with SSE2 `cvtps2pd` instead of `__builtin_convertvector`, which makes the tiled kernel 1.0-2.6% faster per call than the per-edge kernel in fp64 (it was 6-7% slower), so it is now the base module's fp64 default. Both are bit-identical to `TM_CONV_TILE=0` (`test_cpu_conv_tile_bit_identical`: base, v3 and v4 modules, both precisions, 1/4/16 threads, halo and periodic lists, a new 32-channel case, `TM_CONV_TILE_ZMM=0/1`). Measured and not kept (patches in the issue's notes): a scalar tail in the tiled kernel for channel counts that are not a multiple of its chunk (#316; 98 and 100 channels 1-4% faster per call in fp64 and 4-7% in fp32, but with weights in rows (attention, exact radial, `TM_CONV_SKIP=0`) and with the unpacked fp64 table its results differed from the per-edge kernel at rounding level in the v3 and v4 modules, cause not found), receiver blocks of up to 16 pairs in the v4 module (#287; 0 to +0.7% slower), one transposed reduction for all horizontal sums of a receiver block (#287; bit-identical, within -0.6 to +0.5%), 64-byte vectors in the sender kernel of the backward (3-7% slower). The conv backward is 55-59% of a MACE-OMAT-0 medium call at 1080 atoms on 16 threads (fp64 and fp32); its tiled version (#316) was not started. Channel counts that are not a multiple of 8 (#292), measured: 100 and 98 channels take 22-26% (fp64) and 39-40% (fp32) longer per call than 96 channels (synthetic MACE-OMAT-0-shaped models, 1080 atoms, 16 threads, job 62868784), of which the run-time channel count accounts for 0% and 3.4% (96 channels with `TM_CONV_CC=0`, job 62871647); in per-op profiles the symmetric contraction about doubles (forward and backward) and the conv forward takes the per-edge kernel.

Unreleased (#507): the CUDA host now builds its spline tables incrementally as the CPU does (#295): a call that brings a new element reuses the host rows of the element pairs the engine already has (`prepare_tables` with the incremental flag; the host table stays on the host after the upload), and only the new pairs and the few segments whose grid could change are searched and filled; the whole table is still laid out for the device and uploaded again. A100 80 GB (job 62871016), MACE-OMAT-0 medium, a 7-element engine given a structure with Li, 2 fresh processes each: that call 3.22-3.27 -> 1.37-1.39 s in fp64 and 3.01-3.07 -> 1.19-1.20 s in fp32 against `TM_TABLE_INCR=0` (the behaviour before); the host peak of the call is unchanged (6.9 GB fp64, 5.5 GB fp32: the device layout's host copy dominates it). Tables and results are bit-identical to the full rebuild (`tests/backends/cuda/test_cuda_table_incremental.py`: `TABLE_HASH` and energies, forces, stresses over a growing element set, fp64 and fp32). HIP compiles the same source (`cuda_radial.cu` through the transpiler) and gets the same change, not run (no AMD GPU here); Metal keeps the shared grid, where the flag has no effect, and is unchanged. Not done: reusing the knots of level n at level 2n in the interval search, measured as a bound (counted exactly from the grids a cold build chose, job 62870467): 12% of the search's MLP rows could be reused bit for bit (left knots and midpoints), at most 55 ms of the 448 ms search on SrTiO3 (40 atoms, first call about 0.6 s) and 0.48 s of 3.97 s with 10 elements, while the level-synchronous search would have to keep those rows of every active (segment, pair) between levels (about 3.7 MB each for 1794 columns, GBs in all) or go back to the per-segment walk (`TM_TABLE_LEVEL=0`, 0-9% slower).

Unreleased (#507): adding an element to a prepared CPU engine no longer holds the old and the new spline tables together. The build that reuses the tables of the pairs it has (#295) now copies the kept segments in the order of the old rows, about 64 MB at a time, and after each group returns the whole pages of old rows it no longer needs to the system (`madvise(MADV_DONTNEED)`, Linux, old tables of at least 64 MB), so the peak of the call is about the larger table plus one group instead of the sum. MACE-OMAT-0 medium, Ice Lake 8360Y (shared node, 16 threads, 3 fresh processes each, job 62869707), a 7-element engine (Sr, Ti, O, Ca, Zr, Fe, Mn) given a structure with Li: peak resident memory of that call fp64 5.72-5.74 GB on main -> 4.06-4.10 GB with the packed fill of #505 alone -> 2.99-3.01 GB (the resident memory after the call is 2.92-2.95 GB); fp32 2.97-3.00 -> 2.28-2.29 GB; with Hf (all its pairs share existing tables) fp64 5.14-5.16 -> 2.50 GB and 264-286 -> 197-207 ms. Time, on a loaded shared node (jobs 62874110, 62878574, 62878805; the segments are copied in 1 MB pieces so that all threads copy): the copy phase of that call is 10-60 ms longer than on main, e.g. the fp32 call 720-779 ms on main against 747-807 ms, fp64 with `TM_SPLINE_PACK=0` 803-837 against 781-890 ms; a variant that copies whole segments in one parallel loop without the release measured the same, so this was not traced to the grouping. In the default fp64 path the packed fill of #505 more than makes up for it (967-1033 -> 841-877 ms). `TM_TABLE_RELEASE=0` keeps the old rows resident until the copy ends (the copy itself still runs in groups), for A/B. The tables are the same bytes: `TABLE_HASH` of the 7-element and the 8-element builds equal main's for fp64 (packed, and double with `TM_SPLINE_PACK=0`) and fp32, with the release, with `TM_TABLE_RELEASE=0` and with `TM_TABLE_INCR=0` (job 62874110); the synthetic tables of `tests/backends/cpu/test_cpu_table_incremental.py` are under 64 MB, so the suite checks the grouped copy but not the release itself.

Unreleased (#505): the fp64 CPU spline-table build writes the packed rows (#294: double A, B, float C, D) during its fill instead of filling the double table and copying it afterwards, and a build for a larger element set copies the packed rows it keeps instead of unpacking the whole table into a double table first. The double table is no longer held at any point of a build, which removes the peak of #294. MACE-OMAT-0 medium, Ice Lake 8360Y (shared node, 16 threads, 3 fresh processes each, A/B against a build of main in one job, 62869707): first call on 1080 atoms of SrTiO3, peak resident memory 1293-1319 -> 950-979 MB (now the resident memory after the call), 621-647 -> 598-617 ms; first call with 10 elements 8.42-8.43 -> 4.17 GB, 4.45-4.57 -> 4.32-4.40 s; with 7 elements 4.50-4.52 -> 2.41-2.44 GB; adding Li to the 7-element engine 5.72-5.74 -> 4.06-4.10 GB (this change alone; returning the old rows page by page, #507, lowers it further), 950-994 -> 875-886 ms. The values are the same: the rows, `spline_error`, energies, forces and stresses are bit-identical to the old path, which `TM_TABLE_PACK_FILL=0` keeps for A/B (`TABLE_HASH` hashes the rows as the double table holds them; `test_packed_fill_bit_identical` in `tests/backends/cpu/test_cpu_table_incremental.py` over a growing element set, and a check in `tests/native/spline_accuracy_test.cpp`). fp32 and the GPU hosts' tables are unchanged. One behaviour change: an incremental build that has to rebuild everything because a segment is capped at 4096 intervals now asks for float C, D as the full build does (before, it built the double table without the packed-table notice). Not done from the same list: C, D in half precision for fp32 tables, measured and not kept (with the grid of the float table the stored-table error is 9.3e-5 against `spline_tol` 1e-7 and forces move by up to 1e-4 eV/A against the exact radial MLP, 3e-6 eV/A with float C, D; and a grid search that includes the half rounding does not reach the tolerance at all: every segment of SrTiO3's six tables runs into the 4096-interval cap, 80 GB of tables), and the knot-storage variant, which needs new row readers in the conv kernels (not attempted).

Unreleased (#505, open part of #298): the MD and relaxation drivers keep a large CPU engine's workspace across a neighbour-list rebuild when the next list fits beside it, as they already did on CUDA (W2), and an arena that a rebuilt graph outgrows is reallocated with 1/32 headroom. From 2^20 atoms the drivers released the workspace before every rebuild, and the next call then faulted the whole arena in again: MACE-OMAT-0 medium on SrTiO3, 72 threads over both sockets of an exclusive Ice Lake 8360Y node (job 62872163), the call after a release took +27 ms (fp32) and +36 ms (fp64) at 10985 atoms and +212 ms and +275 ms at 98415 atoms on the same graph, 13-21% of a call, about 25-40 ms per GB of arena (5.5 and 10.9 GB at 98415 atoms), so an estimated 2-3 s per rebuild at 1M atoms (55-111 GB of arena; not run, the job's memory was smaller); the release itself took 2-25 ms. On rebuilt graphs (98415 atoms fp32, 16 threads of a GPU node, new rattle per rebuild, job 62872779) the first call on a new graph took 95-100 ms more than the next with the workspace kept, and 313-483 ms more after a release, or when the kept arena had to grow for a few more edges (373 ms; 1 of 3 kept rebuilds there), hence the headroom (it costs at most 3% more arena, and only after such a growth; a first allocation and one after `release_workspace` stay exact). The workspace is now released only when 160 bytes per edge (the CPU search's measured peak, 145.5 bytes per edge, estimated from the engine's last graph) plus 1 GiB exceed the free host memory, read as `MemAvailable` capped by the free part of every memory-limited cgroup of the process (in a Slurm job its `--mem`; checked there), or when that cannot be read (not Linux); `TM_NL_RELEASE=1` always releases, as before. HIP models release as before. The headroom and the kept workspace do not change results (bit for bit in the test). Tests: `test_cpu_rebuild_keeps_the_workspace_when_the_list_fits`, `test_cpu_arena_regrows_with_headroom` in `tests/backends/cpu/test_cpu_plan.py`. Not timed: the headroom itself on rebuilt graphs (follows from the two measurements), a full MD run, 1M atoms.

Unreleased (#505, follow-up of #303): subnormal weights are set to zero by every engine and by the exporter, as the CPU engine did since #281. The CUDA engine (and the HIP engine, generated from its sources) and the Metal engine now set each real-valued op parameter whose magnitude is below the smallest normal number of their precision to zero when the ops are built (Metal in fp32; its polar ops, which run on a host fp64 engine, in fp64), and `TM_FLUSH_SUBNORMAL=0` keeps them with the same one notice as on the CPU; the flush and notice code is now shared (`turbomace/subnormal.hpp`). `export_model` sets float64-subnormal weight tensors and float attributes to zero, so new `.tmace` files hold none (MACE-MPA-0 medium: 3217 values); `TM_FLUSH_SUBNORMAL=0` set while exporting keeps them. For the engines this changes nothing (each flushes on load); files exported before are read as before. CUDA (A100, job 62872779): MACE-MPA-0 medium on SrTiO3 at 1080 and 10985 atoms, fp64 and fp32, flushed against kept (`TM_FLUSH_SUBNORMAL=0`, one notice with 3217 and 513 values): the same energy, forces and virial bit for bit, run to run as well, and the same call time within 0.5% (fp64 5.10 and 45.0 ms, fp32 3.10 and 23.1 ms), so on the GPU the flush buys consistency between backends, not speed. HIP and Metal are not tested (no such hardware here; the HIP change is the transpiled CUDA one, the Metal change is the same call). Tests: `tests/backends/test_fallback_warnings.py` (`test_cuda_subnormal_weights_notice_and_flush`, `test_metal_subnormal_weights_notice_and_flush`, `test_export_sets_float64_subnormal_values_to_zero`; the CPU test unchanged).

Unreleased (#507): on CUDA the spline tables are now built on the GPU by default (`cuda_table_device.cuh`, added opt-in as `TM_TABLE_DEVICE=1` in #572). `TM_TABLE_DEVICE=0` gives the host build (`RadialOp::prepare_tables`, with the incremental reuse of #295/#575) and is the A/B and fallback switch (documented in `docs/reference/configuration.md`); an out-of-memory error in the device build's scratch still falls back to the host build. The device build is CUDA only (cuBLAS and device kernels): the generated HIP sources drop it (`build_tools/hip_transpile.py`, which `test_generated_sources_reference_no_missing_definition` had flagged since #572), so HIP and the CPU always build on the host. The results differ from the host-built tables at rounding level, not bit for bit: the same interval counts and stored-table error on MACE-OMAT-0, fp64 forces within about 1.5e-11 eV/A and fp32 within about 5e-6 eV/A (the MLP's sums run in another order and the device's exp/sin/tanh round differently), and a segment whose sampled error lies within that rounding of `spline_tol` can take another interval count. The first call drops by 0.5 s at 40 atoms and by 2.6 s with eight elements (see #572 for the figures). Tests that are about the host build (`test_cuda_table_incremental.py`) set `TM_TABLE_DEVICE=0`; `test_cuda_table_device.py` compares the two builds within tolerance.

Unreleased (#490): an engine failure in the middle of a call no longer needs a model reload unless the CUDA context itself is lost. Before, any CUDA runtime or cuBLAS error other than out of memory, and a host `std::bad_alloc`, left the CUDA engine refusing every later call (`CUDA engine is unusable after an allocation or runtime failure; reload the model`), and an out-of-memory error in `prepare()` (`load(..., elements=)`) did the same (as did any CUDA error in `check_geometry()`). Now every such failure is rolled back as an out-of-memory error was already (graph, graph version, prepared tables, captured CUDA graph and memory plan dropped, grown buffers kept), so the next call rebuilds them and gives a fresh engine's results bit for bit. Only a sticky error (an illegal address, a failed launch, a device-side assert, an uncorrectable ECC error, ...), or a context that still fails after the rollback, makes the engine unusable, and the error now says a new process is needed (reloading in the same process cannot help). The classification runs on the failure path only: a successful call does no extra work. A failed `set_halo` now leaves no halo and the next evaluation raises until `set_halo` succeeds or `clear_halo` is called (it could leave the old offsets with new or freed index buffers), and a failed `set_cell_list` leaves no cell list instead of a half-replaced one. CPU engine: a graph rebuild that fails part way (`std::bad_alloc` after the arrays started changing) or a `prepare_graph` that fails at its image indices now drops the cached graph; a later call under the previous version could reuse a half-rebuilt graph, and an engine-owned graph without its image indices could be read. Rejected inputs keep the previous graph as before. The HIP engine, generated from the CUDA sources, gets the same classification (not run on AMD hardware). Tests inject the failures with LD_PRELOAD libraries (cudaMalloc, cudaGraphLaunch, nvrtcCompileProgram, malloc), plus a real illegal-address fault (opt-in: `TM_TEST_GPU_FAULT=1`); no test hook in the engines.

Unreleased (#507): CUDA spline tables can be built on the GPU, `TM_TABLE_DEVICE=1` (opt-in; the host build stays the default). The host build (`RadialOp::prepare_tables`) evaluates the radial MLP with OpenBLAS in OpenMP tasks for the column scale, the interval search and the fill, and the engine then interleaves the rows and uploads them; on MACE-OMAT-0 medium (three elements, 8478 intervals x 1794 columns) that is about 0.55 s of a 0.67 s warm first call. The device build (`cpp/src/cuda/cuda_table_device.cuh`) runs the same algorithm with every evaluation of a search level, of the fill and of the test points as one batch of rows on cuBLAS DGEMMs and float64 kernels, the search errors, the coefficients and the stored-table error on the device, and the coefficients written straight into the device layout; the host keeps the decisions (powers of two, the 5/8-3/4-7/8 steps, the 4096 cap, column scale, budget, notices). First call on an A100-SXM4-80GB with 16 Ice Lake cores (SrTiO3, `compute` with forces and stress, fresh process, load not included, median of 3, job 62869992), host -> device tables: warm kernel cache fp32 40 atoms 0.674 -> 0.170 s, 40,000 atoms 0.808 -> 0.321 s, fp64 0.694 -> 0.117 s and 0.914 -> 0.364 s; cold cache fp32 1.80 -> 1.62 s and 1.98 -> 1.69 s, fp64 2.22 -> 1.86 s and 2.30 -> 1.84 s (the cold call is then bound by the longest NVRTC program). The table build itself: 0.56 s (search 0.43 s, fill 0.10 s, colmax 0.03 s, then 0.03-0.07 s of device layout and upload) -> 0.066 s; with eight elements (35 tables, 48,675 intervals; Sr Ti O Ba Ca Zr Pb F at random on the 40-atom cell) 2.6 s + 0.19-0.35 s upload -> 0.24 s, warm first call fp32 2.92 -> 0.31 s and fp64 3.02 -> 0.27 s (job 62873966). With `load(..., elements=)` the gain moves into `load` (fp32 2.65 -> 2.16 s, fp64 3.09 -> 2.16 s warm). Not bit-identical: the MLP's sums run in another order and the device's exp/sin/tanh round differently from glibc's, so table values differ from the host build at rounding level (OMAT-0, three and eight elements: the same interval counts and stored-table error as the host build; fp64 forces within 1.5e-11 eV/A and energies within 6e-12 eV of the host-table results at 40-2560 atoms, fp32 forces within 6e-6 eV/A, the fp32 rounding level; the test models of the table tests agree within 6e-11 relative in fp64 and 3e-9 in fp32, against test bounds of 1e-6 and 1e-5 that allow a changed interval count); a segment whose sampled error lies within that rounding of `spline_tol` can choose another interval count. Not supported by the device build: the incremental reuse of an earlier build (#295). An out-of-memory error in its scratch (about 512 MB) falls back to the host build (not exercised by a test). With `TM_TABLE_DEVICE=1`, `test_cuda.py`, `test_cuda_tiling.py` and `test_cuda_prepare_at_load.py` pass (58). Tests: `tests/backends/cuda/test_cuda_table_device.py` (nine radial variants in both precisions within 1e-6 / 1e-5 of the host tables and the same stored-table error to 1.5x; preparation at load and after an added element; the budget fallback bit for bit).

Unreleased (#507): a CUDA first call generates and hashes its NVRTC sources once: the symmetric-contraction parts (with the multi-node set) and the conv programs that `prefetch_jit` queues are kept for the op's own build, and their cache keys are passed down instead of hashed again (each program was hashed up to three times). Same sources, keys, cubins and results (bit-identical; `tests/backends/cuda/test_cuda_kernel_cache.py`). Warm first call from 8192 nodes, MACE-OMAT-0 medium fp32 40,000 atoms: 0.806 -> 0.785 s median (6 fresh processes each, alternated; ranges 0.78-0.84 and 0.78-0.82; the comparison arm regenerated the sources as main did, in the same build); 40 atoms unchanged (0.659 / 0.660 s).

Unreleased (#491): CUDA test for more than 2^31 flat node-feature elements (the open item of the list). `test_compute_beyond_int32_feature_elements` (slow, 80 GB GPU) computes a rattled 64-atom diamond cell replicated 41^3 times (4.41M atoms, 1.8e7 edges with a 2 A cutoff) with a 64x0e+64x1o, l <= 3 model, so the linear outputs hold 2.26e9 elements (asserted from `memory_report`), and every replica atom matches the small cell's energy, force and stress: fp32 spline and exact radial (force/energy errors 4e-7 and 1e-6), fp64 spline (2e-13, 8e-15), each 3-8 s on an A100 80 GB. The earlier slow tests (#112) pass 2^31 edges but their node arrays hold only about 1e8 elements. No kernel or host code needed a change: results are unchanged. No new code paths, no new `TM_*` switch.

Unreleased (#512): the CPU ATM dispersion term (D3 and D4 host contexts, vector kernels and the scalar loop) keeps its per-thread scatter buffers in the context, in grow-only vectors that are emptied and refilled on every call, instead of allocating them per call (after the anchor plan of #566). Results are bit-identical: every output array of 72 configurations (`TM_ISA` base, v3 and auto, 1 and 16 threads, D3 and D4, the #512 kernel, the #317 kernel and the scalar loop, 40 and 6 atoms; a call sequence that alternates with and without gradients and atomic energies and moves the atoms) equals that of main 43247949. The time per call did not change measurably (SrTiO3 with 5 and 40 atoms, 1 and 16 threads, default and 9 bohr three-body cutoff, A/B against the build of main in alternating processes on a shared Ice Lake node, job 62868855: new/old 0.98-1.01 on one thread and at 40 atoms, one 16-thread 5-atom case 0.83 within a shared node's spread): the allocation is microseconds against 0.4 ms and more per call. Test: `test_atm_scatter_buffers_kept_by_the_context_give_the_bits_of_a_fresh_one` in `tests/dispersion/test_dispersion_cpu_paths.py`.

Unreleased (#516): a training path. `turbomace.training.TrainableProgram(program)` is a `torch.nn.Module` that evaluates a program with plain torch operations (the reference executor, which gains an optional `tensors=` override) and holds its weights as `nn.Parameter`s, so the energy is differentiable to any order in positions, shifts and weights: `create_graph=True`, Hessians, force-matching and energy losses work. `energy_forces(...)` returns forces that keep their graph; `to_program()` writes the trained weights back into a `Program` for `load()` and the fast engines. Trained: every weight tensor of the ops (element embedding, radial MLPs with biases, LayerNorm and pair inputs, linear and per-element linear maps, symmetric contraction weights, attention edge MLP, readouts) and the density normalisation `a`, `b` of `node_div` (mace-torch's `beta`, `alpha` of the non-linear blocks; also the density blocks' constants 1, which mace-torch does not train: freeze them to stay within its model); fixed: coupling coefficients, other op attributes (scale, shift, basis frequencies, ZBL), joint-embedding weights, and `e0` unless `train_e0=True`. The parameters are the exporter's reparametrisation of the mace-torch weights (normalisation folded in), so optimiser settings do not carry over one to one. CPU and float64 only; polar programs raise `NotImplementedError`, a model with dispersion `ValueError`. It is slow: a training step on 64 atoms (16 threads, Ice Lake) takes 0.28 s at 16 channels and 1.6 s at 128 channels, about 1.2x mace-torch's step and 250x the spline engine's energy and forces, and at 128 channels raises the peak memory by 5.8 GB over the loaded state, against 2.5 GB for mace-torch's step (`docs/guide/training.md`). `torch_op.energy` and the engines are unchanged (no numerical code touched; `create_graph=True` there still raises `RuntimeError`, whose message now names the training path, and a test checks the op never reaches the reference executor). Tests: `tests/interfaces/test_training.py`: energies and forces equal the exact-radial engine's (1e-10 eV/atom, 1e-9 eV/A) for plain, non-linear, joint-embedding and mixed-head programs, and again after an Adam step on the weights written back by `to_program()`, and strain derivatives through differentiable positions and shifts equal the engine's `dE_dstrain`; for every architecture variant, moving all mace-torch parameters moves only program tensors and attributes that are parameters (apart from the joint embedding's); energy- and force-loss weight gradients agree with mace-torch's autograd to 1e-7 relative along random directions of the mace parameters (mapped through the exporter by central differences) and position Hessian-vector products to 1e-9, for the residual, non-linear and attention blocks; second derivatives in positions and weights against central differences for nine more architectures (ZBL/Agnesi, density, attention, soft transform, Chebyshev and Gaussian bases, correlation 4, l = 2 features, several heads). Capability matrix: a "Training path" row; the second-derivative row now names `torch_op.energy`.

Unreleased (#490): a structure periodic in some directions only (a slab, a wire) no longer needs a fully invertible cell. ASE's `Atoms(pbc=[1, 1, 0], cell=[a, b, 0])`, a c vector lying in the slab's plane, or a wire with zero cross-section vectors raised `neighbour list: singular cell` in `compute()`, the ASE calculator, relaxations and the CUDA/Metal searches' host preparation, and failed at step 0 in `MD.run`. When such a cell is singular, the searches now invert a frame in which every non-periodic vector is replaced by a unit vector orthogonal to the periodic ones (the dispersion lattice's completion); no image is taken along those directions, so the edges, energies, forces and MD trajectories equal those of the same structure with a proper vacuum vector (bit for bit when that vector is the frame's; to rounding, in another edge order, otherwise). Invertible cells are used as before: lists, energies, forces and MD trajectories of bulk, molecule, slab and wire inputs are bit-identical to main (76 arrays, CPU, fp64 and fp32). A singular cell periodic in all three directions still raises, and dependent periodic vectors raise `singular cell (the periodic cell vectors are linearly dependent)`. The stress keeps its convention: zero from `compute()`, not available from ASE, NaN pressure in MD logs, for any structure not periodic in all three directions. The ASE skin list is reused while such a cell is unchanged. Paths that sum images along all three cell vectors still need a non-zero volume and now say so: D4's charge model raises `... needs a cell of non-zero volume` (it raised `the EEQ charge equations are singular`), and polar models keep `polar: system N has a singular cell`; in a batched `md()` run only the structures with such a cell fail, with a warning, as when the search refused them on main (#493). D3 gives the result of any vacuum vector. torch-sim's default neighbour list (CPU, Metal) returned wrong pairs for such cells (a 4.5% energy error on a test slab), so `TorchSimModel` raises `ValueError` for them with that list; TurboMACE's searches take them. The CUDA and Metal kernels need no change (their non-periodic frame rows only multiply zero shifts) but are untested on a GPU. Tests: `tests/interfaces/test_neighbors.py`, `test_nl_input_contract.py`, `test_ase.py`, `test_torchsim.py`, `tests/md/test_md.py`, `tests/dispersion/test_dispersion_partial_pbc.py`, `tests/backends/cuda/test_cuda_neighbors.py` (GPU, not run).

Unreleased (#511): `pair_style turbomace` with polar models after #429 (#448), checked by reading the plugin: each step passes LAMMPS's box as the one system's cell (triclinic boxes too; the CUDA test uses an orthorhombic one), the `charge` and `spin` keywords as its total charge and spin multiplicity, and all-reduces the long-range sums over the ranks (CUDA engine). Not available: an external field (no keyword; the pair style passes zero), the CPU and Metal engines, `turbomace/kk`, open and slab boxes and per-atom virials; all raise a LAMMPS error. The CPU plugin's refusals (a polar model with `device cpu`, `charge`/`spin` with a model that is not polar, a spin multiplicity below 1) are now tested without a GPU (`test_lammps_polar_keywords_on_the_cpu`; the module is marked `cuda`, so select it with `-k` and set the `TM_LAMMPS_*` variables). Docs: the polar guide no longer says polar models are not in the pair style, the error table lists these cases, and the pair style's usage comment lists `charge` and `spin`.

Unreleased (#511): polar models exported with `pbc_handling="mixed_periodic"` or `"molecule_in_box"` now evaluate an open structure (no periodic flag) as a molecule in a box, as mace-torch does, instead of raising `ValueError`: a k-space sum in mace-torch's box around the atoms (their extent along x, y and z plus `2 r_max + 1`; the given cell is not used, as in mace-torch's calculator) plus graph_longrange's corrections of the total charge (cubic Madelung constant), dipole and isotropic quadrupole in the energy and in the field features. The exporter now takes `molecule_in_box`, which refuses a structure with a periodic direction (`ValueError`, as mace-torch's calculator). Forces are fixed-box derivatives, as mace-torch's; the strain derivative strains the box. CPU engine only (and Metal, which runs the CPU's polar ops, not verified); CUDA raises `ValueError`, and the reference executor raises too. Other handlings and periodic structures take no changed arithmetic (bit-identical by construction; not measured separately). Tests: `tests/parity/test_polar.py` (energies, forces, mace-torch's virials, charges and dipoles against mace-torch for three configurations in both precisions, finite differences, batches, the periodic twin in the same box).

Unreleased (#512): the CPU three-body (ATM) dispersion kernel is 1.17-1.25x faster on one core and 1.18-1.6x on 16 cores (SrTiO3, D3 + ATM and D4 + ATM at 40-2560 atoms; D4 + ATM at 2560 atoms on 16 cores 1.04x within a wide spread; A/B in one process on a shared Ice Lake node, job 62804156, table in `docs/guide/dispersion.md`; against a build of main 1-2% less, e.g. 320 atoms D3 + ATM 1.16x on one core and 1.22x on 16). It evaluates the same triangles with the same formulas and sums them in the same order; the work is rescheduled: the cube root of the damping and the energy/gradient pass run as two shorter passes each (a triangle's chain of dependent operations limited the overlap of consecutive vectors), each atom's gradient and dE/dCN share one per-thread record updated with one vector add, a C6 table of at least 32 MiB is prefetched, and the anchors go to the threads by cost instead of round-robin (the first atoms own far more triangles; 40 atoms on 16 threads 1.5x). The context keeps that assignment in grow-only buffers, so an evaluation allocates nothing for it after the first; it is reassigned only when the thread count or an anchor's cost (its upper sites within the ATM cutoff, counted on every call) changes, which in MD is nearly every step, and takes no measurable time either way. One gather-and-passes loop was slower (0.76x) and is not used. Results: on one thread energies, virials and atomic energies keep their bits; forces keep them in builds without hardware FMA and differ by at most about 2e-15 of the largest force otherwise, because the new kernel adds the products of its force sums unfused where the compiler had fused one into the #317 kernel. Several threads assign the anchors differently: rounding-level changes (forces up to about 3e-14 of the largest), energies unchanged. `TM_ATM_SIMD=1` keeps the #317 kernel for A/B (bit-identical to before); `HostDispersionContext.info["atm_kernel"]` reports 0 (scalar loop), 1 or 2. Large D4 without ATM was measured only: with the default `ewald="upstream"` about 90% of an EEQ matrix entry is its real-space lattice sum (15-52 images with two error functions each at 320-8640 atoms), so a real-space truncated kernel would need a larger Ewald parameter and, per matrix-vector product, a reciprocal sum over some 10^4-10^5 vectors (estimated) unless the reciprocal part moves to a mesh; not implemented. Test: `test_atm_kernel_512_against_317_kernel` in `tests/dispersion/test_dispersion_cpu_paths.py`.

Unreleased (#507): `TurboMACE.compute(atoms, skin=0.5)` reuses the neighbour list across calls on one structure on a CPU model (opt-in; the default `skin=0` builds a fresh list per call as before). The model keeps the last call's list, built out to `r_max + skin`, and reuses it while no pair can have entered the cutoff. This is the ASE calculator's `SkinGraphBuilder` and rule: the same atomic numbers and periodic flags, and `2u + eps (r_max + skin) < skin`. A reused call skips the list and the engine's graph preparation. MACE-MP-0 small, skin 0.5, positions moved by 0.01 A per call (Ice Lake, 16 threads): 2-40 atoms 4-12% of a call in fp64 and 14-20% in fp32; 216-4096 atoms 1-4% (fp64) and 2-8% (fp32); 0.5-9% at one thread. Results agree with fresh lists to rounding, not bit for bit (the reused list's edges can come in another order). A 2-atom cell differed by 3.6e-15 eV (fp64) and 7.7e-7 eV (fp32); the six larger cells measured gave the same bits. It is not the default for that reason. Alternating unrelated structures rebuilds the wider list every call (slower than `skin=0`). Batches and GPU models raise; there the ASE calculator and `TorchSimModel` keep skin lists. Tests: `tests/interfaces/test_skin_neighbors.py` (reuse, a rebuild on each of a move beyond the skin, a large strain, changed numbers and changed periodic flags, every call against a fresh list, `skin=0` unchanged).

Unreleased (#507): the CPU neighbour list of small cells is cheaper; the edges, their order and the errors are unchanged. When the setup runs serially (systems small enough that their image points and search are not threaded, and every system under 256 atoms in a `neighbor_list_batch` call), the in-box image points now go into one vector, not one per periodic image. The search writes one buffer, not one per atom, and a point outside the search box costs no division. Measured per phase at one thread (each change alone, against main): in the 8-atom cell (125 images) the per-image vectors cost 3.8 of the 13.3 us spent generating image points, the divisions 1.1 us, and the per-atom search buffers 0.9 of the 10.8 us search; the rest of the point generation is the arithmetic for its 1000 points. At 32-40 atoms the single search buffer saves the most (all three together: sheared 32 atoms, search 53.6 -> 43.6 us; 40-atom slab, 68 -> 51 us). Ice Lake (icelake-shared), Si diamond, cutoff 6 A, the same at 1 and 16 threads: 2 atoms 11.0 -> 7.0 us, 8 atoms 27.8 -> 20.8 us, 32 atoms (sheared) 73 -> 55 us, a 40-atom slab 80 -> 57 us, 64 x 8-atom batch 2.35 -> 1.75 ms at one thread (0.22 -> 0.18 ms at 16). With MACE-MP-0 small, that is 0.7-1.5% of an energy+forces call at 16 threads in fp64 and 0.9-2.9% in fp32 (0.1-0.9% at one thread). Measured before choosing this: the serial counting sort of the in-box points is at most 0.3% of a call and a parallel version was not faster, and finding each pair once could save at most about 2% (fp32, 16 threads) before the cost of merging the mirrored edges back into order; neither was done. Test: random cubic, sheared, thin and partially periodic small cells, alone and batched, against `TM_NL_PAR=0` (`tests/interfaces/test_neighbors_order.py`, at 1 and 16 threads), with the recorded digests unchanged.

Unreleased (#505): two leftovers of the closed CPU work. (1) A CPU model's `num_threads` now also sets the OpenMP count of the host neighbour search (`compute`, the ASE calculator, the MD and relaxation drivers' graph builds) and of the host D3/D4 dispersion, as it did for the engine calls only (#314); a new `turbomace._core.OmpThreads(n)` context manager sets and restores the calling thread's count, and `num_threads=0` (default) and non-CPU models add nothing. The neighbour list is the same bits at every thread count (tested at 1, 2, 3 and 7 threads, 512 atoms); the dispersion is not: its ATM term and EEQ gradient add per-thread partial sums in thread order, so a model set to `n` threads gives the same bits as a process with `OMP_NUM_THREADS=n` and agrees with other counts to rounding (tests pin both). The PIMD driver's centroid search, the `relax` preconditioner's searches (`StepContext.model`), and `md`'s close-contact check use the model's count too; only `electrostatics`, which has no TurboMACE model, follows `OMP_NUM_THREADS`. (2) `TurboMACECalculator.check_state` returns the same changed-property list as ASE's `compare_atoms` (also with `ignored_changes` and `tol`; `cell` and `pbc` first, then the arrays in `all_changes` order, where ASE's order follows a set) at 14-19 us per call instead of 115-145 us (Ice Lake node, 5-216 atoms, ASE 3.29, repeated 15 times, spread under 1 us): identical arrays and finite differences skip `np.allclose`, NaN and infinity defer to it. `TM_ASE_CHECK=0` calls ASE's check (A/B). Tests: `tests/backends/cpu/test_cpu_blas_threads.py`, `tests/interfaces/test_ase.py`.

Unreleased (#490): a thin cell, one with a periodic direction thinner than the cutoff (more than one image on each side), is admitted by the CPU neighbour search and the CPU dispersion terms only up to 2^28 image points (images times atoms), not 2^31 - 1: nearly every point of such a cell is kept, so a search at the old limit could take 86 GB (earlier path) to about 150 GB (default path) before it failed; at 2^28 it is about 11 and 19 GB. Other cells keep 2^31 - 1 (their 27 images per atom are mostly discarded), so bulk structures of up to 79.5 million atoms are searched as before; their refusal now reads `the structure has too many atoms for one search`. `TM_NL_MAX_POINTS` raises either limit, and `_core.nl_point_limit(thin)` gives them. MD fails a collapsing cell alone at the same limit. Edges are unchanged. Tests: `test_native_thin_cell_limit_is_2_28`, `test_native_point_limit_only_rises`, `test_collapsed_cell_thin_point_limit_fails_alone`.

Unreleased (#490): the CPU neighbour search admits its periodic-image enumeration before it allocates anything. A thin or skewed cell with a large cutoff gives every atom in every image within the cutoff as a candidate point; the image count is now counted in 64-bit integers (the per-direction `2 nrep + 1` was an int product that could overflow, and the total a size_t product that could wrap) and refused with `RuntimeError: neighbour list: periodic image count exceeds integer range` when it does not fit the search's int32 image index (above 2^31 images the default path truncated that index), and with `... exceeds the enumeration limit: ...` (images, atoms, candidate points, an upper bound in GB) when images times atoms exceeds 2^31 - 1 points per structure. Such cells ran out of memory before (the earlier path reserved 40 bytes per point). The limit guards against counts no machine holds, not a memory budget: a search below it can still need up to 86 GB. `TM_NL_MAX_POINTS=n` raises the limit; `_core.nl_point_limit()` returns it. The GPU searches' host bin table (`_core.nl_table` and its numpy twin, identical) now also refuses more than 2^31 - 1 bin offsets scanned per atom ((2 reach + 1) per direction multiplied; the Metal kernel counted them in int, which could wrap and skip pairs), with the same `... integer range` message. `md()`'s failure diagnosis (#493) checks both limits, so a collapsed NpT cell that crosses one fails its structure alone instead of stopping the run. Overflow checks before allocation elsewhere: the LAMMPS library's CUDA halo buffers (`rows x chunk x element size`, `chunk` unclamped from the C API, could wrap into a small buffer the engine then filled) now raise `std::overflow_error`; the CUDA graph build refuses exactly 2^31 - 1 atoms or edges where a cub scan takes `int(n + 1)` items, and a regenerated tile with 2^31 - 1 or more edges raises before its kernels instead of passing a truncated count to the segmented sort (by estimate none reachable on an 80 GB GPU; compiled, not run on a GPU). Other CUDA narrowings found in the audit are left (see #490). Edge lists of accepted inputs are unchanged bit for bit (the recorded digests in `tests/interfaces/test_neighbors_order.py`). The same admission in three other enumerations, each before anything is allocated: the CPU dispersion's neighbour build refuses more than 2^31 - 1 image sites (images times atoms, the neighbour search's limit and `TM_NL_MAX_POINTS`) with `RuntimeError: the cell is too thin for the dispersion cutoff: ...`, and its brute-force candidate count (sites times atoms) no longer overflows a signed integer (an overflow could pick the brute-force builder for an astronomically long loop); the polar k-vector search (all backends, `polar_common.hpp`) refuses more than 2^31 - 1 integer triplets with `polar: system s needs too many k-vectors: ...` (before, only one direction reaching 2^30 was refused), and the CPU phase-table budget test compares without a product that could overflow (same decisions); `find_symmetry` / `FixSymmetry`'s lattice-rotation search refuses more than 2^26 lattice points with `ValueError: symmetry search: ...`. Accepted inputs take the same code as before. Tests: `tests/interfaces/test_neighbors.py`, `tests/md/test_md_runaway.py`, `tests/dispersion/test_dispersion_cpu.py`, `tests/native/polar_params_test.cpp`, `tests/constraints/test_constraints_symmetry.py`.

Unreleased (#517): `FIRE2` now evaluates the forces after the half step back of an uphill iteration and takes the MD step from rest with them, as the MD step of Algorithm 2 of Guénolé et al. (2020) uses the force at the corrected positions (and as the authors' LAMMPS `min_style fire` does). Such an iteration counts two evaluations in `RelaxResult.steps`; the first iteration has nothing to step back and costs one. New argument `FIRE2(reevaluate=...)`: default `True` for FIRE 2.0 and `False` for ABC-FIRE (`abc=True`, as LAMMPS's ABC-FIRE), whose results are therefore unchanged; `FIRE2(reevaluate=False)` reproduces the earlier FIRE 2.0 bit for bit (pinned against a frozen copy of the earlier step). Measured with MACE-OMAT-0 medium on the CPU (340 structures: rattled and strained bulk, vacancies, slabs, molecules; fmax 0.01 and 0.001 eV/Å): uphill iterations are about 4% of the evaluations on bulk and 8-13% on the fixed-cell set; the new default took 2-12% more evaluations on bulk, vacancy and slab structures (about two uphill iterations each, unchanged) and 4-20% fewer on molecules, where the stale-force MD step sent stiff bonds uphill again (half as many uphill iterations); every structure converged with both, to the same minimum (largest difference 4e-5 eV/atom at fmax 0.01). ABC-FIRE with `reevaluate=True` took 2-33% more evaluations on most sets, so it keeps the earlier step. The `fire2_*` cases of `tests/fixtures/ensembles_golden/relax_45.npz` were recorded again (`record_45.py` takes case prefixes now). Tests: `tests/relax/test_relax_cellaware.py` (the step-back protocol, the old step, arguments), `test_refill_matches_one_batch[fire2]`. Not changed: a refill still rebuilds the whole batch's neighbour list. Splicing the kept structures' lists in was measured on the CPU (1024 structures of 1-16 atoms, batches of 32-256, L-BFGS and FIRE 2.0): the search it would skip is 0.5-1.4% of the run, and kept lists built at older positions change energies and forces in the last bits (1e-14 eV), so it is not bit-identical to the rebuild (`relax/driver.py` docstring).

Unreleased (#516): mixed heads in one batch on the CPU. `export_model(model, heads="all")` (or a list of head names; `turbomace-export --heads all|A,B`) writes one program with every listed head's readouts, energy offsets and scale/shift on the shared backbone, and each structure of a call is evaluated with its own head: `atoms.info["head"]` (mace-torch's key) in `compute`, the ASE calculator and the batched MD, relaxation, PIMD and vibration drivers, or `features={"head": ...}` (names or indices) in `compute_graph`, `compute_torch` and `torch_op.energy`, and the per-system extra `state.system_extras["head"]` in the torch-sim model, which requires it (torch-sim keeps it through its autobatchers' split and concatenation; a state without a head raises instead of silently taking the default); a structure without one takes the default head (`head=`, else `Default`, else the first). The program computes every head's readout for every atom and the CPU energy op picks each atom's head in the single-head order, so every structure gets the bits of its head's single-head program, in the same batch and also when the structures of each head are evaluated alone (fp64 and fp32: energies, forces, stresses, node energies; NVE and path-integral trajectories in the same batch; vibrations, whose displaced copies of several molecules share engine calls; torch-sim), and a batched relaxation with mixed heads ends where each structure relaxed alone with its head does, at the same step, to rounding (5.6e-17 A, as a single-head program relaxed batched and alone differs: the batched optimizer, not the engine); on a 864-atom batch the multi-head call costs 0.7-2.7% more than one single-head call. Loading such a program on CUDA, HIP or Metal raises `NotImplementedError` (export one head per file there; so `domains=`, which needs CUDA, does not take one), LAMMPS refuses it (a per-structure input), and `PolarMACE` exports one head per file. Its file has format version 2, so older TurboMACE versions refuse it with a clear message; single-head exports, files (version 1) and results are unchanged (bit-identical to main; single-head engine calls within 0.4% of main, inside the interquartile range, in 16 interleaved runs per build with pinned threads; the builds are reproducible and differ only in the energy op's and the reader's object files). Tests: `tests/interfaces/test_mixed_heads.py`, `tests/interfaces/test_torchsim.py`, `tests/export/test_tmace_reader.py`.

Unreleased (#491): the default CPU spline-table budget (`spline_mem_budget`, also `pair_style turbomace` on the CPU) is now 4 GiB instead of 2 GiB. MACE-OMAT-0 medium needs 1979 MiB in fp64 for eight elements, and 9-10 elements exceeded 2 GiB, so the CPU fell back to the exact radial MLP (1.8-2.3x slower). A smaller budget can still be passed with `load(..., spline_mem_budget=bytes)`.

Unreleased (#491): the CPU engine can use one radial spline table in the transformed distance for every element pair (`TM_XTABLE`). For models with `apply_cutoff=False`, an Agnesi or Soft distance transform and no element-pair inputs in the radial network (residual, plain and density blocks), R_st(r) = G(x_st(r)) cut(r) with the same network G for every pair, so a table of G over the x range of the present pairs replaces the per-pair tables; the engine forms R and dR/dr from x, dx/dr and the envelope per edge. The x grid is searched against the error it makes in R and 0.1 A x dR/dr of every pair (the per-pair tables' measure and column scales) and checked again per pair in r. With 8 elements it is 20-35x smaller (synthetic Agnesi/Soft/density models: 6.1/14.5/6.5 MB instead of 208.7/283.2/208.4 MB in fp64; MACE-OMAT-0 medium with `apply_cutoff` forced off, a sizing proxy: 76 MB instead of 1750 MB, its first call with `TM_XTABLE=1` 0.5 s instead of 2.0 s), with radial errors no larger than the per-pair tables' (sweep over every pair against the exact network, fp64 0.95-1.0e-7 against 1.03e-7 at `spline_tol=1e-7`, fp32 1.1-1.4e-7 against 1.2-1.6e-7; the fp32 error the engine reports, sampled in x, can be higher: 1.83e-7 against 1.60e-7 on the OMAT-0 proxy), but per call within about 10% of the per-pair tables on residual blocks and up to 20% slower on density blocks (synthetic density model +9% fp64, +20% fp32; the OMAT-0 proxy, also density blocks, +4% median over six alternating rounds, 0-13% across jobs; Ice Lake, 16 threads, same-job A/B; the transform is evaluated per edge and consumer, and the convolution evaluates weights into scratch instead of reading table rows in place), against 1.7-2x for the exact network. So by default it only replaces the exact-MLP fallback when the per-pair tables exceed `spline_mem_budget` (with a notice); `TM_XTABLE=1` uses it whenever it applies, `TM_XTABLE=0` never. Models it does not apply to, and models under the budget, are unchanged bit for bit. No cached foundation checkpoint qualifies: MACE-OMAT-0 medium has `apply_cutoff=True`. GPU engines keep the per-pair tables.

Unreleased (#514): per-atom masses for out-of-core input and default X-H lengths for rigid hydrogen bonds. `read_gro`, `read_pdb` and `io.convert` take `masses=` as one mass (amu) per atom in file order (an array, a `numpy.memmap` or the path of a `.npy` file, which is memory-mapped); chunks may also carry a `"masses"` entry. They are stored with the blocks, so a `domains=` run restarts with, for example, hydrogen-mass-repartitioned masses (from `repartition_masses(...).get_masses()` of an in-memory copy). Wrong length, non-positive masses, masses in some chunks only, or per-atom and per-element masses together raise `ValueError`; the default (standard per-element masses, or `convert(masses={Z: m})`) is unchanged. `hydrogen_bonds(atoms, return_lengths=True)` returns `(pairs, bondlengths)` with tabulated equilibrium lengths from the AMBER force field (parm99/ff99SB: C-H 1.090, N-H 1.010, O-H 0.960, S-H 1.336 A; Cornell et al. 1995, Wang et al. 2000), for `FixBondLengths(*hydrogen_bonds(atoms, return_lengths=True))` without a relaxed start; `lengths={"O": 0.9572}` overrides per element, `missing="current"` takes the structure's length for an X without a table value (otherwise `ValueError`), and `bondlengths=` of `FixBondLengths` still sets single pairs. New `turbomace.constraints.XH_LENGTHS` and `hydrogen_bond_lengths`. `hydrogen_bonds(atoms)` and `FixBondLengths` without `bondlengths` (the starting lengths) are unchanged. Tests: `test_per_atom_masses_through_the_out_of_core_path` in `tests/domain_decomposition/test_domain_io.py`, `test_default_xh_lengths_and_overrides` in `tests/md/test_md_hmr.py`. The four X-H lengths were checked against the Amber-MD mirror of `parm99.dat` (CT-HC and CT-H1 1.090, N-H 1.010, HO-OH 0.960, HS-SH 1.336): unchanged.

Unreleased (#514): atom-pair restraints with barostats and variable-cell relaxations, and constraints with `MonteCarloBarostat`. A `Hookean` spring between two atoms and `ExternalForce` now add their virial (`dE/d eps_ab = -f_a r_b`) to the one a barostat reads and a variable-cell `Relaxation` turns into cell forces and stress; before, both combinations raised `NotImplementedError`. A `Hookean` spring to a point stays refused with a barostat or a variable cell (the point does not move with the cell: no well-defined virial); both restraints stay refused with `domains=` and a barostat or variable cell. `MonteCarloBarostat` now runs with position constraints (`FixAtoms`, `FixCartesian`, `FixedLine`, `FixedPlane`, `FixCom`) and restraints: the move scales all atoms about the origin, so constrained atoms keep their place in the reference frame of the cell (lines and planes scale with it), the restraints' energy is in the trial energy, and `N` of the acceptance rule becomes the position degrees of freedom left over three, `(3 n - removed) / 3` (an ideal gas with fixed atoms, a plane or a fixed centre of mass follows the matching Gamma law). `FixBondLengths`, `FixInternals` and `FixSymmetry` with `MonteCarloBarostat` stay refused (atomic scaling stretches bonds, the exact move scales molecular centres of mass and is not done; `FixSymmetry` is untested with the move). Variable-cell relaxation with `FixCartesian`, `FixedLine`, `FixedPlane`, `FixBondLengths` and `FixInternals` is still refused (left open in #514: a design decision). Results of every existing run without these combinations are unchanged. Tests: `tests/constraints/test_constraints.py` (virial against finite differences, `ExpCell` stationarity, NPT pressure), `tests/md/test_md_montecarlo.py` (Gamma laws, trial energy).

Unreleased (#494): the CPU engine's thread-count independence is measured and pinned beyond the OpenBLAS linear layers. On Ice Lake (icelake-shared), conv, attention (att, att_mixed) and polar models (charges, dipoles, one and two field steps), fp64 and fp32, `TM_ISA` auto/base/v3, exact and spline radial, give bit-identical energies, forces, virials, node energies, charges and dipoles at 1, 2, 4, 8 and 16 threads; no code changed. New test: `test_polar_results_do_not_depend_on_thread_count` in `tests/backends/cpu/test_cpu_blas_threads.py`.

Unreleased (#493): a blow-up whose positions stay finite now fails one structure in `md()`/`MD.run`, not the whole batched run. This covers an NpT cell that collapses (singular, or so thin that the list cutoff spans more periodic images than the search takes), coincident atoms (also through a periodic image) and a thermostat or barostat that raises on a structure whose virial or cell is non-finite (the anisotropic barostats' SVD). Before, only positions that were non-finite or beyond 1e7 A were caught per structure. The searches stop at the first bad structure without naming it. After a failed evaluation, each structure is checked alone (its cell's image count on the host, then a 1e-6 A search of it on the batch's device), and those that fail finish as failed with a warning that quotes the search's message. Normal steps do no extra work, and an error that no structure explains is still raised. `MD(..., domains=)` (one structure) now also ends as failed, with a warning, when the cell becomes non-finite, singular or collapsed (`Grid.set_cell`), and the cell rejections that already ended it now warn. Coincident atoms there still raise the search's error, as does a failed `MonteCarloBarostat` trial evaluation in the batched driver. Tests: `tests/md/test_md_runaway.py`, `tests/domain_decomposition/test_domain_grid.py`.

Unreleased (#519): `MD.run(..., first_step=N)` continues a single-device (or `MultiGPU`) run that has completed `N` steps: steps are numbered from `N + 1`, so a temperature `Ramp`, counter-based noise (`noise="hash"`), log and trajectory steps, step intervals and `result.steps` continue where the earlier call stopped (no log row for step `N`, as after a `domains=` resume). Given velocities are taken as they are (no second centre-of-mass removal); missing ones are drawn at the target of step `N`. A moving `Ramp(steps=None)`, `exchange` and `domains=` refuse `first_step`; component state (thermostat chains, barostats) and the `noise="torch"` generator start again with each call. With `noise="hash"` and Langevin, Bussi, Berendsen, Andersen, GJF or VEC Langevin, 20 + 30 steps equal 50 steps on the CPU engine bit for bit in positions, velocities and the log at the default skin, except the logged pressure, whose virial is summed over the second call's fresh neighbour list (4e-16 GPa). This holds when the velocities pass through `ase.Atoms` unchanged (test: masses 1 and 16). ASE stores momenta (mass times velocity), so for most masses a velocity can change in the last bit and the runs agree to rounding (1.8e-15 Å on a water lattice). `domains=` checkpoints now store the resolved temperature schedule in `ensemble.json` (`"temperature"`), and resuming with another moving schedule (or a ramp against a saved constant, or the reverse) raises `ValueError` instead of silently following a different ramp; constant temperatures may still change, and checkpoints written before this resume unchecked. Calls without `first_step` are unchanged.

Unreleased (#477): the front ends return the per-atom outputs the engines compute. `compute`, `compute_graph` and `compute_torch` take `atom_virial=True` and return `"atom_virial"` `(N, 3, 3)` in eV, in input atom order: each atom's share of `dE/dstrain` (half of every bond's symmetrised `vec (x) dE/dvec` at each end, the convention of LAMMPS `compute stress/atom` and mace-torch's atomic stresses), summing per structure to its `dE/dstrain` (the stress times the volume when fully periodic). The ASE calculator provides `"stresses"` (`atoms.get_stresses()`, Voigt `(N, 6)`, eV/A^3, ASE's convention: the per-atom virial over the cell volume, summing to `get_stress()`, equal to mace-torch's) on structures periodic in all three directions. `TorchSimModel(per_atom_energies=True, per_atom_stresses=True)` adds `"energies"` `(N,)` and `"stresses"` `(N, 3, 3)` (torch-sim's names), and a polar model's output dict now holds `"charges"`, `"dipoles"` and `"dipole"` as `compute` returns them. All of it is opt-in and costs nothing when not asked for, except the polar outputs, which the engine call already read back. Per-atom virials are CPU and CUDA only: polar models (the long-range strain terms belong to no atom) and dispersion corrections (D3/D4 give no per-atom virials) raise `ValueError`, Metal and HIP `NotImplementedError`, and the ASE calculator does not list `stresses` for them; a new capability row records this. `ipi.serve(stress=)` is the option's name, as in `compute`; `virial=` stays as an alias, and disagreeing values raise `ValueError`.

Unreleased (#536 follow-up): kinetic isotope effects along a collective variable. `kinetic_isotope_effect(..., cv=DistanceCV(...))` (instead of `atom` and `axis`) holds the reactant and barrier points, or a bound reactant's grid, by RATTLE on the centroid, as `rpmd_rate(cv=...)` does, and reweights every average by the blue-moon weight `Z_m0^(-1/2)` (`Z = sum_i |grad_i xi|^2 / m_i` at the light masses): the PI-FEP exponential averages, the bound profile's mean force with its Jacobian term, and the flux factor. The prefactor `sqrt(m1_a/m0_a)` becomes the ratio of the flux factors `<Z^(1/2)>` on the dividing surface, each in its isotope's ensemble (the heavy one's weighted by `exp(-beta dV)`, since the scaled paths keep their centroids), and is returned as `prefactor`; the error is a bootstrap over the replicas. `cv=CartesianCV(a, x)` is `atom=a, axis=x` bit for bit, and runs without `cv` are unchanged. `rates._cv_force_and_weight` now holds the mean-force term and weight that `rpmd_rate` and the new path share. `tests/pimd/test_pimd_kie.py` checks one distance at one bead (`sqrt(mu_D/mu_H)` exactly), the flux factors of `r_OH - r_HN` with a varying `Z` against Monte Carlo over the exact Gaussian centroid density (within 0.05%; unweighted 0.2% off), a bound proton transfer at P = 8, and at P = 16 (slow) 2.95 +- 0.06 against 3.29 +- 0.47 from two `rpmd_rate(cv=...)` calculations. `examples/pimd/malonaldehyde_kie.py` computes the H/D kinetic isotope effect of malonaldehyde's intramolecular proton transfer along `r(O1-H) - r(H-O2)`, substituting the transferring proton only. With MACE-OFF23 small on the CPU (300 K, 13 nodes x 4 replicas, 4000 steps) the relaxed classical barrier is 199 meV, and `k_H / k_D` was 4.79 +- 0.23 at P = 16 and 5.64 +- 0.13 at P = 32 against the classical 1.39: not yet converged in P (P = 64 was not run on this machine).

Unreleased (#527 follow-up): a fixed centroid centre of mass in path-integral runs. ASE's `FixCom` in `atoms.constraints` is now supported: after every kick and thermostat step, and in the initial momenta, each such walker's total centroid momentum is removed, `m_i/M` of it from every bead of atom `i` (the same shift on every bead, so the internal modes are untouched; in the thermostat step before its heat is counted, so `conserved` stays exact), and the centroid centre of mass stays at its input value to rounding. The estimators describe the motion relative to the centre of mass: `kinetic_cv` and `kinetic_prim` lose its `(3/2) kB T`, each atom's `kinetic_cv_atoms` the mass share `(3/2) kB T m_i/M` (and `kinetic_cv_tensors` `(kB T/2) m_i/M` on the diagonal, which `log_stress` uses too), and `temperature` counts three fewer bead momenta. PILE-G rescales three fewer centroid degrees of freedom. `FixCom` combines with Eco springs, both splittings, PILE-L and PILE-G, biases, contraction, `log_stress`, `rpmd` and replica exchange when every walker has it, and walkers with and without it share a run. It is refused on a single atom, with fixed atoms on the same walker, a barostat, `freeze_centroid` or `constrain_centroid`, on some walkers of an exchange only, and in `isotope_free_energy`, `isotope_fep`, `quantum_excess_free_energy` and `mean(..., reweight="ti")` (`rpmd_rate` and `kinetic_isotope_effect` refuse all constraints). The configuration records the walkers with it (`fix_com`), and a restart refuses a change. `turbomace.pimd.driver.com_fixed` reads it. Runs without it are unchanged bit for bit. `tests/pimd/test_pimd_fix_com.py` checks H-D pairs joined by a harmonic spring (P = 8) against the exact finite-P relative oscillator of the reduced mass: the potential, both kinetic estimators and the temperature under PILE-L (OBABO, Trotter and Eco springs) and PILE-G (BCOCB), each atom's share `m_j/M` of the relative kinetic energy (and its tensor's trace), the centre of mass fixed to 1e-12 A (also with a bias, contraction, `rpmd` and exchange), `(3/2) kB T` more without `FixCom`, zero centroid-virial pressure for one pair in a box (the removed share would add `kB T / V`, about twenty times the error), `H_P` conservation, a walker without `FixCom` keeping its bits beside one with it, restarts, speculative chunks and the refusals. The CUDA test is added but not run.

Unreleased (#536 follow-up): bound reactants in `kinetic_isotope_effect(..., reactant="bound", points=...)`: the light isotope's centroid profile from the mean force on a grid across the reactant well, the heavy one's from it plus the PI-FEP difference at every node, and the ratio of the two QTST integrals with a bootstrap error; `KineticIsotopeEffect` gains `nodes`, `profile` and `delta_f_profile`. For a bound double well at 300 K (P = 16) it gives 4.61 +- 0.04 against 4.57 +- 0.14 from two bound-reactant `rpmd_rate` calculations (slow test); one bead gives the prefactor exactly. A general `cv=` is still not done.

Unreleased (#143): ring-polymer instanton rates. `instanton_rate(ts, model, beads, temperature, reactant, reactant_atoms)` (new in `turbomace.pimd`, module `turbomace.pimd.instanton`, with `InstantonRate` and `bead_hessians`) finds the first-order saddle point of the ring-polymer potential by eigenvector-following Newton steps (finite-difference bead Hessians from one batched force call per step), and returns the rate of Eq. 22 of Richardson, J. Chem. Phys. 144, 114106 (2016), with a bound (harmonic ring polymer at the minimum) or unbound (single free atom, per unit length) reactant, invariant translations projected out of both, and a refusal at or above the crossover temperature. `tests/pimd/test_pimd_instanton.py`: on the Eckart barrier the rate converges in the bead number and is 0.87-0.95 of the exact quantum rate for H and D at 100-200 K; the finite-difference Hessian matches the analytic one; a bound double well converges. Not done: tunnelling splittings, rotational zero modes, multi-fragment unbound reactants.

Unreleased (#531 follow-up): classical water (MACE-OFF23 small, 32 molecules, 300 K, CPU): the H power spectrum's O-H band under a 50 fs Langevin thermostat is 382 cm^-1 wide against 319 cm^-1 without a thermostat; deconvolved it is 333 cm^-1 wide with its centre within 10 cm^-1 of the unthermostatted one. The anharmonic band keeps part of the broadening, which the harmonic kernel does not describe.

Unreleased (#526): replica exchange in path-integral runs. `pimd(..., exchange=ReplicaExchange(interval, groups))` (new in `turbomace.pimd`, module `turbomace.pimd.exchange`) lets walkers of one structure swap their paths every `interval` steps, alternating neighbour pairs with counter-based decisions; each walker keeps its temperature or window. Temperature ladders swap paths with every internal mode scaled onto the new temperature (`s_k^2 = beta_old omega_k(T_old)^2 / (beta_new omega_k(T_new)^2)`, per mode with Eco tables), so the spring terms cancel and the acceptance needs only the moved paths' potentials (one force call per attempt); on a harmonic ladder plain swaps accepted 0.70 at P = 8 and 0.37 at P = 32, the rescaled ones 82-90% at both. Umbrella windows (a `DistanceRestraint` with one centre per walker, one temperature) swap paths on the restraints alone. Swaps are booked into the heat, exchange steps are single steps with rebuilt lists, the counters are checkpointed, and `PIMDResult.exchanges` gives (attempts, accepted). Barostats, fixed atoms, frozen or constrained centroids, contraction, PLUMED windows and the RPMD and isotope drivers refuse it. Runs without it are unchanged bit for bit. `tests/pimd/test_pimd_exchange.py`: exact per-temperature averages on harmonic ladders at P = 8 and 32 and with Eco springs, the same double-well MBAR PMF with and without window exchange, a continuous `conserved` without a thermostat, restarts, extensions and chunks. A CUDA test is added but not run; the i-PI comparison is not done.

Unreleased (#373, #530 follow-ups): slow tests of an Eco timestep series (0.25-1 fs, P = 16) for every free-ring step and splitting (`kinetic_cv` within 0.1% of exact; the primitive estimator's error reaches 3.4% at 1 fs with OBABO and 0.7-0.9% with BCOCB) and of centroid diffusion in LJ liquid argon (P = 4, tau = 50 fs: 32.8 +- 1.8 x 1e-5 A^2/fs under PILE-G and 4.1 +- 0.1 under PILE-L against 36.2 +- 2.1 without a centroid thermostat).

Unreleased (#535, part 1 of 3): the quantum step of crystal free energies. `quantum_excess_free_energy(atoms, model, beads, ...)` (new in `turbomace.pimd`, with `QuantumExcess`) integrates `F_quantum - F_classical` at the given masses from the classical limit, along masses `m / lambda^2`: `int_0^1 sum_i 2 (<K_i> - (d_i/2) kB T) / lambda d lambda` (free components only), whose integrand vanishes at the classical end, at Gauss-Legendre nodes as walkers of one batched run. One bead gives exactly zero. `tests/pimd/test_pimd_quantum_excess.py` checks trapped hydrogens at the H and D masses against the exact finite-P excess, the one-bead limit and fixed atoms. Not done: the classical harmonic-to-anharmonic integration (Frenkel-Ladd, with the centre-of-mass handling), the `crystal_free_energy` workflow, constant pressure, and the benzene polymorph check.

Unreleased (#65): isotropic constant-pressure path-integral MD. `pimd(..., barostat=CentroidBarostat(pressure, compressibility, tau))` (new in `turbomace.pimd`, module `turbomace.pimd.barostat`) samples the isothermal-isobaric ensemble of fully periodic walkers by first-order stochastic cell rescaling (Bernetti and Bussi 2020) of the cell and the centroids: internal displacements and momenta are not scaled, which makes the instantaneous centroid-virial pressure of #524 the exact generalised force on the volume; `d eps = -(beta_T/tau)(P0 - P_cv) dt + sqrt(2 kB T beta_T dt/(V tau)) xi` follows from the joint density with the Ito term, and `xi` is one counter-based normal per walker and step. The step runs on the device inside the half steps (speculative chunks give the single-step bits). `BeadForces(..., fixed_cell=False)` keeps integer images whose shifts follow the cells, adds the strain to the skin bound and takes new cells by `set_cells`. The log is `LOG_NPT_DTYPE` (the pressure and stress fields and `volume`), the frames keep their cells (`PIMDResult.trajectory_cells`, `read_trajectory`'s `cells`), `atoms` has the final cell, and the checkpoint keeps the cells and the last strain derivative; the configuration records the barostat. A centroid bias (`DistanceRestraint`, `PlumedBias`) enters the sampled density once, so the barostat's pressure adds its `dB/dstrain` once, `P_cv - tr(dB/dstrain)/(3V)` (the logged `pressure_cv` stays the model's); PLUMED gets the current cell at every step, and the checkpoint keeps the bias's last strain derivative. Metal models, isolated walkers, fixed atoms, frozen or constrained centroids, contraction, Takahashi-Imada reweighting and the RPMD and isotope drivers refuse it; `conserved` does not include the barostat's work. Runs without a barostat are unchanged bit for bit. `tests/pimd/test_pimd_npt.py`: an ideal gas has the exact gamma-distributed volume and the free ring polymer's spread; LJ argon at P = 4 gives `<pressure_cv>` = 0.199 +- 0.003 GPa against the target 0.2 with rebuilt lists; at one bead the volume's mean and variance agree with `turbomace.md.CRescale` (mean 1214.7 +- 1.3 against 1213.2 +- 1.8 A^3, slow test); crystals compressed with the LJ test model and with a synthetic MACE model on the C++ engine (one call and microbatches) have final potentials equal to fresh evaluations in their final cells; restarts, extensions and chunks; an ideal gas with two atoms held together by a `DistanceRestraint` has the shape-`N` gamma volume (mean `N kB T/P0`, against `(N+1) kB T/P0` without the bias's virial), and biased runs restart bit for bit. Against i-PI 3.3.1's Bussi-Zykova-Parrinello path-integral barostat on the same LJ argon crystal (32 atoms, 60 K, 0.2 GPa, P = 4; `tests/pimd/test_pimd_ipi.py`, slow, `TM_IPI`): volume 1221.1 +- 1.5 against 1222.3 +- 0.3 A^3, potential -1.5057 +- 0.0010 against -1.5044 +- 0.0014 eV, `pressure_cv` 0.2017 +- 0.0024 against 0.2004 +- 0.0005 GPa. On CUDA (RTX 4080 SUPER) runs follow the CPU engine, with and without a bias; the CUDA test found that the warm-up before the first capture of a half step ran the barostat on the real cells, rescaling twice in that step (`_StepGraphs` now restores the tensors a half step writes besides its arguments). Not done: anisotropic cells, MTK or BZP-style barostats with a cell momentum, and a trained-model example.

Unreleased (#536): kinetic isotope effects by path-integral free-energy perturbation. `kinetic_isotope_effect(atoms, model, masses, beads, x_reactant, x_barrier, atom, axis, ...)` (new in `turbomace.pimd`, with `KineticIsotopeEffect`) runs replicas of the light isotope with the coordinate's centroid held at the reactant point and at the dividing surface, perturbs every frame's ring polymers to the heavy masses by scaled coordinates (PI-FEP, Major and Gao 2007), and returns the ratio of the centroid QTST rates of a reactant free along the coordinate, `sqrt(m1_a/m0_a) exp(-beta (dF(x_r) - dF(x_b)))`, with its error. Multiply by the transmission coefficients' ratio from `rpmd_rate` for RPMD rates. `isotopes.exponential_average` is shared with `isotope_fep`; the Eckart model of the rate tests moved to `tests/support/eckart.py`. `tests/pimd/test_pimd_kie.py`: H against D on the Eckart barrier at 600 K (P = 16) gives 1.681 +- 0.004 against the exact quantum ratio 1.729, two `rpmd_rate` QTST calculations 1.676 +- 0.019 (slow test) and the classical 1.414; one bead gives the prefactor exactly; run directories resume. A general `cv=`, bound reactants (which need both isotopes' reactant-well profiles), umbrella windows with MBAR and a molecular example are not done.

Unreleased (#531): deconvolution of Langevin thermostat broadening in spectra. `turbomace.pimd.rpmd.deconvolve(nu, power, friction)` removes the broadening of a Langevin thermostat from a velocity spectrum by image space reconstruction with the kernel `rpmd.langevin_kernel` (the velocity spectrum of a harmonic mode under friction `gamma`, `2 gamma w^2 / ((w0^2 - w^2)^2 + gamma^2 w^2)`), and returns the residual after every iteration. It applies to classical Langevin MD and the PILE-L centroid (`friction = 1/tau`), exactly for harmonic modes; not to TRPMD, PILE-G or Bussi rescaling (the guide says why). `tests/pimd/test_pimd_deconvolve.py` checks the kernel, synthetic lines, and hydrogens in a harmonic trap under a 20 fs Langevin thermostat: the 295 cm^-1 wide line deconvolves to 91 cm^-1 at the harmonic wavenumber, against 84 cm^-1 without a thermostat. The water O-H band against an NVE reference is not done.

Unreleased (#530): PILE-G. `PILE(tau, centroid="global")` keeps the internal modes' Langevin thermostats and rescales each walker's centroid momenta together by stochastic velocity rescaling (Bussi, Donadio and Parrinello 2007, eq. A7, `turbomace.md`'s `bussi_alpha`), with `c = exp(-delta/tau)`, on the centroid kinetic energy of the walker's free centroid coordinates (less fixed components and `freeze_centroid` coordinates). The normal and chi-square variate come from the centroid mode's counter-based normals of the same O step, so a walker's trajectory does not depend on the batch; the step is device-only (speculative chunks give the single-step bits on the CPU; CUDA-graph capture is not run here). The rescaling's energy goes into the heat. `tau=None` is `PILE(tau=None)` exactly; `constrain_centroid` is refused with it. PILE-L's configuration record is unchanged (no `centroid` key), so older checkpoints restart, and its runs are unchanged bit for bit. `tests/pimd/test_pimd_pile_g.py` checks the canonical mean and variance of the centroid kinetic energy (11.86 +- 0.07 and 11.7 +- 0.3 kT against 12 for 24 coordinates), exact static averages in a harmonic trap, the centroid velocity autocorrelation of free particles after two relaxation times (1.01 of its start under PILE-G, 0.14 under PILE-L), the `tau` limits, batching, restarts, the heat in `conserved`, and fixed and frozen coordinates. A CUDA test is added but not run; a liquid diffusion coefficient is not measured.

Unreleased (#528, items 1 and 2): thermodynamic isotope FEP and site fractionation. `isotope_fep(..., method="td")` estimates the substitution free energy from the frames' spring energies alone (Ceriotti and Markland 2013): `-(d P/2) kB T ln(m1/m0) - kB T ln <exp(-(beta/P) sum_i (m1_i/m0_i - 1) U_i)>`, with Trotter or the run's Eco springs, no potential evaluations, and `per_atom` at no extra cost. Its variance grows quickly with `P` and the mass ratio (for H -> D at P = 8 its error is more than three times the scaled-coordinate one's), so the default stays `method="sc"`. `IsotopeFEP.fractionation(a, b)` is the direct fractionation estimator between two substituted sites from one run (Cheng and Ceriotti 2014), with an error that accounts for the correlation of the two averages; `IsotopeFEP` records `method` and `temperature`. `tests/pimd/test_pimd_isotope_td.py` checks the thermodynamic estimator against the exact harmonic substitution free energy (a 25% mass change, P = 8, Trotter and Eco, total and per atom), the classical limit at P = 1, and the fractionation of two trapped sites against the exact value with both estimators. Isotope swaps by Monte Carlo (item 3), the fourth-order estimators and the comparison with i-PI's `isotope_tdfep` and `isotope_zetatd` are not done, nor the water comparison with `examples/pimd/water_fractionation.py`.

Unreleased (#524): centroid-virial pressure and stress of path-integral runs. `pimd(..., log_stress=True)` logs `pressure_cv` and the Voigt components `stress_cv_xx` ... `stress_cv_xy` (GPa, ASE's sign) of fully periodic walkers: `Pi = (1/V) [2 K_cv + (1/P) sum_s W_s]` (Martyna, Hughes and Tuckerman 1999), with `K_cv` the walker's centroid-virial kinetic-energy tensor and `W_s` the model's bead virial, derived from the volume derivative of the partition function and equipartition over the internal modes (valid for Trotter and Eco springs). The model's strain derivative is then evaluated at every step (about 1% more time per step on the CPU). `Contraction` now gives a virial: the contracted difference's strain derivative, added like its energy. Only such runs have the seven fields (`LOG_STRESS_DTYPE`, NaN for isolated walkers); other logs keep `LOG_DTYPE`, and `read_log` now reads columns by the names in a log's header. Fixed atoms, `freeze_centroid` and `constrain_centroid` are refused with it, and a restart refuses to change it. Runs without it are unchanged bit for bit. `tests/pimd/test_pimd_pressure.py` checks a periodic Einstein crystal with a volume-dependent spring constant against `-dF/dV` of its exact finite-P free energy (P = 8: 0.869 +- 0.004 GPa against 0.868, classical 0.596) with Trotter and Eco springs, P = 1 against the engine's stress, contraction, restarts and refusals. A CUDA test is added but not run; the comparison with i-PI's `pressure_cv` for water and the per-backend cost on GPUs are not done.

Unreleased (#527): fixed atoms in path-integral runs. ASE's `FixAtoms` and `FixCartesian` in `atoms.constraints` fix atoms or Cartesian components: every bead of a fixed coordinate stays at its input position with zero momentum (the thermostat's noise for it is drawn and discarded, so the free atoms' noise does not change). The estimators count only free coordinates: `kinetic_cv`, `kinetic_prim` and `temperature` count `kB T/2` per free coordinate, a fixed atom has no kinetic energy, bead spread or Takahashi-Imada term, `rgyr` averages over atoms with a free coordinate, and `kinetic_cv_tensors` have zero rows and columns for fixed components. The configuration records the fixed coordinates (a restart refuses others). Fixed atoms combine with Eco springs, both splittings, `freeze_centroid`, biases, contraction and `rpmd`; `constrain_centroid`, `rpmd_rate`, Takahashi-Imada reweighting (`mean(..., reweight="ti")`, not validated with fixed atoms) and other constraints (`FixCom`, `FixBondLengths`, ...) are refused, and `initial_beads` must keep fixed coordinates in place. `isotope_free_energy` and `isotope_fep` count `kB T/2` per free component in `delta_f_classical` (and so in `isotope_fep`'s `delta_f`). `turbomace.pimd.driver.fixed_coordinates` reads the masks. Runs without constraints are unchanged bit for bit. `tests/pimd/test_pimd_fixed_atoms.py` checks a harmonic trap with fixed atoms and a fixed component against the exact finite-P values of the free subsystem, fixed beads for every splitting and Eco, `H_P` conservation, restarts, and mass TI and FEP against the exact substitution free energy. `examples/pimd/slab_hydrogen.py` runs hydrogen on a Cu(100) slab with its bottom layers fixed; with MACE-MP-0 medium on the CPU (P = 8, 28 atoms) the fixed atoms never moved and the hydrogen's kinetic energy was 92 meV against the classical 39 meV. With a trained model a restart halfway agreed with the uninterrupted run to rounding (largest bead difference 3e-14 A after 400 more steps), not bit for bit, since the neighbour lists are rebuilt, as the guide states. The CUDA test is added but not run; the i-PI comparison and `FixCom` (a fixed centroid centre of mass) are not done.

Unreleased (#525): per-atom centroid-virial kinetic-energy tensors. `pimd(..., kinetic_cv_tensors=True)` (with `trajectory_interval`) keeps `K_i,ab = (kB T/2) delta_ab - 1/(2P) sum_s sym[(q_si - qbar_i)_a F_si,b]` for every atom at the trajectory frames, as `PIMDResult.kinetic_cv_tensors` `(frames, N, 3, 3)` and in a `kinetic_cv_tensors.bin` frame file that `read_trajectory` reads (with `mmap=True` too). Its trace is `kinetic_cv_atoms`. `turbomace.pimd.estimators.bond_frame` turns an atom's tensors into a frame that moves with a bond (along it, in the plane of a third atom, and out of that plane; minimum images with `cell`), and `estimators.kinetic_cv_tensors` computes them from a state. The configuration records the option and a restart refuses to change it. Runs without it are unchanged and write no tensor file. `tests/pimd/test_pimd_kinetic_tensor.py` checks the principal components in an anisotropic harmonic trap against the exact finite-P values (P = 8, errors of 0.1-0.2%), the traces, Trotter and Eco runs, microbatches, disk frames and restarts. A CUDA test is added but has not been run, and the comparison with i-PI's `kinetic_tens` is not done (no i-PI reference environment here).

Unreleased (#373): economised (Eco) path integrals (Zeng and Manolopoulos, J. Chem. Phys. 165, 134104 (2026)). `pimd(..., path_integral="eco", omega_max=4000.0)` keeps the Trotter normal modes and estimators, but its internal-mode frequencies are fitted to the exact harmonic radius of gyration up to `omega_max` (cm^-1). The fit is in `turbomace.pimd.eco.eco_fit`: the paper's regularised Newton method, stopping where a step no longer helps, at an rms error of 1e-7 or after 10 000 steps, once per walker temperature. The free ring-polymer step (exact and Cayley), PILE, `init="free"`, and the logged `spring`, `kinetic_prim` and `conserved` use the fitted frequencies; the spring energy is summed in normal modes for Eco runs and is unchanged for Trotter runs. The configuration records `path_integral` and `omega_max` (a restart refuses others) and the fitted tables, and a restart runs on the saved tables instead of fitting again. Configurations written before Eco read as Trotter. Eco runs log `ti_correction` as NaN, and `PIMDResult.mean(..., reweight="ti")` refuses them. `rpmd` and `rpmd_rate` refuse `path_integral="eco"` (RPMD with Eco springs is not validated). Isotope free energies, centroid biases and constraints, and contraction accept it. Trotter runs are unchanged bit for bit. `tests/pimd/test_pimd_eco.py` checks the fit against the paper's Fig. 1 trend, and Eco sampling against exact finite-P harmonic values for every free-ring step and splitting. `examples/pimd/eco_water.py` sweeps the bead count against a converged Trotter reference for trained-model evidence, which is not yet archived.

Unreleased (#476 follow-up): `TorchSimModel` builds its neighbour list off CUDA with TurboMACE's C++ list by default (`neighbor_backend="native"`, the ASE calculator's default; also the host list of a Metal model) instead of torch-sim's `torchsim_nl`. With the locked dependencies `torchsim_nl` takes torch-sim 0.5's pure-torch fallback (nvalchemi-toolkit-ops 0.5 no longer exports the function torch-sim imports, and vesin's torch module is not installed), and that list leaves out every periodic image of a system that is not periodic in all three directions: energies, forces and stresses of slabs and wires were wrong (a 2-atom Si slab by 0.019 eV in `test_mixed_periodicity_batch_gets_per_system_stress`, which failed). Fully periodic and open systems give the same results. Inputs that `compute()` and the ASE calculator reject now raise here too: a fully periodic system with a singular cell (`RuntimeError: neighbour list: singular cell`; slabs and wires with a zero vector along an open direction are searched since #490), non-finite positions or cells, and two atoms at the same place (also across a periodic image). `neighbor_list_fn=torch_sim.neighbors.torchsim_nl` selects torch-sim's list. The CPU and Metal cases of `bench/configs/torchsim.json` and `bench/bench_torchsim.py` now time the C++ list.

Unreleased (#474, first part): one model-loading contract for the adapters. `as_model` takes every option of `load` (`device`, `precision`, `radial`, `spline_tol`, `dispersion`, `elements`, `spline_mem_budget`, `num_threads`) and applies one rule to a loaded model: a value that differs from its configuration raises `ValueError`, `device` and `precision` included (`device="cuda"` matches any CUDA device, torch's `"mps"` a Metal model; `elements` only prepares a model while loading, so it raises with a loaded one). A path loads in fp32 on Metal unless `precision` says otherwise (`model.default_precision`). `TurboMACECalculator` and `TorchSimModel` take the same named set (the `mps` special case is folded into it), so `TurboMACECalculator(path, precision="fp32")` loads fp32 instead of silently storing `precision` in `calc.parameters`, and `TurboMACECalculator(cpu_model, device="cuda")` raises instead of running on the CPU. `TurboMACECalculator` passes only ASE's own keywords (`restart`, `ignore_bad_restart_file`, `label`, `atoms`, `directory`) to `Calculator` and raises `TypeError` on any other. The drivers (`MD`, `Relaxation`, `pimd`, `ipi.serve`, `md.swap`) still load a path with the defaults.

Unreleased (#475): one rule for which potentials each front end accepts (`model.resolve_potential`). A `.tmace` path (`str` or `os.PathLike`) is loaded and a `TurboMACE` model is checked, everywhere; the ASE calculator, `TorchSimModel`, `ipi.serve` and `as_model` take nothing else, and the drivers (`MD`, `Relaxation`), `pimd`, `BeadForces`, `bead_energies` and `SwapMonteCarlo` also take an object with the methods they call. Anything else raises `TypeError` naming the front end and the accepted types (and, for a `SumModel`, `Electrostatics` or `MultiGPU`, where it runs) instead of `FileNotFoundError: No such file or directory: <...SumModel object ...>`.

Unreleased (#522): the ASE calculator reads a joint-embedding model's features from `atoms.info` twice per MD step instead of four times: once in `calculate` (passed to the engine and kept as the state `check_state` compares), and once in the `check_state` that finds no change. A `check_state` whose ASE check already reports a change returns ASE's list without reading the features, polar inputs or D4 charges, since a new calculation follows anyway. In-place changes to `atoms.info` are still detected.

Unreleased (#476): every front end's `skin=` takes the same values. `TorchSimModel` accepts `skin="auto"` and defaults to it (resolved from the atoms of each call, as the ASE calculator and the drivers do: 1.0 on a CUDA model under 1024 atoms per call, else 0.5, so small CUDA batches now use the wider skin; CPU and Metal keep 0.5), and passes the value to `neighbors.check_skin` unconverted, so a numeric string is now rejected with the validator's message. `TorchSimModel(neighbor_backend="native"|"vesin"|"cuda")` selects the list by the ASE calculator's names (`neighbors.torchsim_neighbor_list`; not together with `neighbor_list_fn`), and both adapters reject an unknown backend name (the ASE calculator used vesin for any name other than `native` and `cuda`). `pimd(skin="auto")` gives its bead-aware 1.0 (the default).

Unreleased (#485): the documentation builds warning-free with `sphinx-build -W` (as `make -C docs html` and Read the Docs' `fail_on_warning` run it): links from the docs to reports outside `docs/` point at GitHub, the FAQ's HIP questions sit under their own section, the HIP runtime-preparation guide is in the guide's table of contents (the development notes are an orphan page), the PIMD building-block summary names its items relative to `turbomace.pimd`, and five docstrings no longer put prose after their parameter list (three) or cut a literal at a summary's first full stop (two).

Unreleased (#120): `bench/domain/check_energies.py` checks that domain-decomposed runs of one structure give the same potential energies on every GPU count (records from `collect.py` or job logs; each run against the 1-GPU run of its structure, at most 1e-8 eV/atom at every logged step; `--require 1,3,6,9` also needs one structure run on all of those). The Sulis set passes: 2.0M atoms on 1, 3, 6 and 9 A100s (NCCL, fp32, 1-3 nodes) agree to 5.8e-10 eV/atom, every structure and mode to 2.9e-9. `tests/bench/test_domain_energies.py` runs it on that set and on a 5e-8 eV/atom error, which fails.

Unreleased: `TODO.md` is retired. Each of its open items is now a GitHub issue (new: #480-#522; existing: #47, #65, #67, #120, #135, #140, #143, #198, #199, #202, #203, #209, #369, #373, #477), and the code's `TODO(perf)` comments name theirs (#211, #478, #479). Its text, including the measurements and the experiments tried and not kept that code comments and reports cite, is frozen in `bench/baselines/todo-records-2026-11-22/RECORDS.md`, with a table from each former item to its issue. Open work goes to issues from now on.

Unreleased (#463): `compute()` with D3 dispersion and a PolarMACE model no longer raises "the D4 total charge and the polar model's total charge differ" on every call. D3 gives no charges and the check compared against `None`; the batched drivers already ran.

Unreleased (#463, #468): D4 + polar total charges are now checked on every path. The CUDA multi-GPU list path of `compute()` skipped the check. HIP's OOM regrouping now also restores charges and dipoles (latent while HIP rejects polar models).

Unreleased (#463): the torch-sim interface decides stress per system, as `compute()` does (fully periodic and V > 1e-10). A batch mixing periodic and non-periodic systems no longer gets zero stress for every system; fully periodic batches run the same device ops as before.

Unreleased (#463): the exporter raises `KeyError` for an unknown activation instead of treating it as the identity.

Unreleased (#462): `ExpCell` and `FrechetCell` treat a non-finite volume ratio as a volume runaway, as `UnitCell` and `StrainCell` do.

Unreleased (#466, #471): `build_tools/build.sh` takes `--source`, `--build-dir`, `--python`, `--cuda-arch`, `--blas-libraries`, `--no-conda` and `--no-deps`, and the cluster build scripts and gates build through it, so every cluster build records its provenance. The benchmark runner changed (`runner_sha256`): `bench.suite compare` calls runs made before #466 incomparable, so re-record baselines.

Unreleased (#461-#472): shared helpers replace duplicated code across MD, PIMD, domain decomposition, relaxation, the Python front end, the C++ engine (one `CudaEngineT` template for fp64 and fp32), dispersion, bench tooling and the tests, from a duplication audit of main 3709d177. Results are unchanged: bit-identity pins where code moved, the CPU/Metal suite on an M1 Max, and on an A100 the full suite and the 3% CUDA bench gate (worst case +1.4%).

Unreleased, experimental (#208/#220/#209): add optional HIPRTC ownership, identity-keyed disk and bounded in-memory caching, and generated node-add integration. Add opt-in graph capture/replay with staged inputs, checked invalidation and recovery. Defaults remain generic; On an MI210 both pass with positive dispatch counters and neither is faster (`docs/development/hip-runtime-preparation-wip.md`).

Unreleased (#457): loading the HIP backend imports an installed PyTorch before `turbomace._hip`. With the
native extension loaded first, ROCm PyTorch's bundled HIP runtime and the system ROCm runtime were both in
the process, and whichever opened the device first left the other with no GPU (`torch.cuda.init()`: "No HIP
GPUs are available"). `tests/backends/hip/test_hip_runtime.py` no longer breaks later tests in the same process.

Unreleased (#355): loading a PolarMACE model on HIP now fails with the polar op it cannot run (`polar
(long-range) models are not supported by the HIP backend (op 'fukui'); use the CPU backend`) instead of
`edge harmonics frame 'yzx' is not supported by this engine`. When an engine lacks the model's harmonics frame,
`lower()` now offers it the ops first, so an engine that rejects one by name reports that op.

Unreleased (#120): multi-node domain runs no longer give up at start-up while the first rank is still importing. `init_from_slurm` meets the ranks at a store with its own timeout (`TM_DD_CONNECT_TIMEOUT`, default 30 minutes, or `init_from_slurm(connect_timeout_s=...)`) instead of torch.distributed's 10 minutes, which ran out on 6 GPUs over two freshly allocated Sulis nodes; collectives keep torch's timeout. Under torchrun nothing changes.

Unreleased (#120): the Sulis multi-GPU benchmarks (strong and weak scaling on 1-9 A100s over 1-3 nodes, halo overlap, NCCL transports, host offload and counts-only capacity) are archived in `bench/baselines/sulis-dd-2026-11` with their harness in `bench/domain/`, and summarised in `docs/performance.md` and `docs/guide/large-systems.md`.

Unreleased (#120): domain-decomposed runs on CUDA build their graphs without edge arrays (`TM_DD_COUNTS`), as single-GPU `compute()`, `md()` and `relax()` already did for large systems. The neighbour search keeps each owned atom's receiver degree and ghost-neighbour count (a second count pass; ghosts receive no edges), the engine's counts-only build sorts the nodes in the domain's (interior, boundary, ghost) order, and every edge is regenerated from the cell list. This removes the stored list (about 29 bytes per edge in the search and the engine's build), the largest use of memory at a rank's capacity limit. Bit-identical to the stored edges (`test_counts_only_graph_matches_stored_edges`).

Unreleased (#120): the CUDA host offload (`engine.host_offload`, `TM_H_OFFLOAD`) now runs with a domain halo, so a domain-decomposed run can keep its tiled layers' inputs in pinned host memory. A layer input that the layer's forward halo exchange completes is copied to the host after that exchange (`HOff::late`, `h_store_value`), so the ghost rows the backward fetches are the exchanged ones; the ranks on a node each take at most their share of the host memory (`TM_HOST_RANKS`). Bit-identical to the same halo run without the offload at a fixed tile size (`test_cuda_halo_with_host_offload`). The halo overlap stays off while the offload is used.

Unreleased (#120): the halo overlap (on by default for `DomainSystem` since 20 Nov; `TM_HALO_OVERLAP=0` or `DomainSystem(..., halo_overlap=False)` turns it off; the engine's new `halo_overlap` property, off for other halo users such as LAMMPS) overlaps the CUDA engine's per-layer halo exchange with the work that does not need the ghost rows. Owned atoms are sorted interior (no ghost neighbour) before boundary, and a domain's tiles are cut there: forward, the interior tile's layer runs while the ghost rows are in flight; backward, the boundary tiles run first and the interior tiles while the ghost rows' gradients go back. The exchange's callback runs on its own thread while the engine queues that work; `DomainSystem` runs NCCL on its own stream and waits for that stream only. Untiled layers split the conv itself (the NVRTC forward kernel takes a start row, `n_beg`). An engine overlaps from its second call in this order (warm-up: with copy-engine P2P, cuBLAS's first use inside the overlap deadlocked against NCCL's proxy thread). `2` gives the same order without the overlap, bit for bit (`test_load_balance_moves_cuts_and_keeps_results`). `TM_HALO_TIME=1` reports the exchanges' exposed time. MACE-OMAT-0 medium fp32, 345k atoms on 3 A100-PCIe (Sulis): step 295 -> 271 ms, and 266 ms with `NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1` (halo exposed 37-45 -> 1-3 ms). Measured on 1-9 A100s over 1-3 Sulis nodes (`bench/baselines/sulis-dd-2026-11`).

Unreleased (#120): domain-decomposed runs no longer hang when the per-layer halo exchange is chunked. `DomainSystem._set_halo` sized each rank's column chunks from its own halo rows, so a rank with more rows ran an extra message round (and segment sizes differed between peers). Weak scaling at 1M atoms per GPU then hung in NCCL on 6 and 9 A100 40 GB GPUs (Sulis jobs 2285756/7), the first runs whose halos exceeded the 256 MB buffer. The chunk width is now taken from the largest rank's rows (one all-reduce per build), and the engine gets exactly that width on every rank. `test_load_balance_moves_cuts_and_keeps_results` checks ranks with different halo rows with a buffer that the old rule chunked differently per rank.
Unreleased (#136, #367, #368): fixed-cell PIMD logs the Takahashi–Imada action correction. For unbiased full-bead
runs, `result.mean(field, reweight="ti")` estimates potential, primitive or virial kinetic energy, primitive total
energy, and the radius of the finite-bead paths, with correlation-aware errors. The A100 water, dispersion, i-PI and
polar benchmarks are archived in `bench/baselines/pimd-a100-80gb-2026-11-16/`.

Unreleased (#384): a `PolarMACE` trained with pair repulsion now leaves the ZBL term out of its energy by default,
as mace-torch through 0.3.17 does (ACEsuit/mace#1776: `PolarMACE.forward` computes `pair_node_energy` and never adds
it), so the model gives the energies it was fitted to. Before, the export always added the term, scaled with the
interaction energy as in `ScaleShiftMACE` and the merged upstream fix (ACEsuit/mace#1799); the two differed by
6.2 eV on a compressed water molecule.

- `export_model(..., polar_pair_repulsion=True)` and `turbomace-export --polar-pair-repulsion include` keep the
  term, for a model trained with the upstream fix; `False` / `omit` is the default. Both warn
  (`TurboMACEWarning`), and the program records the choice in `meta["polar"]["pair_repulsion"]`. A `PolarMACE`
  without pair repulsion is unchanged and does not warn; `MACE` and `ScaleShiftMACE` keep their ZBL term and
  refuse the argument (`ValueError`).
- `tests/parity/test_polar_pair_repulsion.py`: an open water molecule and a periodic crystal, both compressed into
  the ZBL range, on the reference executor and the CPU and CUDA engines (fp64, exact radial), against mace-torch
  without the pair term and against that plus mace-torch's own ZBL module times the interaction scale (forces and
  stress by autograd). The installed mace-torch must match one convention for all three observables in both
  systems. `make_polar_model(pair_repulsion=True)` builds the synthetic model.
- Docs: `docs/guide/polar.md` (which convention to choose), the known limits in `docs/accuracy.md`, the table
  in `docs/guide/export.md`.

Unreleased (#45): `SumModel` and fixed-charge Ewald, PME and DSF potentials work with native MD and relaxation.
`SwapMonteCarlo` runs batched fixed-composition swaps and alternating Langevin MD sweeps.

Unreleased (#200): fixed a missing shared symbol that prevented freshly built HIP wheels from importing.

Unreleased (#137): fixed-cell PIMD can evaluate a dispersion correction on contracted beads. The run records the full model and correction in its checkpoint.

Unreleased (#23): `MultiGPU` validates the model backends at construction for both single-structure and batched calls.

Unreleased (#386): `tests/parity/test_polar_rotation.py` (slow) measures the rotation error of open-boundary
MACE-POLAR-1-S/M/L models. It rotates SO2, water and an ethanol cation four ways and requires TurboMACE's energy
change and rotated-force residual to equal mace-torch's, on the CPU and on CUDA. It also checks that a NaCl crystal
rotated with its cell is invariant. If a mace-torch release changes graph_longrange's finite-offset l = 1 real-space
evaluation, the test fails. `docs/accuracy.md` gives the measured sizes: up to 4.3 meV and 12 meV/Å with -M, 3.2 meV
and 9.3 meV/Å with -L, and 3e-8 eV with -S. The checkpoints are read from `$TM_POLAR1{S,M,L}_MODEL`.

Unreleased (#372, follow-up of #318): `bench/baselines/emerald-rapids-cpu-controlled-2026-11-15/` adds the Emerald
Rapids 8570 controlled set (the #283 procedure on main 30d33575, the commit of the Ice Lake and Sapphire Rapids sets:
the SrTiO3 matrix on MACE-OMAT-0 medium under `v4`, `v3` and `base`, job 61849856, 19 November).
`python -m bench.report` picks it up, so the CPU types, time-per-call and ISA-module tables of `docs/_generated/cpu.md`
and the README CPU table cover all three CPU types the account reaches, and no generated page says a CPU set follows.

Unreleased (#431): per-atom embedding features and partial constraints in finite displacements.

- A joint embedding's per-atom features are read from `atoms.arrays[name]` (then its aliases; a missing array
  takes the feature's default on every atom, or raises naming `atoms.arrays`) by `compute(Atoms)`, the ASE
  calculator, MD, relaxation, PIMD (`BeadForces` tiles the atom rows over the beads and slices microbatches by atom),
  `bead_energies`, `Vibrations` and `Phonons`; they all refused such models. The rows travel with the atoms, so
  batches, refills, displaced copies and `atoms.repeat` supercells keep them. `driver_features` keeps them per
  structure (`PerAtom`) and `select_features` concatenates the selected structures' rows. `domains=` refuses them
  (`NotImplementedError`): the rows would have to migrate with the atoms.
- `Vibrations` accepts `FixCartesian`, `FixedPlane` and `FixedLine` (it raised for anything but `FixAtoms`). A
  partly constrained atom is displaced only along an orthonormal basis of its free directions (the free axes for
  `FixCartesian`; several constraints on one atom intersect), the Hessian in those directions is assembled with
  ASE's formulas (`nfree` 2 or 4, the Frederiksen correction, symmetrised) and diagonalised mass weighted: one mode
  per free direction. `to_ase()` returns ASE `VibrationsData` with the Hessian in Cartesian coordinates (one extra
  zero mode per constrained direction). Structures with whole-atom constraints only keep ASE's `Vibrations`. Other
  constraints and constrained `Phonons` stay refused, recorded in the capability matrix.

Tests: `tests/interfaces/test_per_atom_features.py` (uniform per-atom spins equal the per-system model; every
frontend against `compute()`; Vibrations and Phonons against ASE's own classes through `TurboMACECalculator`),
`tests/vibrations/test_constrained_vibrations.py` (five constraint sets, both stencils and conventions, against the
whole-atom path's Hessian projected on the free directions and the analytic Hessian).

Unreleased (#429, LAMMPS): polar models run in `pair_style turbomace` on CUDA; the library refused them. New keywords
`charge` and `spin` give the whole structure's total charge and spin multiplicity; the box is passed every step
(NPT). As under `domains=` (#427), each rank's long-range sums over its owned atoms are all-reduced over the ranks,
now through `MPI_Allreduce` (host-staged, or on the device with `gpu_aware yes`), and the per-k-vector strain terms
count on rank 0. The LAMMPS C table is version 8: `set_polar` (cell, periodic flags, charge, spin, the all-reduce
callback) and `tm_model_info.long_range`. Polar models need a box periodic in all three directions (open and slab
boxes sum in real space over pairs of atoms, which would need every atom on every rank), and refuse an external
field, the CPU and Metal engines, the KOKKOS style and per-atom virials. The native `.tmace` reader now records the
model's harmonics frame (`Lowered::sh_yzx`, from `meta.sh_frame`) and `add_ops` sets it: a PolarMACE loaded by the
LAMMPS library computed its harmonics in (x, y, z) before (no polar model could load there). Tests:
`test_lammps.py::test_lammps_polar_model_matches_turbomace` (CUDA and host-staged exchange, one and two ranks),
`test_lammps_polar_model_needs_cuda_and_a_periodic_box`, and `tests/export/test_tmace_reader.py` (the frame).

Unreleased (#429, LAMMPS): per-atom virials (`compute stress/atom`) with `pair_style turbomace` on the CPU and
CUDA; the pair style raised for them. Each edge's vector times dE/dvec, symmetrised, goes half to its sender and
half to its receiver (mace-torch's `atomic_virials` convention), ghosts included: LAMMPS sums them back to their
owners. The engines compute them when asked (`set_atom_virial_output`, also bound in Python), from their own edge
lists in a fixed order, and scatter them to the caller's atom order: the CPU engine after its forces, the CUDA
engine after `k_dvec` with graph-sized geometry and per tile (both halves) with per-tile geometry. Polar models
refuse (their long-range strain terms belong to no atom), and a call that asks for them does not replay a CUDA
graph. The LAMMPS C table is version 7: `compute` takes an `atom_virial` output ([rows][6]). The KOKKOS style and
the Metal engine still raise for per-atom virials. D4 stays unavailable in LAMMPS (its EEQ charges are a global
solve), recorded in the capability matrix. Tests: `tests/interfaces/test_atom_virials.py` (engines against
mace-torch, CUDA receiver tiles with and without per-tile geometry, polar refusal) and
`test_lammps.py::test_lammps_per_atom_virials_match_mace` (CUDA, staged and CPU pair styles on one and two ranks).

Unreleased (#445): polar models compute their edge geometry and harmonics per receiver tile on CUDA
(`tile_geometry`), like other models; they kept them graph-sized. The wrong energies that per-tile geometry gave
were not a long-range problem: PolarMACE's harmonics are of (y, z, x) (`set_sh_frame`), which `k_geom` honoured, but
the per-tile harmonics kernel (`k_sph_edges`) and the per-tile dE/dY folds (`k_tile_dvec`, `k_dvec_add`) used
(x, y, z). They now take the frame too, through one helper shared with `k_dvec`. The long-range dE/dpos and strain
terms are added after a call with per-tile geometry again (`k_sub_perm3`, `k_add_sym9`). Non-polar models run the
same arithmetic as before. Test: `tests/backends/cuda/test_cuda_polar_tiling.py` asserts `geometry_tiled` again.

Unreleased (#440): the CPU variant of the LAMMPS tests compares with the CPU engine
(`tests/support/lammps_helpers.reference_device(variant)`); on a GPU node it compared with the CUDA engine, whose fp64
forces differ by about 5e-10 eV/Å through summation order, above the 1e-10 tolerance. Against the CPU engine, the
attention model's fp64 pressure (7e9 bar for the synthetic model) differed by 1.4e-12 relative, above the old bound
of 1e-12 relative; the fp64 pressure bound is now 1e-11 relative (with the 1e-6 bar floor), still ten times tighter
than the forces'. `test_lammps_cpu_profile_bit_identical` called a helper the test trim removed (`_model`) and failed
with `NameError`; it uses the `model_path` fixture.

Unreleased (#427, step 4): polar models run with `domains=` (one structure over several GPUs); the engine raised for
owned rows before. Every global sum over the structure's atoms (the structure factors of `lr_feat` and `lr_energy`,
the Fukui totals, and in the backward pass `lr_feat`'s gradient sums and the Fukui gradient sums) is each rank's
owned atoms, ghosts masked out (`SysDev::ghost`), all-reduced over the ranks through a new engine callback,
`set_halo_allreduce`, that `DomainSystem` provides; a ghost takes no gradient from the long-range ops (its owner's
rank adds it); the per-k-vector and per-system strain terms, which every rank computes alike, count on the first rank
only; and `lr_energy`'s energy-gradient scale is read at the first owned atom. Polar models compute their ghosts'
layer outputs (no ghost skipping). The total charge and spin come from the `ase.Atoms` input; an external field is
refused (`NotImplementedError`), as its energy depends on how each rank wraps its atoms. The capability-matrix row of
#427 is removed. Test: `tests/domain_decomposition/test_polar_domains.py` (two ranks sharing one GPU against one GPU; single points,
as the random-weight test model blows up in MD on one GPU too).

Unreleased (#427, step 3): polar models replay CUDA graphs on small systems (`TM_GRAPH`, below 1280 atoms by
default), as other models do; they ran eagerly before. The long-range ops' host geometry (k-vectors and per-system
data, rebuilt and uploaded only when the graph, cells, periodicity or cutoff change, and the field upload) moved into
`geometry_host`, which `lr_prepare` runs before every pipeline, so a capture never contains those synchronous uploads;
the per-call power tables stay in the pipeline. The per-system inputs (cells, periodicity, total charge, spin, field)
are tracked as `lr_epoch`, a ninth entry of the graph key: a change runs directly once, uploading the new values, and
the next call captures again. Under NPT the cell changes every step, so those runs keep running directly. Non-polar
models have the same key values as before (the epoch stays 0). Test: `tests/backends/cuda/test_cuda_polar_graphs.py`.

Unreleased (#427, step 2): polar models run with receiver tiles on CUDA, set with `engine.tile_rows` or chosen
automatically when the untiled plan does not fit; both raised or were skipped before. For a polar model only, a tiled
layer ends before its first long-range op (`fukui`, `lr_feat`, `lr_energy`, `node_mlp`, `dot_uvu`, `scale_uvu`): the
conv and the row-local ops before it run tile by tile, the long-range stage runs on the whole system after the
tiles. So every conv can be tiled. The edge geometry and harmonics stay graph-sized for polar models: with
per-tile geometry the long-range stage gave wrong energies, a cause not yet found (#427). The tile and checkpoint
choosers count the long-range buffers a call still has to allocate (`lr_need_new`).
Non-polar models run unchanged code and plans. `domains=` and graph replay stay unavailable for polar models (#427,
steps 3 and 4). Test: `tests/backends/cuda/test_cuda_polar_tiling.py`.

Unreleased (#427, step 1): polar models run with layer checkpointing on CUDA. `engine.checkpointing = True` raised for
them, and the automatic choice (an untiled call whose plan does not fit) skipped them, so a polar system had to fit
untiled with every layer's internals kept. A replayed layer runs its ops' forward again; the polar ops are pure
functions of their inputs and of the call's cached k-space geometry, so the results are those of the plain call to
rounding (fp64 within 1e-13 relative), and automatic checkpointing gives the forced results bit for bit. The
checkpoint chooser's estimate now includes the long-range buffers a polar call allocates. Tiling, owned rows
(`domains=`) and graph replay stay unavailable for polar models (#427, later steps). Non-polar models run unchanged
code. Test: `tests/backends/cuda/test_cuda_polar_checkpoint.py`.

Unreleased (#431): `Vibrations` and `Phonons` run beyond one rank and one device, and on charged supercells.

- A `MultiGPU` model splits each batch of displaced structures over its devices (`max_atoms` per device).
- Under several ASE MPI ranks, rank `r` evaluates displacements `r, r + size, ...` and every rank gathers all the
  forces (in-place sums of 256 displacements at a time), so each returns the full result. `checkpoint_dir` with
  several ranks raises `NotImplementedError`.
- Replicated phonons of a joint-embedding model or a charged D4 model give the N-cell supercell the total charge
  N q and the spin multiplicity N (M - 1) + 1 (every cell's unpaired spins aligned); a neutral closed-shell cell is
  unchanged. They raised `ValueError` before.

Constraints keep ASE's rules (Phonons: none; Vibrations: `FixAtoms`) and stay open in #431. Tests
(`tests/vibrations/test_displacement_scaling.py`): the supercell scaling, two and three thread-backed ranks against
one rank for Vibrations and Phonons (including a failure on one rank), and a `MultiGPU` model against one device
(CUDA).

Unreleased (#429, LAMMPS): models with a total-charge and spin embedding run in `pair_style turbomace` once the
charge and spin are fixed at export: `turbomace-export ... --total-charge Q --total-spin S`, or
`turbomace.embedding.fix_features(program, total_charge=..., total_spin=...)`. The embedding's constant row is
folded into the element table (the first layer is a table lookup by element), so the copy has no per-atom input
and gives the original model's results with `atoms.info` set to those values. The pair style's error for such a
model says so. `docs/guide/lammps.md` describes D3 through LAMMPS's own `pair_style dispersion/d3` with
`hybrid/overlay` (untested here); per-atom virials, D4 and polar models in LAMMPS stay open in #429.

Unreleased (#428): D4 dispersion runs on slabs and wires (partially periodic cells), on every backend; it raised
`ValueError` before. The coordination-number, pair and three-body sums run only along the periodic directions, so
no images interact across the vacuum (as D3 already did). The EEQ charge model keeps its 3D Ewald sum for any
periodic cell, as dftd4/multicharge does. dftd4 4.2.0 treats a partially periodic cell as fully periodic in every
sum; with vacuum longer than the cutoffs (31.75 A for the pair sum) the two agree, and the existing reference rows
(fully periodic, nonperiodic) are unchanged. Host (`host_context.cpp`) and CUDA (`d4_context.cu`) change the same
two lines: the neighbour lattice and cache take the input's periodicity. Tests
(`tests/dispersion/test_dispersion_partial_pbc.py`): nonpolar slabs and wires do not depend on their vacuum and
equal the periodic (dftd4) result beyond the cutoffs, a polar hBN slab equals the periodic result at long vacuum,
forces are the central-difference derivative of the energy, and CUDA matches the host.

Unreleased (#430): three options that `domains=` rejected now run over the ranks.

- `Relaxation(..., domains=...)` takes the linear cell variables `UnitCell` and `StrainCell`, through the filters'
  own `gradients` and `advance` on the one system (`NoCell`, `ExpCell` and `FrechetCell` run as before).
- `MD(..., domains=...)` runs `Contour(ContourExploration(...))` (the domain state now carries the potential
  energy it reads) and checkpoints ensembles with per-atom state, such as its directions: the state is written with
  each rank's atoms (`DistributedAtoms.extra`, `x_*.npy` in the rank's part), moves with them at migrations and
  load balancing, and is restored on resume, also on a different grid.
- Constraints with a `DistributedAtoms` input bind to the structure gathered from the ranks once at the start
  (numbers, masses, unwrapped positions, cell); the constraint calls gather the full arrays anyway.

The capability-matrix row of #430 is removed. Tested with two ranks sharing one A100
(`tests/domain_decomposition/test_domains_options.py`).

Unreleased: MACE-POLAR-1 (S and M) runs with forces in fp64 on CUDA. The first call that asked for forces raised
`NVRTC receiver kernel launch failed`: fp64 receiver kernels take one channel per thread, so a block has C threads
(rounded up to a power of two), and polar's 257-512-channel first layer needed 512 threads x 134 registers, more than
the 64K registers of a block (`TM_RECV_CPT=2` was the workaround). A layer whose compiled receiver kernels cannot launch
that many threads is now compiled again with two channels per thread; layers that fit keep one, so other models run
the same code and give the same bits (MACE-OFF24 medium and MACE-MH-1 unchanged). Benzene crystal and molecule against
mace-torch fp64: energy within 9e-8 meV/atom, forces 1.5e-4 meV/A, stress 5e-6 meV/A^3. The launch error now names the
CUDA error, the channel count, threads per block, registers and shared memory, and receiver launches above 48 KB of
shared memory opt in to the larger limit as the forward kernels do. New test: `test_cuda_conv_recv_wide.py`.

Unreleased (#355): path-integral runs reject a HIP model with `NotImplementedError` (`BeadForces`, so `pimd` and the
isotope free-energy runs alike). Before, nothing rejected one: it took the CPU-tensor path, which has never been run or
qualified on AMD (#269). The capability matrix cell is now **no**, and the matrix lists no known gaps.

Unreleased (#355): `MD(..., domains=...)` and `Relaxation(..., domains=...)` evaluate a joint-embedding model with the
structure's total charge and spin multiplicity, read from the `ase.Atoms` input's `info` as `compute` reads them
(they raised `NotImplementedError` for anything other than charge 0 and spin 1). The embedding is a per-atom input to
the first layer, so every rank passes the structure's row for its owned atoms and ghosts and no exchange changes. A
`DistributedAtoms` input carries no `info` and gets the defaults. Tested with two ranks sharing one A100 against one
GPU (`tests/domain_decomposition/test_embedding_domains.py`). New CUDA tests also run the other #355 frontend fixes on
the GPU (`tests/backends/cuda/test_cuda_frontend_inputs.py`): charge and spin through MD, relaxation, PIMD and
`torch_op.energy` in fp64/fp32, and torch-sim polar evaluation at a nonzero external field.

Unreleased (#355, docs): the capability matrix gains rows for the limits found by the #355 audit that it did not
list: polar models with tiling, checkpointing, `domains=` or graph replay on CUDA (#427), D4 with partial periodicity
(#428), the exporter's model set, `torch_op` gradients other than positions, finite displacements over several ranks
or GPUs and replicated phonons of embedding or charged D4 models (#431), LAMMPS with embedding models, per-atom
virials or dispersion (#429), and `domains=` with UnitCell/StrainCell, per-atom ensemble checkpoints or constraints
without the `ase.Atoms` (#430). Each "no" cell names its guard in the code; the exporter and gradient limits are
listed as intentional boundaries.

Unreleased (removal): the global search package `turbomace.search` is removed, as outside the scope of an inference
engine with batched relaxation and MD drivers. Gone are `search`, `BasinHopping`, `MinimaHopping`, `GlobalSearch` and
`SearchResult`, their re-exports from `turbomace.relax` (`from turbomace.relax import BasinHopping, search` now raises
`ImportError`), the guide page `docs/guide/search.md`, the API page, the row of the capability matrix and
`tests/search`. Relaxation and MD are unchanged. For basin hopping or minima hopping, ASE's `BasinHopping` and
`MinimaHopping` run on the TurboMACE ASE calculator.

Unreleased (#109): on CUDA, graphs from 16384 atoms (`TM_MORTON_MIN`) order the nodes along a Morton curve of their positions within each system and species, so a structure whose atoms come in random order runs as fast as one in cell order. MACE-OMAT-0 medium on an A100 80 GB (job 61864789, two rounds), atoms in random order: 1.0M atoms fp64 4882 -> 4370 ms per call (-10.5%), fp32 2401 -> 2126 ms (-11.5%); 102k atoms fp64 440.6 -> 419.4 ms (-4.8%), fp32 218.6 -> 207.5 ms (-5.1%). Atoms already in cell order run as before (102k: within 0.2%), and the arena is the same size. The order is internal: forces, per-atom energies and every other per-atom output come back in the caller's order (`test_morton_outputs_follow_the_input_order` checks a permuted structure against the ordered one). Results change at rounding level (summation order). `compute()` passes the positions; `prepare_graph` and `prepare_graph_counts` take `positions=`. `TM_MORTON=0` keeps the input order (A/B), `1` sorts any size.

Unreleased (#391, Metal): the float64 host post-processing after the GPU backward (dE/dvec from dE/dY and dE/dr,
the forces and the virial) and the host geometry before the GPU are faster at every size, with bitwise the same
results. Apple M1 Max, MACE-MP-0 medium,
rattled diamond, energy + forces + virial through `compute_graph`.

- **Speed:** dE/dvec runs four edges at a time (the spherical-harmonic gradient evaluated in 4-lane float64 vectors
  with the model's lmax as a constant: 0.84 -> 0.42 ms at 77k edges); the force sums run in parallel from 512 atoms
  (`par_for` ran them serially below 2048 atoms) and the virial chunks in parallel (they always ran serially, as
  `par_for` treats fewer than 2048 items as serial) with each system's sums in registers (0.37 -> 0.1 ms). Host
  post-processing (`TM_TIMING=1`, medians of 30 calls) 0.46 -> 0.25 ms at 512 atoms, 1.32 -> 0.58 ms at 1728, 2.85
  -> 1.02 ms at 4096. Wall time per call (100 interleaved pairs, median paired difference [p25, p75]): -0.24 [-0.46,
  -0.14] ms of 7.7 ms at 512 atoms, -0.84 [-1.17, -0.43] ms of 21.9 ms at 1728, -1.83 [-2.12, -1.52] ms of 48.1 ms at
  4096; also lower at 64 and 216 atoms.
- **Host geometry:** the edge checks run in parallel (the serial check then runs from the first invalid edge any chunk
  found, so the error is unchanged: the first invalid edge in edge order) and the edge harmonics four edges at a time
  in 4-lane float64 vectors. Against the previous build (separate processes, `TM_TIMING=1`, medians of 100 calls):
  host-prep 0.31 -> 0.25 ms at 512 atoms, 0.91 -> 0.52 ms at 1728, 2.27 -> 1.10 ms at 4096 (`TM_PROFILE=1` "host
  geometry" 0.33 -> 0.26, 0.88 -> 0.52, 2.22 -> 1.14 ms; "host forces" 0.50 -> 0.30, 1.34 -> 0.59, 2.90 -> 1.09 ms),
  and with both changes wall time per call 7.61 -> 7.41 ms at 512 atoms, 22.08 -> 20.65 ms at 1728, 48.22 -> 45.22
  ms at 4096. `TM_METAL_HOST_POST=0` gives the previous loops, but its host-prep is 0.07-0.27 ms slower than the
  previous build's, so an in-process A/B with it overstates the gain by about that much (100 interleaved pairs,
  median paired difference [p25, p75]: -0.07 [-0.09, -0.04] ms at 64 atoms, -0.31 [-0.45, -0.13] ms at 512, -1.41
  [-1.75, -1.12] ms at 1728, -3.40 [-3.74, -3.16] ms at 4096).
- **Results:** unchanged bit for bit (same float64 operations in the same order per edge, atom and virial chunk;
  `tests/backends/metal/test_metal_host_post.py` compares energies, forces and dE/dstrain against the previous loops,
  `TM_METAL_HOST_POST=0`, on every synthetic architecture, lmax 1-4, the yzx harmonics frame and multi-system graphs,
  and the geometry errors of large graphs).
- Measured and left alone: computing the harmonics' gradient on the host while the GPU runs (stored per edge, 30 MB at
  77k edges) makes the contraction after the GPU memory-bound (0.65 ms against 0.42 ms for the vectorised recompute);
  eight edges per step is no faster than four.

Unreleased (#391): the Metal engine reaches feature parity with CUDA for single-GPU work on Apple silicon (fp32).
Measured on an Apple M1 Max with MACE-MP-0 medium; the archive is `bench/baselines/m1max-2026-11-17/`.

- **Builds on macOS again** (#392): main had stopped compiling with Apple clang. A vexing parse in `neighbors.cpp`
  and the Objective-C `NO` macro meeting a template parameter in `symcon_host.hpp` both broke the build.
- **Models:** polar (MACE-POLAR) models (#395; the six long-range ops run on the host in float64, as on CPU and
  CUDA), D3/D4 dispersion as a host float64 correction (#396), and `radial="exact"`, with the fallback to it when
  the spline tables exceed `spline_mem_budget` (#394).
- **Frontends:** PIMD (#397), LAMMPS `pair_style turbomace ... device metal` on one rank (#401), and MD/relaxation
  state as float32 `mps` tensors from 1024 atoms per call for MD, 6144 for relaxation and 192 for BFGS
  (`TM_METAL_STATE`; #411).
- **Graphs:** engine-owned graphs (`prepare_graph`) and a cell-list neighbour search on the GPU (#400).
- **Speed:**
  - The fused `nl_gate` (#393).
  - One symmetric-contraction kernel per output block, with 4-atom tiles (#402): +7-19% end to end.
  - Reuse of MPS GEMM objects and chunked command-buffer commits (`TM_METAL_REPLAY`), with a small-GEMM kernel
    (`TM_METAL_FAST_GEMM`; #417).
  - One launch per linear layer (`TM_METAL_LIN_FUSED`; #418): a 64-atom call is 26% faster, 216 atoms 12%, 512 atoms 4%.
  - TurboMACE on Metal is 1.9-2.2x Symmetrix-XL `d85c905` on Metal at 64-1728 atoms.
- **Tests and CI:** the Metal CI job fails the build again (#398). The macOS arm64 bit-exact failures are fixed
  (#399). `docs/reference/capabilities.md` lists every backend's support and is checked by a test (#412).
- **Not done:** graph replay of the whole call (MPS kernels cannot go in an indirect command buffer), receiver tiling
  and checkpointing (less useful with unified memory), and a faster convolution: its passes are bound by streaming
  the spline coefficients, and fusing the receiver and sender passes was slower.

Unreleased (#281, arm64 CPU): the edge-tiled conv forward kernel (`TM_CONV_TILE=1`, #316) is now the default in
arm64 builds, in fp32 and fp64, and `TURBOMACE_NATIVE=ON` compiles with `-mcpu=native` on arm64. Apple M1 Max, 10
threads, MACE-MP-0 medium, rattled diamond, energy + forces + stress through the ASE calculator.

- **Speed:** the conv forward per call (mean of 2-3 interleaved runs per build) at 512 atoms 4.28 -> 3.76 ms in fp32
  and 7.07 -> 6.65 ms in fp64, at 1000 atoms 8.93 -> 8.05 ms and 13.79 -> 12.77 ms; lower at 64 and 216 atoms as well.
  The conv forward is 15-20% of a step. `bench.compare_serial` (5 interleaved rounds per build, medians): fp32 8,596
  -> 8,718 (64 atoms), 18,893 -> 19,209 (216), 21,954 -> 22,523 (512), 23,824 -> 23,713 (1000) atom-steps/s; fp64
  7,584 -> 7,435, 11,322 -> 11,378, 11,766 -> 12,263, 12,243 -> 12,396: -2% to +4%, within the round-to-round spread
  (up to 10%).
- **Results:** unchanged bit for bit (`TM_CONV_TILE=1` keeps the per-edge kernel's sums;
  `test_cpu_conv_tile_bit_identical` passes on arm64 in both precisions). `TM_CONV_TILE=0` gives the previous kernel.
- **Build flags:** Apple Clang (21) targets `apple-m1` by default on arm64 macOS. On the M1 Max, `_core` built with
  no flag, `-march=native`, `-mcpu=native` or `-mcpu=apple-m1` had identical machine code, so generic macOS arm64
  wheels lose nothing to CPU tuning there and no default flag was added (on later Apple chips `-mcpu=native` may
  select a newer CPU model; not measured). On other arm64 compilers `-mcpu=native` also sets the tuning (GCC's
  `-march=native` sets the instruction set only).
- Measured and left alone on the M1 Max: the packed-weight linear kernel (`TM_LIN_KERNEL=1`) is 2.7x slower than
  Accelerate in the linear ops (kept off); `TM_CONV_TILE_EDGES`, `TM_CONV_CHUNK`, `TM_SYMCON_REGACC` and 8 instead of
  10 threads gave no step change outside the spread; 16-byte instead of 32-byte vectors (`TM_SIMD_BYTES=16`) did not
  speed up the conv.

Unreleased (#105, defaults): tiled CUDA calls use the device memory they would leave free, by default. `TM_REGEN_ONCE`
and `TM_TILE_DEV_KEEP` (opt-in since #105 round 2) are now on unless set to `0`. MACE-OMAT-0 medium, rattled SrTiO3,
A100-80 in a 240 GB job; every case run with the defaults and with both switches off in one build, identical results
(`bench/baselines/cuda-tiled-defaults-2026-11-17/`).

- **Speed:** `compute()` at 10.0M atoms fp32 24.5 -> 23.0 s per call (4.35e5 atom-steps/s; 73 instead of 54 GiB of
  device memory), 12.0M 30.3 -> 29.9 s; MD at 10.0M 27.5 -> 26.1 s per step; FIRE at 8.0M 18.9 -> 18.1 s per
  evaluation. From 14M atoms fp32 and at 6.5M fp64 there is no room, and with the host offload (from 16M atoms fp32,
  7.5M fp64) both are off: nothing changes there.
- **Capacity:** unchanged. `compute()` at 13-22M atoms fp32 and 6.5-11M fp64, 10.0M and 25.4M calls mixed in one
  process, MD at 13.0M and 20.1M fp32 and 6.5M fp64, and L-BFGS and FIRE relaxations at 2.2-16.1M atoms run with the
  same times (within 0.4%), the same out-of-memory retries (MD at 20.1M: 5 in 6 steps either way) and no workspace
  release for the optimizer.
- A graph of 2^31 edges or more is never materialised (#112: those run with regenerated tiles, as before).
- **Fix at the capacity limit:** the counts-only graph after a host-offload call (#105 round 2) lowered the largest
  system that runs repeated `compute()` calls: 25.89M atoms fp32 ran out of device memory in the second call (25.74M
  runs). `compute()` now repeats such a call once with the stored list and keeps to it for that model: 25.89M runs
  again (128 s, then 124-126 s per call).
- The drivers' counts-only tests (`tests/md`, `tests/relax`) and four tiling tests now also run with `TM_REGEN_ONCE=0`,
  the path of calls with no room for the edges.

Unreleased (#105, round 2): tiled CUDA calls near the capacity limit are 1-2% faster by default, and two opt-in
switches use the device memory a 10M-atom call leaves free for 6% more. MACE-OMAT-0 medium, rattled SrTiO3,
`compute()` with a new neighbour list every call, A100-80 in a 240 GB job, main `e140c456` and the branch alternated
in one job (61986433; `bench/baselines/cuda-tiled-r2-2026-11-17/`).

- **Counts-only graph at the capacity limit** (default): `compute()` now takes the counts-only graph after a call that
  used the host offload too, instead of the stored neighbour list and graph build. 25.4M atoms fp32 91.6-91.8 ->
  89.7-89.9 s per call (2.83e5 atom-steps/s), 13.0M fp64 96.3-96.4 -> 95.1-95.2 s; same 4k- and 2k-row tiles, same
  results; three consecutive calls run at both sizes. `TM_COUNTS_OFFLOAD=0` restores the earlier rule.
- **`TM_REGEN_ONCE=1`** (opt-in): a fully tiled call on a counts-only graph materialises the edges once (5 bytes per
  edge) instead of regenerating them in each of the four passes, when they fit beside the plan, a whole tile's dE/dH
  rows, the next neighbour search and a 3 GiB reserve. **`TM_TILE_DEV_KEEP=1`** (opt-in): the tiles of a host-keep
  layer that the pinned budget leaves to replay keep the same values in free device memory instead and skip the conv
  chain in their replay. Both bit-identical. 10.0M atoms fp32: 24.51-24.54 s per call (main and the branch's
  defaults) -> 23.01-23.07 s with both (4.34e5 atom-steps/s; 3.6 GiB of edges and 59 tiles in 15 GiB), 22.43-22.53 s
  (4.45e5) with `TM_TILE_HOST_SHARE=0.5` as well (main with that share: 23.17-23.24 s). Each alone (job 61982350):
  23.76-23.80 s and 23.63-23.66 s. At 6.5M fp64 and at the capacity limit there is no room and nothing changes.
  They are opt-in because they change the device memory a call uses (73 instead of 54 GiB at 10M atoms).
- The 4.5e5 atom-steps/s target of #105 at 10M atoms fp32 is not reached with the defaults (4.08e5) and is within 1%
  with the opt-in switches and half the host memory for the host keep.
- Measured and not kept (`TODO.md`): a node arena mapped with CUDA virtual memory and trimmed instead of released
  before the neighbour search (25.4M atoms: +1% when the whole arena is mapped again, no gain beside the counts-only
  graph), 64k-row tiles (10M atoms -0.5%, rounding-level), Morton-sorted atoms (10M atoms -1.3%, 25.4M -0.4%; left to
  #109, which puts a spatial key in the graph build).

Unreleased (#387): MD with `domains=` now stops a run whose atoms move more than 10 A in one step, the test #382 gave
the batched driver (the same constant and reason, imported from it). Before, such a run with finite energies ran to
its end: 216 H2O with MACE-MP-0 medium at 3 fs with hydrogen mass repartitioning reached 1e13-1e17 K over one and two
domains with `failed=False` (`MD(..., domains=)`) or a normal return (`run_md`). The ranks put the largest `|v| dt`
into the reduction of the skin check they already make every step (no extra communication or host sync), so every
rank stops at the same step, before anything of that step is written: `MD(..., domains=)` returns `failed=True` with
a warning naming the step and the reason, `run_md` raises `FloatingPointError` as for non-finite values. The same
water box now stops at step 38 (one domain) and 41 (two domains); `run_md` at step 39. Healthy runs are bit-identical
to before (log, positions, velocities, rebuilds; one to three ranks, `MD` and `run_md`; runs with time-based `balance`
are not repeatable on main either and were not compared); speed unchanged within run-to-run noise (-0.1% to +1.4%).

Unreleased (#118, round 2): neighbour-list rebuilds of `turbomace.relax` and `turbomace.md` on CUDA are slightly
cheaper, with bit-identical results, and where a rebuild's time goes is measured in wall time. The issue's targets are
not met: the rebuild window stays at about 1.0-1.15 ms of host time in the 256-structure relaxation, and nothing here
gains 3%.

- **Kept:** the device graph build reads its index check with its final host copies (one synchronisation per rebuild
  instead of two; `TM_GRAPH_CHECK=0` for the old order; the build kernels clamp invalid indices, and an invalid graph
  still gets the host build's exact error), and the skin reference keeps views of the frames and inverses in the
  search's uploaded bin table instead of copying positions and cells and uploading the inverses (`TM_SKIN_TABLE=0`).
  MACE-OMAT-0 medium on an A100-80, main and the branch alternated in one job (job 61981311), median wall time of nine
  runs: 256-structure relaxation fp32 FIRE + ExpCell 2663 -> 2629 ms, L-BFGS + NoCell 1790 -> 1782, fp64 3722 -> 3699
  and 2374 -> 2357; 64 small cells in one MD batch NVT 1938 -> 1934, NPT 1913 -> 1908; SrTiO3 135 atoms 855.0 -> 853.8.
  Under 1.5%; the fastest runs of main overlap the branch's range in five of seven cases.
- **Where a rebuild's time goes** (`bench/baselines/cuda-rebuild-r2-2026-11-17/`, CUDA events at every evaluation):
  in the relaxation a skin rebuild costs 2.4 (fp32 L-BFGS + NoCell) to 7.2 ms (fp64 FIRE + ExpCell) of wall time, of
  which the host window is 25-40%; the rest is the engine's first call on the new list (it runs directly: 3.7 ms
  against 1.5 ms for a replayed call, fp32 FIRE) and its second (the graph capture, 2.9 ms). In MD of 64 small cells a
  rebuild costs 1.0-1.2 ms. That first and second call are the next lever (`TODO.md`).
- **Measured and not kept** (numbers in the baseline's README and `TODO.md`): the small search in one native call
  with its fill launched before the edge count is read (0.3-1% slower: the host then waits for the fill), its launches
  as a CUDA graph (no gain), a speculative search for MD steps that are known to rebuild (no gain; in relaxation it
  cannot pay), an adaptive skin that widens itself when lists are short-lived (1-5% faster with frequent rebuilds,
  3.5% slower on liquid water), and a cluster-pair list (not built: the search is 0.7-1.4% of a step at 512-5000
  atoms).
- **The skin, measured further:** at 135-2560 atoms the best skin is the smallest that removes most rebuilds, which
  depends on temperature and time step as much as on size (1.25 A beats 1.0 A by 1.5-5% at 600 K and 2 fs, loses up
  to 2.3% at 300 K), so `skin="auto"` keeps its rule. It is faster than 0.5 A in every MD run measured beyond round 1:
  liquid water (192 atoms -2.5%, 648 atoms -0.3%), a Si cluster (-7%), C60 (-12%), 8 C60 (-3%), NPT (-6 to -13%), fp64
  (-2 to -7%); one long fp64 relaxation of 320 atoms is 0.6% slower (its fp32 twin 0.8% faster). On the CPU, 0.5, 0.75
  and 1.0 A are within noise at 64-1080 atoms (16 threads), so `"auto"` stays 0.5 A there.

Unreleased (#382): `MD` now fails a structure whose atoms outrun the integrator while its energies and forces stay
finite. Before, a structure failed only on a non-finite energy or force, or when its positions went beyond 1e7 A and
the neighbour search raised. In the #364 runs, 216 H2O with MACE-MP-0 medium (fp32, A100) at 3 fs with hydrogen mass
repartitioning heated to about 1e16 K and all 8 replicas ran 50 ps with `failed=False`. A structure now also fails
when an atom moves more than 10 A in one step (`|v| dt`, read with the skin check at each host sync and at the end of
the run), with a warning that names the reason; the rest of the batch goes on from the step before, and a speculative
chunk that ends too fast is taken again step by step from its start, so the failing step is that of `TM_MD_SYNC=1`.
The same 8 replicas now fail at steps 27-74 (2.3e4 to 8e8 K at the last completed step). Stable runs stay far below the
limit: the largest per-step displacement over 3000 steps of 8 replicas was 0.098 A at 1 fs, 0.154 A at 2 fs with mass
repartitioning, and 0.161 A for water heated to 5000 K at 0.5 fs; a 10 keV hydrogen recoil at 0.01 fs moves 0.14 A.
The neighbour-search failure's warning now reads "blew up (positions non-finite or beyond 1e+07 A; the neighbour
search raised ...)". Healthy runs are bit-identical to before with the same host syncs (CPU and A100, `TM_MD_SYNC` 1
and 16, step graphs on); MD speed unchanged within 1.5% on the CPU and 0.05% on the A100.
`tests/constraints/test_constraints_symmetry.py::test_npt_with_rigid_dimers_keeps_the_bonds` was itself such a run
(50 GPa on a dilute dimer gas, T to 1e14 K) and now uses 0.5 GPa (the volume still falls by a third, bonds exact).

Unreleased (#118): small-cell MD on CUDA is 4-22% faster per step by default. `turbomace.md`, `turbomace.relax` and
the ASE calculator take `skin="auto"`, and small engine graphs are built on the device.

- **MACE-OMAT-0 medium on an A100-80, fp32, NVT at 600 K, 2 fs, ms per MD step with each tree's defaults** (main
  `d647c6e9` and the branch alternated in one job; `bench/baselines/cuda-md-skin-2026-11-16/`): SrTiO3 5 atoms
  0.494 -> 0.394, 40 atoms 0.678 -> 0.598, Si 64 0.600 -> 0.468, SrTiO3 135 0.932 -> 0.864, Si 216 0.903 -> 0.799,
  SrTiO3 320 1.371 -> 1.315, Si 512 1.404 -> 1.326. Disordered, diffusing Si at 3000 K (216 atoms): 0.934 -> 0.889.
  Unchanged from about 1000 atoms: SrTiO3 1080 3.24, 64 small cells in one batch (1067 atoms) 3.26, SrTiO3 5000
  11.0.
- **ASE Langevin MD through the calculator** (600 K, 2 fs, ms per step): Si 64 1.55 -> 1.39, SrTiO3 135 1.94 ->
  1.76, 320 atoms 2.48 -> 2.33, 1080 atoms unchanged (4.9).
- **`skin="auto"`, the new default of `md`, `relax` and `TurboMACECalculator`:** 1.0 A on a CUDA model when an
  engine call has under 1024 atoms, 0.5 A otherwise (larger calls, the CPU and other devices, `domains=`,
  torch-sim). A small GPU call is limited by its launches, not by its pairs, so the wider list costs little and
  removes most rebuilds (Si 64 at 600 K: 93 -> 1 per 1000 steps; SrTiO3 135: 135 -> 44). The drivers go by the
  atoms of one engine call (all structures, or a batch within `max_atoms` and `max_systems`) and report the value
  as `stats.skin`; the calculator goes by the structure. A number is taken as given, as before.
- **What changes for a run that relied on the default:** on CUDA under 1024 atoms the list reaches 1.0 A past the
  cutoff instead of 0.5 A. Pairs beyond the cutoff contribute nothing, so energies and forces agree to rounding
  (the order of the sums changes) and trajectories diverge as they do between any two such runs. Pass `skin=0.5`
  for the earlier list.
- **The cost where no rebuild is saved:** a single ASE calculation on an unchanged or slightly moved structure is
  1-2% slower at 64-320 atoms (135 atoms 0.938 -> 0.950 ms) and unchanged at 40 and from 1080.
- **Relaxations:** one short relaxation of 64-320 atoms shows no measurable change (rebuilds 5-7 -> 2-4 in 20-77
  steps; the run-to-run spread is larger than the difference). Batches of 1024 atoms and more keep 0.5 A, so the
  batched relaxation benchmarks are unchanged.
- **`TM_DEVICE_GRAPH_EDGES` defaults to 256 (was 4096).** Since `prepare_graph` lost its own synchronisation the
  device build takes 0.13 ms at any small size against 0.22-0.30 ms on the host. `compute()` at 40 atoms 1.245 ->
  1.213 ms and at 64 atoms 1.150 -> 1.085 ms; the ASE calculator with `skin=0` 1.85 -> 1.78 and 1.81 -> 1.74 ms.
  Identical results.
- **Measured and not kept:** capturing the CUDA graph on the first call after a rebuild instead of the second. The
  host time of the first calls fell by 0.19 ms per rebuild and the run time did not move (the direct pass launches
  kernels while the GPU already runs them).
- **Not reached from the issue:** a rebuild window under 1 ms for the 256-structure relaxation (1.02-1.15 ms,
  unchanged here) and 3% on batched fixed-cell NVT (1.0% so far). Those batches are above the 1024-atom limit: the
  64-cell batch of 1067 atoms runs as before.

Unreleased (#105): tiled CUDA calls that keep only part of their tiles in host memory are 4% faster. Results are
unchanged.

- **MACE-OMAT-0 medium, SrTiO3, A100-80, a new neighbour list every call, in a job with 240 GB of host memory**
  (main `9dc6bba5` and the branch alternated in one job, three timed calls each;
  `bench/baselines/cuda-tiled-host-keep-2026-11-16/`): 10.0 million atoms fp32 25.5 -> 24.5 s per call (3.92e5 ->
  4.08e5 atom-steps/s; the two runs of each tree agree within 0.1 s), 6.5 million atoms fp64 33.6 -> 32.3 s (1.95e5
  -> 2.02e5). Energies and the summed force magnitudes are equal to the last digit.
- **The host-keep budget goes to the layers in order of replay saved per kept byte** (`hk_select`; the layer with the
  wider conv first: its replay costs 2.4 times the other layer's per kept byte on OMAT-0 medium). A budget that
  holds only some tiles now keeps one layer whole instead of every layer in part. The pinned memory is the same (59
  GiB at 10.0 million atoms, 237 tiles kept against 236).
- **`TM_TILE_HOST_SHARE`** sets the share of the available host memory the budget takes. The default stays a
  quarter. `TM_TILE_HOST_SHARE=0.5` keeps twice the tiles for twice the pinned memory: 10.0 million atoms 23.2 s per
  call (4.32e5 atom-steps/s) with 119 GiB pinned. The two ends on the branch: no host keep (`TM_TILE_HOST=0`) 27.2 s,
  every tile (`TM_TILE_HOST=1`, 153 GiB) 22.9 s (4.38e5).
- **Capacity is unchanged:** 25.4 million atoms fp32 (91.7 s per call) and 13.0 million atoms fp64 (96.3 s) run
  three consecutive calls. These calls use the host offload, not the host keep.
- **Not reached:** the issue's target of 4.5e5 atom-steps/s at 10.0 million atoms (4.08e5 by default, 4.32e5 with
  half the host memory, 4.38e5 with every tile kept: the host keep alone does not reach it).

Unreleased (#362): batched replica exchange in `turbomace.md`. `MD(...).run(replicas, temperature=ladder,
exchange=ReplicaExchange(interval, groups))` runs the replicas of each group in one batch and every `interval` steps
tries to swap the temperatures of neighbouring rungs (pairs (0,1), (2,3), ... and (1,2), (3,4), ... in turn), accepted
with `min(1, exp((b_i - b_j)(U_i - U_j)))` (Sugita and Okamoto 1999), plus `(b_i - b_j) P (V_i - V_j)` under NpT
with `CRescale` or `BerendsenBarostat` (Okabe et al. 2001). An accepted swap moves the targets and the thermostat's
state and scales the velocities by `sqrt(T_new/T_old)`. Decisions are device work at the end of the step (no extra
host sync); the random number of each attempt is a hash of (seed, step, group, pair), so with `noise="hash"` a group
gives the same swaps in any batch, on any device of a `MultiGPU` (which keeps a group on one device) and for any
`TM_MD_SYNC`. The log's `target_temperature` is the temperature each structure holds; `MDResult.exchange` has the
ladder and the attempts and acceptances per pair. Not with `domains=`, `Ramp`, ensembles without a thermostat, or
barostats with their own state (`MTK`, `Melchionna`, `LangevinPiston`, `MonteCarloBarostat`).

- **Tests** (`tests/md/test_md_exchange.py`): the swap rule and the pV term on injected energies; detailed balance
  of the exchange chain in the driver (fixed energies, every attempt's acceptance against `min(1, exp(D))`, equal
  fluxes both ways, the Boltzmann weights of the 24 ladder assignments, measured within 0.0023); harmonic
  oscillators (the Gamma moments of U at four temperatures) and an asymmetric double well (well populations and
  `<U_x>` at four temperatures against quadrature; without exchange the coldest replicas stay in their starting
  well); batch,
  ordering and MultiGPU-split invariance; speculative chunks (`TM_MD_SYNC=16` against 1, bit for bit, also on the
  A100 with a MACE engine in fp64 and fp32); a requeued batch keeps the exchange and chain state; continuation.
  Against i-PI 3.3.1's replica exchange as a black box (slow, `TM_IPI`): well populations, `<U_x>` and `<U>` at
  four temperatures agree within the errors.
- **Throughput** (MACE-OMAT-0 medium, R rattled replicas in one batch with exchange every 50 steps, against R times
  one structure alone; NVT Langevin, 1 fs): A100 fp32 1.68-2.41x at 135-216 atoms, 1.58-1.90x at 512, 1.35-1.46x
  at 1080 (R = 4-8); fp64 1.46-1.88x, 1.40-1.55x, 1.15-1.20x. Ice Lake CPU (16 threads, fp32 and fp64)
  1.17-1.35x at 135-216 atoms, 1.09-1.15x at 512, 1.02-1.07x at 1080. The exchange itself costs 1-20% on the A100 against a plain batch
  of the same replicas (a stateful ensemble does not use the MD step graphs) and nothing measurable on the CPU.

Unreleased (#363): `MD(model, hma=HMA(reference, pressure_shift))` logs the harmonically mapped averaging estimators
of crystals (Moustafa, Schultz and Kofke, Phys. Rev. E 92, 043303 (2015)): `energy_hma`, `pressure_hma` and
`hma_fdr` (`F . dr` from the lattice sites), computed on the device from the forces at each log step. Same means as
`energy` and `pressure`, far smaller fluctuations. Si diamond (216 atoms, MACE-OMAT-0 medium, Langevin NVT, A100):
the energy needs 1250x, 250x and 33x fewer samples for the same error bar at 300, 600 and 1200 K, the pressure
1.5-1.7x; the means agree within one standard error. Fixed-cell NVT at a constant temperature only (not `NVE`, `NPT`,
ramps, constraints or `domains=`); wrong for diffusion or melting (documented, with the melted-Si numbers).
`HMA.fit_pressure_shift` fits the pressure parameter on a pilot run. Off by default: the default log, trajectory and
speed are unchanged (bit-identical to main on an A100; 8.81 vs 8.79 s for 3000 steps of 4 x 216 atoms).

Unreleased (#104): `compute(atoms)` and the ASE calculator on CUDA spend less host time per call. Results are
unchanged.

- **MACE-OMAT-0 medium on an A100-80, fp32, per call** (main and the branch alternated in one job;
  `bench/baselines/cuda-host-calls-2026-11-16/`): at 135 atoms `compute` 1.60 -> 1.49 ms and the ASE calculator
  1.06 -> 0.93 ms, against 0.68 ms for the engine alone (2.2 and 1.4 times the engine; the ASE step through
  `atoms.get_forces()` 1.45 -> 1.28 ms). Si 64: 1.19 -> 1.11 and 0.74 -> 0.61 ms. 1080 atoms: 3.75 -> 3.64 and
  3.19 -> 3.06 ms. fp64 at 135 atoms: 1.89 -> 1.78 and 1.35 -> 1.22 ms. The ASE calculator with `skin=0` (a new
  list every call) at 135 atoms: 2.36 -> 2.17 ms.
- **Structures with a non-periodic axis** (`compute`, fp32): a 135-atom SrTiO3 cluster 1.92 -> 1.26 ms, 320 atoms
  2.33 -> 1.88 ms, a 320-atom slab 2.54 -> 2.12 ms, a 1080-atom cluster 3.82 -> 3.42 ms, four 40-atom clusters in
  one call 1.91 -> 1.23 ms.

- **Neighbour search without a periodic axis.** The GPU search bins a non-periodic axis over the extent of the
  atoms, which it read on the device: about seven small launches and a synchronisation, 0.35 ms per call.
  `compute()` now passes the host positions it already holds and the search takes the extent from them
  (`_host_extent` in `neighbors.py`, `host_extent=` of `batched_neighbor_list`). The host values are used only
  where they are the device's bit for bit, so the bin table and the edges do not change: without a periodic
  axis, or when the non-periodic lattice vector is orthogonal to the others, and up to 16384 atoms. A tilted slab
  keeps the device read. `TM_NL_HOST_EXTENT=0` restores it everywhere.
- **The same for the relax and MD drivers,** whose positions live on the device: one kernel (`k_nl_extent`,
  `_core.nl_extent`) reads the extent of every system of a batch in one block instead of the seven launches, under
  the same exactness rule and for up to 4096 atoms. Per search of a rebuild (cutoff 6.5 A): 16 clusters of 40
  atoms 0.86 -> 0.49 ms, 64 C60 1.13 -> 0.83 ms, a 1080-atom cluster 0.70 -> 0.42 ms, 8 slabs of 320 atoms
  0.95 -> 0.66 ms; 256 C60 (15360 atoms) showed no gain, hence the limit. `TM_NL_EXTENT_KERNEL=0` keeps the torch
  chain. The batched relaxation and MD benchmarks use periodic cells and are unchanged.
- **Which list `compute()` takes.** The GPU list from 128 atoms as before, with the atoms of structures that have
  a non-periodic axis counting half (`_CUDA_NL_OPEN_FACTOR`, `_cuda_gpu_list`): the host list has fewer pairs per
  atom to find there and wins up to about 250 atoms (a 240-atom cluster 1.65 against 1.70 ms, a 320-atom one
  1.93 against 1.87). A call of molecules, clusters or slabs alone therefore takes the GPU list from 256 atoms; a
  periodic cell of 128 atoms with a few molecules beside it takes it as before. Calls that now use the host list
  are one engine call, so `max_atoms` does not apply to them.
- **Packed transfers keep their views.** `CudaIO.stage`, `outputs` and `fetch` keep the views of the last layout,
  so calls on structures of one size no longer rebuild about 15 tensor views each: 6-8% of a `compute` call and
  9-11% of an ASE step at 40-135 atoms, 4% and 2% at 1080. `TM_IO_VIEWS=0` rebuilds them every call.
- **ASE calculator: the copy of the atoms is refreshed in place.** `Calculator.calculate` copies the structure on
  every step (`atoms.copy()`, about 45 us at any size). The calculator now keeps its last copy and writes the new
  values into it while the layout is unchanged (same arrays, shapes and types, no constraints); otherwise it
  copies as before. 3-5% of a step at 40-135 atoms. `calc.atoms` is therefore the same object from one
  calculation to the next (`calc.get_atoms()` still returns a copy), and an object assigned to `calc.atoms` from
  outside is never written to. The calculation directory is checked once per value instead of on every step.
  `TM_ASE_SNAPSHOT=0` copies every time.
- **Measured and not kept:** reading the device graph check's flags at the end of the build for lists the search
  made itself (`prepare_graph` 0.181 -> 0.174 ms at 135 atoms; the paired difference was the 1% that a switch
  doing nothing also showed), and a lower GPU-list threshold for periodic cells (the host list of #311 is faster
  than it was: Si 64 1.21 against 1.34 ms with the GPU list, SrTiO3 90 atoms even).
- Tests: `test_cuda_host_io.py` (the search's edges with and without the host extent, the list choice by size and
  periodicity), `tests/interfaces/test_ase.py` (the refreshed copy equals `atoms.copy()`, through `calculate`,
  `reset` and ASE's own caching).

Unreleased (#371): after a CUDA out-of-memory error, the next call with a graph of the same size no longer keeps the
memory plan chosen while memory was short. The engine's memory choices (tile rows and host offload, checkpointing,
kept tiles, tiled geometry, host keep, the conv gH buffer) are cached by graph size, and the failed call's choices
stayed: `test_neighbor_list_and_engine_work_after_engine_oom` ran 21,952 atoms again with 1024-row tiles and the host
offload instead of untiled, 48.0 instead of 18.8 ms per call on an A100 80 GB, forces up to 3.3e-16 eV/A (relative
1.4e-11) and the virial up to 8.9e-15 eV off a fresh engine's, energy equal, for every later call of that size. An
aborted call now forgets those choices (`forget_choices`, also used by `engine.reserve_external`), so the next call
chooses as a freshly loaded engine and gives its results bit for bit. Calls without an error run the same code as
before. The test runs the fresh engine first, so both see the same free memory on any card, and checks that both use
the same plan. The HIP translation shares the change.

Unreleased (#359): the specialised CUDA convolution forward kernels (`conv_fwd_jit`, NVRTC) are faster, with
bit-identical results.

- **MACE-OMAT-0 medium, SrTiO3, 40,000 atoms, untiled** (one A100-SXM4-80GB, 4 interleaved rounds against main):
  the forward kernels are 8% (layer 2) and 12% (layer 1) faster in fp32, 18% and 17% in fp64. A call is 1.9% faster
  in fp32 and 4.3% faster in fp64.
- **Rattled structure:** 2.0% faster in fp32, 5.5% in fp64.
- **Other sizes** (earlier run of the same kernels): 253k-397k atoms untiled 1.9% / 4.1% (fp32 / fp64); 455k-625k atoms
  tiled 1.9% / 4.0%.
- **MACE-OFF23** (water, 41k atoms): medium 1.8% / 3.9%; small 9.9% in fp32 (forward kernels 32% faster) and 0.6% in
  fp64.
- **Receiver kernels:** their code is unchanged (same SASS), but in fp64 they were timed 1-3% slower in the same
  runs. The whole-call figures above include this.

- The forward kernels are compiled with `__launch_bounds__(128, 4)` in fp32 and `(128, 2)` in fp64. That is the
  occupancy they already had (layer 2: 108 and 174 registers), but ptxas now uses the registers it leaves free (128
  and 216) and issues all of an edge's loads before its arithmetic, instead of interleaving part of them with the
  FMAs. A layer whose forward kernel spills under the bounds is compiled again without them; `TM_CONV_FWD_BOUNDS=n`
  sets the blocks per SM (`0`: none).
- The generator emits every load of an edge (path weights, then each input component once) before the arithmetic and
  loads the next edge's sender and spline location while the current edge computes.
- Found with CompileIQ (#359): the winning advanced-controls files had the same code shape. No CompileIQ, controls
  file or newer toolkit is used; NVRTC 12.6 compiles the kernels as before.

Unreleased (#372, follow-up of #318): `bench/baselines/sapphire-rapids-cpu-controlled-2026-11-15/` adds the Sapphire
Rapids 8480CL controlled set (the #283 procedure on main 30d33575, the SrTiO3 matrix on MACE-OMAT-0 medium under
`v4`, `v3` and `base`, job 61849855) and, in `relax/`, the CPU rows of the batched-relaxation tables (`bench/sweep_relax.py`
with the arguments of the earlier CPU run, 16 threads on one socket, job 61849857). `python -m bench.report` picks
both up: the CPU types, time-per-call and ISA-module tables of `docs/_generated/cpu.md`, the README CPU table, and the
8480CL rows of `docs/_generated/benchmarks.md`. The cost text of the exact-radial fallback notice (`kExactCostCpu`,
text only) now says "about 1.8-2.3x", the range of the Ice Lake controlled set. The Emerald Rapids set came later (entry above).

Unreleased (#318): every CPU figure in the README and `docs/` comes from a run of the present engine (main 30d33575;
main at e8e33df8 has the same CPU engine sources) archived under `bench/baselines/`, or is gone.

- `bench/baselines/icelake-cpu-controlled-2026-11-15/`: the #283 procedure (`scripts/cluster/cpu_gate.slurm`,
  `BASE=CAND`, three interleaved rounds, exclusive Ice Lake 8360Y node, one socket pinned) on a clean worktree: the
  SrTiO3 matrix on MACE-OMAT-0 medium under the default module, `TM_ISA=v3` and `TM_ISA=base` (job 61846955), the
  same cases with `radial="exact"` and the synthetic gate matrix (job 61846956). Against the #283 baseline of the
  roadmap's start (engine 39fc387, same configuration, harness, procedure and node type) a call is 1.41-1.63x as fast
  in fp64 and 1.30-1.46x in fp32 (40-10985 atoms, 1 and 16 threads).
- `bench/baselines/icelake-cpu-advice-2026-11-15/`: the measurements behind the advice in the docs, repeated with
  their archived harnesses: small structures and the OpenMP wait policy (#286 harness, job 61846959), thread scaling
  (#285, job 61846960), two sockets (#298, job 61846961), the LAMMPS CPU pair style (#312, job 61846962), host D3/D4
  dispersion (#317, job 61846963) and the order of the atoms (#301, job 61847093).
- `python -m bench.report` reads several CPU sets (`--cpu-set`, repeatable; absent sets give no figures and a
  sentence that they follow), a comparison with other codes (`--codes-set`), the settings set (`--advice-set`) and
  CPU relaxation runs (`--cpu-relax`, replacing the CPU rows of the A100 relax/MD set; absent: no CPU rows). It writes
  `docs/_generated/cpu.md` (CPU types, time per call, ISA modules, first call, exact radial, against #283),
  `docs/_generated/cpu_codes.md`, `docs/_generated/cpu_dispersion.md` and a CPU table in the README block; `--check`
  covers all of them (`tests/bench/test_report_cpu.py`).
- Docs: the per-change records of what one change gained (#291, #294, #296, #316, #298, #301, subnormal weights,
  the CUDA kernel and MD/relax driver changes, the switch rows of `docs/reference/configuration.md`) are removed from
  `docs/`; they are in this changelog and the sets' own write-ups. Figures not yet recorded here: `TM_CONV_GHBUF`
  9-17% faster per call on MACE-OMAT-0 medium from 135 atoms to 1M in fp32 (to 400k in fp64; 1M atoms fp64 5.25 ->
  4.47 s; 2M atoms fp32 13%), `TM_SPLINE_PLANES` 2-3.5% per fp64 call from 1000 to 1M atoms (A100-80), #296's peak
  memory at 10985 atoms 3.3 GB instead of 23.7 GB in fp64 and 1.9 GB instead of 12.1 GB in fp32.
- Removed claims without a source on the present engine: the CPU comparison with Symmetrix-XL and mace-torch of 4
  November ("1.7x", "1.1-2.1x", "1.06-1.22x", "75x"; the comparison is being measured again with Symmetrix-XL 0.1.2),
  the M1 Max rows (#354), the MI210 speed figures (#366), the RTX 4080 SUPER workstation's polar and PIMD
  figures and the polar table's "16 desktop cores" rows (#367), the PIMD water throughput of the
  ASU Phoenix A100 (#368), the i-PI CPU rates, the PDB conversion rate, and the i7-12700 WSL2 gate reports from
  `docs/` (the reports stay under `bench/baselines/`). `bench/baselines/icelake-cpu.json` (a shared-node record) is
  removed. The Sapphire and Emerald Rapids sets and the 8480CL batched-relax rows are being measured and follow.

Unreleased (#355): the generated HIP sources no longer reference definitions they omit. `cuda_polar.cu` is not compiled for HIP, yet the generated engine called `make_cuda_polar_op`, `lr_begin`, `lr_backward_begin` and `lr_geom_bytes`, so a `_hip` build could not link. The HIP translation now rejects the six polar op kinds by name, so loading a polar model with `device="hip"` raises `ValueError` ("polar (long-range) models are not supported by the HIP backend") instead of failing to link; it drops the long-range calls, which only polar ops enable, and their declarations, so a reintroduced call fails to compile. The translation checks its polar kind list against `make_cuda_polar_op`. CUDA sources are unchanged. Tests: no generated file names an omitted definition (declarations included), every canonical op kind is ported or rejected, the general missing-definition check has no known exceptions, negative controls cover the polar references, and the generated factory is compiled on the host with stub stage factories to check the error.

Unreleased (#355): the CUDA exact radial weight upload (`upload_exact`) marks itself complete only after every upload that can fail, as the HIP translation already did; after a failed upload (out of memory) the next call uploaded nothing and ran with incomplete weights, now it retries. The HIP translation no longer calls `tc_gemm`, the 3xTF32 GEMM of #113 whose definition it removes with the NVIDIA linear kernels: its exact radial GEMMs take hipBLAS, the path `TM_REX_TC=0` selects on CUDA, and the declaration is removed so that a remaining call fails to compile. CUDA results are unchanged. Tests: the fault-injection harness runs the CUDA and HIP functions in fp32 and fp64 with a negative control, and the transpilation tests fail when generated HIP code references a CUDA function the HIP build does not define (the polar entry points of #355 are listed as known).

Unreleased (#113): with `radial="exact"` in fp32 on CUDA, the radial network's GEMMs run on the 3xTF32 tensor-core kernel of the linear layers (`k_lin_tc2`) instead of cuBLAS fp32. MACE-OMAT-0 medium on an A100 80 GB (job 61829124, two rounds): 98,415 atoms 698 -> 636 ms per call (-8.9%), 1,080 atoms 8.0 -> 7.3 ms (-8.8%). The energy error against the fp64 engine goes from 0.9e-6 to 1.3e-6 eV/atom at 98k atoms; the fp32 parity tests against mace-torch pass unchanged. fp64 and the spline path are unchanged. `TM_REX_TC=0` restores cuBLAS (A/B).

Unreleased (#115): the second `compute()` call at the fp32 capacity limit no longer runs out of memory. The first call's outputs (forces, 0.57 GiB at 25.4M atoms) stayed in torch's cache, the next call's inputs were carved out of those blocks, and a block partly in use stays reserved through the `empty_cache()` after the neighbour list, so every later call had a forces-sized block less. `compute()` now empties torch's cache before staging the inputs of calls from 2^20 atoms. MACE-OMAT-0 medium fp32, SrTiO3, A100-80: 25.74M atoms ran one call (the second was out of memory); it now runs three (127.9, 123.4, 123.4 s; free memory after each call 0.56 GiB). `test_repeated_large_compute_keeps_torch_cache_flat` checks that the cache torch holds when the engine starts does not grow across calls.

Unreleased (#115): the CUDA host keep registers its pinned buffer in 128 MiB chunks beside the first call instead of 1 GiB ones (`TM_HK_CHUNK_MB`). Each registration holds the CUDA driver lock, and the call's kernel launches waited behind it, about 40 ms per chunk: MACE-OMAT-0 medium fp32 at 10.0M atoms, the first call over the steady call 4.3% -> 2.8% (same job, two runs each; 256 MiB 3.2%, 64 MiB 2.9%, 32 MiB 4.1%). Copies into and out of the buffer are now split at chunk boundaries (`hk_copy`): a copy across two registrations failed with an invalid argument (64 and 128 MiB chunks at 10M atoms; 1 GiB chunks happened to hold whole slices). Bit-identical.

Unreleased (#115): on CUDA, `load(..., elements=)` prepares the spline tables, symmetric-contraction coefficients and model-specialised kernels while loading (`CudaEngine.prepare`) instead of in the first call; `TM_PREPARE_AT_LOAD=0` restores the old timing. Results are bit-identical (`tests/backends/cuda/test_cuda_prepare_at_load.py`). MACE-OMAT-0 medium fp32 on an A100: first call 0.77 -> 0.32 s at 98k atoms, 2.7 -> 2.3 s at 1.0M, 28.5 -> 28.2 s at 10M (9.4% -> 8.0% above the steady call; job 61727706, second round: the job's first process, a cold start, took 0.90 s to load and 0.90 s for the first call at 98k); `load()` takes about 0.4 s longer, so load plus first call is unchanged.

Unreleased (#113): in tiled CUDA calls with `radial="exact"`, the forward pass computes each tile's radial weights without their distance derivatives. Only the backward passes read the derivatives, and they compute both as before. The forward pass now runs the hidden-layer GEMMs over the value rows only and skips the last layer's dW/dr GEMM. MACE-OMAT-0 medium, 98,415 atoms, A100 80 GB (job 61720800, two rounds): fp32 821 -> 701 ms per call (-14.6%), fp64 1370 -> 1177 ms (-14.1%). The fp64 energy is bit-identical; the fp32 energy changes by 4.9e-11 eV/atom (the value GEMM has half the rows). Untiled calls are unchanged. `TM_REX_VALUES=0` restores the old forward pass (A/B). Profiling for #113 also ruled out fusing the last radial layer into the conv kernels: the radial MLP is 70% of the exact call at 98k atoms and reading the materialised weights is not the cost.

Unreleased (#120): `md(..., domains=)` and `relax(..., domains=)` run on a single rank. A one-domain grid has no exchange directions, and `Grid.neighbours` returned a `(0,)` image array, so `DomainSystem` failed on `image @ cell`; it now returns `(0, 3)`, and `DomainSystem.build` takes the received ghost rows without concatenating an empty list. `test_domain_grid_matches_one_gpu[1]` checks one rank against the plain engine and MD. This is the 1-GPU baseline of strong-scaling runs.

Unreleased, MI210 correctness/direct-copy, strict124 and reversed-order warmed graph/ASE confirmation pass (#218): retain owned HIP host topology uploads for successful nonnegative graph generations, independent of temporary host pointer addresses. Refresh positions/shifts every call; errors, release and resident/prepared entry invalidate readiness. The host API remains synchronous.

- Resident ROCm first-order `torch_op.energy` qualification covers weighted batched VJPs and
  saved-force/caller-stream lifetime. Reject differentiable Cartesian shifts and preserve strict
  version validation instead of coercing version values. Exported weights and higher derivatives
  remain unsupported. Four MI210 GPU cases pass; all four before/after wrapper cost comparisons
  pass the unchanged 3% cutoff (-0.256% to +0.199%). See the autograd qualification report (#251).

Unreleased, MI210-qualified (#246): enable independent host-array inference on multiple HIP devices, preserve result order and feature routing, reject mixed backends, and retain explicit HIP MD/relaxation rejection.

HIP cold spline preparation: serialize batched host MLP evaluations across engines/OpenMP workers only for a resolved dynamic LibSci BLAS provider, after isolating a LibSci 25.09 concurrent DGEMM fault. Cached-table GPU execution and other providers/backends retain their existing paths; cold trained-model two-engine preparation passes with four effective host OpenMP threads per worker.

Unreleased, MI210-qualified: add explicit HIP receiver tiling, retained/replayed tile values and eager/lazy receiver lists (#214/#228/#230). Keep automatic sizing disabled, refresh retention choices after workspace release, retry automatic-retention typed OOM once with replay, and publish exact radial uploads only after all allocations complete.
Unreleased, MI210-qualified (#215): permit explicit host D3(BJ)/D4 corrections with HIP host-array inference, using the existing float64 host component after HIP output readback. Preserve charge/ATM/PBC/output/cache contracts; resident execution remains unsupported for corrected models.

Finished work, newest first. Open work is in `TODO.md`; design notes are in `CLAUDE.md`.
Dates are 2026. Measurements quoted here are from the issue's own runs; the detailed
notes up to early November are in `archive/PERF_NOTES-2026-10.md`.

### Gaudi2: device-resident loops rebuild their skin lists on a thread (#168, step 2)

- **What.** `md_nve`, `md_nvt` and `relax_fire` start preparing the next skin list (neighbour list, grouping,
  device-geometry arrays: about 11.6 ms at 864 atoms) on a background thread once an atom has moved 0.6 of half the
  skin, keep stepping on the current list, and swap the new one in once an atom has moved 0.8 of it, waiting for
  the thread if needed: u on the card becomes the positions minus the new reference (rebuilt at once if the atoms
  have already moved half the skin from the new reference). The swap step depends on the trajectory alone, so runs
  repeat bit for bit (swapping as soon as the thread finished gave run-to-run differences of 3e-7 Å). A build starts only after a resident replay, so the steps it
  overlaps replay without the dry pass and read none of the model state it writes.
  `model.resident_async_rebuild = False` turns it off; `model.last_resident_stats` counts rebuilds and swaps.
- **Accuracy.** Against the synchronous rebuild over 200 steps (864 atoms, 300 K): 2e-7 Å
  (`test_md_async_rebuild_follows_sync`); FIRE still takes the driver's steps (1.5e-7 Å).
- **Speed** (gaudi005, MP-0 medium, 1 fs, in one process): `md_nve` 5.42 → 4.73 ms per step at 864 atoms
  (1.33 → 1.25 at 108). With it, 864 atoms: NVE 4.81, Langevin 4.93, Bussi 5.09 ms per step against 7.18 ms
  through `turbomace.md.MD`; `relax_fire` 4.90 against 8.15 ms through `Relaxation`. The card step alone is about
  4.1 ms.

### Gaudi2: FIRE relaxation with the displacements on the card; MD replays without the dry pass (#168, step 4)

- **`GaudiModel.relax_fire(atoms, fmax=0.01, steps=1500, optimizer=None, skin=0.5)`** (`gaudi/md_device.py`):
  fixed-cell `turbomace.relax.FIRE` (its defaults, or a given instance) with u resident on the card and the force step
  replayed from the device-geometry plan. Each step reads the forces back for the convergence test and FIRE's power
  and norms, takes FIRE's step on the host in float64 as `Relaxation(model, FIRE(), NoCell())` does for one
  structure, and uploads u. It follows that driver to 1e-14 Å with the same step counts, rebuilds included (108 and
  864 rattled atoms, fmax 0.05 and 0.01). Warm, MP-0 medium on gaudi005: 1.80 against 3.21 ms per step (108 atoms),
  5.33 against 7.54 ms (864). Other optimisers raise `TypeError`.
- **Resident replays.** Between two skin-list rebuilds `md_nve`, `md_nvt` and `relax_fire` replay the previous
  step's plan key without the dry host pass (`GaudiModel._replay_resident`; `resident_fast_replay = False` for
  A/B): bitwise the same trajectories, 1.50 → 1.43 ms per step at 108 atoms and 5.85 → 5.72 ms at 864 in one
  process.
- `md_device._Resident` holds what the three loops share (skin list, u on the card, the force step).

### Gaudi2: Langevin and Bussi thermostats in the device-resident MD loop (#168, step 3)

- **What.** `GaudiModel.md_nvt(atoms, steps, thermostat, temperature_K, timestep=1.0, skin=0.5, log_interval=0,
  seed=0, fix_com=True, step0=0)` (`gaudi/md_device.py`) runs `turbomace.md.Langevin` (BAOAB: kick, half drift,
  Ornstein-Uhlenbeck step and half drift in one kernel) or `turbomace.md.Bussi` (the rescaling folded into the next
  step's kick kernel) with u and v resident on the card, as `md_nve`. Other thermostats raise `TypeError`.
- **Noise.** `turbomace.md`'s counter-based noise (`noise="hash"`), drawn on the host in numpy int64 (the same
  integers as the torch hash; the torch form cost 0.5-2 ms per step on the node's 18 threads) for 32 steps at a time,
  the next block on a background thread. Langevin uploads 16 bytes per atom per step; Bussi reads v back for the
  kinetic energy and uploads one factor. With `fix_com` the noise's centre-of-mass part is removed before the upload.
- **Accuracy.** Against `MD(model, NVT(...), noise="hash")` with the same model and seed over 40 steps at 2 fs
  across skin-list rebuilds (108 atoms, 1000 K start, 600 K target): positions within 1.3e-7 Å (Langevin) and
  1.5e-7 Å (Bussi), velocities within 8e-8; another seed differs by 1e-2 Å and more. Both hold 300 K within 4% over
  600 steps (`test_md_nvt_on_card_*`).
- **Speed** (gaudi005, MP-0 medium, 1 fs, medians of 4 × 100 steps in one process): 108 atoms NVE 1.46, Langevin
  1.53, Bussi 1.60 ms/step, against 2.61 ms for `turbomace.md.MD` with Langevin on the card; 864 atoms 5.40 / 5.54 /
  5.67 against 6.72 ms.

### Gaudi2: launch plans keyed on the model's own allocations (#179)

- Plan keys held the runtime-wide allocation generation, so another model's allocation or free (a second model for
  multiple time stepping, `compute_pipelined`'s twin, a larger call elsewhere) dropped every plan of this one. Each
  `Buffers` now counts its allocations and frees, and `GaudiModel._alloc_gen` sums them with the model's new pinned
  arrays (`test_other_models_allocations_keep_plans`).

### ASE calculator: cheaper state check when nothing changed (#167)

- **What.** `TurboMACECalculator.check_state` first tests whether the structure is bitwise equal to the last one
  in everything ASE compares (cell, pbc, positions, numbers, initial charges and magnetic moments); if so it reports
  no change without ASE's `compare_atoms`, which runs `allclose` on each. Anything not exactly equal still goes to
  ASE's check, so the reported changes are the same (`test_same_state_fast_path_agrees_with_ase`). All backends.
- **Why.** An ASE MD step checks the state three times, twice with nothing changed. At 864 atoms an unchanged check
  took 77 µs and now takes 12 µs; the Gaudi MD step (MP-0 medium, device geometry) went 5.76 → 5.66 ms in an A/B in
  one process.
- **Profile of that step** (gaudi008, cProfile over 200 steps): about 4.15 ms waiting for the card (the replayed
  plan), about 1.5 ms of host work before the launch. #167's 4.5 ms target needs the host work overlapped or gone.

### Gaudi2: `MultiHPU.compute` caller time measured; split and reassembly vectorised (#406, step 3)

- **Measured** (gaudi008, job 2094305, MP-0 medium, `build/gaudi/s1121/t_caller406.py`, medians of 20 calls). The
  caller's serial work per `compute`: packing the shares 0.06–0.6 ms, sending 0.1–0.9 ms, unpickling the replies
  ≤ 0.05 ms (0.1–0.7 MB), and the work estimate plus reassembly outside the send/receive loop 0.4–2.9 ms. That is
  about 3% of a call on 2 cards (2 cards: 32 × 108 atoms 16.3 ms, 256 × 108 106 ms, 32 × 864 113 ms).
- **Changed.** `work_estimate` computes the fully periodic structures' volumes in one stacked determinant (256 × 108
  atoms: 1.5 → 0.7 ms, identical values), and the per-atom results go back through one index array instead of a
  slice per structure.
- **Step 2** (workers keep their structures and receive only positions) would save at most the packing, 0.06–0.6
  ms per call, so it is not built.

### Gaudi2: `main` merged again; per-atom embedding features refused on the card (#151, #431)

- **Merge.** `origin/main` (3709d177, 113 commits: PIMD, polar CUDA tiling and domains, LAMMPS per-atom virials,
  per-atom features from `atoms.arrays` #431, `SumModel`, fixed-charge electrostatics) merged into `gaudi_dev`.
  Conflicts: `domain_decomposition/driver.py` (the Gaudi host halo next to main's polar all-reduce and `features=`;
  both kept), the README feature rows and the capability matrix.
- **Capability matrix.** Gaudi2 cells for main's new rows: `SumModel` and fixed-charge Ewald/PME/DSF are refused
  (`device="hpu"` is neither CPU nor CUDA), LAMMPS inputs are n/a, and joint embeddings are now **partial**.
- **Per-atom features.** A program with per-atom embedding features is now refused by `check_program` (so
  `GaudiModel` raises `NotImplementedError` at load). Before, such a model would have run with the feature rows in
  input order against the card's element-sorted nodes. Test: `test_per_atom_features_rejected`.

### Gaudi2: `MultiHPU` workers can pipeline their share (#405, opt-in)

- **What.** `pool.pipeline_atoms = n` makes each worker run its share of a `compute` in chunks of about n atoms
  (`multi.chunk_by_atoms`, structures whole) through `GaudiModel.compute_pipelined`, so one chunk's host work
  overlaps the card's work on the previous one. The default stays 0 (one call per share).
- **Measured** (gaudi008, job 2094305, MP-0 medium, `build/gaudi/multi/multi_hpu_scale.py`): on one card with 9
  cores, 64 × 864 atoms 437–466 → 280–284 ms and 24 mixed cells 288–317 → 171–176 ms (chunks of 1728 atoms). On 2
  cards it pays only with enough CPUs per worker: with 4 CPUs each, 64 × 864 went 227 → 340–480 ms; with 8 each
  (hyperthread siblings), 219 → 195–203 ms and the mixed cells 165–169 → 109–112 ms. Table in `docs/guide/gaudi.md`.
- **Results** keep the batch layout and are bitwise those of one call per share, except chunks holding a single
  structure (rounding level, 2.2e-6 eV).
- **Tests.** `test_pipelined_compute_in_the_workers`, `test_chunk_by_atoms`. The 2-card hang of the first attempt
  was the shared neighbour-list state fixed in bb31da9e.

### Gaudi2: `compute_pipelined` aborted on single-structure batches (fixed, #405)

- **Bug.** The runtime kept the last native neighbour list (`tmg_neighbors`, read by `tmg_graph_prep_last`) in one
  process-wide variable. `compute_pipelined` runs two models on two threads, and with single-structure batches
  both take that path: one thread's search resized the other's buffers mid-read. 16 cells of 864 atoms in chunks of
  one aborted with glibc `double free or corruption`. Batches of 2 or more build their graphs in Python and were
  not affected.
- **Fix** (`cpp/src/gaudi/runtime.cpp`). The list state is per thread (`thread_local`; the prep workers read it
  through a reference taken on the calling thread). The same audit found other shared state that two threads could
  corrupt: the pinned staging buffer of `tmg_h2d`/`tmg_h2d_const`/`tmg_d2h` (one thread could regrow and free it
  under another's copy; now a mutex from the size check to the copy's sync), the error string and the last
  recipe-cache path (now per thread), the recipe-cache statistics (atomic) and the cache key's version string
  (initialised once, thread-safely).
  A second pass found the list of pinned host buffers (`tmg_pinned`/`tmg_pinned_free`) unguarded too: both threads
  grow their buffers. It is now under a mutex, and freed slots are reused.
- **Test.** `test_compute_pipelined_single_structures` (8 cells of 864 atoms, equal sizes, 3 rounds, bitwise
  against `compute`). The reproducer `build/gaudi/s1120/pipe_repro.py` now runs chunks of 1 cell at 66 ms per
  round of 16 cells, bitwise equal to `compute`.

### Gaudi2: density models replayed launch plans with another call's host data (fixed, #167)

- **Bug.** The host data of density normalisation (`node_div`: the node of every row, and recorded buffers) was one
  dict, refreshed only when a step ran its forward pass. A replayed launch plan used whichever call had last run
  its forward.
- **Reproducer** (64-atom `density` variant): a padded batch of 2 (136 nodes), then a skin-list call of 64 atoms
  that replays its plan. `_host_terms` raised `operands could not be broadcast together with shapes (136,) (64,)`.
  With equal node counts and a different graph, density gradients would have been wrong without an error.
- **Fix.** Each plan key keeps its recording's `node_div` data (`_plan_nd`), and a replay restores a copy of it.
- **Test.** `test_density_host_data_follows_the_replayed_plan` fails without the fix. The extended audit has 0
  mismatches on the density variant.
- **Affects:** models with density normalisation (MP-0b3, MPA-0, OMAT-0, MH-1) when one model mixes call sizes.

### Gaudi2: the ASE calculator ignored charge and spin (fixed, #162)

- **Bug.** `GaudiModel._compute_built`, the ASE calculator's path, did not read `total_charge` and `total_spin`
  from `atoms.info`, as `compute()` does. A model with a joint embedding therefore used the features of its last
  `compute()` call, or the defaults (charge 0, spin 1). On the 64-channel embedding variant this was off by up to
  66 eV.
- **How it was found.** An extended plan-key audit, interleaving call modes on one model.
- **Fix.** `_compute_built` now sets the features from the structures.
- **Test.** `test_ase_calculator_passes_charge_and_spin` (`test_gaudi_variants.py`) fails without the fix.
- **Same audit, no mismatches:** card D3 (24 calls) and `md_nve` between calls (30 calls).

### Gaudi2: the host malloc setting applies from the first large step (#404 follow-up)

- **Regression found.** A 3% gate run (`bench.suite`, `bench/configs/gaudi2.json`) compared HEAD with the start
  of the day (b56ae662) on one node (gaudi003, job 2085836). `molecule-e2e` (32 atoms) went 0.60 → 1.26 ms
  per call, reproducibly across reruns in both orders. With `TM_GAUDI_MALLOC=0` it passed (−1.3%). Every other
  case was within ±2%.
- **Fix.** `tune_host_malloc` now runs at a model's first step with at least `GaudiModel.MALLOC_MIN_EDGES` (2^18)
  edges, not at construction.
- **After the fix,** the gate passes on all 8 cases, within ±0.9% of b56ae662. The #404 gain stays: 16 × 864 atoms
  102.0 ms against 129.6 ms with the setting off, and 64 × 864 436.8 ms against 533.4 ms.

### Gaudi2: `MultiHPU` relaxations from a shared queue, opt-in (#408, part 2)

- **What it does.** With `pool.relax_chunks = c` (c > 1), `relax` splits the batch into c work-balanced chunks per
  card and hands them out largest first. A worker that finishes takes the next chunk. `return_stats` merges each
  card's `RelaxStats`. All of this lives in `MultiHPU`; the shared relaxation driver is unchanged.
- **The default stays 1** (one fixed share per card) because of the measurement (gaudi003, job 2085836, 2 cards,
  two warm rounds):

  | Batch | Fixed split | 3 chunks per card |
  |---|---|---|
  | 8 × 864 Cu cells, 0.3 Å and 0.005 Å rattles alternating, so the fixed split gives one card every slow cell | 793–800 ms | 715–734 ms |
  | 20-step relaxation of the 24 mixed Cu cells | 1103–1173 ms | 1404–1520 ms |

  Each chunk is a smaller batch with more fixed cost per step. A per-structure queue inside the relaxation driver
  would avoid that, but it would change the driver all backends share.
- **Tests.** `test_relax_chunks_from_a_shared_queue`: same energies as the fixed split, in input order, with
  merged stats. `test_merge_relax_stats`.

### Gaudi2: relaxations no longer re-permute the skin list's image shifts every step (#409)

- **Measured** (#409; gaudi003, job 2085836, MP-0 medium, one card). One card relaxing one 8-card worker's share
  of 4,284 atoms takes the same time per step as that worker in the 8-card run, so `MultiHPU` adds no per-step
  cost. Each model evaluation was about 43 ms wall, against about 20 ms of card kernels (launch-synced, an upper
  bound). The rest is host work:
  - live-edge compaction, about 14 ms (cProfile);
  - the L-BFGS step on CPU tensors, about 10 ms.
- **Cause.** About 9.4 ms of the compaction was re-permuting the 334k image shifts into the stored order on every
  evaluation. The relaxation driver forms a new shift tensor each step even with a fixed cell, and the cache
  matched it by identity.
- **Fix.** `compute_torch` now compares new shifts with the last call's by value (about 1 ms) and passes its
  private copy on when they match, so the stored grouping keeps its permuted shifts.
- **Effect.** Relaxations of the share 343–369 → 320–364 ms (−7 to −9%). Results are unchanged.
- **Not changed.** Setting torch to 1 thread for the L-BFGS step was 20% slower. Moving the optimiser onto the
  card is #168's open relaxation item.
- **Test.** `test_skin_shifts_compared_by_value` (host and device geometry).

### Gaudi2: a device-geometry step could replay a host-geometry launch plan (fixed, #167)

- **What went wrong.** The launch-plan key did not record which geometry path a step took. A skin-list step with
  the geometry on the card and a step with host geometry could have the same sizes, and then shared one plan.
  The device-geometry step then replayed the host plan, which re-uploaded the last host call's edge vectors from
  its pinned buffer, and returned that call's energies and forces.
- **Reproduced** on MP-0 medium with 864 atoms (67k edges, below `DGEO_MAX_EDGES`):
  - `compute_torch` without a skin list, with strained image shifts;
  - then a skin list with the original shifts.

  The second call returned the strained energy (−4221.4287 against −4221.6719 eV). The full test suite showed it
  only through test order: `test_skin_device_geometry[mp0_864]` running before a host-path call of the same size.
- **Fix.** The path (`_dgeo_step`) is part of the plan key.
- **Test.** `test_plan_key_separates_geometry_paths` fails without the fix and passes with it.

### Gaudi2: `MultiHPU` splits batches by estimated card work (#408, part 1)

- **What changed.** `MultiHPU` now weights each structure by atoms + `EDGE_COST` (1/13) × expected edges within
  r_max, where it used atoms alone (`work_estimate`). The edges come from the density: n²/V × (4/3)π r_max³, with
  extents along non-periodic directions. `pool.balance = "atoms"` restores the old split.
- **The estimate.** It gives bulk Cu fcc 76.9 edges per atom against the true 78, and a sparse periodic gas 12.2
  against 12.1.
- **The weight.** A least-squares fit of one card's time (MP-0 medium; bulk 4 and 8 cells, 26.6 and 50.9 ms; gas
  16 and 24 cells, 28.9 and 41.8 ms; every point above 2^17 edges) gives about 1.04 µs per atom and 0.082 µs per
  edge. A structure with a degenerate cell counts its atoms only.
- **Measured** (gaudi003, job 2085836, 2 cards, 4 bulk and 4 gas cells interleaved): one-shot `compute` takes
  21.5–22.6 ms against 27.1–28.1 ms, because the atom split gave one card every bulk cell. Results are bitwise
  the same. A 20-step relaxation was within noise (405–490 against 418–441 ms).
- **Not done.** The shared queue for relaxations (part 2 of the issue).

### Gaudi2: `MultiHPU.compute` sends shares as arrays (#406, step 1)

- **What changed.** Each card's share goes to its worker as contiguous arrays (positions, numbers, cells, pbc,
  atom counts, plus each structure's `info`) instead of a list of pickled `ase.Atoms`. The worker rebuilds the
  structures (`turbomace.gaudi.multi.pack_structures` / `unpack_structures`).
- **Caller's pickling plus unpickling of one share** (the caller pickles every card's share in turn):

  | Share | Before | After |
  |---|---|---|
  | 16 × 108 atoms | 0.33 ms | 0.03 ms |
  | 128 × 108 atoms | 2.8 ms | 0.19 ms |
  | 32 × 864 atoms | 1.1 ms | 0.39 ms |

- **Wall time on 2 cards** (gaudi003, job 2085836; 32 × 108, 256 × 108 and 16 × 864, alternating processes):
  unchanged within the node's noise. Results are bitwise the same. The 8-card case, where the serial part is
  largest, has not been rerun.
- **Tests.** `test_pack_structures_round_trip`.

### Gaudi2: batches no longer slow down per atom as they grow (host malloc, #404)

- **Cause.** One `compute` call grew faster than its batch: 864-atom cells cost 6.5 ms per cell up to about 13
  cells and 8.0–8.4 ms from 16 cells on. The device time is linear; the step was in the host's neighbour-list and
  graph work.
  - glibc maps large arrays with a fresh `mmap` and returns freed heap memory to the system. Every call therefore
    page-faulted its temporaries in again, in 4 KB pages, since transparent huge pages are off on Sol.
  - Which size crossed over depended on the heap's history (glibc's dynamic mmap threshold), so 13 cells took 84 ms
    in one process and 105 ms in another. That explains the reading in the issue that did not reproduce.
- **Fix.** `GaudiModel` calls `turbomace.gaudi.runtime.tune_host_malloc()` once per process:
  `mallopt(M_MMAP_MAX, 0)` and `mallopt(M_TRIM_THRESHOLD, INT_MAX)`, so the process keeps and reuses the memory
  it frees. `model.host_malloc_tuned` says whether it applied.
  - `TM_GAUDI_MALLOC=0` turns it off.
  - It is skipped when the user sets a glibc malloc variable (`MALLOC_MMAP_MAX_`, `MALLOC_MMAP_THRESHOLD_`,
    `MALLOC_TRIM_THRESHOLD_`, `MALLOC_TOP_PAD_`) or a `glibc.malloc` tunable, or when `mallopt` is missing.
- **Measured** (job 2085836, gaudi003, MP-0 medium, one card, 18 CPUs, same process order, medians of 5 calls):

  | Cells (atoms) | glibc default | heap kept |
  |---|---|---|
  | 8 (6,912) | 51.7 ms | 51.7 ms |
  | 16 (13,824) | 128.4 ms | 101.3 ms |
  | 32 (27,648) | 261.6 ms | 205.0 ms |
  | 64 (55,296) | 536.1 ms | 414.8 ms |

  - Host RSS after the 64-cell batch is 2.30 against 1.82 GiB.
  - Unchanged: 108 atoms 1.64 ms, 864 atoms 5.20 ms, 32 × 108 atoms 15.0 ms and 97,556 atoms 0.42 s.
  - The device's share was linear before too: launch-synced kernel times total 29.8 ms at 8 cells and 54.6 ms at
    16.
- **Effect on #157's figures.** The multi-card speed-ups measured before this change (64 × 864 8.04× on 8 cards,
  16 × 864 2.30× on 2) were inflated by the slow one-card baseline.
- **Tests.** `test_gaudi_malloc.py` runs in fresh processes and needs no card: tuned by default, applied once, and
  user settings win.

### Gaudi2: `MultiHPU` keeps a core free for the caller (#407)

- **What changed.** When the workers' CPU shares would cover every CPU the caller may use, `MultiHPU` now holds
  the last physical core back for the caller: `reserve_caller=True` (the default), `caller_reserve`, and the held
  CPUs in `caller_cpus`. This happens with no hyperthreading, or with a booking of one thread per core.
- **Why.** On gaudi003, a caller confined to the CPUs of 8 workers made one-shot `compute` 1.5–3.6× slower.
- **Sol is unchanged.** Its default shares take one CPU per core, so the siblings stay free and nothing is held
  back.
- **Measured** (job 2085836, gaudi003, 2 cards, the caller on 9 cores with one thread each, 12 mixed Cu cells,
  two alternating rounds):
  - one-shot `compute`: 213–238 ms with a core held back, 218–269 ms without;
  - a 20-step relaxation: 814–864 ms with, 789–908 ms without;
  - so no difference beyond the node's noise at 2 cards, and results are bitwise the same.
- **Tests.** `test_gaudi_multi_cpus.py` covers fake topologies with and without hyperthreading.

### Gaudi2: a call that runs out of memory with kept workspace is repeated (#403)

- **The problem.** `GaudiModel` buffers never shrink, and the first call of each launch-plan key keeps the buffers
  that grew while it recorded. A call that fits on its own could therefore run out of device memory after
  earlier calls, and `compute` freed the workspace but did not retry.
- **Retry.** `compute`, `compute_graph`, `compute_torch` and the ASE calculator's path (`_compute_built`) now
  release the workspace and repeat the call once, with a `TurboMACEWarning` once per model.
  - **Only if the release freed memory held before the call:** a call too large for the card fails once, and
    the drivers' back-off takes over.
  - **Never** under a domain halo, or in `md_nve`.
  - `oom_retry = False` turns it off.
- **`MultiHPU`.** New `release_workspace()` and `memory_report()` for every worker.
- **Testing.** `Runtime` counts the bytes it allocates (`held`), and `mem_limit` / `TM_GAUDI_MEM_LIMIT` (GiB) cap
  them, so the out-of-memory paths can be tested on small systems (`test_gaudi.py`, `test_gaudi_multi.py`).
- **The issue's reproducers** (gaudi004, MP-0 medium, one card):
  - 48 mixed Cu cells (68k atoms) after 64 × 864 atoms now run in 3.3 s, ending at 57.2 GiB held, the
    fresh-process figure;
  - 64 × 864 after 16 and 32 × 864 (as one call and in calls of 8) now runs.
  - Without the retry, both still fail, needing 25.62 GiB and 20.62 GiB more.

### Gaudi2: one structure over several cards, domain decomposition (#178)

- **Halo hooks in `GaudiModel`.** `set_halo` / `clear_halo` (host buffers and an exchange callback),
  `set_owned_rows` (energy seed on owned atoms only), `prepare_graph` (a graph kept for `compute_torch` without
  edges), `halo_width` and `halo_dtype`.
  - **Forward.** Before every conv whose input is not an element embedding, the input's owned rows go to the
    neighbours, and the ghost rows come back into the device buffer.
  - **Backward.** After that conv's backward, the ghost rows' gradients go to their owners, are added, and the
    ghost rows are zeroed.
  - **Plans.** Launch plans are bypassed while a halo is set.
  - **Layout.** Node values are TPC `[C, N*(2l+1)]`, so each (node, m) row has its C channels contiguous.
- **`DomainSystem` on Gaudi.** The model's host path takes host tensors instead of device pointers, the
  `torch.cuda` calls only run for CUDA devices, and the buffers are float32. The CPU neighbour list now applies
  `receiver_limit`; it used to be ignored there.
- **Accuracy.** A rattled 2,048-atom Cu cell on 2, 4 and 8 cards (grids 1×1×2, 1×2×2, 2×2×2) matches one card:
  |ΔE| ≤ 6e-9 eV/atom, |ΔF| ≤ 2.5e-6 eV/Å, stress 2e-9.
- **Tests.** `tests/backends/gaudi/test_gaudi_domains.py` checks 2 domains on 2 cards against the fp64 CPU engine,
  and `receiver_limit` on the CPU list.
- **Speed.**
  - **`pin_rank(rank, size)`** (`turbomace.gaudi.multi`) binds each rank to its own cores and sizes its thread
    pools. Unpinned, 8 ranks spent 1.4 of 1.8 s per call in oversubscribed gloo copies.
  - **Host staging** now uses pinned buffers, and owners add ghost gradients per direction instead of with
    `np.add.at`. On 131k atoms on 8 cards, a call went from 1.78 to 0.27 s.
  - **Measured** (Cu fcc, gaudi003): 131,072 atoms take 0.69 s on 1 card, then 1.31× / 1.97× / 2.49× on
    2 / 4 / 8 cards. 442,368 atoms take 1.09 s on 4 cards and 0.75 s on 8. 1,048,576 atoms take 1.68 s on
    8 cards (6.2e5 atoms/s), against a single-card limit of about 256k.
- **Ghost-row uploads.** The forward exchange uploads only the ghost rows' contiguous runs, not the whole conv
  input; results are bitwise unchanged. At 1.05M atoms on 8 cards a call went from 1.67 to 1.61 s. Host
  staging is still about 0.55 s of that: row gathers 0.18 s, copies 0.28 s, gloo 0.12 s.
- **MD and relaxation over several cards.** `domains=` (in `domain_decomposition/execution.py`) takes a
  `GaudiModel`: tensors stay on the CPU device. `run_md` worked unchanged.
  - 40 NVE steps on 2 and 8 cards follow the one-domain run to 1.1e-7 Å.
  - `MD(domains="auto")` and `Relaxation(domains="auto")` on 2 cards agree with 1 card to 8e-8 (new test in
    `test_gaudi_domains.py`).
- **Seed fix.** The owned-only energy seed now applies only while a halo is set. Before, a later
  `compute_graph` on the same model seeded only the last domain's owned atoms. `set_halo` refuses models
  with dispersion.
- **More cases** (gaudi004, 2 cards):
  - a Cu/Ni alloy at 131,072 atoms: 3.2e-10 eV/atom and 6.0e-7 eV/Å against one card;
  - the exchange in column chunks (`halo_buffer_mb=0.05`): 2.2e-9 eV/atom;
  - 40 NVE steps with 3 list rebuilds: 2.4e-8 Å against one domain.
  - New tests in `test_gaudi_domains.py`:
    - density-normalised and Agnesi+ZBL models (host terms over edges) against one card;
    - a variable-cell `ExpCell` relaxation on 2 cards against 1.
- **HCCL evaluated (step 3).** Point-to-point `hcclSend`/`hcclRecv` work between two cards from TurboMACE's own
  runtime, at 33.7 GB/s (`build/gaudi/dd/hccl_smoke.py`).
  - On 2 cards at 131k atoms, host staging is about 0.26 s of a 0.50 s call; an exchange over HCCL would take
    about 1 ms.
  - The on-card exchange is not implemented yet. The guide lists what it needs.

### Gaudi2: device-resident NVE, first step (#168)

- **What it does.** `GaudiModel.md_nve(atoms, steps, timestep, skin, log_interval)` (`gaudi/md_device.py`) runs
  velocity Verlet with the atoms' displacements since the last skin-list rebuild and their velocities on the card.
  - The kicks and drift are generated kernels.
  - The skin check reads the displacements back (16 bytes per atom).
  - The force step is the device-geometry launch plan of #167, reading the displacements where they lie (no
    per-step upload; the plan key carries the resident flag).
  - At a rebuild the state comes back to the host, which rebuilds the list from x0 + u in float64.
- **Accuracy.** Follows ASE's `VelocityVerlet` with the same model to 1.7e-7 Å and 7e-8 in velocity after 100
  steps (864 atoms, 300 K). `test_md_nve_on_card` runs 40 steps at 1,500 K with rebuilds.
- **Speed** (same process, alternating blocks of 50 steps, against ASE with device geometry): 108 atoms 2.08 →
  1.62 ms per step, 864 atoms 6.63 → 6.13 ms. The 864-atom step is the card's 4.1 ms plus the rebuilds and
  Python. Thermostats, batches and on-card skin checks remain (#168).

### Gaudi2: NaN at random steps for models below lmax 3 (fixed, #167)

- The geometry kernel wrote only the model's (l+1)² harmonic rows and left the rest of the 16 as stale device
  memory. The conv kernels load an edge's 16 harmonics as one vector, and a NaN bit pattern times a zero
  coefficient is NaN.
- A `max_ell = 2` model gave NaN at a random MD step on the host skin path with launch plans.
- The rows past lmax are now written as zeros. `test_skin_device_geometry_variants[corr2_lmax2-64]` covers it.

### Gaudi2: largest structure per card measured (#176)

- MP-0 medium on rattled Cu fcc n³ cells (78 edges per atom), one 96 GB card, gaudi002. All chose R0
  automatically:
  - 219,488 atoms: 76.2 GiB, 1.19 s per step;
  - 237,276 atoms: 82.8 GiB, 1.30 s;
  - 256,000 atoms: 89.5 GiB, 1.41 s (182k atom-steps/s).
- 275,684 and 292,668 atoms raise `GaudiOutOfMemory`, and the same model runs the next size.
- The layer-2 conv's `P` takes 33 GiB at 256k atoms.

### Gaudi2: skin-list edge geometry on the card (#167)

- **What it does.** A Verlet-skin list (ASE calculator, batched drivers, torch-sim) with fewer than 2^17 listed
  edges keeps its topology on the card from one rebuild to the next. Each step uploads only the atoms'
  displacements since the rebuild. The card forms vec = vec0 + u[rcv] − u[snd], the spline locations and the R1
  backward's strided copy (`_upload_dgeo`; kernels `generate_dvec_rows`, `generate_spline_loc` and two exact
  GEMMs). A replayed MD step has no host edge work left.
- **Edges.** Every listed edge stays in the graph. Edges between r_max and r_max + skin contribute exactly zero:
  the host path with and without live compaction is bitwise the same.
- **Precision.** The reference vectors are stored as float32 plus their rounding error, so a vector is rounded
  once. t comes from r − k h. Against the fp64 CPU engine the forces are within about 3e-6 eV/Å, against 9e-7
  on the host path (r is formed in float32 on the card). Energies are within 3e-8 eV/atom on both.
- **Speed** (ASE velocity Verlet, MP-0 medium, same process, alternating blocks): 108 atoms 2.24 → 2.08 ms per
  step, 864 atoms 7.75 → 6.44 ms. The #167 target of 4.5 ms at 864 atoms is not met. The card's step grows
  by the 27% more edges, and Python/ASE overhead remains.
- **Size gate.** Above 2^17 listed edges the host's live compaction stays (10,976 atoms: 67.3 ms on the host
  path, 76.7 ms with every skin edge on the card). On-card live compaction is the open part of #167.
- **Switch.** `TM_GAUDI_DGEO=0` or `model.device_geometry = False`. It is off for models with host terms that
  read the call's edge vectors (ZBL, density sums) and for element-pair radials.
- **Tests.** `test_skin_device_geometry` covers R0 (108 atoms) and R1 with the Z path (864 atoms), across list
  rebuilds and cell changes, against the host geometry. `test_skin_device_geometry_variants` covers seven synthetic
  architectures. It is also off when the radial table does not vanish at r_max.

### Gaudi2: D3(BJ) dispersion on the card (#191)

- **What it does.** With `dispersion=tm.Dispersion(model="d3", ...)` and no three-body term, `GaudiModel`
  evaluates D3(BJ) on the card (`turbomace/gaudi/d3.py`) instead of on the host. D4 and ATM stay on the host;
  `dispersion_on_card=False` or `TM_GAUDI_D3=host` keeps D3 there too.
- **How.** Atoms are grouped into 64-atom clusters by recursive bisection, so the 64 lanes of a TPC vector are
  one cluster's atoms. Each cluster lists the sites (atoms and periodic images) within the cutoff plus a skin
  of its bounding box, per element. Three generated kernels do the coordination numbers, the pair term and the
  CN-mediated gradient over those lists, each lane summing its own atom's directed pairs (no scatter). The host
  forms the reference weights in float64 between the first two kernels. The lists are rebuilt when an atom has
  moved by half the dispersion skin, or the cell or species change.
- **Kernel lessons** (D3 alone at 6,912 atoms). Per listed site, one vector load of a 16-float site record with
  lane broadcasts replaced a dozen scattered scalar loads (145 → 88 ms). Kernels using two special functions
  (exp with rsqrt) overflowed the TPC's LUT cache and ran ~4x slower; rsqrt is now a bit-pattern seed and three
  Newton steps (88 → 36 ms). Partial sums per block of 128 sites keep the float32 energy within 1e-7 eV/atom.
- **No host round trip.** The reference weights, their C6 contractions and each site's weights are formed on
  the card too (`generate_weights`, `generate_wgather`), so a call queues every D3 kernel before the network's
  step. Each cluster's site lists are split into parts (partial outputs summed on the card or the host), so
  small systems fill the 24 TPCs (D3 alone at 108 atoms 6.5 → 2.6 ms).
- **Accuracy** against the float64 host engine: about 1e-7 eV/atom, 2e-7 eV/Å and 1e-8 eV/Å³ in stress (bulk
  Cu, a Cu(111) slab with benzene, an open molecule).
- **Timings** per `compute` call, MP-0 medium + D3(BJ), Cu fcc, gaudi002, host D3 → card D3: 108 atoms
  10.5 → 5.2 ms (2.4 ms without D3); 864 atoms 42.6 → 14.6 ms (6.6 ms without); 6,912 atoms 274.2 → 67.3 ms
  (34.0 ms without). The acceptance target of #191 (at most 10% over
  the step) is not met: with the default 60 bohr pair cutoff each atom has about 11,000 pairs, so D3 is as
  much work as the network.
- **Cell changes.** Sites are stored as atoms plus integer image vectors, and the lists are kept under a
  changing cell by the host engine's rule (rebuild unless 2u + ε R < skin, u from the affinely deformed
  reference positions), so cell relaxations and NPT do not rebuild them every call.
- **Tests.** `test_dispersion_matches_cpu_engine` runs D3 on the card (with a strained cell that keeps the
  lists), D3 on the host and D4.
- **Native.** `turbomace._core.d3_reference_tables(numbers)` exports the D3 reference tables for device ports.

### Gaudi2: `MultiHPU`, batches across a node's cards (#157)

- **What it does.** `turbomace.gaudi.MultiHPU(program, cards=None, **model_kwargs)` gives `compute`, `relax` and
  `md` over several cards. It starts one worker subprocess per card (`turbomace.gaudi._hpu_worker`), each talking
  to the caller over a socket pair. Batches are split with `split_by_work`, and results come back in input order.
- **MD and relaxation.** These go through the drivers' `MultiGPU` path (MultiHPU subclasses `MultiGPU`). MD keeps
  each structure's global `structure_ids` stream.
- **Constraints.** Options and results are pickled. A callback runs in the worker, and an unpicklable option raises
  `TypeError`.
- **Tests.** `tests/backends/gaudi/test_gaudi_multi.py` passes on one card (3 tests). It skips when the test
  process already holds the only card, so run it in its own pytest process.
- **Overhead on one card.** About 2 ms per batch of 16 × 108 atoms; nothing measurable at 4 × 864.
- **Scaling, 2 cards against 1** (18 CPUs, MP-0 medium, gaudi002, after the per-worker CPU shares of 14cf438;
  results bitwise the same): 16 × 864 atoms 141.6 → 82.6 ms (1.71×); a 20-step relaxation of 12 mixed Cu cells
  1,523 → 878 ms (1.74×); 32 × 108 atoms 0.84× (IPC about 2 ms against an 18 ms step); a one-shot `compute` of the
  12 mixed cells 1.09×, limited by the host neighbour list on each worker's half of the CPUs.
- **CPU shares by physical core.** `turbomace.gaudi.multi.cpu_shares` gives each worker whole cores, one CPU per
  core (sysfs `thread_siblings_list`; the contiguous cut of the CPU numbers stays as the fallback). The earlier cut
  gave one worker the hyperthread siblings of another's cores whenever siblings are numbered apart, which on Sol is
  every booking (whole cores; `i` and `i + 76`). gaudi003, job 1762763, against the earlier cut: 2 cards 11–27%
  faster (relaxation of 24 mixed Cu cells 1,502 → 1,294 ms), 4 cards 4–12%, 8 cards 0–6%; with 18 CPUs per
  card 2–13%. Giving each worker both hyperthreads of its cores was never faster (5–11% slower on
  relaxations). The free siblings also leave the caller room: with the caller confined to the workers' CPUs,
  one-shot `compute` of 24 mixed Cu cells on 8 cards took 145 instead of 43 ms (the caller's own thread counts at
  1 did not help).
  `tests/backends/gaudi/test_gaudi_multi_cpus.py` checks the split on fake topologies (no card needed).
- **Scaling to 8 cards** (gaudi003, 152 CPUs, MP-0 medium; against one card with 19 cores): 64 × 864 atoms
  2.03× / 3.79× / 8.04× on 2 / 4 / 8 cards; 16 × 864 2.30× / 4.23× / 6.26×; 256 × 108 2.28× / 3.93× / 5.68×;
  32 × 108 1.74× / 2.37× / 3.10×; 20-step relaxations of 24 mixed Cu cells 1.96× / 3.46× / 6.09×. Above N× on N
  cards where a share is 8 cells of 864 atoms: one card runs 8 of them in 46 ms but 16 in 113 ms (cause not yet
  known). Results are
  bitwise those of one card except where a share takes another path (a single structure, the R0 radial path below
  `R1_MIN_EDGES`, device geometry in relaxations), at rounding level (≤5e-6 eV, ≤7e-7 eV/Å).

### Gaudi2: host dispersion overlapped with the card's step (#191)

- **Change.** The host D3/D4 of a `compute`, `compute_graph` or `compute_torch` call on `device="hpu"` now runs
  on a thread while the card runs the network (`GaudiModel._start_dispersion`; the native contexts release the
  GIL). Its float64 terms are added afterwards, so results are bitwise those of the sequential path.
- **Timings** (MP-0 medium + D3(BJ), Cu fcc, gaudi002, shared node):
  - 6,912 atoms: 285 → 247 ms per call (34 ms without D3);
  - 108 atoms: 12.9 → 10.5 ms;
  - 864 atoms: unchanged within noise (40–55 against 54–59 ms).
- **Still open.** The host D3 is already OpenMP-parallel (233 ms on 18 threads, 2.4 s on one), so the 10%
  target needs the device version of the pair sums.

### Gaudi2: results bitwise reproducible across processes (#164)

- **Cause.** About one process in four gave results that differed at float32 rounding level. The spline
  tables are built on the host with the torch reference executor. The first multi-threaded float64 `torch.sin`
  of a process sometimes returned values up to 7e-9 off in one thread's rows. That is a torch 2.8 CPU bug that
  also affects `cos`, `exp` and `sqrt` with plain torch; loading other OpenMP/BLAS libraries makes it more
  frequent. The tables built in that call then differed by up to 5e-4.
- **Fix.** The host tables (`spline_table`, `hidden_table`, species tables, `spline_error`) are evaluated on
  one torch thread. The table build costs no measurable extra time.
- **Checks.** 16 of 16 cache-off processes now agree bitwise (108 and 864 atoms, eager and planned).
  `test_host_tables_reproducible_across_processes` guards it.

### Gaudi2: first call records its launch plan, background fusion (#166)

- **First call recorded.** A new shape's launch plan is now recorded in its first call, so the second call
  already replays it.
  - Constant buffers filled on first use (identity and selection matrices, element tables) are uploaded with
    `tmg_h2d_const` (`Runtime.h2d_const`, used by `Buffers.put`). These uploads neither enter nor spoil a
    recording.
  - A buffer that grows while recording keeps its old allocation until the plan key is dropped
    (`Runtime.defer_free`), because launches recorded before the growth hold its address.
- **Frees while recording.** Any other free while recording (`tmg_free`) now spoils the plan. Before, a buffer
  that grew mid-recording left recorded launches pointing at freed memory.
- **Background fusion.** Fusing a key's segments into recipes runs on a thread (`GaudiModel.fuse_async`,
  default on). The key keeps replaying its unfused segments, and the call after the thread finishes swaps the
  fused plans in. Threads are joined before the runtime shuts down.
  - A background fusion starts as soon as the key is reused; the thread waits for the recipe reads itself.
    Fusing in place still waits for the prefetch to land.
  - Effect: short runs fuse even when scratch is slow. Before, benchmark cases of about 40 calls sometimes never
    fused and measured the unfused step, about 2× slower for tiny systems.
  - 108 atoms: fusion starts at call 3 instead of 5–6, and the worst call after the first is 1.75–1.80× the
    step.
- **Timings** (fresh process, warm recipe cache, gaudi002):
  - 108 atoms: call 2 takes 2.0–2.5 ms (was 4.2–4.7 ms), and every call after the first is within
    1.92–1.95× the 1.28 ms step (was 3.3–3.7×).
  - 864 atoms: within 1.10–1.18× (was 1.3–1.5×).
  - Cold cache: no call after the first stalls on the 0.3 s fusion compile.
### Tests: audit and trim of the suite

- Each code path is asserted once, in its designated home (the rule is now in `CONTRIBUTING.md`). Collected
  tests 4345 -> 2338 (CPU selection 3454 -> 1850, CUDA 831 -> 442).
- Time of the non-slow suite on the workstation (RTX 4080 SUPER, `.conda/cuda13`, one pytest per folder,
  `nice` under a 14 GB memory cap; both runs without the multi-process domain-decomposition tests and the CUDA
  OOM test, which fills the GPU): 59.5 -> 24.5 min. CPU backend 13.7 -> 4.8 min, CUDA backend 17.2 -> 7.4,
  `test_kernel_conv_fuse.py` 7.9 -> 2.6, md 3.7 -> 1.6, relax 3.2 -> 0.8, parity 3.1 -> 0.1.
- Parity of every variant with mace-torch is only in `tests/qualification/test_q1_parity.py`: exact mode for
  all 24 variants, spline mode for the 11 whose radial code differs, CPU fp32 (moved from `test_cpu_fp32.py`)
  and a gated default-tolerance spline case. `tests/parity/test_parity_mace_torch.py` keeps the CUDA
  default-tolerance case, batch vs single and the real models; its path-switch tests repeated
  `tests/backends/cuda`, `tests/domain_decomposition` and `tests/interfaces/test_lammps.py`.
- A/B tests that need a fresh process run one subprocess per switch value with every model and precision
  inside it; host-side checks run in one precision; the ISA axis is gone where the default module is v3; the
  dispersion oracle test runs 79 explicit rows instead of 521; validation tests keep one value per branch.
- Shortened statistical tests (Monte-Carlo ideal gas, umbrella bootstrap, two constraint statistics) passed on
  the original and five other seeds with clear margin. On six seeds the LJ Monte-Carlo volume sat 0.5% above
  CRescale's against a 1% tolerance, so that test keeps its length.
- `test_cuda_memory.py` now compares checkpointed results with the default path to rounding; the removed
  parity test asserted bit identity, which fails on main (2.7e-16 in fp64 forces).
- Failing on main before and after, unrelated to the trim: `test_existing_backends_do_not_import_hip`
  (`model.py` imports `_hip_backend` at module level), the CUDA `TM_CONV_FUSE=1` asymmetric-list check in
  `test_kernel_conv_fuse.py` (fp64 forces not bitwise equal to the unfused path) and
  `test_native_graph_build.py` (`graph_build_test.cpp` lacks `#include <algorithm>` for g++ 15).

### CPU: the convolution's node loops keep each socket on its own atoms (#298)

- Over two sockets, the conv's dynamic schedule handed the chunks of rows to the threads of both sockets in turn, so
  both walked the same atoms at the same time and their neighbour rows sat in both sockets' caches. The node loops
  (forward, receiver and sender passes, `TM_CONV_LOOP` in `cpp/src/cpu/conv_numa.hpp`) now cut the rows into one
  contiguous share per NUMA node, in proportion to the node's threads; each thread takes chunks of its own node's
  share first and then helps with the others'. The chunks are still handed out by an OpenMP `schedule(dynamic, 1)`
  loop over chunk numbers, so on one NUMA node the loop is the old one. `TM_CONV_NUMA=0` restores the old schedule
  everywhere; `TM_CONV_NUMA=2` forces two shares by thread number (tests).
- Bit-identical: energy, forces, virial and per-atom energies have the same bytes with `TM_CONV_NUMA=0`, the default
  and `=2` (MACE-OMAT-0 medium, 1080-98415 atoms, 1, 16 and 72 threads, fp64 and fp32, job 61822804;
  `tests/backends/cpu/test_cpu_conv_numa.py`).
- Exclusive node, 2 x Ice Lake 8360Y (36 cores each), MACE-OMAT-0 medium, SrTiO3, graph mode, median of 3
  interleaved rounds against main 5e70d9d7 (job 61822804):

  | prec | atoms | 72 threads | 64 threads |
  | --- | ---: | ---: | ---: |
  | fp64 | 1080 | +0.0% | -0.2% |
  | fp64 | 10985 | -2.4% | -2.7% |
  | fp64 | 98415 | -6.1% | -8.2% |
  | fp32 | 1080 | +1.4% (ranges overlap) | +0.3% |
  | fp32 | 10985 | -1.4% | -1.7% |
  | fp32 | 98415 | -2.6% | -3.9% |

  One socket (1, 16 and 36 threads, 40-98415 atoms): -0.6% to +0.6%, inside the spread of the baseline timed twice
  (-0.9% to +0.6%).
- Measured first (#298 quick test, job 61810041): local first touch and `--interleave=all` are equal within 1%;
  binding all memory to one node costs 8-23% at 72 threads; two processes, one per socket with local memory, compute
  10-17% more structures per second than one process over both sockets, and with the same split of the work
  interleaved memory costs them 3.4-7.2% against local memory. Tried and not kept (see `TODO.md`): a static
  schedule (19-31% slower at 10985 and 98415 atoms, also on one socket) and first touch of the arena by the owning node's threads (no gain).
  Write-up, scripts and tables: `bench/baselines/cpu-numa-2026-11/`. Docs: "Running across two sockets" in
  `docs/performance.md`.

### CPU: edge-tiled convolution forward kernel (#316)

- The forward pass of the CPU convolution (`ConvOp::forward_tiled`, `tile_instr` in `cpp/src/cpu/conv_host.hpp`) runs
  on tiles of a node's edges below the cutoff, 8 in fp64 and 16 in fp32 (`TM_CONV_TILE_EDGES`). Per instruction and
  channel chunk of two vectors the instruction's output rows stay in registers across the tile instead of being loaded
  and stored once per edge; on the spline path each edge's weights are evaluated from its table row inside the kernel
  (`RadialFn::spline_layout` and `spline_row`; the packed fp64 rows of #294, the double table under `TM_SPLINE_PACK=0`,
  the float table in fp32); the tile's pair coefficients are formed for all its edges at once. Materialised weights
  (attention, `TM_REX_BLOCK=0`) are read in place; blocked exact radial rows (#296) are copied into the tile's scratch,
  since a pointer into a thread's block is valid only until the block changes. Kernels: the dense pattern of every
  shape up to 7 x 7 components, the three sparse patterns of MACE-OMAT-0 medium (l 1 x l 0/1/2 -> l 1/2/3), and a
  kernel per shape that takes any other pattern at run time.
- Bit-identical (`TM_CONV_TILE=1`): an output row with 2 or 3 pairs adds their sum, formed first, as `fwd_block` does,
  and every other row one term at a time, so energy, forces, virial and per-atom energies are the same bytes as
  `TM_CONV_TILE=0` (`test_cpu_conv_tile_bit_identical`: base, v3 and v4 builds, fp32 and fp64, 1, 4 and 16 threads,
  spline, exact radial and attention models, a periodic list, a domain halo, a thinned list and moved atoms; also 3
  edges per tile, the double table, materialised exact weights and `TM_CONV_SKIP=0`). The timing job's result hashes
  agree with main in every case.
- Falls back to the per-edge kernel: an op with an l > 3 block (`max_ell` 4), two paths into one output block, or a
  channel count that is not a multiple of 8 (fp64) or 16 (fp32); `TM_CONV_FWD=0` and `TM_CONV_SIMD=0`. `TM_DEBUG=1`
  prints each conv op's path.
- Default per build, from the timing: on in the v3 and v4 builds and in the base build in fp32; off in the base build
  in fp64, where it was 6.0-6.8% slower per call.
- MACE-OMAT-0 medium on SrTiO3, exclusive Ice Lake node, socket 0, three interleaved rounds against main 5e70d9d7
  (job 61814599), per call: v4 fp32 -8.5 to -11.3% and fp64 -5.0 to -7.1% at 40, 320, 1080 and 10985 atoms on 1 and 16
  threads; 36 threads -5.7 to -8.3% and -4.5 to -5.4%; v3 (16 threads) -6.5 to -7.0% and -3.5 to -4.3%; base (forced
  on) -3.8 to -4.1% and +6.0 to +6.8%. Conv forward at 1080 atoms, 16 threads: fp64 15.7 -> 12.2 ms (22.9% -> 18.8% of
  the call), fp32 9.9 -> 6.2 ms (23.9% -> 16.4%); one thread 244.5 -> 187.8 ms and 150.7 -> 93.9 ms. Synthetic and
  other models (16 threads, 320-1080 atoms): 16 channels -12.1 to -12.9% (fp64) and -19.0 to -19.1% (fp32), l = 2
  features at 64 channels -3.0 to -3.2% and -8.6 to -9.3%, `radial="exact"` -0.5 to -1.0% and -2.8 to -3.1%, an
  attention model at 128 channels -0.3% and -1.5 to -2.0%; `max_ell` 4 at 64 channels keeps the per-edge kernel
  (within 0.4%).
- `TM_CONV_TILE=2` adds one term at a time everywhere (rounding-level; not the default): 0.1-1.4% faster per call than
  `TM_CONV_TILE=1` in the same job (conv forward at 1080 atoms 12.2 -> 11.7 ms fp64, 6.2 -> 6.0 ms fp32), under the 3%
  bar.
- Tried and not kept: GCC's `__builtin_convertvector` for the float C and D of the packed fp64 rows. It made the
  fp64 kernel 17% slower per call than main in the v3 build and halved its gain in v4 (jobs 61810971, 61812179); one
  `vcvtps2pd` from memory (`_mm256_cvtps_pd`) replaced it.

### CPU: attention models no longer depend on the thread count (#281)

- Cause: the `edge_mlp` op (`cpp/src/cpu/edge_mlp.cpp`) ran its GEMMs through `blas::gemm_rows`, which cuts the
  edge rows into one OpenBLAS chunk per thread (one call, threaded by OpenBLAS itself, at one thread or below 128
  rows). OpenBLAS rounds a row differently depending on the call it is in, so on main c6f5b6b the fp64 forces and
  virial of `att` and `att_mixed` differed between 1, 2, 4 and 16 threads in the last bits (relative 6e-18 to
  1.2e-16; default and `v3` modules; fp32 and energies were the same bits there). Forcing one serial call does not
  help; calls of a fixed row count do (jobs 61737734, 61738181).
- Fix (`TM_ATT_GEMM`): in the `v3` and `v4` modules the edge MLP multiplies through the packed-weight kernel of the
  linear layers (`linear_kernel.hpp`, unchanged), whose bits do not depend on the row split, so the rows are still
  split per thread; in the baseline module (no FMA, where the linear layers also keep OpenBLAS) through OpenBLAS in
  48 calls of at least 128 rows, a function of the edge count only, each made inside a parallel region. `att` and
  `att_mixed` are the same bits at 1, 2, 4 and 16 threads, fp64 and fp32, default, `v3` and baseline modules
  (jobs 61746684, 61781087; the baseline module needs the linear-layer entry below as well).
- Results change at rounding level against `TM_ATT_GEMM=0` (main's split, the same bits as main at one thread):
  default module fp64 forces and virial up to 3.6e-16 relative at one thread, fp32 the same bits on the cases
  measured, energies unchanged (job 61771685). Test: `test_att_results_do_not_depend_on_thread_count`.
- Calls of fixed row counts through OpenBLAS everywhere were measured first and not kept (job 61738867, att128):
  128-row calls cost 7-10% at one thread; 48 calls of at least 128 rows cost 8-10% at 40 atoms on one thread and
  17-26% at 40 atoms on 16 threads.
- Cost, accepted for determinism (job 61748050, exclusive Ice Lake node, synthetic 128-wide att128 model, SrTiO3,
  median of 3 interleaved rounds, against main). The default (`v3`/`v4`) module is slower in fp64 on one thread,
  because the packed kernel's single-core fp64 rate is below OpenBLAS's AVX-512 DGEMM on these 128-wide layers:

  | fp64, one thread | main (ms) | this change (ms) | change |
  | --- | --- | --- | --- |
  | 40 atoms | 144.0 | 153.4 | +6.5% |
  | 320 atoms | 1195.6 | 1253.9 | +4.9% |
  | 1080 atoms | 4057.6 | 4260.4 | +5.0% |

  The baseline module's fixed OpenBLAS calls cost most on small cells: at 40 atoms +5.9% (fp64) and +7.2% (fp32)
  on one thread, +11.3% (fp64) and +15.1% (fp32) on 16 threads; within -0.4 to +1.9% at 320 and 1080 atoms.
  Everything else is faster: default module fp32 1.3-1.6% at one thread and 4.4-5.8% at 16 threads, fp64 1.8-3.3%
  at 16 threads. MACE-OMAT-0 (no edge MLP, control): within -0.2 to +0.9%. `TM_ATT_GEMM=0` restores the earlier
  split and its speed (and its thread-count dependence).

### CPU: OpenBLAS linear layers no longer depend on the thread count (#281)

- Cause: on OpenBLAS (`TM_LIN_KERNEL=0`, the default in the baseline module `TM_ISA=base`) the linear layers cut
  their row tasks per thread count (`TM_LIN_TASKS`), and at one thread ran one `blas::gemm_rows` call per path.
  OpenBLAS rounds a row differently depending on the call it is in, so on main c6f5b6b results in the baseline
  module changed with the thread count in the last bits for every model: on a 216-atom cell the forces and virial
  of `nonlinear`, the node energies of `residual` and `three_layers`, every force and virial of `att` and
  `att_mixed` (jobs 61737734, 61738181).
- Fix (`TM_LIN_FIXED`, default on; `0` keeps the earlier split): the OpenBLAS tasks are cut from the row layout as
  for 8 threads at every thread count, one thread included, and every GEMM call runs inside a parallel region
  (OpenBLAS single-threaded). The packed-weight kernel (`v3`/`v4` default) is unchanged. Residual, nonlinear and
  three_layers are the same bits at 1, 2, 4 and 16 threads in the baseline module and with `TM_LIN_KERNEL=0` in the
  default module, fp64 and fp32 (job 61781087). The attention models also need their edge MLP fixed, a separate
  change.
- Results change at rounding level against `TM_LIN_FIXED=0`, at one thread too: up to 1.7e-15 relative in fp64 and
  5.3e-7 in fp32 on the 216-atom cell (residual, nonlinear, three_layers, att, att_mixed), energies unchanged there
  (job 61771685). Parity under `TM_ISA=base`: fp32 `agnesi_zbl` stress against mace-torch 3.89e-7 (limit 1e-6), as
  before. Test: `test_cpu_linear_openblas_same_bits_at_any_thread_count`.
- Split chosen by measurement (job 61776447, MACE-OMAT-0, `TM_ISA=base`): as for 16 threads cost up to 2.8% at
  40 atoms on one thread, as for 8 threads up to 2.1% with no loss at 16 threads; 32-row minimum chunks cost up to
  3.8% at 40 atoms on 16 threads.
- Timing (job 61785681, exclusive Ice Lake node, MACE-OMAT-0 medium, SrTiO3, `TM_ISA=base`, median of 3 interleaved
  rounds, against main): one thread +1.9% (fp32) and +2.9% (fp64) at 40 atoms, +0.4 to +1.0% at 320 and 1080
  atoms; 16 threads -1.0% (fp32) and +0.8% (fp64) at 40 atoms, +0.1 to +1.0% at 320 and 1080 atoms.

### CPU exact radial: the last layer per block of edges, no per-edge fallback (#296)

- `radial="exact"` on the CPU (`RadialOp` in `radial_host.hpp`): the forward pass runs each radial network up to
  the input of its last layer and keeps that per edge with its r derivative (`rex_h`, 2 KB per edge in fp64 on
  MACE-OMAT-0 medium instead of the 30 KB of weights and dW/dr). The last layer is evaluated for a block of one
  atom's edges below the cutoff (the receiver's row; in the conv's separate sender pass the sender's list,
  `RadialFn::sender_order`) into a buffer of the calling thread, just before the consumer reads it; the conv reads
  the rows there in place (`RadialFn::block_row`, `WeightSource` in `conv_host.hpp`), other consumers copy them.
  The last layer runs on the packed-weight kernel of #302 in the `v3` and `v4` modules (`TM_REX_KERNEL`), the
  BLAS in the baseline module; at most `TM_REX_ROWS` rows per product (default 48 on the kernel, 128 on the BLAS).
  The hidden layers use the vector activations of #304 (`RexKernel::act_layer`, registered by `radial.cpp` so
  that the GPU hosts, which include the header, compile the same inline code).
- No memory budget and no per-edge fallback: `TM_REX_MB` now only applies with `TM_REX_BLOCK=0`, which restores the
  materialised path bit for bit (same result hashes as main), and above it that path also takes the blocked one.
  `TM_REX=0` (per-edge float64 evaluation) remains as the tests' reference.
- Rounding level against the materialised path (vector activations, kernel sums). A block follows from the graph
  alone, so results are the same bits at 1, 4 and 16 threads and, on the kernel, for any block size. Tests in
  `test_cpu_exact_radial.py`: per-edge reference (fp64 1e-11 / 1e-10), the materialised path to rounding, bit
  identity across block sizes and threads (fp32 and fp64, default, `base` and `v3` modules, fused and separate
  sender pass, skin edges), the over-budget case bit-identical to the default, in-place reads; the exact parity
  tests against mace-torch pass at 1e-10 eV/atom and 1e-9 eV/A in fp64 in every module (job 61737195).
- Exclusive Ice Lake 8360Y node, MACE-OMAT-0 medium on SrTiO3, four interleaved rounds, a fresh process each
  (job 61737196), exact against spline per call (main -> this change) and peak RSS:

  | prec | atoms | 1 thread | 16 threads | peak RSS (16 threads) |
  | --- | --- | --- | --- | --- |
  | fp32 | 320 | 2.45 -> 1.87 | 2.52 -> 1.67 | 508 -> 219 MB |
  | fp32 | 1080 | 2.79 -> 1.88 | 2.55 -> 1.78 | 1337 -> 331 MB |
  | fp32 | 10985 | 2.43 -> 1.83 | 2.38 -> 1.78 | 12136 -> 1929 MB |
  | fp64 | 320 | 2.70 -> 2.00 | 2.60 -> 1.84 | 952 -> 309 MB |
  | fp64 | 1080 | 2.65 -> 1.97 | 2.61 -> 1.88 | 2548 -> 525 MB |
  | fp64 | 10985 | 2.56 -> 1.93 | 2.57 -> 1.85 | 23855 -> 3474 MB |

  The call is 23-34% faster. Over the old budget (`TM_REX_BLOCK=0 TM_REX_MB=1`) the times and hashes equal the
  default's. The spline control is within 0.8% of main. The two timing modes of main's fp32 exact path from process
  to process (fp32 320 atoms, 1 thread: 389-483 ms) are gone: the blocked path's round range is under 1.9% in every
  case.

### CPU conv: materialised weights read in place (#291)

- The convolution's weight source (`WeightSource::row`, `row_d` in `conv_host.hpp`) hands the kernels a pointer
  into the stored `[E, n]` weights instead of copying each edge's row into scratch: the attention block's edge-MLP
  output, and the exact radial weights of `radial="exact"` (`RadialFn::materialised_rows`, `RadialOp` in
  `radial_host.hpp`, with their d/dr rows for dE/dr). The unused zero-filled d/dr row of an edge value is gone.
  The spline path still evaluates into scratch. `TM_CONV_INPLACE=0` keeps the copy.
- Bit-identical to the copy path: tests in `test_cpu_exact_radial.py` (exact and spline, four variants) and
  `test_kernel_attention.py` (`att`, `att_mixed`), fp32 and fp64, default, `base` and `v3` modules (job 61719597).
- Exclusive Ice Lake 8360Y node, one socket, 320 and 1080 atoms, three interleaved rounds against main (job
  61719842), change per call against `TM_CONV_INPLACE=0` in the same build:
  - attention model (128 channels, spline radial): fp32 -3.0% at 1 thread, -1.6 to -1.7% at 16; fp64 -2.3 to
    -2.4% and -1.2%. Round ranges do not overlap.
  - MACE-OMAT-0 medium, `radial="exact"`: fp64 -4.2 / -4.3% at 1 thread, -0.5 / -0.6% at 16. fp32 is within the
    noise of the exact radial op itself, which has two modes per process (its forward varied 233-303 ms at 320
    atoms in the one-run profiles).
  - MACE-OMAT-0 medium with splines (control): within 0.8% either way.
  - conv forward 14-19% less and backward 6-12% less at one thread on the attention and exact cases (one-run
    profiles), 2-10% at 16 threads. Under 3% of a call at 16 threads: kept as bit-identical (#289 rule).

### CPU conv: the fused sender pass stays on domain halos and other asymmetric lists (#293)

- Before: the convolution's backward formed dE/dH in its receiver pass (through each edge's reverse edge) only when
  every edge of the graph had a reverse edge. One edge without one sent the whole graph to the separate sender
  pass, which evaluates the radial weights of every edge a second time. A domain with a halo (a LAMMPS rank, or
  `Engine.set_halo`) always has such edges: those sent by ghost atoms, which receive none.
- Now (`TM_CONV_FUSE_PART`, default on): the reverse-edge map is partial. Two edges are a pair when each is the
  other's only edge with the ends swapped and the exactly negated vector. Paired edges stay in the fused pass; a
  residual sender pass runs over the unpaired edges only, per sender, and adds to the rows the fused pass wrote. The
  map is kept between calls and checked once per call: every pair again, and every unpaired edge for still having
  no partner (nothing to scan for a ghost sender), so a kept map is the map a new scan gives.
  `TM_CONV_FUSE_PART=0` restores the old rule.
- Results: on a list where every edge has its reverse edge the code path is the old fused pass, bit for bit. On a
  halo or another asymmetric list the order of the dE/dH sums differs from the two passes, so results change at
  rounding level against `TM_CONV_FUSE_PART=0`; each row's order is fixed (paired edges, then unpaired ones), so
  results do not depend on the thread count or on the calls the engine has seen.
- Halo rules checked in `engine.cpp` (unchanged): the residual pass writes the ghost rows of dE/dH inside the
  convolution's backward, before `halo_exchange` returns them to their owners; first-writer overwrite is off with a
  halo, and without one the fused pass still writes every row before the residual pass adds.
- Tests (`tests/backends/test_kernel_conv_fuse.py::test_cpu_conv_partial_fusion`; fp64 and fp32; default, `base`
  and `v3` modules; 1, 4 and 16 threads; one engine over a halo graph, the same with moved atoms, the periodic
  graph, a thinned list with a duplicated edge, and a new engine): to rounding against `TM_CONV_FUSE=0`;
  byte-identical to `TM_CONV_FUSE=0` with `TM_CONV_FUSE_PART=0` on the asymmetric lists and to the default on the
  symmetric ones; attention and NonLinear models (never fused) byte-identical to the two passes. Also passing
  (job 61732273): `test_cpu_halo.py` and the q1 parity tests against mace-torch under the three modules; and
  `tests/interfaces/test_lammps.py` on the CPU with the cluster's LAMMPS, by default and with
  `TM_CONV_FUSE_PART=0` (job 61732256).
- Timing, exclusive Ice Lake 8360Y nodes, one socket, MACE-OMAT-0 medium, SrTiO3, three interleaved rounds per job
  (jobs 61719933 and 61730832 with trial switches compiled in, 61732283 the committed code).
  - Bare engine against main, one domain with every periodic image as a ghost atom (13-37% of the edges sent by
    ghosts), per call: fp32 -3.3 to -6.7% at 320-1080 atoms and -7.9% at 10985 (16 threads); fp64 -4.0 to -7.1%
    and -7.8%; 1 and 16 threads; round ranges never overlap. The convolution's backward is 7-13% less (one-run
    profiles); `TM_CONV_FUSE_PART=0` timed as main (within 0.8%).
  - LAMMPS (`pair_style turbomace` on the CPU, the cluster's LAMMPS 22Jul2025, x86-64-v4 library of this
    change, 1080 and 10985 atoms, default against `TM_CONV_FUSE_PART=0` in the same library, job 61732283), per
    step: 2 ranks x 8 threads -4.9 to -6.8%, 1 x 16 -5.5 to -7.4%, 4 x 4 -3.0 to -5.6%; ranges never overlap.
  - Periodic single-process graph: no systematic change. At 320-10985 atoms within 0.7% on 16 threads, and on one
    thread between -1.3% and +1.2% with the sign differing between the three jobs for the same case; at 40 atoms
    -0.9 to +1.1%.
- Measured and not kept (details in `TODO.md`): the fused pass for radial weights that depend on the direction
  (NonLinear blocks), and a short cut for rows without edges in the conv loops.

### CPU conv: channel counts and sender groups of more than 8 pairs (#292)

- The gap first (exclusive Ice Lake node, SrTiO3 40-1080 atoms, fp32 and fp64, 1 and 16 threads, three
  interleaved rounds, jobs 61719957 and 61730763). Since #287 and #288 the receiver and forward block kernels take
  the channel count at run time for every model, in whole vectors with a short scalar tail; only the sender kernels
  and the row offsets had a compile-time count, for 32, 64 and 128 channels. Forcing the run-time count
  (`TM_CONV_CC=0`) costs 3.4-6.2% of a call at 16 channels, 0.1-2.7% at 96, 0.3-2.0% at 128 (MACE-OMAT-0 medium)
  and 0.5-1.5% at 192 at 320-1080 atoms; 1.0-2.6% with l = 2 hidden features at 128 channels.
- The compile-time count now also covers 16, 96 and 192 channels. Other counts keep the run-time count and record
  no notice: there is no slower fallback kernel, only the constant is missing.
- An input component with more than 8 (output component, input component) pairs in the sender pass (models with
  `max_ell=4`) forms its sum in a register in one pass over the channels (`send_group_n`) instead of a scratch
  row with one pass per pair. `TM_CONV_SENDN=0` keeps the previous path.
- A conv op whose blocks have different multiplicities (for example hidden irreps `128x0e+64x1o`) is rejected when
  the engine is built, naming the instruction and the counts. Before, the CPU engine used the multiplicity of the
  last instruction's input block for every block and computed wrong rows.
- Bit-identical: outputs are the same bytes as `TM_CONV_CC=0` and `TM_CONV_SENDN=0` (energy, node energies, forces,
  virial; default ISA, `base` and `v3`, fp32 and fp64, 1 and 4 threads, fused and separate sender pass;
  `tests/backends/cpu/test_cpu_conv_channels.py`, job 61737190).
- Against main (job 61737192), per call at 320-1080 atoms: 16 channels -2.9 to -5.5%, 96 channels -1.8 to +0.3%,
  96 channels with l = 2 hidden features -0.5 to -1.9%, 192 channels -0.9 to +1.4% (mostly within noise); the
  64-channel `max_ell=4` model -5.4 to -7.9% in fp32 (+3.5% at 40 atoms on 16 threads) and unchanged in fp64.
  MACE-OMAT-0 medium (unchanged path): fp32 -0.7 to +0.5%, fp64 one thread +0.8 / +1.0% at 320 / 1080 atoms
  (outside the round ranges; the first job measured +0.8% too), 16 threads +0.1 to +0.3%.
- Tried and not kept: the sender kernels with a run-time count unrolled two vectors at a time for every model
  (bit-identical; job 61730763): they recovered half of the 16-channel gap in fp32, none in fp64, and were about
  1% slower than the compile-time count at 128 channels.

### CPU radial: packed fp64 spline table, 24 bytes per column (#294)

- `TM_SPLINE_PACK=0` restores the double table. CPU fp64 only; fp32 and the table the GPU backends upload are
  unchanged.
- Bound first (job 61719562, a hack reading B, C, D as float, accuracy ignored): fp64 calls 7.7-8.7% faster at 1080
  and 10985 atoms, 1 and 16 threads. Patch: `scratch/2026-11/cpu-wave1/cpu-294-spline-bytes/bound-hack-294.patch`.
- Built: a CPU-only copy with rows of [double A, double B, float C, float D], 64-byte aligned. `table` is built with C
  and D rounded to float, the grid search and the stored-table error include that rounding, the packed copy is exact
  and the double table is freed; it is unpacked losslessly before an incremental rebuild (`TM_TABLE_INCR`). If the
  stored-table error with float C, D exceeds `spline_tol` the table is rebuilt in double with a notice.
- `TM_SPLINE_PACK` is read at every table build. The CUDA tests that compare against a CPU fp64 reference more
  tightly than the spline tolerance (`test_cuda_symcon.py`, `test_cuda_atomic_energy_output_modes`, q1's
  `test_cuda_fp64_against_cpu_and_fp32_against_mace`) build that reference on the double table
  (`support.helpers.gpu_spline_table`); with the packed table they differed by 2e-10 in forces (relative 1.1e-9
  in stress), the expected spline-level change, not a CUDA defect.
- Float B was tried and not kept: its rounding is 6e-8 of dR/dr at every knot. MACE-OMAT-0 medium's stored-table
  error became 1.04e-7 > 1e-7, and the packed table was refused at the default tolerance. Making the search include
  it pushed tables at `spline_tol=1e-8` over the memory budget (synthetic models 2.7-8 GB, MACE-OMAT-0 medium 60 GB).
- Rounding-level change: another grid where the rounding moves a segment over the tolerance. MACE-OMAT-0 medium, 135
  atoms, against the exact radial MLP: energy 6.88e-10 eV/atom, forces 7.81e-7 eV/A with either table; packed
  against double 3.6e-13 eV/atom, 2.0e-9 eV/A. Synthetic models: within the double table's own spline error (job
  61730928).
- Exclusive Ice Lake node, MACE-OMAT-0 medium SrTiO3, 3 interleaved rounds (job 61730929): fp64 -6.1 to -7.0% per
  call at 40, 320, 1080 and 10985 atoms, 1 and 16 threads (ranges do not overlap). Conv forward -13% and backward
  -7% at 1080 atoms, 16 threads. fp32 within -0.7 to +0.1%; `TM_SPLINE_PACK=0` times as main. The resident table is
  25% smaller (464 to 348 MB). The first call pays the packing: +36 ms at 40 atoms, 16 threads. Peak RSS of the
  first 1080-atom call rises from 1041 to 1294 MB (both tables briefly exist); RSS after it falls from 1041 to 946 MB
  (job 61737001).

### Docs: order of the atoms in the input (#301)

- New section "Order of the atoms in the input" in `docs/performance.md`, linked from `docs/guide/compute.md`. It
  explains what ordering atoms spatially means, which inputs are usually ordered already, and gives a tested
  Morton-order recipe with ASE and NumPy, including how to map forces back to the original order.
- Measured on the CPU (job 61719593; MACE-OMAT-0 medium, SrTiO3 at 10985 and 98415 atoms, Ice Lake): atoms in
  random order are 15-35% slower per call than atoms in spatial order, almost all of it in the conv backward.
  A supercell in lattice order is within 3% of the best order, so the engine does not sort.

### CPU: subnormal model weights set to zero at load, `TM_FLUSH_SUBNORMAL=0` keeps them (#281, follow-up of #303)

- Found while counting paths for #303: MACE-MPA-0 medium holds 3217 fp64-subnormal weights. 1023 of them are one
  whole output channel (56) of 8 of the 10 paths of `msg1`, the linear after the second interaction's convolution;
  2194 are in a symmetric-contraction weight (`pc1`). In fp32 the float cast makes all but 513 zero (those 513 are in
  the `pc0` symmetric-contraction weight). MACE-OMAT-0 medium, MACE-OFF23 small and MACE-OFF23 medium have none.
- Cause: zeroing the values made `msg1`'s forward 10-13x faster, left its backward and the rest of the call
  unchanged, and gave the same energy, forces and virial bit for bit (measured); the `pc1` values had no visible cost.
  Why only the forward (inferred from where the values sit, not profiled): in the forward pass channel 56's
  accumulator takes only subnormal products, so every multiply-add on its vector has a subnormal result, which x86
  handles in microcode; the backward pass meets each of those weights once inside a sum of normal terms (subnormal
  operand, normal result), which runs at full speed.
- `Engine::add_op` (CPU engine only; CUDA, HIP and Metal unchanged) now sets every real-valued op parameter with
  magnitude below the smallest normal number of the engine's precision to zero, silently. Default on (maintainer's
  decision, 14 Nov: it changes what is computed, though in every measured case not a bit of the results).
  `TM_FLUSH_SUBNORMAL=0`, set before the model is loaded, keeps the stored values (the previous behaviour) and records
  one notice with their count that names the switch.
- Exclusive Ice Lake 8360Y node, three interleaved rounds, flushed against kept (job 61738960), per call: MACE-MPA-0
  fp64 -19.9% (320 atoms, 1 thread), -17.5% (320, 16), -19.2% (1080, 1), -18.3% (1080, 16), round ranges far apart;
  `msg1` forward 79.7 -> 6.3 ms (320, 1 thread), 270.8 -> 22.5 ms (1080, 1), 5.36 -> 0.62 ms (320, 16), 18.1 -> 2.0 ms
  (1080, 16). Controls within noise: MACE-MPA-0 fp32 -0.6 to +0.4%, MACE-OMAT-0 -1.3 to +0.6%. Kept values timed
  as main (-0.5 to +1.6%). `base` module, shared node (job 61737717): -5 to -6%.
- Accuracy (job 61737988): flushed against kept bit-identical in energy, forces and virial on MACE-MPA-0 and
  MACE-OMAT-0, SrTiO3 135 and 1080 atoms, fp32 and fp64, default, `base` and `v3`, 1, 4 and 16 threads.
  `tests/backends/test_fallback_warnings.py` (`test_subnormal_weights_notice_and_flush`: silent and flushed by
  default, flushed equals zeroed bit for bit; with `TM_FLUSH_SUBNORMAL=0` one notice with the count in each
  precision, silent where the values are normal or zero after the cast; a model without subnormals unchanged by the
  switch) under the default, `base` and `v3` modules; `tests/parity/test_mace_mpa.py` CPU fp32 and fp64 pass both
  ways in all three modules.

### CPU engine with a halo: parallel exchange and gradient overwrite (#312)

- `TM_HALO_PAR` (default on): the halo exchange's reverse pass (pack, zeroing, adding the ghosts' gradients
  to their owners) runs in parallel, the additions per distinct owned row in the serial loop's peer order, and
  the LAMMPS glue copies image rows over the threads. `TM_HALO_PAR=0` is the serial exchange.
- `TM_HALO_OVW` (default on): first-writer overwrite of gradients (`TM_OVERWRITE`) also under a halo, wherever
  no one reads the ghost rows a row-local first writer leaves unwritten (not exchanged and produced by an op
  that reads owned rows only, or a first writer that writes every row). It was off for every gradient under a
  halo. `TM_HALO_OVW=0` restores that. The rule assumes the halo contract's owned receivers: a graph in which a
  ghost row receives edges is run with every gradient zeroed, as with `TM_HALO_OVW=0`, and records a notice (one
  comparison per plan; `test_cpu_halo_ghost_receiver_falls_back` checks the bytes).
- Both byte-identical to the previous path at 1, 4 and 16 threads, fp64 and fp32, default, `v3` and `base`
  ISA builds, also with `TM_SKIP_GHOSTS=0`, each run from a stale arena (`test_cpu_halo_switches_byte_identical`).
- LAMMPS step, 16 cores (job 61739218, MACE-OMAT-0 medium, SrTiO3): both together 9.8-22.1% faster at one rank
  (1080 atoms fp32 67.8 -> 52.8 ms, 10985 atoms fp64 973 -> 878 ms) and 7.9-18.5% at 2x8 and 4x4;
  `TM_HALO_PAR` alone 1.9-16.2%, `TM_HALO_OVW` alone 3.7-12.2%. One rank now reaches 78-85% of the bare engine
  (was 61-77%); the rest of the gap is the conv on ghost senders (#293). A periodic graph without a halo is
  unchanged. `bench/baselines/cpu-lammps-2026-11/README.md`, section 5.

### LAMMPS CPU pair style against the bare engine (#312)

- `bench/baselines/cpu-lammps-2026-11/` (job 61719924, exclusive Ice Lake 8360Y node, socket 0, MACE-OMAT-0
  medium on SrTiO3): `pair_style turbomace ... device cpu` on one rank and 16 threads reaches 59-64% of the bare
  engine's atom-steps/s at 1080 atoms and 74-76% at 10985 atoms (fp32 and fp64). At a fixed 16 cores, 2x8 ranks x
  threads is level with 1x16 (within 4%), 4x4 costs 1-10% and 8x2 5-22%; on 36 cores at 10985 atoms 1x36 to 4x9
  reach 70-75% of the bare engine.
- The gap at one rank, from the engine's time record inside LAMMPS: halo exchange 26-47% (pack, copy and the
  serial reverse pass, with no MPI data at one rank), unfused conv 17-31% (ghost senders turn the fused sender
  pass off; #293), other conv work on ghost senders and skin pairs 18-21%, gradient zeroing 13-19% (no
  first-writer overwrite with a halo), graph rebuilds under 0.1%, the glue outside the engine 0.02 ms per call.
- The default (portable) `libturbomace_lammps.so` is 36-53% slower than one built with
  `TURBOMACE_LAMMPS_MARCH=x86-64-v4`; the LAMMPS guide now says so.
- `TM_LAMMPS_PROFILE=1`: each rank's CPU engine prints its time record (stages, conv, halo, rebuilds, glue time)
  to stderr when the pair style is destroyed. Timers only, results bit-identical (tested at `%.17g` on 1 and 2
  ranks, fp64 and fp32).
- Not kept: removing the per-step zero shift array (engine-owned graph with zero image indices) and the per-step
  per-atom energy copy. Bit-identical, but within noise (-1.7% to +0.9% per step) and it needed a C table
  version bump; patch in the baseline folder, entry in `TODO.md`.

### CPU: BLAS threads kept to one per engine call for any BLAS, and a per-model thread count (#314)

- The engine identifies the BLAS library at run time (`blas.cpp`; `turbomace._core.blas_info()`: the file that provides
  `cblas_dgemm`, found with `dladdr`, and its control functions, found with `dlsym`) and keeps it at one thread during
  each engine call (`blas::ThreadScope` in `Engine::compute` and `prepare_graph`): MKL and BLIS/AOCL-BLAS with their
  thread-local setters on the calling thread (restored after the call) and on each OpenMP worker that calls a GEMM;
  OpenBLAS pthreads builds and FlexiBLAS (unless its backend is an OpenBLAS OpenMP build) with the process-wide setter
  while at least one call runs, restored after the last; OpenBLAS OpenMP builds need nothing (one thread inside
  parallel regions by themselves). Before, the engine
  called `openblas_set_num_threads(1)` once for the whole process (`TM_BLAS_SCOPE=0` keeps that), which did nothing
  for MKL or BLIS and also limited NumPy when it shared the library. An unrecognised library records a notice
  (`TurboMACEWarning`).
- `turbomace.load(..., num_threads=n)` and `TurboMACE.num_threads` (`Engine.num_threads`): the OpenMP thread count of
  one model's engine calls, set on the calling thread for the call and restored after it. Default `None`/`0`:
  `OMP_NUM_THREADS`, unchanged. A model set to n threads gives the same bits as `OMP_NUM_THREADS=n`
  (`tests/backends/cpu/test_cpu_blas_threads.py`, fp64 and fp32, `TM_ISA` default, `base`, `v3`).
- Results: bit-identical to the previous path with the same BLAS (the scope changes thread counts only; tested
  against `OMP_NUM_THREADS`). Another BLAS changes results at rounding level (table below).
- Found on BlueBEAR: NumPy puts FlexiBLAS's `cblas_*` into the process's global scope, so the engine's GEMMs run
  through FlexiBLAS (backend OpenBLAS 0.3.27, an OpenMP build) whatever library `_core` was linked with.
- Per-BLAS timing (exclusive Ice Lake 8360Y node, one socket pinned, MACE-OMAT-0 medium, SrTiO3, graph mode, median of
  3 interleaved rounds, ms per call; each library preloaded so that it serves the engine; jobs 61730756 for OpenBLAS
  and FlexiBLAS, 61736969 for MKL 2024.2 (GNU threading layer) against OpenBLAS again, 61720395 for BLIS 1.0 against
  OpenBLAS). OpenBLAS is 0.3.27 (OpenMP build); FlexiBLAS 3.4.4 runs the same OpenBLAS.

  | config, 1080 atoms | prec | thr | OpenBLAS | FlexiBLAS | MKL (its job's OpenBLAS) | BLIS (its job's OpenBLAS) |
  | --- | --- | --- | --- | --- | --- | --- |
  | default (`v4`) | fp64 | 1 | 1054.9 | 1057.0 | 1053.1 (1055.9) | 1038.9 (1041.6) |
  | default (`v4`) | fp64 | 16 | 72.39 | 72.84 | 72.88 (72.94) | 72.49 (72.48) |
  | default (`v4`) | fp32 | 16 | 41.33 | 41.24 | 41.24 (41.19) | 41.43 (41.71) |
  | `TM_LIN_KERNEL=0` | fp64 | 1 | 1068.5 | 1065.0 | 1075.1 (1068.5) | 1062.4 (1048.3) |
  | `TM_LIN_KERNEL=0` | fp64 | 16 | 74.19 | 73.78 | 74.16 (74.59) | 76.76 (74.05) |
  | `TM_LIN_KERNEL=0` | fp32 | 16 | 42.75 | 42.74 | 42.03 (42.67) | 44.29 (43.33) |
  | `radial="exact"` | fp64 | 1 | 2803.7 | 2799.7 | 2581.3 (2821.2) | 2777.9 (2784.4) |
  | `radial="exact"` | fp64 | 16 | 189.1 | 190.6 | 175.6 (190.0) | 190.6 (188.9) |
  | `radial="exact"` | fp32 | 16 | 111.0 | 115.2 | 95.9 (111.3) | 110.4 (105.4) |

  Default build: no BLAS in a call (the first call's spline table build only; 5.9 s at one thread, 0.45 s at 16 at
  40 atoms, OpenBLAS; BLIS 10% slower there), so every library is within noise. `TM_LIN_KERNEL=0` (the `base` build
  and other architectures): MKL 1.5% faster at 16 threads in fp32 (40 atoms: 2.9%), BLIS 3.7% slower at 1080 atoms and
  23% at 40 atoms on 16 threads (fp64 4.76 against 3.87 ms). Exact radial: MKL 7-14% faster per call, BLIS within 5%.
  Results against OpenBLAS (16 threads, 40-1080 atoms): fp64 forces 2e-13 eV/A in every config (the spline tables
  round differently), fp32 default identical, fp32 exact forces 3e-6 eV/A; FlexiBLAS identical bits.
- Scope cost (40 atoms, fp64, every call through the BLAS): MKL's thread-local set and restore 0.0% (1 thread) and
  -0.2% (16) against `TM_BLAS_SCOPE=0`; default build with the BLAS variables unset, 40 atoms, against the base
  worktree: -1.3% to +0.4% (job 61730756); 320 and 1080 atoms at 1 and 16 threads: -0.5% to +1.1%, round ranges overlapping (job 61720395).
  Setting FlexiBLAS's count per call cost 0.8% at 40 atoms and one thread, so FlexiBLAS with an OpenMP OpenBLAS
  backend is left alone. `TurboMACE.num_threads=16` in a process started with `OMP_NUM_THREADS=1`: -0.4% to +0.8%
  against `OMP_NUM_THREADS=16` (job 61720395).
- Threads during a call (`/proc/self/task`, 16 threads, exact radial and `TM_LIN_KERNEL=0`): no thread beyond the
  engine's team with OpenBLAS, FlexiBLAS, MKL (GNU and Intel threading layers) and BLIS, with and without
  `TM_BLAS_SCOPE=0` (jobs 61730756, 61736969): in these runs the uncontrolled libraries did not oversubscribe either,
  so the check does not show a case the scope fixes. BLIS 1.0: `test_cpu_linear_tasks.py` fails or times out, with
  `TM_BLAS_SCOPE=0` as well (jobs 61720395, 61730756); not investigated further.

### CPU: measured on Sapphire Rapids and Emerald Rapids as well as Ice Lake (#315)

- Measurement only, no engine or selection change: `bench/baselines/cpu-types-2026-11/` (one set per CPU type,
  write-up in its `README.md`); `docs/performance.md` now lists which CPUs are measured and which are not.
- Setup: Xeon 8360Y (Ice Lake, job 61720039), 8480CL (Sapphire Rapids, 61730658) and 8570 (Emerald Rapids,
  61720038), exclusive nodes, one socket pinned, main c6f5b6b built on each type with its own BEAR tree;
  MACE-OMAT-0 medium on SrTiO3, 40-10985 atoms, fp64 and fp32, 1 and 16 threads, three interleaved rounds.
- The automatic `v4` is the fastest module on Sapphire and Emerald Rapids in every case (`v3` 3-10% slower, `base`
  1.6-1.8x); the packed linear kernel and the symcon chunk widths are confirmed on all three types.
- 512-bit vectors in `v4`: fp64 4-8% faster on Emerald Rapids and 0-4% on Sapphire Rapids, fp32 12-35% slower, both
  slower on Ice Lake; not shipped, the options are in `TODO.md`.
- Targeted CPU tests (`test_isa`, `test_cpu_linear_tasks`, `test_cpu_activations` under v4/v3/base,
  `test_cpu_symcon`, `test_cpu_fp32`) pass on all three types (jobs 61720432-61720434).
- Not measured: AMD (the account cannot use BlueBEAR's Genoa partitions), AVX2-only x86, aarch64 and Apple Silicon.

### CPU: host D3/D4 dispersion, vector ATM kernel, C6 table and MINRES charges (#317)

- Vector three-body (ATM) kernel (`TM_ATM_SIMD=0`: the scalar loop): screening, a block gather by 4 x 4
  transposes and the triangle formulas in short passes over four lanes, with a vector cube root (cubic seed,
  two Newton steps and a correction from exact products; at most 0.5 ulp against 80-bit `cbrtl` in the base,
  v3 and v4 builds). Same triangles, rounding-level results (forces 2.5e-13 relative to the largest at 320
  atoms).
- Per-atom-pair C6 table for that kernel (`TM_C6_CACHE_MB`, default 256 MiB: `24 N^2` bytes with forces, up
  to 3344 atoms): bit-identical to forming the products per triangle.
- D4 charges by Jacobi-preconditioned MINRES on a packed symmetric matrix from 1024 atoms (`TM_EEQ_MINRES`):
  half the memory of the dense LU (27 instead of 52 MB at 2560 atoms), backward error refined to 2^-48,
  charges independent of the thread count, results within 1e-12 relative of the LU.
- `HostDispersionContext.info` reports the path, triangle count, table bytes, solver iterations and matrix
  bytes of the last call; `bench/dispersion_cpu.py` records it with the peak memory.
- SrTiO3, one Ice Lake socket: D3 + ATM and D4 + ATM 4.2-4.7x faster at 40-320 atoms and 3.5-4.1x at 2560
  atoms (320 atoms D4 + ATM on one core 23.2 -> 5.2 s; job 61737099); D4 without ATM at 2560 atoms 9-18%
  faster; D3 and small D4 unchanged; MACE without dispersion unchanged. Milliseconds per warm call, before (main) / after
  (SrTiO3, default cutoffs, `bench/dispersion_cpu.py`; moved here from `docs/guide/dispersion.md` in #318):

  | atoms | threads | D3 | D3 + ATM | D4 | D4 + ATM |
  | ---: | ---: | --- | --- | --- | --- |
  | 40 | 1 | 16.6 / 16.6 | 2764 / 630 | 17.6 / 17.5 | 2897 / 624 |
  | 40 | 16 | 5.1 / 5.1 | 284 / 67 | 4.4 / 4.6 | 295 / 67 |
  | 320 | 1 | 132 / 132 | 22126 / 5092 | 302 / 302 | 23152 / 5242 |
  | 320 | 16 | 11.7 / 11.8 | 1504 / 344 | 24.4 / 24.1 | 1560 / 358 |
  | 2560 | 1 | 1062 / 1059 | 178778 / 43886 | 13975 / 12737 | 196748 / 56321 |
  | 2560 | 16 | 66.7 / 66.7 | 11239 / 2783 | 972 / 825 | 12559 / 3592 |


### CPU: thread scaling beyond 16 threads explained (#285)

- Measurement study, no engine change: `bench/baselines/cpu-thread-scaling-2026-11/thread-scaling.md`.
- Setup: one exclusive two-socket Ice Lake 8360Y node (job 61650069); MACE-OMAT-0 medium, SrTiO3 at 1080, 10985
  and 98415 atoms, fp64 and fp32, 1-72 threads, three memory policies.
- Efficiency at 72 threads (graph mode, local memory): 54% at 1080 atoms and 59% at 10985 atoms (fp64; 52% and
  67% in fp32).
- Causes, as shares of the lost core-time at 64-72 threads:
  - memory and cross-socket contention: 30-71%, inferred;
  - idle threads: 45-60% at 1080 atoms, 15-25% at 10985;
  - clock drop under the package power limit: 8-15%;
  - memory placement: 0-3%.
- Local first touch already spreads the arena over both sockets and equals `--interleave=all` within 3%.
  Binding all memory to one socket costs up to 23%.
- 36 threads as 18 + 18 cores are 9-18% faster than one full socket, which runs at its 250 W limit.

### CPU: where the per-call time goes at 3-200 atoms (investigation, #286)

- No engine change. `bench/baselines/cpu-small-systems-2026-11/small-systems.md` (Ice Lake, exclusive node, MACE-OMAT-0
  medium, jobs 61650152 and 61665029): at 16 threads conv is 55-61% of a 5-40 atom call, the linear layers 20-31%, 45-54
  OpenMP regions cost an estimated 3.6-9.7% (#300 then measured fewer regions: 0-2% gain, not kept), the Python front end of the engine call is 0.02-0.04 ms, `compute()` adds
  0.15-0.7 ms and the ASE calculator 0.35-0.75 ms (10-23% at 5-40 atoms, 5-7% from 135 atoms). 16 threads is fastest from
  10 atoms, 8 threads at 3-5 atoms (-8% fp64, -21% fp32 at 5 atoms). `OMP_WAIT_POLICY=passive` or `GOMP_SPINCOUNT=0`
  cost 4.5-60%, `active` gives nothing.
- The per-process bimodality of the 40-atom call was the unaligned arena: it returns with `TM_ALIGN=0` (fp64 4.22 or 4.36 ms,
  fp32 2.52 or 2.62) and is gone on main (#297).

### CPU radial: reuse of spline tables when an element is added (#295)

- A call that brings a new element to a prepared CPU engine no longer rebuilds every spline table. The engine keeps,
  per element pair, the grid, the column maxima and the measured stored-table error of the last build
  (`RadialOp::table_cache`). The next build for a larger element set searches and fills only the pairs it has not
  seen and the few segments whose grid could change, and copies the other rows to their place in the new layout.
  The column scale (`colmax`) only grows when pairs are added, which can only lower the interpolation error of every
  level, so an old segment keeps its grid when the levels that failed before still fail at the new scale (checked
  with a bound on their recorded errors) and was not capped; every other segment is searched again. The stored-table
  error is recorded per column and segment and divided by the scale at the end, so it is rescaled exactly.
  The tables, `spline_error` and every result are bit-identical to the full rebuild, in fp64 and fp32 and under the
  default ISA, `TM_ISA=base` and `v3` (`tests/backends/cpu/test_cpu_table_incremental.py` compares a hash of the
  table bytes, pair index, grids and error, `TM_TABLE_HASH=1`, and the results). `TM_TABLE_INCR=0` rebuilds
  everything as before. Applies to per-pair grids on the CPU only (the CUDA, HIP and Metal hosts rebuild).
- MACE-OMAT-0 medium, SrTiO3 elements plus Ca, Zr, Fe, Mn (7 elements, 28 tables), one more element, whole call
  (fresh process, 3 samples, median, jobs 61651269): Li (8 new tables) 2518 -> 743 ms on 16 threads, 35.2 -> 8.6 s on
  one thread (fp64; fp32 2474 -> 703 ms and 36.6 -> 8.7 s); Hf (all its pairs share an existing table) 1961 -> 123
  ms and 28.7 -> 0.61 s. Cost: the old and new tables exist together while the rows are copied, so the peak resident
  memory of such a call grows by about the size of the old tables (fp64, 7 -> 8 elements: 3.3 -> 5.2 GB). The cold
  first call (3 to 10 elements) is not changed (-1% to +5%, within the noise of the shared node).
- Not done (reasoned from the code, not measured): reusing the knots of n for 2n in the interval search. The levels do not evaluate the same distances
  bit for bit (the sum a + k h and (a + k h) + h round differently), so only a part of the rows could be reused, and
  a batch of different size may go through another OpenBLAS kernel, so the reused rows could differ from a fresh
  evaluation in the last bit; the tables would then be rounding-level, not bit-identical, for an estimated 10% of the cold
  build at best.

### CPU linear layers: packed-weight small-GEMM kernel (#302)

- `linear` and `elem_linear` run on TurboMACE's own kernel (`cpp/src/cpu/linear_kernel.hpp`) instead of one OpenBLAS GEMM
  per path, element range and row chunk. Each (path, element) weight matrix is packed on first use into column panels
  (forward and transposed, only for elements present in a graph); a register tile of 6 rows by 4 vectors (v4, 64-byte
  vectors), 2 vectors (v3) or 1 vector (base) sums every path into a block in one accumulator, with the zero fill and
  the bias folded in, and the backward adds the old gradient last unless the op is its first writer. Each output
  element has one fixed order of operations, so the row chunks no longer need 16 rows (they are cut at multiples of 6)
  and the results are the same bits at every thread count and chunking, in both precisions and every ISA module.
  Against OpenBLAS the results change at rounding level. `TM_LIN_KERNEL=0` restores the OpenBLAS paths (and with them
  `TM_LIN_TASKS`).
- Single-core microbenchmark, 128 x 128 weights, 1-256 rows, Ice Lake 8360Y, shared node (job 61646968; indicative
  only): the v4 kernel takes 0.23-0.87 of OpenBLAS's time at every row count in both precisions and both passes; the
  v3 build (256-bit vectors) is faster up to 48 rows and 15-50% slower from 64 rows, where OpenBLAS uses AVX-512.
  With 32-byte vectors in the v4 build the kernel was also slower from 64 rows (job 61645880), hence its 64-byte
  vectors.
- MACE-OMAT-0 medium on SrTiO3, graph-only energy + forces + virial, exclusive Ice Lake 8360Y node, one socket
  pinned, five interleaved rounds against main 007aaee (`wt/cpu-w2-base`, job 61649770; v4 module), median of the
  round medians, ms: 16 threads fp32 40 atoms 2.508 -> 2.271 (-9.4%), 320 14.432 -> 13.991 (-3.1%), 1080 45.410 ->
  44.269 (-2.5%); fp64 4.198 -> 3.841 (-8.5%), 24.268 -> 23.514 (-3.1%), 78.838 -> 77.024 (-2.3%); one thread -1.3 to
  -2.1% at every size and precision. The rounds' ranges do not overlap at any case; `TM_LIN_KERNEL=0` in the same
  build was within 0.8% of main in every case. The four linear ops together (`TM_PROFILE`, one run each), base -> kernel: 16
  threads fp32 0.58 -> 0.35 / 2.05 -> 1.64 / 5.32 -> 4.05 ms at 40 / 320 / 1080 atoms, fp64 1.13 -> 0.69 / 3.43 ->
  2.70 / 9.33 -> 7.65 ms; one thread fp32 2.62 -> 2.02 / 15.6 -> 12.8 / 52.5 -> 42.9 ms, fp64 4.41 -> 3.75 / 29.3 ->
  25.5 / 101.2 -> 88.7 ms.
- Accuracy (job 61651819; default, `v3` and `base` modules; 1 and 16 threads bit for bit in every case): largest
  difference against `TM_LIN_KERNEL=0` on MACE-OMAT-0 medium SrTiO3 40 and 320 atoms, fp64: energy 3e-15 eV/atom,
  forces 8e-15 eV/A, stress 3e-17 eV/A^3; fp32: 2e-7 eV/atom, 3e-6 eV/A, 2e-8 eV/A^3. On seven synthetic variants
  (residual, hidden_l2, corr4, att, nonlinear, bias_readout_multihead, embedding; 216 C/H/O atoms) the force differences
  are at most 2.2e-6 of the largest force in fp32 (nonlinear, `base` module; 1e-6 or less elsewhere) and 1e-14 in fp64. q1 CPU parity passes.
- Tests: `tests/backends/cpu/test_cpu_linear_tasks.py` (bit identity at 1, 4 and 16 threads and rounding-level
  agreement with OpenBLAS on four model cases including the CPU halo; the OpenBLAS task test now sets
  `TM_LIN_KERNEL=0`) and `tests/native/linear_kernel_test.cpp` (every row tail and panel shape against long double,
  and bit identity of other row splits, compiled with each ISA build's flags in both precisions).
- Default per ISA module (group merge, #281): the kernel in the `v3` and `v4` modules, OpenBLAS in the baseline
  x86-64 module and on other architectures; `TM_LIN_KERNEL=1` / `0` force either. In the baseline module (no FMA, each
  product rounded on its own) the kernel moved the fp32 stress of `test_cpu_engine[fp32-exact-1e-07-agnesi_zbl]`
  against mace-torch from 3.9e-7 to 1.05e-6, above its 1e-6 limit, and made calls 9-34% slower than OpenBLAS (job
  61664240, Ice Lake 8360Y, same build with `TM_LIN_KERNEL=0`). `v3` module on the same node, where OpenBLAS uses
  AVX-512 whatever TurboMACE's module: 16 threads 0 to 20% faster per call (40/320/1080 atoms, fp32 and fp64), one
  thread 2-4% faster at 40 atoms and 0.9-2.9% slower at 320 and 1080 atoms; kept on. An AVX2-only CPU was not
  measured. `test_cpu_linear_kernel_default_per_isa_build` pins the default; the thread-count test forces the kernel
  in every module.

### CPU symmetric contraction: chunk width per precision and register accumulators (`cpu-306-symcon-width`, #306)

- **Register accumulators** (`TM_SYMCON_REGACC=0` for the previous path): the forward walk added every (monomial,
  output) pair to an accumulator row in memory, a load and a store per pair with a store-to-load chain between pairs
  to the same output. An op with at most 4 output components (`128x0e+128x1o`, a scalar last layer) now keeps each
  output's chunk sum in registers, from a per-node table of the coefficient row of each output (`wrow`, CPU only),
  and stores it straight to the output row. The walk keeps one call site per instantiation.
- **Chunk width per precision**: the walk's default is 32 channels in fp32 and 16 in fp64 (was 32 in both;
  `TM_SYMCON_CHUNK=32` restores it). Measured at 8, 16, 32 and 64 channels with and without register accumulators,
  1 and 16 threads, `v4` build: fp32 is fastest at 32 either way; fp64 at 16 only with register accumulators (without
  them 16 was 2-3% slower per call than 32 on the correlation-4 model); 8 and 64 are slower in both precisions.
- Same bits: every channel's arithmetic is lane-wise and in the same order at every width, and each output adds its
  pairs in walk order either way (`test_cpu_symcon_chunk_width_is_bit_identical` at 8/16/32/64 channels with and
  without register accumulators, `test_cpu_symcon_register_accumulators_are_bit_identical`; both precisions, default,
  `base` and `v3` builds).
- Ice Lake Xeon 8360Y, exclusive node, one socket pinned, SrTiO3, graph-only energy + forces + virial, base 007aaee,
  three interleaved rounds (job 61650008, median of the round medians). Per call at the new defaults: correlation-4
  synthetic model (128x0e+128x1o, max_ell 3) fp32 -3.0% (320 atoms, 1 thread) / -2.9% (1080 atoms, 16 threads), fp64
  -4.5% / -3.7%; MACE-OMAT-0 medium fp32 -0.9% / -0.4%, fp64 -1.6% / -0.7% (under 3%). Forward symcon -24 to -37% in
  fp32 and -8 to -16% in fp64; backward unchanged in fp32 (within 1%) and -3 to -12% in fp64 (16 channels).
  Confirmation of the defaults without switches (job 61656326, same setup): correlation-4 fp32 -0.9% / -2.7%, fp64
  -3.1% / -3.3% (`v3` build: fp32 -2.9% / -0.1%, fp64 -5.1% / -6.4%); MACE-OMAT-0 medium -0.3 to +0.2% (within the
  noise); `TM_SYMCON_REGACC=0 TM_SYMCON_CHUNK=32` times as the baseline (0 to +1.9%).

### CPU: node-operation clean-ups (#307)

- The unfused `gate` op's backward (models without the `nl_gate` fusion, or `TM_NL_FUSE=0`) walks each gated block in
  contiguous rows of channels and stores into the input gradient when it is the first writer, as `nl_gate` does;
  `gate` and `nl_gate` keep their per-thread scratch in the op (indexed by thread, counted in `workspace_bytes`,
  freed by `release_workspace`) instead of `thread_local` vectors. ZBL keeps dV/dr from its forward pass for the
  backward (8 bytes per edge, freed with the workspace) and sizes its parallel grain from the node count. The
  energy op sums each node in one pass, and the executor caches the index of the first conv instead of comparing
  op names on every call. No switches; results are bit-identical to the previous code (energy, forces and virial,
  fp64 and fp32, default, `TM_ISA=base` and `v3`, 1 and 4 threads, fused and unfused gate; job 61650761).
  Exclusive Ice Lake node, job 61651625: `bwd gate` on an OMAT-sized nonlinear model with ZBL (`TM_NL_FUSE=0`,
  SrTiO3 320 atoms) 7.8 -> 4.0 ms (fp64, 1 thread), 0.60 -> 0.30 ms (fp64, 16 threads), 2.6 -> 1.5 ms (fp32, 1
  thread); the whole call -0.3% to -3.8% (320 atoms fp64: -1.5% at 1 thread, -2.4% at 16). MACE-OMAT-0 per call
  within noise (-0.6% to +0.2% at 320 and 1080 atoms), because it has no gate op.

### CPU: instruction-level forward kernel of the convolution (#288)

- The conv forward pass runs each instruction as a few blocks of up to 10 (output component, input component)
  pairs (`fwd_block` in `conv_host.hpp`), with the channel vector outermost: the weights are loaded once per
  vector, the weighted inputs h * w are formed in registers instead of a scratch row per input component, and each
  accumulator row is read and written once per vector and block. Output components that read the same input
  components share their weighted inputs; instructions whose output components have one pair each are grouped by
  input component.
- Bit-identical to the previous loops: the sums keep their terms and order (groups of up to 3 pairs as one sum
  added to the accumulator, larger groups one term at a time). `tests/native/conv_fwd_block_test.cpp` checks every
  block shape bit for bit against the previous loops and to rounding against long double, base / v3 / v4 flags,
  fp32 and fp64 (job 61646573); `test_cpu_conv_fwd_blocks_bit_identical` compares whole models.
- `TM_CONV_FWD=0` (or `TM_CONV_SIMD=0`) keeps the previous loops for A/B. The model-level test passed under the default
  ISA, base and v3, fp32 and fp64, 1 and 4 threads (job 61649725).
- MACE-OMAT-0 medium on SrTiO3, energy + forces + virial, exclusive Ice Lake node, one socket, three interleaved
  rounds (job 61649726), per call against main: fp64 -4.6 to -4.8% (1 thread) and -3.8 to -4.1% (16 threads), fp32
  -3.6 to -3.7% (1 thread) and -2.9 to -3.2% (16 threads) at 320 and 1080 atoms; against `TM_CONV_FWD=0` in the same
  build 3.6-4.9% faster. Conv forward (TM_PROFILE) 99.6 -> 82.4 ms (fp64, 320 atoms, 1 thread), 20.8 -> 18.0 ms
  (fp64, 1080 atoms, 16 threads), 11.4 -> 10.0 ms (fp32, 1080, 16): 11-17% less; conv backward unchanged.

### CPU conv backward: reverse edge's T by parity, one reverse-edge map per engine (#289)

- The fused sender pass took the reverse edge's T from a second `pair_T` over that edge's row of harmonics. The
  engine's Y is a sum of degree-l monomials of the unit vector, and the reverse-edge map already requires the
  reverse vector to be the exact negation, so Y of the reverse edge is (-1)^l Y bit for bit: its T is now 0 - T
  for odd l and T for even l. This applies when the conv's second input is the engine's own Y and each instruction
  reads one whole l block; otherwise the old path runs.
- The conv ops of an engine share one reverse-edge map (`Engine::conv_rev`), built once per graph and checked once
  per compute call instead of once per op and call.
- Outputs are identical bit for bit to the old path (`TM_CONV_REVT=0`): energy, node energies, forces and virial
  compared byte for byte under `TM_ISA` default, `base` and `v3`, fp32 and fp64, 1, 4 and 16 threads, on one
  engine over a symmetric list (with periodic self-images), an asymmetric one and moved atoms. A native check of
  the identity (base, v3, v4) found that under FMA contraction an exactly zero sum can come out -0 on one side and
  +0 on the other (l = 5); a zero T adds nothing to the gradient, so this cannot change a result.
- Exclusive Ice Lake node, MACE-OMAT-0 medium on SrTiO3, three interleaved rounds against main (job 61649278),
  median of the round medians in ms:

  | prec | atoms | threads | main | #289 | change |
  | --- | --- | --- | --- | --- | --- |
  | fp32 | 40 | 1 | 23.77 | 23.20 | -2.4% |
  | fp32 | 40 | 16 | 2.517 | 2.508 | -0.4% |
  | fp32 | 320 | 1 | 191.0 | 187.2 | -2.0% |
  | fp32 | 320 | 16 | 14.50 | 14.08 | -3.0% |
  | fp32 | 1080 | 1 | 649.0 | 633.2 | -2.4% |
  | fp32 | 1080 | 16 | 45.63 | 44.37 | -2.7% |
  | fp64 | 40 | 1 | 40.72 | 40.05 | -1.6% |
  | fp64 | 40 | 16 | 4.233 | 4.190 | -1.0% |
  | fp64 | 320 | 1 | 330.3 | 324.8 | -1.7% |
  | fp64 | 320 | 16 | 24.27 | 24.11 | -0.7% |
  | fp64 | 1080 | 1 | 1145.3 | 1125.3 | -1.7% |
  | fp64 | 1080 | 16 | 78.57 | 77.81 | -1.0% |

  The conv backward itself is 2.4-5.4% faster (per-op profiles, one run each); `TM_CONV_REVT=0` timed as main.
  Under the usual 3% bar, kept because it is exact. Tests: `test_cpu_conv_reverse_t_parity_bit_identical` and
  `test_cpu_sph_parity_native` in `tests/backends/test_kernel_conv_fuse.py`.

### Neighbour-search bin table in one host call (#118)

- `_cuda_nl_search` builds its per-system bin table (`NlSys`) with one native call, `_core.nl_table`, instead of about
  40 small numpy operations (0.17-0.27 ms per call whatever the batch size). The C++ code repeats the numpy arithmetic
  operation for operation (volatile stores keep it from contracting into FMAs; when the bins are capped by the atom
  count, numpy's own cube root is passed in, since numpy may use another `cbrt` than libm), so tables and edges are
  bit-identical. `TM_NL_TABLE=0` keeps the numpy code (`_nl_table_numpy`) for A/B. Test:
  `test_host_bin_table_matches_numpy` (periodic, mixed, sparse with the cap, skewed cells; both error paths).
- A100-80, MACE-OMAT-0 medium fp32, 256 mixed structures, interleaved `TM_NL_TABLE=0`/default, two repeats (job
  61664983): search 0.62 -> 0.46 ms (FIRE + ExpCell) and 0.55 -> 0.40 ms (L-BFGS + NoCell) per rebuild; the rebuild
  window (`build_graph` + `prepare_graph`) 1.33 -> 1.17 and 1.17 -> 1.02 ms; wall time -0.8% (FIRE; its second
  repeat of the numpy path had a 1.2 s outlier in `compute_torch`) and -1.0 to -1.3% (L-BFGS). Energies, step counts,
  convergence and rebuild counts identical. A search alone (`_cuda_nl_core`, same edges): 16 systems 0.48 -> 0.35 ms,
  256 systems 0.87 -> 0.69 ms.

### Dependencies: NumPy 2

- The package requires `numpy>=2` (`pyproject.toml`, `docs/requirements.txt`): PIMD (#193) uses
  `numpy.trapezoid`, which NumPy 1.x does not have. On BlueBEAR the PyTorch 2.7.1 module still puts NumPy
  1.26 on `PYTHONPATH` ahead of the venv, so the PIMD spectrum, rate and bias tests fail there until the cluster
  environment moves to NumPy 2.

### Benchmarks: LAMMPS pair style parity, memory and two-node scaling (#121)

- `bench/baselines/lammps-2026-11/` archives the KOKKOS plugin measurements on A100-80 nodes (MACE-OMAT-0 medium fp32,
  SrTiO3): at 40,000 atoms the plugin is within 0.6-1.3% of the bare engine on main (3.3% before #276), and with
  `ghbuf no` it peaks at 4.9 GB (1.4x Symmetrix-XL); on two nodes, 975,560 atoms run 1.92x faster than on one GPU
  (95.8% strong- and 96.0% weak-scaling efficiency), with communication 0.14% of the loop.

### Relaxation: GPMin length scale by maximum likelihood (#45)

- `GPMin(update_hyperparams=True, update_every=5, scale_min=None, scale_max=None)` chooses each structure's kernel
  length scale every `update_every` observations by maximising the log marginal likelihood of its data (eq. 15 of
  Garijo del Rio et al. 2019), with `sigma_f` in closed form at the fixed ratio `noise / weight` (which leaves the
  posterior mean unchanged). The search is a two-level grid of 9 + 9 log-spaced values over `[scale_min, scale_max]`
  (default `scale / 10` to `10 scale`), batched on the device; deciding whether any structure is due costs one host
  read per step. Padding rows of a batch are taken out of the likelihood exactly, so the choice is the same alone and
  batched. A length scale whose kernel does not factorise is never chosen; if none does, the structure keeps its
  current one. The default (`update_hyperparams=False`) is unchanged.
- It is not faster on the Lennard-Jones test structures. Steps to fmax 1e-4 for five structures: fixed scale
  11, 16, 8, 10, 12; updated every 5 observations 68, 15, 71, 9, 13; every 3: 9, 13, 6, 9, 16. The likelihood
  in `l` has two peaks there, and an early update that takes the wider one (1.1 Angstrom at the 5th observation
  against the default 0.4) costs many steps before later updates bring it back to 0.3-0.35. Hence off by default.
- Tests: the likelihood against a covariance built with autograd and a scan over `sigma_f`, padding invariance, the
  grid against a fine scan, the update schedule, failed factorisations, and LJ minima against ASE BFGS alone and batched
  (`tests/relax/test_relax_more_optimizers.py`).

### PIMD neighbour-list follow-up (#138)

- Fix CUDA force microbatches: compact neighbour searches omit per-edge system ids, so recover them from
  the sender atoms before forming Cartesian image shifts. Tiled and untiled microbatches match CPU forces.
- Add opt-in shared centroid neighbour searches (`TM_PIMD_CENTROID=1`), with a bead-spread bound, per-bead
  fallback, microbatch support and CUDA retry coverage. The ordinary per-bead skin test remains conservative.
  Keep per-bead searches as the default: fewer searches can be offset by extra candidate-pair work.
- `bench.pimd --neighbor-list bead|centroid` records the selected strategy and reports process peak RSS
  separately from CUDA engine and Torch allocation scopes.
- 129 CPU and 15 CUDA PIMD checks pass. Rebuild probes improve by up to 82%, but full water runs show no
  reliable net speedup; keep the option disabled by default. The
  [report](bench/baselines/pimd-neighbors-2026-11/REPORT.md) records 8/32-bead time, throughput and memory.

### Path-integral and polar merge integration (#193)

- Integrate main's CPU profiling, HIP host support and fixed-input gradient checks with polar models.
- Update the PIMD benchmark, umbrella restart example and polar driver test to the `MD` / `Relaxation` API.
- Route CUDA polar host-array and ASE calls through the path that carries charge, spin, field, cells and
  periodic flags and returns multipoles; the packed-output shortcuts only carry energy, forces and virial.
- Fix CPU fp32 polar accuracy and batch consistency with float64 accumulation in polar readout/field linear maps, MLP
  internals and tensor-product mixes/path sums, keeping fp32 feature storage. The accuracy limits are unchanged.
  A regression covers native-neighbour batches, system order/size changes and workspace release.
- CPU and sm_80/sm_89 CUDA builds pass locally. CPU polar/export/fallback validation passes 151 checks (one
  optional checkpoint-reader skip). The expanded 37-check polar suite also passes on portable and AVX2 builds
  with MKL and OpenBLAS, including a shared-input gradient check. On RTX 4080 SUPER,
  all 40 targeted CUDA polar, PIMD and packed-I/O checks pass, including MACE-POLAR-1-S in both precisions.
- CPU CI explicitly installs the compatible polar oracle after the ordinary suite and fails if it cannot run,
  instead of silently skipping it under the standard mace-torch 0.3.16 development pin.
- The CPU fp32 accuracy fix costs 15–48% in four local MACE-POLAR-1-S exact-mode cases; fp64 timings are similar.
  The [measurement report](bench/baselines/cpu-polar-2026-11/REPORT.md) records time, throughput, memory and scope.

### CPU: controlled timing gate and benchmark matrix (#283)

- `scripts/cluster/cpu_gate.slurm` builds a base and a candidate (worktrees or git refs) in one exclusive-node job,
  pins one socket and times both with `bench/cpu_gate.py`: fresh process per case, build and round, at least three
  interleaved rounds with the build order alternating. It writes one `bench.suite` report per build, the comparison
  and a pass/fail table. The procedure is in `bench/README.md` ("Controlled CPU timing gate").
- New configs: `cpu-fp32.json` (fp32 twins), `cpu-16t.json` (16 threads, 64 to 10648 atoms, fp64 and fp32),
  `cpu-sweep.json` (1 to 64 threads at 1000 atoms), `cpu-large.json` (97336 atoms) and `cpu-real.json` (the SrTiO3
  matrix for a real checkpoint through `--model`). `bench.suite` gains the `perovskite` structure kind and the
  optional case field `"validate": "repeat"`.
- Noise-aware `compare`: reports with per-round medians fail a case only when every candidate round is slower than
  every base round and the median is more than 3% slower; overlapping rounds are `inconclusive`, and a spread above
  the threshold marks the case `noisy`. `--strict` keeps the plain median rule. CPU workers record
  `environment_check` (unset pinning, oversubscription, a busy node); `--require-controlled` refuses such runs.
  Reports and runner hash change, so older CPU reports are not comparable with new ones.
- Baseline set `bench/baselines/icelake-cpu-controlled-2026-11/` recorded with the gate script itself on the tree
  with #284 merged (`BASE=CAND`, jobs 61619782 and 61622341), so its runner hash matches the merged `suite.py`;
  `manifest.json` lists the cases too noisy to gate on. The gate runs #284's profile pass in round 1 only.
  `OPENBLAS_NUM_THREADS` (set to the case's thread count by `bench.suite`) does not affect the timed calls: the
  engine sets OpenBLAS to one thread on its first call.

### CPU: per-op and per-stage time record in the engine and in benchmark reports (#284)

- `Engine.set_profiling(True)` / `profile()` / `reset_profile()` (both precisions): accumulated forward and
  backward time of every op and of the stages outside the ops (graph, prepare, geometry, plan, harmonics, halo,
  energy, zero_grad, dE_dvec, forces, virial). A lap clock on the calling thread charges every interval of the
  call to one stage or op, so they add up to the engine's call time. Off (the default) nothing is timed; results
  are bit-identical either way (tested). `TM_PROFILE=1` turns the record on and keeps its stderr lines.
- `TURBOMACE_PROFILE_CONV=ON` (diagnostic build) splits the CPU conv into spline evaluation, receiver groups,
  dE/dY scatter and sender part with per-thread clocks.
- `bench.suite run` adds a `profile` table to every CPU case from three extra calls after the timed samples
  (`--profile-calls`, 0 for none).
- Profile of the current main (MACE-OMAT-0 medium, SrTiO3 40-10985 atoms, fp32/fp64, 1/16 threads):
  `bench/baselines/cpu-profile-2026-11/`.

### CPU conv backward: instruction-level receiver kernel (`cpu-287-recv-kernel`, #287)

The receiver pass of the CPU convolution's backward ran one `recv_group` call per output component of every
instruction. Each call reloaded the instruction's weights and loaded and stored its dE/dweights block, which
was zeroed per edge first. `recv_block` (`cpp/src/cpu/conv_host.hpp`) now does an instruction in a few blocks:
- The pairs (M, m1) of an instruction are grouped by "hub": the output component or the input component,
  whichever the instruction has fewer of. A hub costs 2 + 2 x (its pairs) multiplications per vector, so an
  l = 0 input with 7 output components is one hub with 7 partners: 16 multiplications instead of 28.
- A block is 1-10 hubs with the same number of partners (at most 8 partners and 10 pairs). Inside it the channel
  chunk is the outer loop and the hubs the inner one: the weights are loaded once per chunk, dE/dweights stays
  in a register across the hubs and is stored once. The first block of an instruction stores instead of adding,
  and the per-edge zero fill is gone when the instructions write every weight column exactly once.
- Each row is loaded once into a register for its two uses. GCC had folded the load into both instructions, so
  the old loops did 4 + 2 NP loads for 2 + 2 NP multiplications per vector.
- MACE-OMAT-0 medium, counted from its instruction tables: 19 kernel calls per edge instead of 56, 232
  multiplications per vector position instead of 296, 140 row loads instead of 408.
- Register use, read from the generated code of every block shape in both precisions (GCC 13.3, job 61595662):
  in the `v3` build (16 vector registers) and the `v4` build the shapes MACE-OMAT-0 uses keep every accumulator,
  the weights and dE/dweights in registers through the channel loop. With 10 accumulators `v3` reads the
  broadcast pair coefficients from the stack as memory operands of the multiplications and reloads two
  pointers per chunk. The widest shapes (7-10 hubs of one partner, 5 hubs of two) also store one or two vectors
  per chunk. The baseline x86-64 build (a 32-byte vector is two SSE registers) spills in every loop, as it did
  in the old kernels.

`TM_CONV_RECV=0` restores the per-component kernels and the zero fill (`TM_CONV_SIMD=0` selects them too).
Results agree to rounding, not bit for bit: the pairs are grouped by another component and summed in another
order. Over ten model cases (the seven of the new test and three more: spline and exact radial, attention
weights, 5-32 channels, l up to 4; fused and asymmetric lists; ISA builds auto (v4), base and v3; 1 and 4
threads) node energies, forces and virials differ by at most 7.3e-16 in fp64 and 3.1e-7 in fp32, relative to the
larger of 1 and the largest value (job 61596151). The result does not depend on the thread count.

Ice Lake Xeon 8360Y, exclusive node, one socket pinned, MACE-OMAT-0 medium on SrTiO3, graph-only energy, forces
and virial, `v4` build, three interleaved rounds against main 43d2fdf, median of the round medians in ms (job
61595507; "old kernels" is `TM_CONV_RECV=0` of the same build):

| precision | atoms | threads | main | new | change | old kernels, same build |
|---|---|---|---|---|---|---|
| fp32 | 40 | 1 | 25.98 | 23.90 | -8.0% | 26.09 |
| fp32 | 40 | 16 | 2.887 | 2.624 | -9.1% | 2.719 |
| fp32 | 320 | 1 | 221.4 | 200.0 | -9.7% | 224.6 |
| fp32 | 320 | 16 | 16.43 | 15.00 | -8.7% | 16.47 |
| fp32 | 1080 | 1 | 748.1 | 678.1 | -9.4% | 759.7 |
| fp32 | 1080 | 16 | 52.24 | 47.23 | -9.6% | 52.31 |
| fp64 | 40 | 1 | 45.94 | 41.09 | -10.6% | 45.03 |
| fp64 | 40 | 16 | 4.633 | 4.242 | -8.4% | 4.587 |
| fp64 | 320 | 1 | 396.2 | 352.5 | -11.0% | 394.7 |
| fp64 | 320 | 16 | 29.50 | 25.71 | -12.8% | 29.29 |
| fp64 | 1080 | 1 | 1369.0 | 1220.6 | -10.8% | 1363.1 |
| fp64 | 1080 | 16 | 96.18 | 83.21 | -13.5% | 95.16 |

- Spread of the three round medians: at most 1.5% in every 320- and 1080-atom cell of main and of the new kernel,
  except fp64 on one thread (main 8%, from one slow round of 423 and 1457 ms; new 3%); 0.4-14% at 40 atoms. Round
  by round the fp64 one-thread change is -10.8 to -16.2% against main and -8.9 to -13.0% against the old kernels
  of the same build.
- Per-op profile (`TM_PROFILE=1`, one run each): the convolution's backward at 1080 atoms 805.5 -> 641.7 ms in
  fp64 and 472.5 -> 377.7 ms in fp32 on one thread (-20%), 54.4 -> 42.4 ms (-22%) and 29.2 -> 24.4 ms (-16%) on
  16. Its forward (fp64, one thread: 345.1 -> 344.8 ms) and the other ops are within their single-run variation.
  Peak RSS is unchanged (16 threads: fp64 1014 -> 1019 MiB, fp32 717 -> 708 MiB).
- Atom-steps/s at 1080 atoms on 16 threads: fp32 20.7k -> 22.9k, fp64 11.2k -> 13.0k.
- The other ISA builds, new against `TM_CONV_RECV=0` in the same job and rounds: `v3` -7.7 to -11.9% at 320 and
  1080 atoms (fp32 -7.7 to -10.6%, fp64 -11.4 to -11.9%) and -2.0 to -10.7% at 40; baseline x86-64 -1.9 to -3.8%
  at every size.
- Not measured: 135 and 10985 atoms, 4 and 8 threads, `bench.suite`, any CPU other than Ice Lake, other models.
- Tests: `tests/backends/test_kernel_conv_fuse.py` compares the two kernels under the ISA builds auto/base/v3,
  fp64 and fp32, 1 and 4 threads, on fused and asymmetric lists (channel counts with and without a scalar tail,
  attention weights, the exact radial path, l = 4), and checks every block shape against a long-double reference
  (`tests/native/conv_recv_block_test.cpp`, compiled with the flags of each ISA build): 23 passed (job 61598110).
  The conv-related tests of `tests/backends/cpu` under the default ISA, `TM_ISA=base` and `TM_ISA=v3`: 148 passed
  each (job 61595460). `tests/qualification/test_q1_parity.py` under the same three: 73 passed, 2 skipped each
  (job 61595461). The CUDA static library, whose host code includes the header, compiles (job 61597519, no GPU
  run). The whole suite and the Metal build were not run.

### CPU: 64-byte aligned arena, spline tables and owned buffers (#297)

- The planned arena, the spline tables and the buffers of `TM_PLAN=0` now come from a 64-byte aligned
  allocator (`turbomace/aligned_alloc.hpp`; arena and tables do not zero-initialise, as before for the tables).
  Before, the 64-byte offsets inside the arena sat on a base that glibc aligned to 16 bytes (measured: base mod 64
  = 16 for arena and table), so wide vector loads straddled cache lines (the likely cause; not counted, `perf` is
  not available on the compute nodes). MACE-OMAT-0 medium on SrTiO3, one socket of an exclusive Ice Lake node, graph mode (job 61594062): 5-7%
  faster per call at 320, 1080 and 10985 atoms, fp32 and fp64, 1 and 16 threads. Results are bit-identical;
  `TM_ALIGN=0` restores the previous allocation for A/B. The table's row stride is unchanged (the layout is shared
  with the CUDA, HIP and Metal host code).
- `madvise(MADV_HUGEPAGE)` on 2 MiB aligned arena and table blocks was measured and not kept: within 1.2% of the
  aligned build on a node whose transparent huge pages are `always`.

### CPU: vectorised activations, one exponential for value and derivative (#304)

- The `act`, `gate`, `nl_gate` and `edge_mlp` ops evaluate SiLU, sigmoid and tanh on whole vectors with
  TurboMACE's own exponential (`cpp/src/cpu/simd.hpp`: Cody-Waite reduction, Taylor polynomial of degree 13 in
  fp64 and 7 in fp32, scaling by 2^n in two exact steps) and get value and derivative from one exponential
  (`act_eval` in `ops_common.hpp`, the switch on the activation hoisted out of the loops). No fast-math: NaN
  propagates, +-inf and huge inputs give the limits. Measured against long-double references over dense ranges
  in both precisions and every ISA module: exp within 1.0 ulp, values within 3 ulp, derivatives within 5.2 ulp
  (the scalar derivatives `1 - s` and `1 - t^2` lost up to all digits for large |x|). Exponentials that would
  be subnormal (below -708.39 in fp64, -87.33 in fp32) are flushed to 0: subnormal SiLU outputs fed to the next
  SGEMM made a first version 40-75% slower in fp32 on a synthetic attention model (job 61595201).
- Results change at rounding level against the C library path (fp64 energies, forces and virials within
  1e-11 relative on residual, NonLinear and attention models; q1 parity unchanged). `TM_ACT_SIMD=0` keeps the
  previous scalar code, bit for bit (checked against the pre-change build on four variants, both precisions,
  base, v3 and v4). The host-side table construction keeps the scalar `act_f` / `act_df`.
- Ice Lake 8360Y, exclusive node, one socket, SrTiO3 1080 atoms, energy + forces + stress, base against
  candidate interleaved over 3 rounds (job 61598240): seeded synthetic attention model (128x0e+128x1o,
  r_max 6) -11.7% / -10.3% fp64 and -10.9% / -9.3% fp32 per call at 1 / 16 threads (`edge_mlp` forward
  1785 -> 1528 ms, backward 1883 -> 1559 ms fp64 t1); NonLinear model -1.3% to -2.4% (`nl_gate` forward and
  backward 1.5-1.8x faster); MACE-OMAT-0 medium within +-1.5% (320 and 1080 atoms; `act` about 2x faster but
  under 0.2 ms). `TM_ACT_SIMD=0` times as the baseline (+-2.5%).

### CPU symmetric contraction: chunk-major coefficient table (`cpu-305-symcon-table`, #305)

- The depth-first walk processes each node in chunks of W channels (32 by default) but read its coefficients from
  the shared `[slot][P_total][C]` table: W values at each of P_total rows, a strided read across the whole table.
  The CPU now keeps its own copy laid out `[slot][C / W][P_total][W]`, built in `SymconOp::prepare` for the chunk
  width the walk runs at, so a (node, chunk) task reads its coefficients front to back. `coef_all` keeps its layout
  (the CUDA generic walk uploads it; on the CPU it is released while the chunk-major copy is in use, so memory is
  unchanged). The row and chunked-row fallbacks read the per-block tables as before.
- **`TM_SYMCON_TABLE=0`**: the walk reads the shared `[slot][P_total][C]` table (the previous layout, for A/B).
  Same values, same arithmetic order: the same bits (`test_cpu_symcon_chunk_table_is_bit_identical`, both
  precisions, chunk widths 32 and 8, correlation 4, task split, row kernels).
- Ice Lake Xeon 8360Y, one socket pinned, SrTiO3, graph-only energy + forces + virial, base 43d2fdf, candidate and
  candidate with `TM_SYMCON_TABLE=0` interleaved, three rounds (job 61594902, median of the round medians).
  Correlation-4 synthetic model (128x0e+128x1o, max_ell 3): fp64 per call -8.3% (320 atoms, 1 thread) and -6.2%
  (1080 atoms, 16 threads), symcon forward / backward -27% / -19% and -35% / -20%; fp32 per call -2.9% / -1.7%,
  symcon -11% / -9% at one thread, equal at 16. MACE-OMAT-0 medium: symcon forward -2 to -11%, backward -8 to +1%;
  per call within +-1% (the symcon is 5-7% of an OMAT-0 call).

### CPU: parallel host graph build (#299)

- `build_graph_host` (index checks, the stable counting sorts of nodes by species and edges by receiver, the
  sender transpose) runs on all OpenMP threads from 32768 atoms or edges: per-chunk bucket counts, prefix sums,
  a stable scatter by bucket and one key range per thread, so `node_perm`, `row_ptr`, `edge_perm` and the
  transpose are identical bit for bit to the serial build on any thread count, and a bad index raises the same
  error. `TM_PARALLEL_GRAPH=0` keeps the serial build (A/B). Shared with the GPU engines' host graph build.
- MACE-OMAT-0 medium, SrTiO3, `compute()` (graph rebuilt every call), Ice Lake 8360Y (job 61592692): the build
  took 3.4% of the fp32 call at 16 threads and 5-9% at 64 threads; 192 -> 11 ms at 98415 atoms and 20.6 -> 1.6 ms
  at 10985 atoms on 64 threads. The other serial passes of the executor (finite checks, the copy of `r`, the
  energy sums and per-atom scatter, the image-shift scan of `prepare_graph`) stay serial: each is under 0.4%
  of the call at 64 threads.

### CPU compute(atoms): fewer copies between the neighbour list and the engine (#310)

- `compute(atoms)` on the CPU engine keeps the native list's int32 indices and integer image indices up to the engine
  (`build_graph(..., images=True)`, `compute_graph` passes them with `cells=`), which forms each shift as `n . cell`: no
  int64/float64 conversions, no `S @ cell`, no int32 cast, and no concatenation of the edge arrays for one structure (one
  fill of the final arrays for a batch). `TM_NL_IMAGES=0` restores the old path (A/B); CUDA, HIP, Metal and the `"cuda"` list
  backend are unchanged, vesin works (int32 arrays).
- Results are bit-identical to the old path (tested in fp64 and fp32, single and batched, including a triclinic cell and a
  molecule). Bare `build_graph` on SrTiO3 (job 61592695, Ice Lake, one thread): 40 atoms 0.30 -> 0.22 ms, 320 2.16 -> 1.8,
  1080 5.9 -> 5.0, 10985 74 -> 48 ms. Per `compute` call that is 0 to 1% at one thread and 1 to 3% at 16 threads
  (10985 atoms fp32 -3.1%). With #299 and #311 merged (job 61599401, `compute` mode, 5 interleaved rounds against
  `TM_NL_IMAGES=0`), the share grows as the rest of the host path gets faster: 1.5-3.7% of a call at 16 threads
  (one socket) and 4.5-12% at 64 threads (both sockets) at 1080 and 10985 atoms; energies unchanged.

### CPU neighbour list: parallel setup and batches of small systems (#311)

- `_core.neighbor_list` (`cpp/src/common/neighbors.cpp`, `TM_NL_PAR`, default on; `0` = the earlier path): the wrap
  and the periodic image points are computed in parallel; only the image points inside the search box are kept,
  sorted by bin into one contiguous array (before, every image of every atom was stored as a 40-byte point and
  gathered through an index); the bins of one row are scanned as one range; the search runs on threads from 64
  atoms (was 256); each chunk's edges are written into the output in parallel instead of a serial concatenation,
  and the output arrays are not zero-filled first.
- `batched_neighbor_list` on the CPU makes one native call, `_core.neighbor_list_batch`, instead of a Python loop
  over the systems: systems under 256 atoms are searched in parallel, one per thread; larger ones one after
  another with all threads.
- `build_graph` of two or more structures on the native list (`compute(atoms)` batches, with #310's int32 image
  indices, and the `neighbors` benchmark scope) makes the same single `_core.neighbor_list_batch` call instead of
  one `_core.neighbor_list` per structure. Every graph array is bit for bit the per-structure loop's
  (`tests/interfaces/test_build_graph_batch.py`, with and without image indices); on any error the loop runs
  again, so the error and its order (a list error or `species_of`) are unchanged. `TM_NL_PAR=0` keeps the loop.
  64 eight-atom Si cells (job 61599401, 5 interleaved rounds): `build_graph` 5.52 -> 3.48 ms on one thread and
  5.54 -> 1.15 ms on 16; with image indices (the `compute(atoms)` path) 4.10 -> 3.00 and 4.11 -> 0.59 ms against
  `TM_NL_PAR=0`.
- Same edges in the same order as before, at every thread count, and the same errors (coincident atoms including
  periodic images, non-finite positions, wrap and shift range) naming the same atoms and systems:
  `tests/interfaces/test_neighbors_order.py` checks hashes recorded at 43d2fdf for cubic, unwrapped, triclinic,
  partially periodic, small-cell (many images) and open inputs and a 66-system batch, at 1, 4 and 16 threads on
  both paths. Results downstream are therefore bit-identical.
- Ice Lake 8360Y, one socket, cutoff 6 A, Li bcc (job 61593841, 5 interleaved rounds, base 43d2fdf), base -> new,
  ms: `_core.neighbor_list` 512 atoms 1.81 -> 1.12 (1 thread), 0.85 -> 0.43 (16); 3456 atoms 11.2 -> 7.2, 5.05 ->
  1.30; 16000 atoms 63.6 -> 38.7, 27.7 -> 5.4. `batched_neighbor_list` of 64 eight-atom Si cells 4.23 -> 2.98 (1
  thread), 0.55 (16). `build_graph` (the `neighbors` benchmark scope, still one `_single_nl` per structure) 16000
  atoms 89.1 -> 66.0 and 50.3 -> 27.9; 64 x 8 atoms 5.5 -> 5.1 (its Python loop dominates). Peak RSS unchanged.
- Tried and not kept: full-cutoff bins (27 scanned instead of 125) are 5-20% slower than half-cutoff bins on the
  new path (more distance tests per candidate found) and would change the edge order. Finding each pair once
  was not built: the mirrored edges would have to be merged back into the present order per atom (an estimate,
  not measured: that merge costs about what the halved distance tests save).

### Domains: a checkpoint restored on the same grid keeps every atom

- `DistributedAtoms.load` on the grid a checkpoint was written with reads only the rank's own part, and it kept only
  the rows whose position lay in the rank's domain. Owned atoms may sit up to half a skin outside their domain
  between rebuilds, so such atoms were dropped (no other rank reads that part): a resumed `MD(..., domains=)` run lost
  atoms and its final gather failed with a CUDA device-side assert (found while testing #127 ramps across a
  restart; 1 of 375 water atoms on 2 ranks). It now keeps the whole part, and the first `DomainSystem.build` sends
  every atom that is outside its rank's domain to its owner (`_migrate`, as every later build does) before it makes
  the ghosts and the neighbour list: an atom kept on the wrong side of the periodic face would otherwise have had
  no neighbours on its rank until the next skin rebuild. Restored atoms are then checked to hold every id exactly
  once over the ranks (`check_ids`: count, sum and sum of squares of the ids), so a lost or duplicated atom raises
  at once. Loads on another grid already read every overlapping part and are unchanged.
### MD: a structure that blows up fails instead of stopping the run

- When a structure's atoms run away (too large a time step: water at 2 fs without constraints, found while measuring
  #42), the neighbour search raised `RuntimeError: neighbour list: periodic wrap count exceeds int32 range` and the
  whole `MD.run` stopped. `MD` now marks systems with non-finite positions or positions beyond 1e7 A when the
  evaluation fails, so they finish with `failed=True` (a warning names them and quotes the error) and the rest of the
  batch goes on from before the step, also when the structure arrives already blown up. A speculative chunk goes
  back to its start and takes single steps up to the failing one, so the others' trajectories are those of one sync
  per step. With `noise="hash"` the others match their runs without the failed structure; with torch noise their
  batch is requeued with a new generator stream, as after any dropped structure. Other errors are raised as before;
  a blow-up that keeps positions finite and in range (an NpT cell collapse) still stops the run (`TODO.md`).
### MD: rigid bonds to hydrogen and hydrogen mass repartitioning (#42)

- `turbomace.constraints.hydrogen_bonds(atoms, scale=1.2)`: the (heavy atom, hydrogen) pairs for
  `FixBondLengths` (nearest non-hydrogen within `scale` times the covalent radii, minimum image; the pairing is
  vectorised, linear in the number of hydrogens; a hydrogen with several heavy neighbours in range warns).
- `turbomace.md.repartition_masses(atoms, hydrogen_mass=3.024)`: a copy with heavier hydrogens, the mass taken from
  their heavy atoms (total unchanged) and the velocities of an input with momenta kept; works with `MD(...).run`
  and with `domains=` for an in-memory `ase.Atoms` (out-of-core input gets per-element masses).
- Water with MACE-OFF23 small (216 molecules, fp64): 2 and 5 fs with both are stable (NVE drift -0.0007 and +0.0009
  meV/atom/ps against -0.008 at 0.5 fs without; plain 2 fs blows up). With acetamide in water 2-4 fs are stable and
  5 fs blows up (the repartitioned heavy atoms are light), so the docs recommend up to 4 fs for organic molecules.
  Documented in `docs/guide/constraints.md`.
### MD: temperature ramps (#127)

- `MD(...).run(..., temperature=Ramp(start, end, steps=None, hold=0))` moves every thermostat's and barostat's
  target linearly from `start` to `end` K: the target of step n is `start + (end - start) clamp((n - hold) / steps, 0,
  1)` (`steps=None`: the rest of the run). One `Ramp` for all structures or one per structure, mixed with constant
  temperatures; initial velocities at `start`.
- The target is written into the batch's `kt` at the start of every step from the step number alone
  (`turbomace.md.schedule.KtSchedule`, also from the CUDA graphs' device step counter), so speculative chunks,
  step graphs, restarts and `domains=` follow it; values derived from `kt` (Langevin, Andersen, GJF and VEC noise
  scales, Nose-Hoover chain and MTK masses) are recomputed each step while it moves (`MDState.kt_cached`). A moving
  target keeps CUDA batches off the fused Langevin step kernel.
- The log has a new field, `target_temperature` (K). `Ramp(T, T)` and constant temperatures run as before, bit for
  bit.
- `NoseHooverChain` and the MTK barostats reject a ramp that starts or ends at 0 K (their masses scale with kT and
  would reach 0); `NVE` with a ramp warns. The plateau is exactly `end`; `Ramp` takes NumPy scalars and rejects
  bools. A single-device run starts the ramp again on every call; a `domains=` resume continues it when given the
  same `Ramp` and `steps`. `tests/domain_decomposition/test_md_ramp_domains.py` checks that a run checkpointed in
  the middle of the ramp and resumed equals the unbroken run (positions and velocities within 1e-8, equal logged
  targets). `tests/md/test_md_ramp.py` also follows a ramp under the Andersen, G-JF and VEC Langevin
  thermostats and in NpT under C-rescale, isotropic and full MTK, Melchionna and the Langevin piston.
### Benchmarks: random displacements drawn outside the timed step (#108)

- `bench/compare_common.time_calculator` (serial comparison) and `bench/compare_batched.py` drew each step's
  random displacements inside the timed step, which added about 40 ns per atom to every tool (4 ms of the 210 ms
  call at 102k atoms, so the measured times were about 2% high there). They are now drawn before the clock starts,
  with the same random sequence, so the positions and results are unchanged.
- The plan harness's Symmetrix-XL ASE runner (`bench/plan/common.py`) drew new displacements in every timed call
  while the TurboMACE ASE runner evaluates an unchanged structure. It now draws one displacement per structure up
  front and flips its sign each call.
- Published numbers from earlier runs include the draw; rerun before quoting large-system differences of a few
  percent.

### A second MD run at capacity no longer runs out of memory (#123)

- A counts-only graph (`prepare_graph_counts`) whose edges the host offload filled in to count each tile's senders
  (`materialise_edges`) now still regenerates them per tile under automatic `regen_edges`, and the plan drops them
  again. Before, the graph then counted as stored: when the tile lists were kept (room enough, as at the start of a
  second `MD.run` in one process at 19.7M atoms fp32 on an 80 GB A100) the plan held 8.1 GiB of stored edges and
  10 GiB of kept lists that the lazy-list estimate does not count, ran out of memory, and the retry repeated it, so
  the structure failed. `TM_COUNTS_REGEN=0` restores the earlier rule (A/B).
- Dropping those materialised edges restores the graph's counts-only state. A later `compute_torch` call using the
  same prepared graph can switch to graph-sized geometry and materialise its edges again, without a graph rebuild.

### CUDA graph replay with tiled host work

- Repeated calls with a cached graph and lazy tile sender lists or per-tile receiver sub-blocks no longer
  attempt CUDA graph capture around host synchronization. Host-offload debug statistics receive the same
  guard. These schedules execute directly with a once-per-model notice and retain their memory plan.
- Ordinary stored-list tiles, untiled receiver chunks and energy-only calls remain eligible for replay.
  Explicit `TM_GRAPH=0` stays silent; `TM_GRAPH=1` respects capture compatibility.

### LAMMPS: `ghbuf` keyword for the per-edge gradient rows (#121)

- `pair_style turbomace ... ghbuf auto|no|yes` chooses whether the CUDA engine forms the
  convolutions' dE/dH from per-edge rows (`TM_CONV_GHBUF`). On SrTiO3 with 40,000 atoms
  (MACE-OMAT-0 medium fp32, one A100, KOKKOS plugin) the GPU peak is 13.1 GB with the rows
  (default) and 5.0 GB with `ghbuf no`, 1.4x Symmetrix's 3.5 GB, at 4.05e5 instead of 4.74e5
  atom-steps/s.
- C table version 5 adds `set_option(state, "conv_ghbuf", -1|0|1)`; plugins must be rebuilt.
  The CUDA engines gain the `conv_ghbuf` and `conv_ghbuf_active` properties.

### CUDA: no per-edge dE/dH rows for edges past the cutoff (`cuda-ghskip-121`, #121)

- With the per-edge dE/dH rows (`TM_CONV_GHBUF`) and the spline location buffer, the conv receiver
  pass no longer writes a zero row for an edge beyond the cutoff, and `k_conv_gh_sum` skips the
  edge (`TM_CONV_GHSKIP=0` restores the zero rows). Skin lists carry many such edges: the LAMMPS
  plugin at 40,000 atoms passes 4.11M pairs within 6.5 A against 2.96M within the 6 A cutoff, and
  its profile put about 6 ms of the 3.3% gap to the bare engine in the conv passes over them.
  Bare engine on that skin list (A100-40, MACE-OMAT-0 medium): fp32 94.39 -> 92.32 ms per call,
  fp64 183.61 -> 181.24 ms, energies and forces bit-identical. Test:
  `test_ghbuf_skin_edges_past_the_cutoff` (skin list against the sender kernels and the exact list).

### Real-model CUDA regressions find the checkpoint through `TM_OMAT_TMACE` (`cuda-ckpt-182`, #182)

- The slow CUDA tests on MACE-OMAT-0 medium (`test_rattled_replica_matches_the_small_cell` in fp32 and fp64,
  `test_indexing_above_two_to_the_31_flat_feature_elements`, `test_cuda_exact_large_system_runs_in_tiles`)
  hardcoded the BlueBEAR path of the checkpoint and skipped everywhere else. They now read it from `TM_OMAT_TMACE`,
  as the NpT and reader tests already did, through `tests.support.helpers.omat_checkpoint`, which skips with the
  variable to set when it is unset or not a file. Accuracy checks unchanged.

### Exact radial MLP in tiled calls: weights per tile (`cuda-rex-tiles-113`, #113)

- `radial="exact"` (and the fallback when the spline tables exceed `spline_mem_budget`) used to materialise the
  weights and dW/dr of every edge before the call (14 KB per edge fp32, 28 KB fp64 on MACE-OMAT-0 medium), so
  systems past about 30k (fp64) or 60k (fp32) atoms ran out of GPU memory however the call was tiled. In a tiled
  call the radial op now materialises nothing; each conv and edge_sum computes the radial groups covering its
  own columns for the edges of its current view (`rex_view`, cached per view and forward pass). Tiled consumers
  use tile edges; consumers outside tiled segments, including some attention layers, still need graph-sized
  weights. The planner accounts for both and can tile geometry when all its consumers tile. Untiled calls are
  unchanged. `TM_REX_VIEW=0` restores the graph-sized weights (A/B).
- Switching from tiled exact evaluation back to splines releases the per-view weights before uploading the
  tables; the shared radial scratch remains allocated. CUDA `memory_report()` exposes `radial_exact_held`
  (allocated weight buffers plus shared scratch) and `radial_exact_planned` (raw bytes required by the current
  plan). These diagnostics overlap the existing memory categories and must not be added to them.
- Budgeting and spline-transition checks: 36 selected GPU cases pass on an A100 40 GB, including fp32/fp64
  attention with partial tiling and the disabled-planner/per-view switches. On eight 1,728-atom synthetic
  workloads, interleaved before/after timings differ by less than 1% and energies, forces and virials are
  bit-identical. Switching density models back to splines releases 8.48 MiB (fp32) / 16.96 MiB (fp64) of
  per-view weights that were previously retained; the shared scratch is unchanged.
- A100, OMAT-0 medium, SrTiO3 98,415 atoms (7.3M edges; graph-sized weights would need 103 GB fp32, 205 GB
  fp64): fp32 815 ms per call (spline 206 ms), fp64 1.35 s (spline 417 ms), 36-37 GB in use; energy within
  6e-9 (fp32) and 6e-10 (fp64) eV/atom of the spline result. Before: out of memory. 1,080 and 10,985 atoms
  (untiled) unchanged. Per-tile and graph-sized weights agree to rounding on every variant tested, kept or
  replayed tiles. The tile's weights are recomputed per pass, so exact stays 3-4x slower than splines at this
  size (fusing the MLP into the conv remains open in `TODO.md`).

### Graphs beyond 2^31 edges on CUDA (`cuda-int64-112`, #112)

- **Counts-only graphs past the int32 edge range.** Large `compute()` calls and MD/relax batches from 2^21 atoms use the
  counts-only graph, whose tiles regenerate their edges. Three things capped it at 2^31 edges, and all three are fixed:
  - `build_graph_counts_device` summed the degrees in an int32 scan. It now uses int64.
  - The lazily built tile sender lists stored each edge's global id as int32. They now hold the id within the tile,
    and the view carries one base (`GView::send_base`). Every sender-side consumer adds it back: the conv sender
    kernels (generic and NVRTC), the gH sums and their receiver blocks, the attention edge MLP and the tile forces.
    The same edges are read, so results are the same bit for bit (`TM_TILE_LOCAL_IDS=0` restores global ids).
  - Python's `prepare_graph_counts` and `compute_torch` refused more than 2^31 edges.
- **Clear errors where int32 ids remain.** Graphs given as edge arrays, and the lists that hold global edge ids (sender
  transpose, per-system edge lists, kept tile lists, receiver chunks), raise a clear error beyond 2^31 edges instead of
  wrapping. `compute()` picks the counts-only graph by itself there.
- **Tested** (A100-80; jobs 61499820, and the slow tests in `tests/backends/cuda/test_cuda_int64_edges.py`): a synthetic
  carbon model with a 10 A cutoff on a rattled 64-atom diamond cell replicated to 3.24M atoms (~2.4e9 edges). Every
  replica atom's energy and force equal the small cell's to rounding in fp32 and fp64 (20 s per test). MD of the same
  system (skin list ~2.8e9 edges) runs. The tile-local ids are bit-identical to global ids in fresh processes,
  including the gH receiver blocks, and the tiling, gH, owned-graph and memory suites pass (83 tests).
### MI210 resident API cluster (#207, #217, #234, #233)

- Add capability-aware ROCm tensor dispatch, reusable resident outputs and feature embedding, caller-stream
  ordering and explicit geometry checks, and engine-owned topology with integer image shifts/current cells.
- Native HIP checks pointer device/type/alignment/allocation range and output overlaps. Python additionally
  checks logical tensor storage and registers allocator ownership before queued consumers, including errors.
- Host-array calls remain synchronous and do not import Torch. Model calls share a fail-fast instance gate;
  direct engine controls must be externally serialized. Event failures drain the actual submission stream.
- MI210 resident correctness, stream/lifetime and controlled copy/time/memory checks pass; the final integration
  has four cross-feature checks and a strict matched 124-case default comparison. Async evidence covers warmed
  untiled cached topology; setup may block. Radeon and #202 accuracy findings stay open.

### Opt-in HIP interaction-layer checkpoint controls (#213)

- Expose `checkpointing`, `auto_checkpoint` and read-only `checkpoint_active` through
  the HIP host boundary, preserving the existing default-off behavior and restoring
  the caller's current HIP device. Workspace release refreshes automatic memory decisions.
- Reuse the canonical checkpoint scheduler and backward-read declarations without
  changing CUDA kernels or enabling HIP JIT, graph replay or receiver tiling.
- MI210 replay qualification passes 24 native tests, all four calibrated pressure/recovery cases and
  eight profile workers. The separate default-off 124-case warm 3% gate passes. Measured replay
  costs 10.881–13.104%; its 36.066% arena reduction yields 3.518–3.535% total-owned savings in exact
  mode and 27.554–28.238% in spline mode. This is an explicit opt-in memory/performance tradeoff.
- Pressure qualification retains a 512 MiB reserve and proves typed OOM, same-allocation automatic
  success, same-model decision refresh and recovery. An earlier zero-free-memory HSA process abort
  remains a limitation; universal exhaustion recovery is not claimed. See the
  [archived report](bench/baselines/hip-checkpoint-2026-11/REPORT.md).

### HIP host spline preparation (#210)

- Moved host spline construction into a non-inline C++ translation unit. GNU HIP
  builds use the host OpenMP runtime already selected for CPU code, without
  adding libomp or changing HIP device kernels and layout/upload code.
- Preserved CPU fp64/fp32 storage and CUDA/Metal host callers. Native tests require
  identical coefficient bytes and accuracy/cap notices across one/four threads.
  These simple fixtures do not imply cross-compiler bit identity; richer model tables show small
  AMD Clang/GNU coefficient rounding differences (see `docs/accuracy.md`).
  Integrated MI210 native54, cold108 workers/table36 and profile36 gates pass; the fresh matched
  124-case warm comparison passes the 3% gate. All 18 cold first-call medians improve (0.921–94.244%).
  Worst pre-validation host RSS grows 11.687% (+286.234 MiB) for OMAT fp32 at 16 threads, alongside
  an 11.09x shorter first call; owned GPU peaks match. This measured host-memory tradeoff is explicit.
  See [the report](bench/baselines/hip-host-tables-2026-11/REPORT.md); Radeon remains unqualified.

### HIP host supercell phonons (#236)

- Enable native HIP models in host-batched Phonons while preserving periodic-cell, constraint and
  embedding restrictions. ASE assembles force constants, bands, DOS and acoustic corrections on the host.
- Synthetic carbon-cell MI210 checks pass force constants, bands, DOS normalization, acoustic
  correction, rebatching, restart and failed-input isolation in all four precision/radial modes.
- Add `scripts/hip/bench_displacements.py` for both finite-displacement workflows. The archived
  serial/batch-eight comparisons report 5.47-5.67x force-submission throughput and 3.86-4.08x full-workflow
  throughput, with unchanged existing parity gates and separate host/device memory. These synthetic
  fixtures do not qualify trained-model convergence or Radeon execution.

### HIP host finite-displacement vibrations (#235)

- Enable native HIP models in host-batched Vibrations, with native memory budgeting and typed OOM
  isolation. Host geometry and ASE analysis preserve existing constraint and feature restrictions.
- Synthetic constrained-water MI210 checks cover Hessians, squared frequencies, modes, constraints,
  rebatching and persistent restart in fp64/fp32 and exact/spline modes. Saved-force checkpoints
  fingerprint the HIP extension build. Trained-model displacement convergence and Radeon remain unqualified.
- The shared [workflow archive](bench/baselines/hip-host-workflows-2026-11/REPORT.md) records serial/batched
  throughput and host/device memory for these synthetic cases; MD/relaxation remain rejected.

### HIP host batching and allocation recovery (#219)

- Host `compute` honours `max_atoms` at every batch size, preserves input/output order and graph
  features, and returns shaped float64 outputs for an empty list. A single oversized structure runs alone.
- Native free-memory queries provide the initial conservative budget. Typed HIP allocation failures
  release workspace and shrink the batch; both atom and structure counts shrink so empty structures
  cannot cause an endless retry. Remaining structures are grouped by species, with results restored to
  their original system and atom order. Retry chunks drop unused species tables; a single structure
  gets one retry before its failure propagates. Unrelated runtime errors propagate immediately.
- Input-upload failures invalidate cached embedding rows before retry. HIP allocation handling does
  not query or clear Torch's CUDA allocator. Rebuild the optional extension for the new memory query
  and `OutOfMemoryError` type.
- MI210 qualification passes real allocation-failure/recovery checks in fp64/fp32 and exact/spline
  modes. The [archived comparison](bench/baselines/hip-host-workflows-2026-11/REPORT.md) passes the
  3% gate across 124 cases using the complete matrix and scoped reruns after the budget adjustment.
  Radeon execution and the separate trained-model accuracy findings remain open.

### HIP trained-model qualification investigation (#202)

- Added a strict offline checkpoint runner with checksum/source provenance, all heads and precision/radial
  combinations, independent float64 MACE checks, repeated/workspace-release checks and derivative sweeps.
- Archived 60 MI210 geometry/mode cases: OFF23 small passes 20/20; MP-0 and OMAT medium each pass 13/20.
  Existing accuracy limits remain unchanged. Five selected failures reproduce the same error maxima on
  original main HIP; four also fail on CPU. #202 remains open; see `archive/reports/hip-foundation-2026-11.md`.

### Controlled MI210 baseline (#203)

- Archived 124 graph/e2e/ASE benchmark cases, including homogeneous and mixed-size batches, on an
  exclusive ARCHER2 MI210. Every case passes independent MACE accuracy and bitwise repeat checks;
  12 per-op profiles and exact build/library/source metadata accompany the reports.
- The archive provides the reference for candidate 3% comparisons. Radeon profiling and candidate
  acceptance remain open; owned device peaks retain their documented runtime/hipBLAS exclusions.
  See `bench/baselines/hip-mi210-controlled-2026-11/REPORT.md`.

### CPU planner and historical trajectory regression checks (#198 prerequisites)

- The CPU NonLinear gate now reduces its density gradient independently of
  conditional gradient stores. GCC previously selected different floating-point
  contraction paths for first-writer overwrite and accumulation; the planner
  comparisons remain bit-exact in both precisions, with fusion still enabled.
- Historical MD/relaxation tests pin the recorded cluster's atom identities instead
  of relying on NumPy's unstable equal-distance sort. Replaying the original
  implementations in the current environment reproduces all 987 arrays exactly.
  Saved floating recordings permit only documented FP64 roundoff, while discrete
  results, repeated runs and speculative-chunk equivalence remain exact. No
  reference archive or engine accuracy target was changed.
- Linux CPU validation passed 2629 tests, with 46 skips and no failures, including
  all 26 formerly failing cases. Four NonLinear performance comparisons passed
  the 3% gate; raw reports and limits are in `bench/baselines/cpu-nl-gate-2026-11/`.

### ASE-backed phonons and vibrations (`phonons-vibrations-46`, #46)

- `Vibrations(model, ...).run(structures)` and `Phonons(model, ...).run(structures)` follow the reusable,
  read-only calculation style of `Relaxation` and `MD`. Native force evaluations batch displaced structures
  with `max_batch` and `max_atoms`; ASE assembles and analyses the resulting Hessians and force constants.
- Vibration results provide ASE `VibrationsData`, mode energies and frequencies. Phonon results provide
  ASE band structures and DOS. The input-cell or molecular potential energy is retained for `IdealGasThermo`,
  `HarmonicThermo` and `CrystalThermo`; imaginary modes remain visible.
- Explicit checkpoint directories retain completed force records with calculation provenance. Independent
  runs preserve input structures and return separate results; analysis remains usable after temporary files
  are removed. See `docs/guide/vibrations.md` for examples, supported constraints and convergence checks.
- ASE's numerical readers consume native force records through one bounded, read-only cache adapter,
  avoiding temporary ASE JSON files, repeated geometry hashing and a second displacement traversal.
- Finite-displacement availability does not close the E19 qualification of spline/precision errors in
  Hessians. Displacement, supercell and DOS convergence remain model-specific checks.

### First call of very large systems: pinned host keep prepared beside the call (`cuda-first-115`, #115)

- The host keep's pinned buffer (59 GiB at 10.0M atoms) used to be allocated, first-touched and registered before the
  first call started (about 3.3 s). It is now allocated at once but touched and registered with `cudaHostRegister` in
  1 GiB chunks (`TM_HK_CHUNK_MB`) on a background thread (`hk_prog`, up to 16 touch threads, touching chunk k + 1
  while chunk k registers) while the call runs; each copy to or from the buffer first waits for its slice
  (`hk_wait`). A chunk that cannot be registered leaves the rest pageable (the copies still work). `TM_DEBUG` prints
  the touch and register times and how long copies waited. `TM_HK_PROGRESSIVE=0` restores the whole-buffer
  preparation (A/B). Results are bit-identical (`test_host_keep_prepared_beside_the_call_is_bit_identical`).
- MACE-OMAT-0 medium fp32 on an A100 80 GB, three calls in one process: 10.0M atoms first call 29.19 -> 28.24 s
  against 25.7 s for later calls (+13.6% -> +10%; copies waited 0.00 s, registration 3.33 s beside the call). 24.1M
  atoms was already within the issue's 10% (85.2 s against 80.0 s).
- What is left of the first call at 10.0M atoms (28.9 s against 25.6 s, job 61476011) is per-process work, not
  planning: the choosers take 4 ms; model preparation (spline tables 0.55 s, kernel loading) 0.9 s, the arena's
  `cudaMalloc` (47 GiB) 0.62 s, the first GPU neighbour list 0.5 s more than later ones, Python setup 0.3 s. The
  issue's 5% at 10M needs those off the first call (open in `TODO.md`).

### Experimental generic AMD HIP engine (#125)

- Opt-in `TURBOMACE_HIP=ON` Linux build for an isolated `_hip` extension with build/device discovery;
  disabled by default, with no ROCm discovery or linkage for existing builds. Explicit gfx targets required.
- Device-owned grow-only buffers, nonblocking streams, hipBLAS handles with atomics disabled and
  fp32/fp64 GEMM wrappers; logical-32 lane/mask arithmetic for wave32/wave64. Host stand-ins test overflow,
  failed allocation/cleanup, device restoration and discovery errors.
- `device="hip"` / `"hip:N"` selects host-array inference in fp64/fp32, exact/spline radial modes, with
  energies, forces, virials and per-atom energies. Default ASE and CPU-tensor Cartesian graphs use native
  staging. Resident tensors, MD/relax, torch-sim, dispersion and distributed workflows are rejected.
- A checked build-time adaptation reuses the canonical generic GPU kernels/planner, excludes NVIDIA PTX,
  JIT and replay, and uses logical-32 shuffles plus the block-based convolution sender. Shared host graph
  construction moved unchanged into `common/graph.cpp`; CPU/CUDA/Metal numerical kernels are unchanged.
- On 11 November, ARCHER2 MI210 (`gfx90a`, wave64, ROCm 6.3.4) passed all 30 native HIP acceptance tests:
  24 synthetic model variants/all heads in fp64/fp32 and exact/spline modes, optional outputs/ASE,
  force/stress derivatives, deterministic repeats/workspace release and empty/invalid graphs. The oracle
  used PyTorch 2.9.1+rocm6.3 and mace-torch 0.3.16 with Python 3.11.7; HIP compile/runtime was 60342134.
- ARCHER2 builds use direct GCC 14 `g++` and explicit CPU LibSci headers/library. The Cray `CC` wrapper
  injected HIP/MPI into `_core`, breaking import-order initialization; the corrected CPU extension has
  neither dependency. Radeon/wave32 remains compile-only.
- Initial MI210 graph-scope measurements for a 512-atom synthetic residual model passed accuracy and
  bitwise-repeat checks in all four precision/radial combinations; see `docs/performance.md`. The shared
  allocation measurements do not satisfy the controlled 3% regression gate, which remains open.
### Cheaper neighbour-list rebuilds in batched relaxation and MD on CUDA (`cuda-nl-118`, #118)

- **Fused search for driver batches (`TM_NL_TRUSTED`).** The relax and MD drivers build the system index themselves,
  so `_driver_graph.build_graph` passes `trusted_system=True` like `compute()`: batches of up to 4096 atoms take the fused
  search (4 launches and one synchronisation instead of ~30 launches and two). Same edges bit for bit.
- **Skin reference on the host (`TM_SKIN_HOST`).** `build_graph` copies the cells and periodic flags to the host once
  (one transfer), takes their determinants and inverses once with stacked LAPACK calls (`_host_cell_lin`) and shares
  them with the search (`lin=`, the same per-matrix values, so the same edges) and the skin reference, which used to
  take them on the GPU (~37 small launches and a synchronisation). The inverses round differently from
  `torch.linalg.inv_ex`, so the skin bound can differ at rounding level; every run measured kept its rebuild counts and
  results bit for bit. Fixed-cell MD keeps its cached reference and is unchanged.
- **`prepare_graph` without its own synchronisation (`TM_GRAPH_PREP`).** On graphs built on the GPU the graph check,
  which already synchronises, also reads the width of the image indices (`k_graph_check(..., sh)`,
  `DGraph::shift_width`), so packing them needs no flag, synchronisation or allocation; `edge_perm`'s buffer is kept
  for the next build of graphs up to 2^19 edges (`DGraph::edge_perm_keep`) instead of freed (`cudaFree` waits for the
  device). 0.30-0.38 to 0.18-0.19 ms per rebuild. Bit-identical.
- **Measured** (job 61493056, A100-80, MACE-OMAT-0 medium, one node, old = all three switches 0, interleaved, median of
  three; relaxations of 256 mixed 2-40-atom structures, fmax 0.05, 500 steps, `refill="eager"`; MD of 64 such
  structures, 600 steps, 600 K, 1 fs). Rebuild host window (`build_graph` + `prepare_graph`) 1.73-1.97 to 1.16-1.34 ms.

  | Run | old (ms) | new (ms) | |
  |---|---|---|---|
  | fp32 FIRE + ExpCell | 2867 | 2734 | -4.6% |
  | fp32 L-BFGS, NoCell | 1948 | 1872 | -3.9% |
  | fp64 FIRE + ExpCell | 4056 | 3942 | -2.8% |
  | fp64 L-BFGS, NoCell | 2596 | 2493 | -4.0% |
  | fp32 NVT Langevin | 2091 | 2070 | -1.0% |
  | fp32 NPT C-rescale | 2080 | 2018 | -3.0% |
  | fp64 NPT C-rescale | 3417 | 3358 | -1.7% |

  Energies, step counts and rebuild counts are identical in every run. Tests: `test_driver_rebuild_host_reference_and_trusted_search`,
  `test_owned_graph_packing_modes_device_build` (memcheck clean). Not reached: #118's window below 1 ms (left: the
  search's numpy table build and launches 0.62 ms, skin reference 0.22, `build_graph`'s own copies 0.32,
  `prepare_graph` 0.19), and 3% on fixed-cell NVT MD, whose rebuilds were already cached.

### Monte-Carlo barostat without a virial (`md-mcbarostat-117`, #117)

- `turbomace.md.MonteCarloBarostat(pressure, interval=25, max_dv=0.01, adapt=True)` (`md/montecarlo.py`):
  isotropic volume moves in ln V every `interval` steps, accepted on `dU + P dV - (N + 1) kT ln(V'/V)` (Frenkel and
  Smit Sec. 5.4, used between MD steps as in Aqvist et al. 2004). Positions are scaled about the origin and momenta
  are untouched. The trial costs one energy-only evaluation (no forces, no virial), and an accepted move one force
  evaluation. Each system's step adapts towards half of the moves accepted, and `noise="hash"` gives it its own
  stream. It needs no virial.
- MD protocol: `Component.evaluates` and `MDState.trial_energy(pos, cell)` / `request_forces(which)`. The driver's
  trial rebuilds the batch's list when the trial geometry leaves the skin (on CUDA the engine owns one graph; a list
  for the trial alone broke the next evaluation). An ensemble with such a component syncs once per step. Not with
  `domains=`.
- Allocation failures in trial moves and accepted-force evaluations now retry the entire step with its previous
  geometry, forces, random stream and barostat state. CUDA honours `needs_virial=False` between logs; pressure logs
  and final stress still request the virial. Regression coverage includes both noise modes, retries after step-size
  adaptation, repeated allocation failure, and fp32/fp64 GPU force/virial flags.
- Tests `tests/md/test_md_montecarlo.py`:
  - **Ideal gas:** zero potential, against the exact Gamma distribution of V, mean and variance. With the Jacobian
    mutated to N the mean is off by 11% and the test fails.
  - **Lennard-Jones argon:** the same mean volume as CRescale within 1%.
  - **Bookkeeping and CUDA:** one energy-only trial per move; batch invariance; CUDA moves that need a new list
    (fp64, fp32); validation and serialisation.
  - **Slow:** MACE-OMAT-0 on SrTiO3 135 atoms at 2 GPa.
- MACE-OMAT-0 medium fp32, SrTiO3 135 atoms, 2 GPa, 300 K, four seeds of 6,000 steps (job 61464113): mean volume
  1654.3 +- 0.4 A^3 (CRescale 1653.4 +- 1.4), volume fluctuation 7.3 (6.9) A^3, mean virial pressure 1.99 +- 0.03 GPa
  (2.07 +- 0.12), though the barostat never reads the virial.
- Speed, ms per step (A100-80, fp32, Bussi thermostat; NVT / CRescale / MC every 10, 25, 100 steps; measured before
  omitting the CUDA virial between logs):

  | atoms | NVT | CRescale | MC 10 | MC 25 | MC 100 |
  | --- | --- | --- | --- | --- | --- |
  | 135 | 1.45 | 5.96 | 4.76 | 4.54 | 4.42 |
  | 1,080 | 3.71 | 6.09 | 4.99 | 4.71 | 4.52 |
  | 10,985 | 23.4 | 24.1 | 25.1 | 24.7 | 24.4 |

  At 135 and 1080 atoms MC is 18-26% faster than CRescale; at 11k atoms it is 1-4% slower (one sync per step). Most
  of its small-system cost is that sync: running speculative chunks that end at each move is a follow-up.
  NpT with CRescale is also 4x slower than NVT at 135 atoms (no step graphs with a varying cell).
### Reusable MD and relaxation configurations

`MD(model, ...).run(structures, ...)` and `Relaxation(model, ...).run(structures, ...)` replace the module-level
`md()` and `relax()` functions (breaking alpha API change). Each call has independent dynamics/optimiser state;
only explicit MD checkpoint paths resume saved state. Batched and distributed runs share evaluation and setup
infrastructure while retaining their existing stepping, capture, refill and migration algorithms. MultiGPU
convenience methods remain available. See the MD and relaxation guides for constructor versus run options.
Packed CUDA uploads record their completion event on the model's device stream, so a single-structure
`MultiGPU.compute` call can reuse staging after calls on another device without an event-device error.

### Engine memory reservation for the relax and MD drivers; MD retries a single structure that runs out of memory (`cuda-reserve-114`, #114)

- `engine.reserve_external` (CUDA, bytes): what the caller will still allocate beside the engine. `room_held` subtracts
  it, so every memory chooser (tile size, checkpointing, offload, keep, geometry, host keep, gH buffer) and the
  near-limit tile growth plan around it; a change resets the choosers' keys. Test: `test_cuda_memory.py::
  test_reserve_external_makes_the_choosers_leave_room` (a reservation of the whole device tiles or checkpoints the call,
  0 returns the untiled bits).
- `relax` from 2^20 atoms reserves the optimiser's memory (`_driver_graph.EngineReserve`, `optimizer_work_bytes`)
  instead of releasing the engine's workspace before the first step. Measured first (job 61445982, 2.16M atoms):
  L-BFGS with `memory=20` grows torch's pool by about 400 row vectors (17.6 GB) over its first two steps, ~130 of them
  temporaries of the captured step that come back every step; FIRE 8, FIRE 2.0 6. The fp32 L-BFGS run without a cell
  had 0.2 GB free before its third step with the old release. MACE-OMAT-0 medium, L-BFGS + ExpCell, 7 steps (job
  61447377): 4.0M atoms fp32 0 releases 71.4 s (release: 77.4 s), 2.1M fp64 0 releases 75.1 s (83.0 s).
  `RelaxStats.workspace_releases` counts the fallback releases; `TM_ENGINE_RESERVE=0` restores the old behaviour.
- MD at 15.9M atoms fp32 on `main` ended "failed" after 11 steps (jobs 61447377, 61448802, 61449854): not a
  non-finite value (every evaluation was finite) but an out-of-memory error at the first skin rebuild (3 GiB free
  beside the workspace), which the driver reports as a failed structure for a batch of one. It now frees the
  engine's workspace and takes the structure again from its last completed step, once per step
  (`retry_alone`; same trajectory, NVE bit for bit in `test_cuda_md_single_structure_retries_an_out_of_memory_call`);
  15.9M atoms then ran 16 steps with 3 rebuilds (job 61450638).
- MD OOM recovery releases the old batch, CUDA step graphs and snapshots before allocating the replacement batch;
  engine reservations hold a weak batch reference. The retry restores the pre-step torch generator state, including
  stochastic thermostats; NpT also keeps its retained pre-rescaling forces, virial, energy and volume. CPU regression
  tests cover NVE, Langevin, Bussi, GJF and NpT, initial and mid-run failures,
  torch/hash noise, speculative chunks, batch lifetimes and repeated failure. The CUDA recovery test also checks Langevin and NpT.
- MD chunk reservation (`TM_MD_RESERVE_STEPS`, default 0): 4 reserved steps at 15.9M atoms gave chunks of 4 instead of 1
  but cost about 10% per step (smaller tiles), and the first rebuild then ran out of memory even after the retry. At
  ~45 s per step a speculative chunk saves nothing, so it stays off; #114's "chunks of at least 4 steps at 16M atoms"
  is available but not the default.
- Tests: CUDA `tests/relax` + `tests/md` 700 passed (before the MD retry), `tests/md` 402 passed after it.

### Coordinates far from the origin at 10^7+ atoms: measured, no change needed (`cuda-coords-111`, #111)

- A rattled SrTiO3 3x3x3 cell (135 atoms, MACE-OMAT-0 medium) replicated R^3 times must give every replica atom
  its original's energy and force. Job 61444413 (A100-80), largest deviation from the small cell, nearest / farthest
  1% of atoms from the origin:

  | fp32 atoms (cube) | force (eV/A) | per-atom energy (eV) | force near / far |
  | --- | --- | --- | --- |
  | 1.08M (234 A) | 3.98e-6 | 3.69e-6 | 3.7e-6 / 4.0e-6 |
  | 4.42M (375 A) | 4.04e-6 | 3.69e-6 | 4.0e-6 / 3.9e-6 |
  | 10.7M (504 A) | 4.11e-6 | 3.69e-6 | 4.0e-6 / 4.0e-6 |
  | 25.0M (668 A) | 4.04e-6 | 3.69e-6 | 4.0e-6 / 3.9e-6 |

  fp64: 8.7e-14 eV/A at 1080 atoms, 9.8e-13 at 1.08M, 1.9e-12 at 4.4M and 10.7M (the float64 rounding of positions
  hundreds of Angstrom from the origin). The error does not grow with N in fp32: positions (float64 on CUDA), the
  neighbour search and the edge geometry are float64, and only relative vectors reach float32. The acceptance of
  #111 (25M no worse than 1M beyond rounding, no speed change) holds without an engine change.
- `tests/backends/cuda/test_cuda_owned_graph.py::test_rattled_replica_matches_the_small_cell` (slow; fp32 4.4M
  atoms, fp64 1.1M) keeps it: deviations from the small cell and the farthest atoms against the nearest.

### Validation gaps of the merged-main gate: CPU nodes, sanitizer coverage, same-job benchmark, tensor-core dynamics, relax/NpT above 2^21 atoms (`cuda-gaps-122`, #122)

- A CUDA build links `libcuda.so.1`, so `turbomace` cannot be imported on a node without the NVIDIA driver. On a
  BlueBEAR CPU node the CPU suite (`-m "not cuda and not slow"`) then stopped with 93 collection errors, and the
  8 `tests/bench` failures reported in #122 (`test_compare_benchmarks.py`, two in `test_benchmark_suite.py`) were
  the tests that import `turbomace` inside the test (job 61394744). `tests/conftest.py` now stops such a session
  at once with one line naming the fixes: the toolkit's stub on the library path (`$EBROOTCUDA/lib64/stubs`), a CPU
  build, or a GPU node. Other import errors are left to the tests. No test is marked or skipped.
- fp64 racecheck: `racecheck.slurm`'s `-k "fp32_against_mace and corr4"` (and `att`) selects
  `test_cuda_fp64_against_cpu_and_fp32_against_mace`, which runs the CUDA fp64 engine before fp32, so fp64 `corr4`
  and `att` were already under the sanitizer; the script and `CLAUDE.md` now say so.
- `scripts/cluster/merged_gate.slurm`: the merged-main gate as one committed job (it lived as a scratch script),
  with the benchmark against a baseline built and run in the same job instead of an older job's report. `BASE`
  (default `origin/main`) is checked out in `build/gate-base` and installed into the same venv for the benchmark;
  both runs use the candidate's `bench/` harness, so `bench.suite compare` sees the same runner and compares the
  engines alone; the candidate is reinstalled afterwards. Each install removes the tree's `CMakeCache.txt` first: the
  first run (job 61395808) found every case incomparable because the candidate's older cache spelled
  `CUDAToolkit_CUPTI_INCLUDE_DIR` without the `../` of a fresh configure (same directory, same timings).
  That run's other stages passed on an A100: CUDA 315, generic kernels 140, q1 103, drivers 854, five sanitizer runs
  with 0 hazards/errors.
- Relaxation and NpT above 2^21 atoms (`tests/relax/test_relax_large.py`, `cuda` + `slow`, 80 GB GPU): at 2,162,688
  atoms the drivers pick the counts-only graph themselves (`TM_MD_REGEN` unset) and follow the stored-edge list
  (`TM_MD_REGEN=0`) bit for bit at a fixed tile size, rebuilds and a moving cell included: relax with `ExpCell` and
  FIRE (fp64), L-BFGS (fp32, fp64), and fp64 NpT (`CRescale`) (jobs 61441723, 61441863; 30-194 s per case, 11 GB host
  memory). Before, only fixed-cell NVT, NpT at 2.1M and relax at 1.1M had been compared, never fp64 or FIRE. The
  small counts-only relax test now runs FIRE and BFGS as well as L-BFGS (6 passed); BFGS is not run large, its
  Hessian is dense. `merged_gate.slurm` has a `large` stage for them (the `drivers` stage skips that file).
- Dynamics-level checks of the 3xTF32 linears (`TM_LIN_TC`, #122 comment; job 61440783, A100, forced with
  `TM_LIN_TC=1` against `TM_LIN_TC=0`, fp64 as reference; scripts `scratch/2026-11/cuda-issues/lintc/`): O2 and
  SrTiO3 bond scans in 0.002 A steps show the same jitter as cuBLAS fp32 (5.6e-7 vs 5.7e-7 eV on the dimer, 9e-6 vs
  1.5e-5 eV on SrTiO3); 30 ps NVE of three SrTiO3 135-atom replicas drifts at most 2e-5 meV/atom/ps with the same
  0.002 meV/atom fluctuation as cuBLAS fp32 and fp64; FIRE takes the same steps to fmax 1e-3 eV/A on five 320-atom
  cells and L-BFGS within one step (fp64 differs from fp32 by up to 10). Table in `docs/accuracy.md`.
- Fused MD kernel timings by ensemble (job 61440653, A100, `TM_MD_FUSED=0` vs default, median of three interleaved
  repeats, script `scratch/2026-11/cuda-issues/mdfused/time_md.py`): faster for every ensemble, size and precision;
  fp32 64 atoms NVE -4.1%, Bussi -3.6%, Berendsen -3.2%, Langevin -6.5%; 135 atoms -2.0 to -4.0%; eight 60-atom
  systems -1.1 to -2.4%; fp64 -0.7 to -5.6%. Full numbers in `docs/performance.md`. The unfused eight-system step is
  1.72 ms now against 2.54 ms when the kernels were added, so their gain there is 1-2%, not 31%.
- Sanitizer coverage of kernels the q1 cases never reach (job 61439995, A100): racecheck and memcheck report 0
  hazards/errors for the tensor-core linears `k_lin_tc` and `k_lin_tc2` (fp32, forced with `TM_LIN_TC=1`, untiled and
  16-row tiles), the multi-node symmetric contraction (`TM_SYMCON_ATOMS` 4 in fp64/fp32 and 3 in fp32 from 0 nodes),
  and the pinned host buffers of the host offload and host keep (`test_host_offload_is_bit_identical`,
  `test_host_keep_is_bit_identical`, `residual`). `merged_gate.slurm` runs them in its sanitizer stage.
  `test_cuda_lin_small` runs each configuration in a child process, which compute-sanitizer did not instrument even
  with `--target-processes all` (one summary, the parent's), so the gate runs that test's child program in the
  checked process itself, one configuration per run; each process writes its own sanitizer log.
- Two native tests failed on `main` wherever the CUDA headers are found (job 61395457, CPU node with the stub):
  `test_cuda_compile` lacked the `cpp/include` include path and an `nvrtcVersion` stub that the on-disk kernel cache
  key reads (the test now also sets `TM_KERNEL_CACHE=0`, so no run hits or writes the user's cache), and
  `test_cuda_math`'s reference layout of `DeviceSpline` lacked `cstride`/`cdoff` from the fp64 plane layout
  (752 vs 744 bytes).
### CPU conv node-loop chunk from the graph size (`cpu-opt-conv-chunk`)

The three conv node loops (forward, receiver pass, sender pass) size their dynamic-schedule chunk from the node
count: n / (16 threads), clamped to 1-4 nodes (`conv_chunk(N)`; `TM_CONV_CHUNK=n` forces n, the earlier default
was a fixed 4). Small systems take one node per grab: at 40 atoms on 16 threads, 4 nodes per grab left only 10
chunks for 16 threads. Large systems keep 4. Results are bit-identical, because every node's sums are its own.

- Final version, job 61368967 (exclusive bear-pg0105u33b, one socket pinned, MACE-OMAT-0 medium SrTiO3, graph-only
  with forces and virial, three interleaved rounds, median of round medians, ms; base main 6f4caaf):
  - 16 threads: 40 atoms fp32 6.30 -> 4.60 (-27%), fp64 10.55 -> 8.35 (-21%); 135 atoms 11.59 -> 10.44 (-10%),
    20.36 -> 18.47 (-9%); 320 atoms 19.61 -> 19.39 (-1.1%), 35.40 -> 34.10 (-3.7%).
  - 1080 and 10985 atoms: the same chunk as before (4), within noise (-0.6% to +0.7%).
  - 8 threads, 40 atoms: -16% (fp32) / -18% (fp64); 4 threads -7% / -9%; 320 atoms at 4-8 threads within ±1.6%.
- Water box, 10125 atoms, MACE-OFF23 small/medium, 41/54 edges per atom, 16 threads (review follow-up; jobs 61366781
  and 61368967):
  - One node per grab against 4: off_small +1.1 to +1.9% (fp32 and fp64, both jobs); off_medium fp32 ±0.2%.
  - off_medium fp64: +3.5% in job 61366781 but -1.0% in job 61368967.
  - That is why large graphs keep 4. The adaptive default takes 4 there and matched the fixed 4 within 0.3%.
- The earlier fixed chunk 1, against main (job 61324156, two rounds, and 61330463, three rounds):
- 40 atoms: fp32 16 threads 5.90-6.40 -> 4.61-4.67 (-24%), 8 threads 7.14-7.21 -> 6.04-6.12 (-15%), 4 threads
  9.26-9.84 -> 9.17-9.21 (-3%); fp64 16 threads 9.71-9.78 -> 8.00-8.37 (-16%), 8 threads 12.2-13.0 -> 10.3-10.9 (-16%).
- 320 atoms, 16 threads: fp32 19.60-19.69 -> 19.20-19.44 (-1.5%), fp64 33.96-35.24 -> 33.78-34.02 (-1.5%).
- 1080 and 10985 atoms (4-16 threads) and every size at one thread: within run-to-run noise (-0.8% to +0.6%).
- Re-check with three interleaved rounds (job 61330463, also `TM_CONV_CHUNK=4` on the same build): 40 atoms 16 threads
  fp32 6.01-6.41 -> 4.51-4.60 (-28%; chunk 4 of the same build 5.82-6.34), fp64 9.94-10.59 -> 8.22-8.34 (-21%);
  320 atoms 16 threads -1.6% (fp32) / -3.1% (fp64); one thread: chunk 1 and chunk 4 of the same build within 0.5%
  at 40 and 320 atoms (the base's 47.3-52.7 ms at 40 atoms fp64 is process-to-process variance). `bench.suite`
  cpu.json (one thread except graph-64-4threads): within +-2.4% except graph-64-rebuild +4.6% (one-thread case,
  where the chunk does not matter; that case measured 7.43-7.50 ms on main in job 61329957) and wide-64 -6.6%.
- Gates, final version (job 61368967): CPU suite (`-m "not cuda and not slow"`) under the default ISA (v4), `TM_ISA=base`
  and `TM_ISA=v3`: 2358 passed, 96 skipped, 2 failed each. The two failures are `tests/native/test_cuda_compile.py`
  and `tests/native/test_cuda_math.py`, which compile `cpp/src/cuda` headers with the host compiler and fail the same
  way on main. `tests/qualification/test_q1_parity.py`: 73 passed, 2 skipped. The fixed-1 version passed the same
  gates (jobs 61330463, 61366781).

### Small-N schedule of the CPU symmetric contraction (`cpu-opt-symcon-sched`, A3)

Ice Lake Xeon 8360Y, one socket pinned (`numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores OMP_PROC_BIND=close`),
MACE-OMAT-0 medium, SrTiO3, graph-only energy + forces + virial, v4 module. Base c125714 and candidate built in the
same job and timed interleaved, three rounds (job 61348591; median of the round medians, ms per call).

- **`TM_SYMCON_TASKS=n`** (default 8; `0` = the previous schedule; any value that is not a whole non-negative number keeps 8): the symcon node loops used `schedule(dynamic, 16)`,
  so 40 nodes were 3 chunks for 16 threads (fwd symcon 2.0x on 16 threads). Now every symcon node loop sizes its grain
  from the node count (`tm_dyn_grain`: about four chunks per thread, at most 16 nodes), and below n nodes per thread
  the depth-first walk runs (node, channel chunk) tasks (40 nodes x 4 chunks of 32 channels). Each chunk's arithmetic
  is unchanged, so the results are the same bits (`test_cpu_symcon_task_split_is_bit_identical`).
- 16 threads: 40 atoms fp32 6.09 -> 5.41 ms (-11.2%), fp64 9.95 -> 8.12 (-18.4%); 320 atoms fp32 19.84 -> 19.11
  (-3.6%), fp64 35.36 -> 34.81 (-1.6%); 1080 and 10985 atoms within +-0.6%. One thread: within -0.6..+0.5% (40-10985
  atoms). Profile, 40 atoms 16 threads: symcon forward + backward 0.90 -> 0.20 ms (fp32), 1.74 -> 0.36 ms (fp64).
- With the other three CPU branches merged (linear tasks, conv chunk, conv SIMD; job 61366781, three rounds, 16 threads),
  `TM_SYMCON_TASKS=0` -> default: 40 atoms fp32 3.52 -> 2.89 ms (-18%), fp64 6.06 -> 4.60 (-24%); 135 atoms -4.0% / -7.1%;
  320 atoms -2.7% / -1.7%. So the gain does not vanish once the other ops fill the threads. At 1080 atoms both settings
  run the same schedule and code (grain 16, no split), so their 0.2% (fp32) and 2.2% (fp64, default slower) gap cannot come
  from the setting (reasoned from the code, not measured further).
- Tried on the way: (node, chunk) tasks at every size cost ~1% at one thread (job 61324566); a separate small-N
  loop beside the old per-node loop gave the recursive walk two call sites, so GCC no longer inlined it (called
  once) and symcon at one thread was 8-15% slower (jobs 61333998, 61342343). One task loop with whole-node tasks
  for large graphs keeps one call site.

### CPU conv backward: explicit-SIMD sender groups (`cpu-opt-conv-recv`)

The fused sender part of the conv receiver pass (dE/dH of node n through the reverse edges) forms, per input
component, `gm += w * sum_i t_i g_i` over the pairs that share it. Groups of 1-3 pairs used auto-vectorised
loops and groups of 4+ (the l = 1 input block of the second layer has 4-7) a scratch row with one pass per pair;
`send_group<NP>` now does every group of up to 8 pairs in one explicit-SIMD pass. The receiver's dot products
(`recv_group`) add their two accumulator chains lane by lane and take one horizontal sum instead of two.
`TM_CONV_SIMD=0` restores the previous kernels; results agree to rounding (every model variant, spline, exact
and asymmetric lists, ISAs default/base/v3: fp64 within 1.2e-15, fp32 within 1.7e-7 relative). Ice Lake Xeon
8360Y, one socket pinned, MACE-OMAT-0 medium SrTiO3, graph-only with forces and virial, median of three
interleaved rounds against main (job 61329957; `TM_CONV_SIMD=0` of the same build matches main):
- fp64: 320 atoms 409.2 -> 391.1 ms at 1 thread (-4.4%), 34.86 -> 33.82 at 16 (-3.0%); 1080 atoms 1413.7 ->
  1351.9 (-4.4%), 101.9 -> 98.4 (-3.4%); 10985 atoms 16 threads 1011-1014 -> 986-987 (-2.6%).
- fp32: 320 atoms -0.8% (1 thread) / -1.8% (16); 1080 atoms 769.1 -> 760.4 (-1.1%), 55.8 -> 54.9 (-1.6%);
  10985 atoms 16 threads -0.9 to -1.5%. 40 atoms: within the run-to-run spread.
- The 3% bar is cleared only in fp64 (320 atoms and more; at 320 atoms on 16 threads only just, -1.6% against
  `TM_CONV_SIMD=0` of the same build); fp32 gains 1-2%. With the other three CPU branches merged (job 61366781,
  three rounds), fp64 on 8 threads: `TM_CONV_SIMD=0` 55.44 -> 53.15 ms at 320 atoms (-4.1%), 182.86 -> 174.51 at 1080
  (-4.6%); 16 threads 1080 atoms fp64 -3.4%, fp32 -1.9%. 4 threads not timed.
- `bench.suite` cpu.json (synthetic models, one thread, by hand: the runner differs between the two commits):
  -0.2 to -8.8% on the conv-bound cases (graph-512-spline -6.5%, graph-1000-spline -3.1%), energy-only and
  neighbour cases (which do not run the backward) within +-3.3%.
- Gates (job 61335170): CPU suite (`-m "not cuda and not slow"`) under the default ISA (v4), `TM_ISA=base` and
  `TM_ISA=v3`: 2358 passed, 96 skipped, 2 failed each (`tests/backends/test_kernel_conv_fuse.py` now compares the
  two kernels under each ISA module, both precisions, one and four threads) (`tests/native/test_cuda_compile.py`,
  `tests/native/test_cuda_math.py`: they compile `cpp/src/cuda` headers with the host compiler and fail the same way
  on main, job 61336227); `tests/qualification/test_q1_parity.py` 73 passed, 2 skipped.

### CPU linear layers on every thread (`cpu-opt-linear-threads`, A1)

Profile (MACE-OMAT-0 medium, SrTiO3, 16 Ice Lake cores, job 61307737): linear and element-dependent linear layers took 30% / 21% /
15% / 13% of a 40 / 320 / 1080 / 10985-atom fp32 call, most of it above perfect scaling. The forward pass zero-filled its output on
one thread, and `blas::gemm_rows` splits rows only from 128, so the 40-atom forward linear ran at the speed of one thread
(0.538 ms on 16 threads, 0.536 on one), and each element range of `elem_linear` was its own serial call.

- **`TM_LIN_TASKS`** (default on; `0` = the earlier loop): with more than one thread `LinearOp` cuts every written block (output
  blocks forward, dE/dx blocks backward) per element range into row chunks of at least 16 rows, about three tasks per thread weighted
  by the paths' cost, and runs all of a layer's tasks in one dynamically scheduled loop; a forward task zeroes its own rows and adds every
  path, then the bias; a backward task keeps the first-writer beta 0. The task lists are kept while the graph's rows and the thread
  count stay the same. One thread takes the earlier loop. Results agree with `TM_LIN_TASKS=0` to rounding: bit for bit on SrTiO3 40 and 320
  atoms at 1 and 16 threads in the v4, v3 and base modules, both precisions (OpenBLAS 0.3.27), but at 135 and 1080 atoms on 16
  threads the fp32 energy differs in the last bits (5e-12 eV/atom, job 61366781), so row-chunked GEMMs are not always rounded as
  the whole block. Another BLAS or version may differ at rounding level too; results stay deterministic at a fixed thread count; `tests/backends/cpu/test_cpu_linear_tasks.py`
  compares the two loops at 4 threads (periodic elem_linear, l = 2 and bias-readout variants, and the CPU halo case) at a
  rounding-level tolerance.
- SrTiO3 graph-only calls, median of three alternating rounds in one exclusive job (61346580), base c125714 -> this branch, ms:
  16 threads fp32 40 atoms 6.22 -> 4.75 (-24%), 135 11.46 -> 8.93 (-22%), 320 19.74 -> 17.91 (-9%), 1080 56.11 -> 53.51 (-5%),
  10985 550.8 -> 531.9 (-3%); fp64 10.05 -> 7.82 (-22%), 19.34 -> 15.37 (-21%), 35.37 -> 32.01 (-10%), 102.49 -> 96.81 (-6%),
  1012.7 -> 980.5 (-3%); `compute()` 40/320 atoms fp32 -23/-9%, fp64 -16/-8%. 8 threads (job 61339555) fp32 40/320/1080 -13/-4/-1%,
  fp64 -12/-3/-1.5%; 4 threads 40 atoms -7/-8%, larger within 1%. One thread runs the same code as before (bench.suite cpu.json,
  three alternating rounds, job 61350165: every case within the run-to-run noise of identical code, -3.6% to +4.1%).
- Gates: CPU suite (`-m "not cuda and not slow"`) at 16 threads under v4, base and v3 (job 61346580) and at one thread under v4
  (61350165): 2358 passed, 96 skipped, 2 failed each; the two failures (`tests/native/test_cuda_compile.py`,
  `tests/native/test_cuda_math.py`, a static assertion in `cuda_math_test.cpp`) fail the same way on c125714 (job 61351151).
  `tests/backends/cpu` at one thread under base and v3: 159 passed. `test_q1_parity.py`: 73 passed, 2 skipped (v4 and base, 16
  threads; v4, one thread).

### Cold first call: NVRTC programs compiled in parallel from the start of the call, multi-node symcon kernels compiled late (`cold-start`, W3/W4)

Same-hardware matrix of the competitor report (A100-80, MACE-OMAT-0 medium SrTiO3, fresh process, empty kernel cache = cold, first
E+F+S call, load not included; job 61353307, two repetitions, the same binary with `TM_NVRTC_THREADS=1` as the "before", which is the
previous compile order: every program of a layer compiled one op after the other during `prepare`, after the spline tables). The phases
were measured with the new `TM_PROFILE` `mark` lines (CLOCK_MONOTONIC seconds, the clock of Python's `time.monotonic()`): the
S1 figure of 4.2-4.9 s was already out of date on `c125714`. The multi-node symmetric-contraction kernels (`TM_SYMCON_ATOMS`, four nodes
per thread, used from 8192 nodes) had been added since, and they are 4 to 6 times the source of the one-node set (189 KB and 386 KB of
source for layer 1, 59 KB and 130 KB for layer 2): a cold first call at 40 atoms was 12-14 s, of which 9.2 s was the larger of those two
programs alone, compiled in `prepare` although no call of that process could use it. Per phase, cold 40 atoms before: tables 0.55 s,
conv layer 1 0.77 s, conv layer 2 1.35 s, symcon layer 1 9.2 s (four parallel compiles), symcon layer 2 1.8 s, in sequence.

- **Everything compiled at once, first.** `compute` calls `COp::prefetch_jit` on every op at the start of a first call (before the graph
  build and the spline tables); the conv layers (`CConv::jit_src`) and the symmetric-contraction parts (`CSymcon::part_sources`, after
  `SymconOp::prepare_structure`, the element-independent pair tables the generated code is made from) queue their NVRTC programs in
  `NvrtcPrefetch` (`cuda_compile.hpp`: up to `TM_NVRTC_THREADS` threads, default min(8, cores), largest source first). `compile_nvrtc`
  takes the finished (or running) program of the same engine, cache key and cache directory instead of compiling, so the kernels, the
  cache keys and the cache files are the same as before. A program that is already in the kernel cache is not queued (a worker thread
  that reads and checks several MB of cubins beside the OpenMP table build slowed the tables by 0.2 s).
- **Multi-node symcon kernels on demand.** They give the same bits as the one-node kernels, so they are no longer part of the first
  preparation: from the second call of at least `TM_SYMCON_ATOMS_N` nodes (the first when they are all in the cache) `CSymcon::poll_jit`
  queues them, the one-node kernels run until they are compiled, and a later call loads them (`multi_state`, `stale_graph` on adoption).
  A warm cache loads them in the first call as before, so warm first calls do not depend on timing.
- **Exit.** A compile still running when the process exits crashed (exit code 139) or spun in libnvrtc, whose statics are destroyed
  before the extension's (found by a stress loop of cold 40,000-atom processes: 7 of 8 exits crashed, one hung). The Python package drains the compiles in an `atexit` hook
  (`_core._nvrtc_drain`), and the last live `CudaEngineImpl` does it too, for hosts without Python (LAMMPS). A process that makes a
  second large call therefore waits up to the compile time (about 9 s cold) at exit; one-call processes do not.
- First call, load not included, seconds (before -> after, mean of two): fp32 40 atoms **12.02 -> 1.36**, 40,000 atoms **12.22 -> 1.53**,
  975,560 atoms 14.05 -> 3.55 (one repetition); fp64 40 atoms 10.60 -> 1.52, 40,000 atoms 10.90 -> 1.84; MPA-0 medium fp32 40,000 atoms
  12.20 -> 1.52; MACE-OFF23 small fp32 600 atoms 3.05 -> 0.97, 40,000 atoms 3.15 -> 1.00. With load (0.1-0.3 s) the cold process is
  about 1.5 s at 40 atoms and 1.7 s at 40,000 atoms; the warm first call is the same as before (fp32 0.60 / 0.79 s before, 0.60 / 0.82 s
  after at 40 / 40,000 atoms; the 40,000-atom figure includes about 0.02 s of source generation and hashing for the multi-node set).
  What remains of the cold call is the longest single program (symcon backward of layer 1, 50 KB, or conv layer 2, 86 KB: 1.3-1.5 s with
  everything running at once) beside the spline tables (0.55 s on 16 cores).
- Results are bit-identical: the energies of every configuration above agree to all printed digits between the two orders
  (`test_prefetched_compiles_give_the_same_cache_and_bits`: same entries as the eager build, same bits;
  `test_multi_node_kernels_are_compiled_late_and_agree`: one-node and multi-node results equal bit for bit, the cache ends with the
  same entries). Peak process memory is 1.7-2.3 GB with and without the threads.
- `TM_NVRTC_THREADS=0|1` restores the old order (A/B). Kernels are unchanged, so no racecheck; the CUDA benchmark matrix is within noise
  (largest change +0.7%, same binary with and without the threads).
### Small-cell engine and chunk planning (`small-md-2`, W3/W4)

A100-80, MACE-OMAT-0 medium, NVT Langevin 1 fs, skin 0.5 A. Base = the three switches below off (same build, same node), candidate = defaults,
alternating processes in one job (job 61350565, three repeats fp32, two fp64, medians; ms per MD step; the engine call is GPU time from queued events).

- **`TM_ZBL_BLOCK`** (default on up to 4096 nodes; `0` = the warp-per-node `k_zbl`): `k_zbl_blk` runs one block of 128 threads per node, thread t
  taking the node's edges t, t + 128, ...; the forward adds the values in the order of the warp kernel (lane l: edges l, l + 32, ... in sequence, the
  same shuffle tree) through shared memory, the backward writes each edge's gradient once. A ZBL evaluation is ~2 us of double-precision exp/pow, so
  the warp kernel's 3-4 serial rounds (each as slow as its slowest lane) took 18 us per call at 135 atoms; the block kernel takes 7 us. Bit-identical.
- **`TM_ENERGY_FUSE`** (default on; `0` = separate launches): the node-energy op is one forward kernel (`k_energy_fwd`: the readouts' sum,
  `k_energy_final` and the further `k_energy_add` terms) and one backward kernel (`k_energy_bwd`) instead of memset + 3 `k_axpy` +
  `k_energy_final` and 3 `k_axpy`; the same per-element arithmetic, bit-identical. (Fusing the residual add's backward the same way made
  the symcon kernels 8-36% slower in the same graph at 1000 atoms fp32 and was dropped; TODO.)
- **`TM_MD_PLAN_SAFETY`** (default 1.0 up to 256 atoms per batch, else 1.5; `_plan_chunk`): a speculative chunk stops where the bound's
  extrapolated growth times the factor reaches the skin; 1.0 ends the one-step chunks before a rebuild sooner (syncs per 400 steps 44 -> 33 at Si 64,
  87 -> 61 at SrTiO3 135) at the price of more undone steps; trajectories are the same bit for bit (A/B in one process, job 61340670: Si 64 fp32
  -2.7% / fp64 -2.1%, 135 -0.9% / -0.6%, 8 x 60 0 / -0.1%; 0.8 is worse).
- Per MD step, ms (base -> candidate): fp32 Si 64 0.4991 -> 0.4775 (-4.3%), SrTiO3 135 0.8862 -> 0.8492 (-4.2%), 8 x 60 atoms 1.695 -> 1.669 (-1.6%);
  fp64 Si 64 0.6410 -> 0.6186 (-3.5%), 135 1.2146 -> 1.1773 (-3.1%), 8 x 60 2.916 -> 2.889 (-0.9%). Engine call: fp32 0.3982 -> 0.3899, 0.7539 -> 0.7243,
  1.5416 -> 1.5152; fp64 0.5436 -> 0.5354, 1.0652 -> 1.0356, 2.6644 -> 2.6368 (ZBL alone: 135 fp32 -2.9%; energy alone: Si 64 -1.3%, 135 -0.7%).
- Gates (A100-80, job 61350829): `tests/backends/cuda/test_cuda_small_kernels.py` (new: ZBL block and energy fusion against the switches at `0`,
  five variants incl. `agnesi_zbl`, an ordinary and a compressed cell with more than 128 edges per node, fp32/fp64, graph off/on, defaults: 0 differing
  bits) and `test_cuda_step_graph_is_bit_identical` 12 passed; `tests/md` 400 passed / 3 skipped; generic path `TM_JIT=0 TM_GRAPH=0` md tests 65 passed /
  1 skipped; `pytest -m cuda tests/backends/cuda` 304 passed / 3 skipped / 2 deselected; q1 parity 103 passed / 2 skipped; `compute-sanitizer` racecheck
  (0 hazards) and memcheck (0 errors) on the q1 `agnesi_zbl` cases, graph off and on; `bench.suite` cuda config, base (switches off) against candidate, twice:
  every case -0.6% to -3.2% against the repeat of the base run (e.g. 64 fp32 -2.4%, 64 energy -3.2%, 216 fp64 -2.2%, 1000 fp32 -1.7%), the one flagged
  case (512 fp64 +9.6%) is a slow first base run (0.382 ms, its own repeat 0.422 ms; candidate 0.419 / 0.416), and the base runs differ from each other by
  up to 3.7% at ASE 64.
### Host-array `compute()` and the ASE calculator on CUDA: packed transfers, one-block search, owned skin list (`e2e-small`, W4)

A100-80, MACE-OMAT-0 medium (SrTiO3 40/135/320/1080 atoms, Si 64), energy + forces + stress, interleaved variants in one process
(median of nine 60-call rounds), jobs 61335259 (before) and 61337072 / 61340050 (after). Timeline of a `compute(atoms)` call at 135 atoms fp32 (2.46 ms,
engine 0.71): ~0.20 ms host setup, **0.69 ms neighbour search** (0.42 ms of it numpy host preparation of the bin tables - determinants, inverse cells, a
structured array and its device copy, repeated every call - and ~25 torch launches with 8 tiny dependent kernels), 0.22 ms `prepare_graph`, 0.4 ms eager launch of
~110 engine kernels, the engine's 0.7 ms, three output syncs; 22 H2D/D2H copies, 17 `cudaStreamSynchronize` and two `cudaMemGetInfo`
(each a device sync) per call. The ASE step (replay of a captured graph, 1.41 ms) sent six pageable arrays (the 24 B/edge Cartesian shifts
rebuilt by a host matmul every call, 2.6 MB at 1080 atoms), read three outputs and the geometry flag back with four synchronising copies.

- **Packed transfers (`TM_PACKED_IO`, default on; `turbomace/_cuda_io.py`).** All inputs of a call go into one pinned staging buffer and one
  host-to-device copy; the outputs are written into one persistent device buffer (`compute_torch(out=...)`) and read back with one copy. `compute_graph`
  and `compute()` use it (up to 262144 atoms per call). `compute()` hands the search its cells and flags from the host arrays (they were copied to the device
  and straight back with two syncs), skips the free-memory query for a single structure (`_auto_max_atoms` is irrelevant for one chunk), and keeps the search's host
  preparation (`prep`) while cells, flags and counts repeat.
- **ASE calculator, engine-owned skin list.** On a CUDA model (no dispersion, `skin > 0`) the skin list's int32 species, system, edges and image shifts are
  copied once per version into `prepare_graph`; a call stages only positions and cell (one copy), passes `sender=receiver=shifts=None` with `cells` (the engine forms the
  shifts, no host `S @ cell`, no 24 B/edge copy) and persistent buffers, so the captured graph reads and writes them directly (static IO), and reads the results back with one copy.
  `SkinGraphBuilder.reusable` decides with the Frobenius norm first (it bounds the spectral norm: when it passes, so does the exact rule; no 3x3 SVD per call).
- **One-block small-system search (`TM_NL_FUSE_SMALL`, default on).** For the searches `compute()` makes itself (system index trusted, up to 4096 atoms) `k_nl_prep_small` does
  the cell assignment, the stable sort by bin (each atom counts the earlier atoms of its bin) and the bin offsets in one block, then the count pass, `k_nl_scan` (exclusive scan, edge total, error
  flags in one status array), one read of it, and the fill pass: 4 launches instead of ~25, the same edges bit for bit. Search host time at 135 atoms 0.69 -> 0.21 ms.
- `prepare_graph` asks `cudaMemGetInfo` (a device sync) only from 2^20 edges (30 MB of scratch); below it the question cannot change the answer.
- Per call, ms (before -> after; fp32 / fp64; engine call in the last column of each precision; the two numbers of a pair come from different jobs, engine times within 2%; fp64 `compute` at 40 and 64 atoms is the unchanged host-list path, +1.6% and +1.6% is noise):

  | atoms | `compute(atoms)` fp32 | `compute(atoms)` fp64 | ASE fp32 | ASE fp64 | engine fp32 / fp64 |
  | --- | --- | --- | --- | --- | --- |
  | 40 | 1.532 -> 1.371 | 1.483 -> 1.507 | 1.109 -> 0.836 | 1.160 -> 0.968 | 0.447 / 0.580 |
  | 64 | 1.376 -> 1.388 | 1.500 -> 1.524 | 0.949 -> 0.751 | 1.099 -> 0.892 | 0.397 / 0.535 |
  | 135 | 2.459 -> 1.679 | 2.760 -> 1.980 | 1.408 -> 1.114 | 1.724 -> 1.418 | 0.708 / 1.003 |
  | 320 | 2.893 -> 2.112 | 3.572 -> 2.802 | 1.918 -> 1.536 | 2.697 -> 2.248 | 1.109 / 1.785 |
  | 1080 | 4.598 -> 3.846 | 6.909 -> 6.168 | 4.312 -> 3.284 | 6.504 -> 5.639 | 2.762 / 4.982 |

  (`compute` below 128 atoms: the host list, same path as before with packed transfers, within noise.) Gap to the engine, fp32: `compute` 3.4x -> 3.1x (40), 3.3 -> 3.5 (64), 3.3 -> 2.4 (135), 2.6 -> 1.9 (320),
  1.6 -> 1.4 (1080); ASE 2.5 -> 1.9 (40), 2.3 -> 1.9 (64), 1.9 -> 1.6 (135), 1.7 -> 1.4 (320), 1.5 -> 1.2 (1080). An unchanged structure and one moved by 1e-3 A per coordinate cost the same in the ASE path (skin list reused:
  1.408 / 1.424 at 135 atoms before, 1.114 / 1.146 after). With `skin=0` (a list every call) ASE is 2.5 ms at 135 atoms.
- Results are bit-identical to `TM_PACKED_IO=0` (energies, forces, stress; fp32/fp64; GPU and host lists; batches; ASE with rebuilds and a strain step:
  `scratch/2026-11/dev/e2e-small/check.py`, 102 comparisons, all 0.0; new `tests/backends/cuda/test_cuda_host_io.py`, 8 tests, also under `TM_JIT=0 TM_GRAPH=0`).
- Not changed: `_CUDA_NL_MIN_ATOMS` stays 128. With the one-block search the GPU list wins from ~56 atoms for OMAT-0 medium (Si 64 fp32 1.33 against 1.39 ms, fp64 1.48 against 1.52),
  the bench's small synthetic model (engine 0.28 ms, `cuda-e2e-64`) is even (GPU list 1.203 against host list 1.197 ms, fp64, paired; job 61341032), but molecules and clusters (an extra host read in the search) were not measured there. Paired, packed transfers on the host-list path cost +0.5% (fp32) and +1.0% (fp64) in that case (1.185 -> 1.197 ms); the bench's `cuda-e2e-64` read 1.168 ms against 1.130 for the small-cells baseline taken on another node (graph-scope cases moved -1 to -2% between those nodes), so it is within the 3% gate only after that correction.

### Fused integrator kernels in the MD step graphs (`small-cells`, W3/W4)

A100-80, MACE-OMAT-0 medium, NVT Langevin 1 fs, skin 0.5 A, interleaved A/B in one job (`TM_MD_FUSED=0` against the default; ms per MD step,
median of three 300-step differences; job 61314731, profile of the base in job 61310372). Profile of an MD step at Si 64 fp32 (0.554 ms; the
bare engine call is 0.403): the engine graph is 0.41 ms of kernels, the two integrator halves were ~34 launches of 1-11 us (~80 us of GPU
time per step: 6.3 elementwise adds, 3.4 reductions, 3 addcmul, 2 ring/check `index_copy_`, `segment_reduce` of the centre of mass 5 us,
`randn`, the stack/cat/long-counter kernels), the rebuild windows (0.02-0.043 rebuilds per step x 1.75-2 ms) ~35-85 us, the rest chunk-end syncs
and graph switches; host time per step is not the limit (the host waits ~0.27 ms per step in the chunk sync).

- **`TM_MD_FUSED`** (default on; `0` = the torch kernels inside the step graphs): `cuda_md.cu` has two kernels, `k_md_pre` (one block per
  system: snapshot of the state into the ring, half kick, first drift, Langevin `v = c1 v + sigma xi` from the generator's draw,
  centre-of-mass removal, second drift, skin bound and non-finite probe; the last block to finish reduces the bound and writes the check ring and
  slot counter) and `k_md_post` (second half kick, step counter). Every rounding is that of the torch kernel it replaces (measured with
  `scratch/2026-11/dev/small-cells/formula.py`: `addcmul(value=h)` is `fma(h, t1 t2, v)`, `add(alpha)` an fma, `addcmul` with value 1 a separately rounded sum, the
  centre-of-mass sum a sequential row-order sum of rounded products), so trajectories are bit-identical to the torch kernels and to the eager chunk
  (`test_cuda_step_graph_is_bit_identical` now also runs `TM_MD_FUSED=0`; langevin torch/hash noise, bussi, nve, fp32/fp64, all 10 pass); the
  non-finite probe is 0 or NaN instead of `sum E + sum F` and the skin bound can differ from `vector_norm` in the last bit (one value in
  ten in `tests/backends/cuda/test_cuda_md_fused.py`), which matters only within one ulp of the skin. Used for `NVE`, `Langevin` with torch noise and the pre half of
  `Bussi`/`Berendsen` (their post half keeps the torch kernels), systems up to 1280 atoms, no constraints.
- Per MD step, ms (base -> fused): fp32 Si 64 0.5605 -> 0.5205 (-7.1%), SrTiO3 135 0.9495 -> 0.9098 (-4.2%), 8 x 60 atoms 2.536 -> 1.739
  (-31%: the torch kernels' MD-minus-engine gap with eight systems was 0.96 ms in this run, 0.17 ms fused), 1080 3.267 ->
  3.261 (0%); fp64 Si 64 0.7031 -> 0.6565 (-6.6%), SrTiO3 135 1.2783 -> 1.2393 (-3.1%). MD minus engine call: Si 64 0.159 -> 0.118 ms, 135
  0.183 -> 0.145, 8 x 60 0.965 -> 0.166. Launch-to-launch step period under the profiler at Si 64: 564.7 -> 511.6 us.
- Gates (A100-80): `tests/backends/cuda/test_cuda_md_fused.py` (the kernels against the torch ops, stage by stage, 4 systems of 64/60/7/135 atoms) 0 differing bits except the
  skin bound once in three trials; `tests/md/test_md.py::test_cuda_step_graph_is_bit_identical` 10 passed (fused, `TM_MD_FUSED=0`, eager,
  single/cache/static-IO variants); `compute-sanitizer` racecheck and memcheck on the kernels 0 errors; `tests/md` 400 passed / 3 skipped,
  generic path `TM_JIT=0 TM_GRAPH=0` md tests 65 passed / 1 skipped, `pytest -m cuda tests/backends/cuda` 296 passed / 3 skipped / 2 deselected,
  q1 parity 103 passed / 2 skipped (job 61315388); the engine is unchanged, `bench.suite` cuda config repeats within 0.9% and is within
  +-0.7% of the last main run on this node type (job 61244512; ASE -2.4%, e2e -1.3%, no case slower).


### Phase 0: same-hardware competitor matrix (`compete-matrix`)

`bench/baselines/compete-2026-11/` (A100-SXM4-80GB, TurboMACE main 6f4caaf with #71-#88; jobs in `manifest.json`): TurboMACE against
mace-torch + cuEquivariance 0.13, mace-torch + OpenEquivariance 0.8, Symmetrix-XL 0.1.2 (ASE and LAMMPS), mace-million and ML-IAP + cuEquivariance (LAMMPS) and torch-sim
(competitor builds from the 6-7 Nov run, controls within 7%; ALCHEMI is published numbers only). OMAT-0 medium SrTiO3 fp32: 5.1-5.2e5 atom-steps/s on a prepared graph
from 5000 atoms (4.1e5 on 6 Nov), 4.9e5 end to end from 200k atoms, 2.2-2.4x Symmetrix (ASE scope) from 5000 atoms and 1.4-1.5x at 135-1080 atoms, 5.7x mace-torch + cuEquivariance
at 40,000; LAMMPS 4.7-4.8e5 (Symmetrix 2.2e5, mace-million 1.0-1.15e5); capacity 25.3M atoms fp32 and 13.0M fp64 tiled (water 25.7M), untiled 1.6M / 0.85M, against
Symmetrix 1.04M / 0.73M untiled (its tiled mode aborts on our install), mace-million 4.4-5.3M, mace-torch + cuEquivariance 61k / 29k; batching 5.6x cuEquivariance at 1024 x 60 atoms;
mixed relaxation with refill 5.4 s for 500 structures against 16.3 s for torch-sim driving TurboMACE. Losses and narrow leads: cold first call at 40,000 atoms 4.2 s against 3.2 s,
the `compute()` floor at 135-1080 atoms, untiled capacity. Added `bench/plan/{capacity,probe,compete_drv,compete_report}.py`, the `mt-cueq13`/`mt-oeq`/`sx012-*` packages in `bench/plan/common.py`,
`scripts/cluster/envs/{cueq13,sx012,_caches}.sh`. `docs/performance.md` (capacity line, A100-80 rows) and `docs/guide/large-systems.md` carry the measured numbers.

### Non-conv kernels at large N, round 2 (`nonconv-2`)

Profile first (A100-80, MACE-OMAT-0 medium SrTiO3, 102k atoms, `compute()` with a new list every call; job 61290115): fp32 call
213.5 ms (busy 203.9: conv 148, linears 25.6, symcon 8.0, neighbour search 5.1, node_div 5.5, `k_geom` 2.3 + `k_dvec` 2.6);
**fp64 call 425.7 ms (busy 416.3): conv 331.7 ms = 79.7%, non-conv 84.6 ms** of which the linears are 38.8 ms (cutlass
`d884gemm` and `xmma` f64 `tensor8x8x4` kernels: already DMMA), symcon 15.5, node_div 10.3, `k_geom` 4.5 + `k_dvec` 3.0, search 5.1.

- **The tensor-core linear in a 128 x 64 tile kernel** (`k_lin_tc2`, `TM_LIN_TC2=0` for the 64 x 64 one): 8 warps of 32 x 32, two CTAs
  per SM, TF32 split in integer arithmetic, MMAs issued breadth first over the warp's tiles. The same arithmetic as before, bit for
  bit (tests `test_lin_tc2_bit_identical`, tiles included). Found with a standalone harness (`scratch/2026-11/dev/nonconv-2/mb/lt.cu`:
  the engine kernel against variants on 1.63M rows x 128 x 128, with ablations): the `mma.m16n8k8` TF32 runs at 9.1 clk per MMA per
  sub-partition (137 TFLOP/s of the 156 peak), so three MMAs per k8 put a floor of 1.2 ms on that GEMM (1.5 ms with the fragment adds), and the
  old kernel took 2.63 ms: removing the global loads gave 1.9, removing the shared-memory fragments and the splits changed nothing,
  so the cost is latency between the dependent MMA chains and the loads, not an operand-supply limit. 3 stages, 4 stages, 128 x 128 tiles,
  pre-split hi/lo operands in global memory and `cvt` vs integer split: 0.7-1.1x (the best is the kernel kept, 1.16x standalone, 1.19x with two terms,
  1.19x at K = 1024). In the engine at 102k atoms the 17 launches take 25.6 -> 23.5 ms.
- **Symmetric contraction, several nodes per thread** (`TM_SYMCON_ATOMS`, `_BWD`, `_N`): the one-node NVRTC kernel issues one
  coefficient load per FMA; R consecutive nodes per thread load it once for R FMAs (same arithmetic per node: bit identical,
  tests `test_symcon_atoms_bit_identical` incl. nodes of different elements in one group). fp32: 4 nodes, symcon 8.0 -> 6.9 ms
  (2 and 3 nodes 6.9 and 7.0: the gain saturates at 2; 8 nodes spill, 23.5 ms backward, 227.7 ms per call); fp64: forward 4 nodes (5.5 -> 4.5), backward 2 (8.1; 4 nodes spill, 18.5).
  Graphs below 8192 nodes keep the one-node kernels (both are compiled).
- **Edge geometry kernels** (`k_geom`, `k_dvec`, `k_sph_edges`): `sph::eval` loops over a runtime L and indexes its power
  tables and output with it, which puts them (and `Yl[49]`, `G[147]` doubles in `k_dvec`) in local memory. `sph_store`/`sph_dvec`
  (`cuda_kernels_common.cuh`) dispatch to compile-time L, so the same expressions run in registers, and `Y` is written as 16-byte
  vectors. Double arithmetic unchanged. 102k atoms fp32: `k_geom` 2.33 -> 0.87 ms, `k_dvec` 2.56 -> 1.15 ms; fp64: 4.48 -> 1.82 and 2.96 -> 1.45.
- Per call, fp32 102k atoms: 213.5-214.0 -> 206.8 ms (4.9e5 atom-steps/s; busy 203.9 -> 197.4 ms); fp64 425.7 -> 418.3 ms (the
  fp64 non-conv share is 20%, but 38.8 ms of it is DMMA GEMMs at ~68% of the fp64 tensor peak; see TODO). fp32 error against the fp64 engine
  unchanged (2205 atoms: 8.5e-7 eV/atom, forces 5.6e-6 eV/A).
- Tests (job 61304113, A100-80): new `test_cuda_lin_small.py` 11 passed (incl. `test_lin_tc2_bit_identical`, `test_symcon_atoms_bit_identical`),
  the same tc/sorted/symcon tests on the generic path `TM_JIT=0 TM_GRAPH=0` 7 passed, tiling/memory 58 passed, `pytest -m cuda tests/backends/cuda`
  299 passed / 3 skipped, `test_q1_parity.py` 103 passed / 2 skipped. `bench.suite` cuda.json against the baseline switches
  (`TM_LIN_TC2=0 TM_SYMCON_ATOMS=1 TM_SYMCON_ATOMS_BWD=1`; the geometry change has no switch): no case beyond +1.0% (e2e-64) or -1.0%. 102k atoms, 20 calls
  (same job): fp32 211.7 -> 207.9 ms, fp64 425.1 -> 421.9 ms. No conv kernel changed, so no racecheck.

### Cheaper refills, a deterministic `refill="auto"` and a measured batch budget (`refill-auto`, W4)

A100-80, MACE-OMAT-0 medium, 256 mixed structures (`bench.plan.drv.relax_set`), `ExpCell`, fmax 0.05, 500 steps, interleaved A/B in
one process, median of three runs (jobs 61290364 profile, 61297667 final A/B; structure steps per second, base -> candidate).
In that run all 256 structures fit one batch, so a refill only compacts: 81-95 refills of 12-15 ms host time against 3.4 ms for a plain
step were 40% of the wall time (job 61290364: L-BFGS fp32 refill window 13.3 ms = harvest 1.4 + merge 1.4 (index tensors built twice,
0.65) + second geometry 0.6 + rebuild 1.5 + 0.4 + step; the GPU is idle during all of it).

- **Cheaper refill path** (`TM_REFILL_FAST=0` restores the old one; results identical bit for bit, checked with eager and 0.5 refills,
  both optimisers, both precisions, with admission around the refills): the finished systems are gathered on the device and
  copied to pinned host memory without waiting (their ASE objects are built when the run ends), the index arrays of the kept
  and finished systems come from one host copy and the merged batch's index tensors (system, rows, local index, sum plan, cell blocks)
  from another (the new batch's own `finish` was a second, discarded set), the cell stiffness scale is built only for
  `CellAwareBFGS` (`Optimizer.uses_cell_scale`), the constraint weights only with constraints, and the harvest reuses the geometry of the step. Host time of a
  refill window 13.3 -> 12.2 ms (L-BFGS fp32; harvest 1.4 -> stash 0.33, merge 1.36 -> 0.83); runs 1.9-2.9% faster at one batch
  (FIRE fp32 7529 -> 7748, L-BFGS fp32 3596 -> 3674, FIRE fp64 5198 -> 5299, L-BFGS fp64 2844 -> 2924) and 3.9-6.4% faster with a 1200-atom
  budget (refills admit queued structures: FIRE fp32 5475 -> 5744, L-BFGS fp32 2758 -> 2934).
- **`refill="auto"` is deterministic**: the ski-rental rule uses modelled costs (`driver._REFILL_MODEL`: step `a + b n`, refill 4 ms, rebuild
  4 ms per device kind and precision; `TM_REFILL_COST` tunes the last two) instead of the run's measured step and refill times, so the same
  run refills at the same steps and, on CUDA, gives the same bits every time (`TM_REFILL_RULE=timed` restores the measured rule, whose
  fp64 L-BFGS run once differed between two identical runs). A refill the skin forces anyway is no longer free (it pays the modelled
  refill part, which is what it costs beyond the rebuild), so refills fall from 95 to 21 (FIRE) and 81 to 18 (L-BFGS) per run. Throughput is
  flat for refill/rebuild costs from 1/1 to 16/8 ms (job 61295275: within the run-to-run noise of 3% of the default 4/4, L-BFGS fp32 +4 to +6% over a
  low reference run; 32/16 ms loses 3-4% in FIRE fp64 and L-BFGS fp64).
  Alone it is +4.8/+1.2/+2.6/+2.8% (FIRE fp32, L-BFGS fp32, FIRE fp64, L-BFGS fp64) at one batch and +3.2 to +9.6% with the 1200-atom budget.
- **Both together:** one batch +5.6/+1.7/+3.0/+3.6%, with the 1200-atom budget +7.9/+11.3/+4.1/+6.1% (FIRE fp32, L-BFGS fp32, FIRE fp64, L-BFGS fp64).
  What remains of the wall time is mostly rebuilds (150-170 per run at 3.5 ms) and the host-bound plain step of the tail.
- **`_BYTES_PER_ATOM` recalibrated** (`_memory.py`): the engine's working set per atom in batched relaxation was measured at 0.205 MB (fp32)
  and about 0.85 MB (fp64) on these structures (job 61295275); the constants were 2.4e6 and 4.8e6, and fp32 never used its own because
  `TurboMACE` had no `precision` attribute (now set), so every batch was capped at ~13.5k atoms. The new 3.0e5 and 1.2e6 (45% margin for
  denser lists; the cap of 131072 atoms is unchanged) let a queue of 2048 mixed structures relax 6-9% faster in fp32 (FIRE 14.5k -> 15.7k, L-BFGS
  11.1k -> 11.8k) and 2-5% in fp64, and 4096 structures 16% (L-BFGS) to 68% (FIRE) faster in fp32 (job 61297027, 61297667). `compute()` of a long list
  chunks under the same budget: 4096 structures 13% (fp32) and 7% (fp64) faster, 512 unchanged (job 61297667). The tiling and out-of-memory
  back-off are unchanged.
- Tried and not kept: replaying graphs above 1280 atoms (`TM_GRAPH_MAX=8192`) in batched relaxation (7831 vs 7833 FIRE, 3625 vs 3615 L-BFGS: a
  graph version lives 2-3 calls between rebuilds, so a size-binned sampler that keeps batches inside a captured envelope cannot pay), and refilling
  at every rebuild with finished systems (what `auto` did: 81-95 refills for 1-3 ms of waste each).
- Tests: `test_fast_refill_equals_the_previous_path`, `test_auto_refill_does_not_read_the_clock`, `test_auto_refill_model_costs`,
  `test_timed_rule_runs` (`tests/relax/test_relax.py`); CUDA `test_cuda_auto_refill_repeats_bit_for_bit` and
  `test_cuda_fast_refill_equals_the_previous_path` (`tests/relax/test_relax_determinism.py`).
- Gates (job 61298627, A100): `tests/relax tests/md tests/constraints tests/search` 831 passed / 10 skipped on the default path and on
  `TM_JIT=0 TM_GRAPH=0`; `-m cuda tests/backends/cuda` 296 passed; `test_q1_parity.py` 103 passed; `bench.suite` cuda.json within +-0.35% of
  the stashed baseline in 16 of 17 cases; `cuda-e2e-64` read +4.5% there (the first, cold run of that job) and 1.136 against 1.140 ms
  over three interleaved runs of each (job 61303591). No engine or conv code changed (no racecheck).

### Merged-main verification (#81-#88), large MD/relax fixes, `bench.suite compare` across jobs (`merged-verify`)

Main 6f4caaf (PRs #81-#88 merged without a merged-main test, including the hand-resolved `neighbors.py` of #85 and #82) on an A100-80,
job 61290113: no failure. `pytest -m cuda tests/backends/cuda` 296 passed / 3 skipped (33 min); the generic path (`TM_JIT=0 TM_GRAPH=0`:
conv split, parity, tiling, memory, ghbuf, fwd split, lin small) 137 passed / 26 skipped; `test_q1_parity.py` 103 passed / 2 skipped;
md + relax + constraints + search + torch-sim 841 passed / 10 skipped; racecheck fp32 `corr4` and `att`: 0 hazards (the `-k` of
the template picks the fp32 tests only); `bench/configs/cuda.json` against the pre-merge `w1w2-close` run (job 61273806, runner hash
set equal by hand): every case within -1.9..+0.9% (jobs 61290113, 61298873). The slow 4.5M-atom indexing test passes on main (job 61297913).

- **Relaxation at >= 2^21 atoms ran out of memory at the optimiser's first step** (both with the counts-only graph and with stored
  edges): the engine sizes its arena and tiles to what is free after its first evaluation (15% margin, minus a 1 GiB reserve for tile
  growth), the L-BFGS CUDA-graph capture needs temporaries of several vectors times the history (15 GiB held by torch at 2.1M atoms), and
  the error was outside the driver's OOM handler. `relax` now gives a large engine's workspace back once before the optimiser's first
  step on a batch (`_driver_graph._release_for_optimizer`, from 2^20 atoms; the next evaluation plans around what the optimiser holds),
  and an optimiser step that still runs out of memory releases once more and repeats the (pure) step; `TM_OPT_RELEASE=0` keeps the
  old behaviour. 2.1M atoms SrTiO3 fp32, ExpCell + L-BFGS, 10 steps with 5 rebuilds: 60 s, 78 GiB peak (job 61298847; before: out of memory
  at step 1, job 61296574). Stored edges (`TM_MD_REGEN=0`) cannot relax 2.1M atoms at all (the structure is reported `failed` at step 4:
  the 36 B/edge list and the optimiser state do not fit); that is what the counts-only graph is for.
- **Counts-only graph tested at scale for relax and NpT** (the #88 follow-up only had the fixed-cell NVT test). Smallest default size:
  2^21 = 2,097,152 atoms (a cubic SrTiO3 cell: 75^3 x 5 = 2,109,375); `TM_MD_REGEN=1` forces it at any size. NpT (Langevin +
  CRescale, skin 0.05, 12 steps, 8 rebuilds) at 2,109,375 atoms, default (counts-only) against `TM_MD_REGEN=0`: positions agree to 1.7e-8 A,
  cell 1.4e-9 A, every log column to 1e-10 relative (energy -1.6838e7 eV), peak device memory 67.6 against 70.6 GiB, wall 63.3 against 61.7 s
  (job 61296574). Relax at 1,116,000 atoms (forced `TM_MD_REGEN=1` against `0`, the largest size where the stored list fits, 10 steps, 5
  rebuilds): energy -8916323.40170 / -8916323.40176 eV (6e-5 eV in 9e6, 7e-12 relative), positions 2.7e-7 A, cell 1.3e-11 A, peak 47.4 against 64.1
  GiB (job 61303286). Bit-identical unit tests at a fixed tile size for relax with ExpCell (virial, moving cell) and NpT:
  `test_cuda_relax_counts_only_graph_matches_stored_edges`, `test_cuda_npt_counts_only_graph_matches_stored_edges`.
- **The "third `md()` call at 16M atoms runs out of memory" was not a leak and not the third call**: it was the first call with
  more than a 2-step chunk. The speculative chunks (`TM_MD_SYNC`, 16 steps) keep a copy of positions, velocities and forces per step
  (72 B per atom: 1.15 GiB at 16.1M atoms) and the step graphs a ring of 16 of them (17.3 GiB), while the engine's workspace leaves about
  1 GiB free; the benchmark script's third run happened to be the first with 4 steps. A single 6-step call on a fresh process fails
  the same way (job 61297913, traceback in `snap_of`), `TM_MD_SYNC=1` passes. `md` now caps the chunk length (and the step graph ring)
  at a quarter of the free device memory over 72 B per atom (`_snapshot_cap`; 16.1M atoms: no chunks, so also no "MD step graph not used"
  warning from the failed 17 GiB ring), and a chunk that still runs out of memory is retried with half the steps instead of requeueing the
  batch (a single structure was reported `failed`); trajectories do not depend on the chunk length. 16.1M atoms fp32: three successive 6-step
  `md()` calls in one process pass (342, 340, 339 s; job 61298847), and 20.1M atoms 4 steps (354 s). Test
  `test_cuda_md_chunks_follow_the_free_memory` (free memory patched to 1 and 2 steps, an injected out-of-memory in a chunk: bit-identical).
  The earlier note that stored edges "fail at 16M (2 of 3 runs)" in the entry below was this snapshot failure: at 16M atoms the
  plan uses the host offload and materialises its edges either way (`graph_counts_only` is 0 at the end of a 16M run).
- **`bench.suite compare` said "incomparable" for every pair of GPU jobs**: the report's runtime provenance holds the cores the job was
  given (`cpu_affinity`, 54-61 in one job, 4-11 in the next). `_comparable_provenance` now compares their number, and also ignores the
  kernel patch level of `platform` and the CMake project file hash and build-package versions (compiler flags, compiler and BLAS
  versions, GPU, driver, packages and environment are still compared; the 3% gate is unchanged). Checked on old reports (job 61296588):
  `gh-block` against `counts-graph` was incomparable, now it compares (pass/regression per case). A changed runner (`bench/suite.py`)
  is still incomparable by design. Test `test_comparison_allows_other_cores_and_cmake_file_hash`. `tests/bench/test_compare_benchmarks.py`
  fails 8 tests on a CPU-partition node (the CUDA build does not import there) and passes on a GPU node (111 passed, job 61297913).

### W1/W2 close-out: first calls near and above 10M atoms, counts-only MD graph, regression tests (`w1w2-close`)

Measured on main 9d66811 first (A100-80, MACE-OMAT-0 medium SrTiO3, `compute()` with a new list every call; jobs 61258082,
61258823, 61259292): fp64 runs 13.0M atoms (arena 80.4 GB with 1k-row tiles, 6.42 KB/atom of device peak including
everything, 6.49 at 12.5M, 6.74 at 12.0M; 13.5M is out of memory), below the 6.5 KB/atom target; fp32 25.0M atoms for any number of calls
(3.33 KB/atom peak, 3.0 arena), 25.74M atoms one call only (the second is out of memory, before and after this change).
Speed at 0.5 and 0.95 of capacity: fp32 12.86M 3.11e5, 24.42M 2.78e5 atom-steps/s; fp64 6.53M 1.79e5, 12.39M 1.41e5.

- **Pinned buffers are allocated at once** (`TM_HK_SYNC=0` restores the background thread). The host keep's buffer above 4 GiB was
  prepared on a thread while the first calls replayed, and the call after it was adopted re-planned with a larger arena (plan
  1.45 s). 10.0M atoms fp32: first call 32.9 -> 30.8 s, second 29.2 -> 27.9 s (jobs 61262379, 61265682).
- **The host offload's buffer uses `posix_memalign` + parallel first touch + `cudaHostRegister(Mapped)`** like the host keep, not
  `cudaHostAlloc` (`TM_H_ALLOC=1` restores it). With the next item, the first call at 24.1M atoms 119 -> 89.9 s (steady 84.9 s;
  25.0M 127 -> 109 s, steady 90.3 s; 25.74M 160.7 -> 151.0 s; job 61267295).
- **First-call tile growth near the limit keeps a 1 GiB reserve, not 2** (`TM_TILE_RESERVE_GB`): at 24.1M atoms the estimate was 0.3 GiB off the
  measured free memory, and the 2 GiB left the first call at 16k-row tiles where the regrow chose 32k.
- **Counts-only graph for MD/relax rebuilds** (`graph_inputs`, `build_graph` in `_driver_graph.py`): from 2^21 atoms (always tiled)
  the skin search only counts degrees and the engine regenerates every tile's edges (`TM_MD_REGEN=1` always, `0` never; from
  2^20 atoms as `compute()` decides). It is also faster per step: 10.0M atoms fp32 30.83 -> 28.99 s per MD step (+6.4%; the
  "4% slower" of `TM_MD_REGEN` was against the stored path before the counts-only graph, and rebuilds are rare: none in the
  timed steps). MD capacity: stored edges fail at 16M atoms (2 of 3 runs), counts-only runs 20.1M atoms (70.5 s per step;
  jobs 61267873, 61269934). Beyond about 22M atoms the skin list has more edges than int32 holds (2.2e9 at 22M): a clear error now
  names the edge count (it said "invalid species, system or atom count"). Test `test_cuda_md_counts_only_graph_matches_stored_edges`.
- **Indexing audit above 2^31 flat feature elements** (dynamic): a perfect SrTiO3 crystal gives every atom of a species the same
  energy and zero forces: 4.5M fp32 atoms (2.3e9 elements; energies equal to 3e-6 eV, forces below 6e-6 eV/A), 25.0M fp32 (1.3e10 elements; 2.2e-6,
  5e-6), 12.5M fp64 (6.4e9; 2e-13, 1e-12; job 61259292). Test `test_indexing_above_two_to_the_31_flat_feature_elements` (slow).
- **Tests** (`tests/backends/cuda/test_cuda_owned_graph.py`): engine-owned graph and int32 image shifts against Cartesian shifts
  (int8 and int32 packing, strained cell, contract errors), `TM_DEVICE_GRAPH_EDGES=1` against the host build (bit identical,
  tiled and untiled), tiled runs under NVRTC and `TM_JIT=0` (agree, deterministic), automatic tiling under a memory hog.
- Not kept / not needed: exact-radial fusion (the default spline radial has no per-edge weights; the exact path only exists for
  models over the spline budget), bf16 at rest (earlier negative result stands). The fp32 capacity on A100-80 stays 25.0M atoms for repeated calls.

### Non-conv kernels at large N (`nonconv-large`)

- **Sorted-key CSR offsets.** `build_graph_device` counted the offsets of keys it had just sorted with `k_count`
  (one `atomicAdd` per element): on the equal receivers of a sorted edge list that serialises (3 launches, 8.1 ms at
  102k atoms, 78 ms at 1M, 3.6% and 3.1% of a fp32 call). `k_sorted_offsets` writes `ptr[k]` = first index with key >= k
  from each index and its predecessor, one kernel instead of memset + count + scan; same values (the transpose, the
  per-system edge lists and the node lists use the sort's key output). `TM_SORTED_OFFSETS=0` for A/B.
- **Tensor-core linear (3xTF32, fp32).** The linear/elem_linear GEMMs of graphs above 1280 atoms (31.5 ms of a 226 ms call
  at 102k atoms, 74 cuBLAS launches) run as `k_lin_tc`: the small-row kernel's segments/terms (one launch per layer and
  pass, paths summed in registers), 64 x 64 output tiles, `cp.async` double buffering, `mma.m16n8k8` TF32 with the
  operands split into a TF32 high part and remainder (`hi*hi + hi*lo + lo*hi`), each k8 step summed in a fresh fragment
  and added in fp32 (the tensor cores truncate when they accumulate: chaining all of K in the MMA gave 2e-5 eV/atom error,
  1e-6 now). GEMM 31.5 -> 25.4 ms at 102k. fp32 error against the fp64 engine on 3200 atoms: 1.0e-7 -> 9.1e-7 eV/atom,
  forces 4.2e-6 -> 4.0e-6 eV/A, stress 6e-9 -> 3e-8. `TM_LIN_TC=0` is cuBLAS bit for bit, `TM_LIN_TC_CHAIN` the k8 steps
  per fragment (1 default; 2 and 4 no faster, less accurate). Tests `test_lin_tc_matches_cublas_fp32`,
  `test_sorted_offsets_bit_identical`.
- Per call, A100-80, OMAT-0 medium fp32, `large.py` compute (30 calls, median): 102k 226.5 -> 218.9 (offsets only),
  219.1 (TC only), 213.5 (both) ms; 1M 2243 -> 2139 ms (-4.7%) (jobs 61258627, 61259317). Tests: job 61260766 (cuda suite 284 passed, q1 parity 103 passed, tiling/memory 58 passed, generic path, `cuda.json` bench: no case beyond +-1.2%).

### Cheaper neighbour-list rebuilds in batched relaxation (W4 round 8, `w4-rebuild`)

- **The search's host preparation is stacked, and `skin_reference` reads once.** A relaxation rebuild with a variable cell
  cannot cache the search's cell checks (the cells move), and `_cuda_nl_search` ran `np.linalg.det`/`inv` once per system
  in a Python loop: 3.8 ms of the 4.7 ms host window (GPU idle) of a rebuild at ~2000 atoms in 126 systems. The checks are
  now one stacked LAPACK call each (the same per-matrix results: edges bit for bit, errors unchanged), and
  `skin_reference` takes its "periodic" and "singular cell" flags in one synchronisation instead of four
  (`TM_NL_PREP=0` restores both for A/B). Rebuild window 4.7 -> 1.9 ms (search 3.8 -> 1.2, job 61258557).
- 256 mixed 2-40-atom structures, fmax 0.05, refill auto, A100-80, same node, interleaved `TM_NL_PREP=0` / default, two
  rounds of two runs each (job 61258678), structure steps per second (same rebuild and refill counts in every pair):

| case | fp32 | fp64 |
| --- | --- | --- |
| FIRE, ExpCell | 6128 -> 6479 (+5.7%) | 4760 -> 4974 (+4.5%) |
| L-BFGS, ExpCell | 2977 -> 3100 (+4.1%) | 2630 -> 2722 (+3.5%) |
| FIRE, NoCell | 7827 -> 8160 (+4.3%) | 5567 -> 5773 (+3.7%) |
| L-BFGS, NoCell | 3951 -> 4059 (+2.7%) | 3348 -> 3415 (+2.0%) |

  `bench.suite` cuda.json: every case within +-1.1% of the `TM_NL_PREP=0` path in two runs (job 61259315). Test:
  `test_stacked_host_preparation_matches_the_per_system_loop` (`tests/backends/cuda/test_cuda_neighbors.py`).
- **Per-system skin check with per-system list splicing: measured, not built.** With a reference per system the driver
  would rebuild more often (270 of 501 steps against 146 for the batch-wide rule in FIRE + ExpCell, 162 against 127 for
  L-BFGS), because a batch-wide rebuild resets every system's reference; see TODO.md for the shadow-simulation numbers.


$1### Tiled gH buffer in receiver blocks, one room for every chooser (`room-fp64`)

- **gH buffer inside a tile.** fp64 at 1M atoms is tiled (32768 rows) and a tile's gH rows (10.75 GiB) did not fit beside
  the plan (59.4 of 64.6 GiB), so the call ran the sender kernels (about a quarter of the call). `choose_ghbuf` now also
  tries receiver blocks of the tile (R = rows/2 down to 2048, 64 B per tile edge for the block lists' scratch):
  `gh_chunk` is then the block rows of every tile, the conv's backward builds the tile's per-block sender lists from the
  tile's own sender-sorted list (`gh_sub_build`: one stable 16-bit radix pass by block, kept or lazy tile lists alike, a
  host sync per tile and layer) and runs each block's receiver pass and sums like the untiled blocks. No new kernels.
  1M fp64 5248 -> 4470 ms per call (blocks of 8192 rows; 4096: 4494, 16384: 4460), 2M fp64 11.01 -> 9.35 s and 2M fp32
  5.35 -> 4.69 s against `TM_CONV_GHBUF=0` (whole tiles fit there already). `TM_CONV_GHBUF_SUB=R` forces the blocks;
  `memory_report()["conv_gh_sub"]`; test `test_ghbuf_tile_receiver_blocks`. Results change at rounding level (sum order).
- **One `held` for the choosers.** Checkpoint, offload, tile size, lazy lists, keep, geometry and host keep each built
  their own sum of the buffers they may count as room (`CudaEngineImpl::room_held`, `cuda_plan.cu`). It now includes the
  per-atom force and virial buffers, the tile lists and their build scratch, the transposes, block lists and the gH
  scratch, so a second call sees the room of the first (free + held at call 2 against call 1: 1M fp64 75.87 vs 75.97 GiB, was 75.43 vs 75.97; 10M fp32 70.16 vs 70.65 GiB, was 65.82 vs 70.65). The choices (tile
  rows, keep mask, geometry, host keep, gH, checkpoint) of call 1 and 2 are identical on both probes before and after;
  1M fp32 (untiled gH blocks) chose 8192-row blocks on call 1 and 4096 on later calls before the per-edge values were counted (room 76.88 vs 76.22 GiB), now 8192 and 76.88 vs 76.79 on every call;
  `TM_DEBUG` prints a `choices:` line per call and the room of each chooser.

### Counts-only graph for regenerating plans (round 6, `counts-graph`)

- A tiled plan that regenerates each tile's edges from the search's cell list (`engine.regen_edges`) never reads the
  pair arrays, yet `compute()` built them (20 bytes per edge) and sorted them into the graph (24 bytes of scratch). At
  10M atoms that was a 15 GB list `cudaMalloc`'d after the arena had been freed (1.6 s), a 0.17 s graph build and a 1.1 s
  arena `cudaMalloc`, because the 47.9 GB arena could not sit beside 44 bytes per edge. Now the search's count pass
  gives each atom's degree (its receiver degree too: the list is symmetric), the engine takes `row_ptr` from
  `counts[node_perm]` (`CudaEngine.prepare_graph_counts`, `build_graph_counts_device`) and nothing else: no fill pass, no
  pair arrays, no sort. The arena stays allocated beside the search (`_release_for_list(..., per_atom=300)`).
- Taken from 2^20 atoms (`regen` as before: `regen_edges` 1, or automatic) when the last call here was tiled without the host offload and of about the
  same size, or when the stored path's 36 bytes per edge would not fit beside the engine's workspace (beyond the
  capacity of the stored path); a counts-only graph regenerates whenever the plan is tiled (`regen_want` also under automatic `regen_edges`).
  A plan that is not fully tiled materialises every edge by regeneration first (`materialise_edges`: row ranges of 2^22
  edges, senders and image indices as the build would keep them), so a wrong guess costs one pass, never correctness.
  The host-offload chooser, which counts distinct senders per tile from the stored senders, does the same.
  `TM_COUNTS_GRAPH=0` turns it off, `1` forces it (tests). MD/relax rebuilds are unchanged (they build their list and
  graph as before; `graph_inputs`).
- A100-80, OMAT-0 medium fp32, SrTiO3, `compute()` steady state: 10.0M atoms 29.36 -> 27.80 s (-5.3%; neighbour list 1.60 ->
  0.19 s, prepare graph 0.17 -> 0.03 s, no arena `cudaMalloc`; job 61240738), 4.0M 11.17 -> 9.58 s (-14%, mostly the
  regenerating plan with lazy lists, which `regen_edges=1` alone gives at 9.79 s), 2.0M 4.72 -> 4.68 s, 1.0M tiled
  (`regen_edges=1`, 32k rows) 2.37 -> 2.32 s (job 61246520). 25.0M (host offload: the tile choice sits on a knife edge of free memory, so the stored path stays) 90.2 s as before, 28M runs out of memory in the engine with and without the counts-only graph; whether the 36 B/edge rule extends the stored path's capacity was not shown. Results are bit-identical to the stored graph of the same plan
  (`test_counts_graph_matches_stored_regen`: tiled, lazy, graph-sized geometry and untiled plans, both precisions).
- `check_geometry` now reports a regenerated receiver whose degree differs from the graph's (flag 32: a cell list that
  is not the one the graph was built from, or an asymmetric list), which was silent before.

### Small cells: larger register tile and one wave of CTAs in the small-row linear kernel (round 7, `lin-64`)

- **`k_lin_small` is 4-5% faster per call at 64 atoms to 1080 atoms in fp32 and 3-4% at 64-135 atoms in fp64.** Profile
  (Si 64 fp32, 78 launches): the 512-CTA launches of the 4-block linears took 11-20 us while a 16-CTA launch took 6 us,
  because a CTA lives ~4 us (one global round trip per K chunk, then the multiply-adds) and the kernel used 158-195
  registers, so 3 CTAs per SM were resident and 512-640 CTAs ran in two waves (the rule "up to 8 CTAs per SM" chose
  the k split for a residency it never had). Changes: fp32 threads own 4 x 4 outputs with the A rows read as `float4`
  along k (`TM_LIN_SMALL_RM`, 8 shared-memory reads per 64 FMAs instead of 12 per 32; 125 registers); the K chunk is
  halved (`TM_LIN_SMALL_KCD`: half the registers and shared memory, the second half of K loads while the first is
  multiplied); the k split aims for at most 2 CTAs per SM (`TM_LIN_SMALL_CTA`, was 8) so a layer runs as one wave;
  the 2-row tile is used when even four k groups leave the GPU under half full (tiny channel counts); the fp64 size limit moves from 384 to 512 atoms (8 x 60 atoms: kernel 2.70 ms vs cuBLAS 2.78; 1080 atoms: kernel
  +1.4%, stays cuBLAS). A100, MACE-OMAT-0 medium, GPU ms per call (job 61237877 before, 61241729 after): fp32 Si 64
  0.420 -> 0.404 (-3.8%), SrTiO3 135 0.848 -> 0.816 (-3.8%), 8 x 60 1.667 -> 1.572 (same-job old shape), 1080 3.160 ->
  3.003 (-5.0%); fp64 Si 64 0.570 -> 0.548 (-3.9%), 135 1.165 -> 1.128 (-3.2%), 8 x 60 2.783 -> 2.759, 1080 5.303 ->
  5.303 (cuBLAS). Results agree to rounding (the k split changes the summation grouping; `RM=2 KCD=1 CTA=8` gives the
  previous kernel bit for bit); tests in `test_cuda_lin_small.py` (`test_lin_small_tile_variants`). `bench.suite` cuda config (same job 61244512, old shape via env vs new): fp64 216/512 atoms -5.6/-9.0%, fp32 216/512/1000 -4.1/-8.4/-7.6%, batch of 8 -9.1% (fp64), -8.5% (fp32), 64 atoms fp32 0.0%, no case slower (att-64 +0.6%).

### Small cells: single steps, rebuilds and static IO in the MD step graphs (round 7, `md-engine-graph`)

- **`TM_MD_GRAPH_SINGLE`** (default on): the single steps between speculative chunks (the first step, steps after an
  undone chunk or a short plan, and the rebuild steps themselves) replay the step graphs. The step syncs on the graph's
  skin bound and probe as before; if the bound is out, the neighbour list is rebuilt right there from the positions the
  graph just produced, instead of undoing the chunk's last step and taking it again eagerly (about 50 kernels from
  Python, a second skin check and sync).
- **`TM_MD_REBUILD_CACHE`** (default on, fixed cell): `build_graph(cache=...)` keeps the host-side preparation of the
  neighbour search (cell checks, inverse cells, bin tables, the clamped system index, `neighbors._cuda_nl_search(prep=...)`)
  and of `skin_reference(cache=...)` (cell checks, inverse cell, mode; four host syncs) for the batch. A rebuild's host time
  at 135 atoms went from 3.5 ms to 1.75 ms together with the single-step change (timeline job 61247558). Same lists.
- **`TM_STATIC_IO`** (default on): `compute_torch(..., out=...)` takes the results into given buffers and calls the new
  `set_static_io`: the engine's captured graph then reads the positions and cells and writes the energy, forces and
  virial in the caller's buffers (same addresses every call, part of the graph's key) instead of staging them in and
  out (four device copies per call; the step graph's three result copies are gone). Owned graphs without node inputs
  only.
- Per step, A100, interleaved on one node, median of 9 (job 61248046), main -> all three, fp32 / fp64 ms: Si 64
  0.595 -> 0.549 / 0.748 -> 0.704; SrTiO3 135 1.034 -> 0.962 / 1.366 -> 1.291; 8 x 60 1.945 -> 1.862 / 3.150 -> 3.066;
  SrTiO3 1080 3.518 -> 3.445 / 5.773 -> 5.692 (each switch alone: single -2.1% / -1.7% at Si 64 / 135 in fp32, cache -3.3% /
  -3.7%, static IO -2.5% / -1.7%; single and static IO are each under 3% and are kept for what they do together). The
  step is now 35% / 22% / 12% / 9% above the engine call in fp32 (job 61248374), no case slower, `bench.suite` cuda
  config: no case moved more than 1.1% (att-64 +0.4%, density-64 0.0%, e2e-64 +1.1%, noise).
- Trajectories, lists and logs are bit-identical to `TM_MD_GRAPH=0` and to each switch off (`test_cuda_step_graph_is_bit_identical`
  now runs five variants). Tried and not kept (one graph with the engine call inside, the chunk-end safety factor, hiding
  the chunk-end sync): `TODO.md`.
- `tests/md/test_driver_graph.py::test_prepare_failure_keeps_edges_for_retry` fails in the full tests/md run (job 61248374): it passes `species=None` to `graph_inputs`, whose
  unchanged round-6 line `_release_cached(tm, len(species))` raises a `TypeError`; not touched here (not run on main).

### Small cells: MD step graphs and one forces + virial launch (round 6, `small-md`)

- **`TM_MD_GRAPH`** (default on, CUDA). A speculative MD chunk issued ~60 tiny kernels per step from Python
  (0.4-0.6 ms of host time at 64 atoms against 0.1 ms of GPU time). The integrator half of a step now replays as two
  CUDA graphs around the engine call (`md/_stepgraph.py`): `pre` copies the state (positions, velocities, forces,
  energy, virial: one buffer, views for the batch) into the chunk's snapshot ring, runs `before_forces` (components,
  half kick, drift, noise) and the skin bound and non-finite probe into a check ring; `post` is `after_forces` and the
  step counter. The engine's outputs are copied into the static buffers in between. The step number is a device
  counter (`hashed_normals` takes a tensor step) and the batch's generator is registered with the graphs, so the
  trajectory is that of the eager chunk bit for bit (`test_cuda_step_graph_is_bit_identical`: Langevin, Bussi, NVE with
  torch and hash noise, both precisions, rebuilds, undone chunks, logs and frames inside chunks). For ensembles whose
  components are marked `graph_safe` (Langevin, Bussi, Berendsen), a fixed cell, no constraints and no stateful
  component; anything else, and a failed capture (warning), takes the eager chunk. A100, MACE-OMAT-0 medium NVT, ms per
  step, both changes together (job 61235435): Si 64 fp32 0.919 -> 0.632, fp64 0.896 -> 0.783; SrTiO3 135 fp32 1.128 -> 1.081,
  fp64 1.443 -> 1.403; 1080 atoms 3.607 -> 3.571, 8 x 60 2.092 -> 2.046, 64 x 60 9.88 -> 9.84 (GPU bound; the graphs alone
  gain only at 64 atoms: job 61231446, 61231884). `bench.suite` cuda config: no case slower (att-64 -2.5%, density-64 -3.7%).
- **`TM_TAIL_SMALL`** (default on up to 1280 atoms): forces and the virial partials in one launch
  (`k_forces_virial_small`, a warp per node with a fixed shuffle tree, virial chunks of ~256 edges); engine call
  Si 64 0.436 -> 0.421 ms fp32, 0.591 -> 0.572 fp64, SrTiO3 135 0.876 -> 0.852 / 1.192 -> 1.165, 8 x 60 -2.2% / -1.4%
  (job 61232117). Results agree with the two kernels to rounding.
- The graph replay for batched MD above 256 atoms asked for in TODO was already the default (`TM_GRAPH_MAX` 1280).

### MD and relaxation rebuilds no longer starve the tiled plan of memory (round 6)

- At 10M atoms a skin-list `md` step took 33.6 s against 30.1 s for `compute()`. Not the 27% more edges of the 0.5 A skin
  (skin 0.1, 0.74e9 edges, took 32.8 s), but memory: `compute()` returns torch's cached neighbour-search blocks before
  the engine sizes its buffers, the MD/relax rebuild did not, so the choosers saw 10 GB less and picked the host offload
  of H (no host keep, replayed conv in every tile) and no per-edge dE/dH buffer. `build_graph` users now call
  `torch.cuda.empty_cache()` once the engine owns the graph (from 2^20 atoms; `TM_MD_EMPTY_CACHE=0` for the old
  behaviour): 33.6 -> 30.9 s per step, 238 of 306 tiles host-kept like `compute()` (jobs 61230427, 61231248).
- The per-edge system array (4 bytes per edge) is no longer made when the engine takes the graph (`compute()`, `md`,
  `relax` rebuilds on CUDA; `batched_neighbor_list(..., with_system=False)`).
- `TM_MD_REGEN=1` (off): hand the cell list to MD graphs; measured 4% slower per step at 10M atoms.
- `TM_PROFILE=1` prints the host stages of `compute()` (`compute stages:` line); `TM_NL_BYTES_PER_EDGE` and a
  `TM_DEBUG` line for the keep-the-arena decision.

### Fix: the gH buffer was dropped from the second `compute()` on near-full devices

- At 1M atoms fp32 (A100-80) the per-edge gH buffer (`TM_CONV_GHBUF`, in receiver blocks of 4096 rows) was chosen
  by the first `compute()` but every later call logged "142.44 GiB (74.7M edges) -> off" and ran the sender
  kernels (`conv_send_jit`, 656 ms of 2.6 s). Not `row_ptr_h` (it is kept, `rp` was true on every call): the room.
  `choose_ghbuf` counts the graph arrays and the block lists in its estimate of the plan but the next call finds them
  allocated, so `cudaMemGetInfo` showed 1-2 GiB less and the margin (0.03 GiB) was gone. Those buffers
  (`g.sender/receiver/send_edges32/edge_perm/sys_edges`, the image shifts, `c_snodes/c_sedges/c_sptr`) now count as
  reusable room, so the decision is the same on every call (untiled plans; tiled ones use `tiled_need`, unchanged).
  `memory_report()["conv_gh_room"]` is the room last measured. 1M fp32 `compute()` 2576 -> 2275 ms. Regression test
  `test_ghbuf_choice_stable_across_calls` (device-built graph, block lists held and not held: same room, buffer on).

### Tiled layers keep their conv chain's output in host memory instead of replaying it (W2 round 5)

- **Host keep** (`TM_TILE_HOST`, default automatic; `TM_TILE_HOST=0` for the old replay). A tiled layer whose
  backward reads values it cannot keep on the device (from about 4M atoms of MACE-OMAT-0 medium) recomputed its
  conv forward per tile in the backward pass: the conv, the linear after it and the row-local ops behind (a fifth
  of a call at 10M atoms). Now the planner keeps the output of the op that reads the conv output (the linear after
  the conv, 8 KB per atom in fp32 on OMAT-0 medium) in pinned host memory: in the forward pass that value lives in a
  device ring of two tiles (`TSeg::hkeep`, a `keep` value bound to slot `tile & 1`) and each tile's rows are copied
  to host memory on a side stream (`hk_stream`) while the next tiles compute; in the backward pass tile t + 1's rows
  are copied back while tile t computes, and the tile replays only the cheap ops behind (node_div, elem_linear),
  skipping the conv and the linear (`TSeg::hk_skip`). Two values of 8 KB per atom cross PCIe twice per call
  (24 GB/s each way on the A100-80 nodes; the copies hide behind the conv passes). `TM_TILE_HOST_FRAC` copies only
  that share of the tiles (spread evenly; the others replay as before). Same values, so the results are
  bit-identical at a fixed tile size (`test_host_keep_is_bit_identical`, both precisions, with and without graph
  capture, against replaying and against keeping on the device).
- **When.** `choose_hkeep` (`cuda_offload.cu`) runs after the keep and geometry choices: a tiled call with
  gradients, a layer that still replays its conv, no host offload (which needs the PCIe and host memory near the
  capacity limit) and no domain halo; the dry-run plan with the device rings (2 tiles x 8 KB per atom and layer,
  1 GiB at 32k-row tiles) must fit with `choose_keep`'s reserve. Otherwise the layer replays as
  before, so the largest system that fits is unchanged (25.0M atoms still run with the host offload). Stream capture
  (small systems' CUDA graphs) replays every tile. `memory_report()["tile_host_keep_pinned"]` (host bytes) and
  `["tile_host_keep_tiles"]` (tiles copied in the last call).
- **Pinned memory.** The buffer is page-locked host memory made by `posix_memalign`, first touched by up to 16
  threads and registered with `cudaHostRegister`: 1.8 s for 32 GB against 9.7 s for `cudaHostAlloc` (job
  61218644). Above 4 GiB it is prepared on a background thread and the calls replay until it is ready (10.0M atoms:
  153 GiB; the first call takes 34.7 s instead of 30.7 s, the later ones 26.2 s); a failed allocation is not
  retried for that size. It is kept across calls and given back when a plan does not use it.
- **Host-memory budget** (`TM_TILE_HOST_MB`). The automatic mode uses at most a quarter of the host memory available
  to the process (MemAvailable and the job's cgroup limit minus its usage, the smaller, plus what the host keep already
  holds; `TM_TILE_HOST_MB=n` for another budget in MiB), and keeps as many tiles as that holds: an even spread of
  budget / (all tiles' bytes) of the tiles, each taken while the copied rows stay within the budget (`hk_select`; the
  pinned buffer holds only the copied tiles' rows, back to back). Below a quarter of the tiles it is off (not worth
  the first-call cost). `TM_TILE_HOST_FRAC=f` given explicitly sets the share, and `TM_TILE_HOST=1` keeps every tile;
  both skip the budget but not a safety floor (4 GiB or a tenth of the available host memory always stays free).
  TM_DEBUG prints the budget, the floor, the fraction and the reason. 10.0M atoms, job with `--mem=240G` (job
  61225881, with PR #76 merged): no host keep 31.27 s per call (first 30.43 s); default budget 59.4 GiB of the
  152.6 GiB, fraction 0.39, 29.21 s (first 32.56 s); every tile 25.89 s (first 31.99 s). Bit-identical
  (`test_host_keep_budget`: half the full bytes give a partial keep, a tenth gives none).
- MACE-OMAT-0 medium SrTiO3 fp32, A100-80, E+F+S, `compute()` with a new neighbour list every call, steady call
  (job 61219498: the starting commit and this change on the same node; identical energies and force sums):

  | atoms (tiles) | before | after |
  |---|---|---|
  | 400k, 32k-row tiles forced to replay | 1.169 s | 0.996 s (untiled 0.873, keeping on the device 0.911) |
  | 2.0M (automatic: keeps every layer) | 4.580 s | 4.569 s |
  | 4.0M, 8k-row tiles | 10.47 s | 9.84 s (first calls 12.1, 11.7) |
  | 10.0M (automatic, 32k rows) | 31.59 s, 3.17e5 atom-steps/s | 26.06 s, 3.84e5 (first call 30.7 -> 34.6 s) |
  | 12.0M (automatic, 32k rows) | 41.57 s, 2.89e5 | 35.07 s, 3.43e5 (first call 41.0 -> 46.0 s) |
  | 25.0M (host offload, 16k rows; host keep off) | | 90.1 s (capacity unchanged) |

  `TM_TILE_HOST_FRAC=0.5` at 10.0M atoms: 28.8 s (job 61218468).

### Small-row linear kernel (W3 round 5)

- **Linear and element-dependent linear layers run as one kernel per pass on small graphs** (`TM_LIN_SMALL`, default
  automatic up to `TM_LIN_SMALL_N` atoms: 1280 in fp32, 384 in fp64). Before, every path and element range was its
  own cuBLAS GEMM: at 64 atoms 51 sgemm launches of 6-9 us each (latency-bound, 56% of the GPU time of a
  graph-replayed MACE-OMAT-0 medium call). `k_lin_small` covers every irreps block, element range and path of a
  layer in one launch: a thread block sums all paths into its output tile in registers and writes it once (bias
  added, gradient accumulated), loading the next operand chunk while it multiplies the current one; small graphs
  split the inner dimension over up to four warp groups to fill the GPU. fp32 uses FMAs, fp64 the DMMA tensor-core
  instruction (as cuBLAS's dgemm does on A100). GPU time per call on an A100, MACE-OMAT-0 medium: fp32 64 atoms
  0.642 -> 0.435 ms, 135 atoms 1.095 -> 0.770 ms, 8 x 60 atoms 1.788 -> 1.608 ms, 512 Si 1.394 -> 1.308 ms, 1080
  atoms unchanged (3.049 -> 3.036 when forced); fp64 64 atoms 0.656 -> 0.590 ms, 135 atoms 1.190 -> 1.070 ms, 320
  atoms 1.951 -> 1.869 ms. Above the thresholds cuBLAS is faster (fp32 2560 atoms +6%, fp64 1080 atoms +3% when
  forced) and stays in use. `bench/configs/cuda.json` (synthetic models, same build A/B, job 61219324): 64-512 atoms
  fp32 -24 to -35%, fp64 64/216 atoms -26/-19%, 1000 atoms fp32 -17%, no case slower (fp64 512/1000 and fp64 batch
  unchanged: above the fp64 threshold). Results agree to rounding (fp32 energies within 4e-8 eV/atom, forces 4e-6 eV/A on
  SrTiO3; fp64 1e-14). `TM_LIN_SMALL=0` restores the cuBLAS calls bit for bit, `1` forces the kernel; tests in
  `tests/backends/cuda/test_cuda_lin_small.py`.

### Conv sender pass from per-edge dE/dH rows (W3 round 4)

- **The NVRTC conv receiver pass also writes each edge's contribution to dE/dH and the sender pass only sums
  them** (`TM_CONV_GHBUF`, default automatic). The receiver already holds an edge's weights, harmonics and its
  receiver's dE/dout in registers; a variant of it (`conv_recv_gh_jit[_wm]`) forms per channel
  `sum_paths w sum_M c(m1, M) g_M` for every input component and stores the row (`nci * C` values: 2 KB per edge
  in fp32, 4 KB in fp64 on MACE-OMAT-0 medium) to an edge buffer, and the sender pass becomes `k_conv_gh_sum`, a
  fixed-order sum of each sender's rows over the same sender lists (deterministic, no atomics). It replaces the
  sender kernels' second spline evaluation and the per-edge dE/dout gather (the fused reverse-edge pass of #23
  kept its accumulators live across edges and lost on registers; here they live for one edge: OMAT-0 layer 2
  receiver 168 -> 254 registers in fp32 with no spills, 252 -> 252 in fp64, and still faster than the two
  passes it replaces).
- **Memory and the planner.** `choose_ghbuf` (`cuda_plan.cu`) runs after the tile, checkpoint, keep, lazy-list
  and geometry choices, which never count the buffer, so the largest system that fits is unchanged; it uses
  the buffer only when the call's plan plus the buffer fit under the same 15% margin: untiled with all edges,
  else untiled in receiver blocks (the largest power-of-two block from 2^20 down to 4096 rows whose edges fit,
  with the block sender lists of `sender_chunk_rows`, now built from the sender transpose with one short radix
  pass instead of a segmented sort), and tiled with the largest tile's edges unless the tile size was a
  fallback or grown from the headroom. Never with checkpointing. Freed before the arena when unused;
  `memory_report()["conv_gh_edge"]`.
- Whole call, OMAT-0 medium SrTiO3, A100-80, median ms, `TM_CONV_GHBUF=0` -> default (jobs 61206687, 61206856,
  61210246, 61211014):

  | atoms | fp32 | fp64 |
  | --- | --- | --- |
  | 135 | 3.76 -> 3.29 (-12%) | 3.79 -> 3.44 (-9%) |
  | 1080 | 7.23 -> 6.48 (-10%) | 9.54 -> 8.43 (-12%) |
  | 10k | 30.3 -> 27.5 (-9%) | 54.7 -> 46.5 (-15%) |
  | 102k | 266.9 -> 228.7 (-14%) | 527.7 -> 436.1 (-17%) |
  | 200k | | 1041 -> 861 (-17%, blocks of 128k rows) |
  | 407k | 1057 -> 905 (-14%, blocks of 256k rows) | 2099 -> 1857 (-12%, blocks of 32k rows) |
  | 1.0M | 2638 -> 2268 (-14%, blocks of 8k rows) | 5295 -> 5296 (tiled; one tile's rows do not fit: off) |
  | 2.0M (tiled) | 5434 -> 4712 (-13%) | |

  MACE-OFF23 medium water 1080 / 10k / 100k: fp32 -14% / -8% / -12%, fp64 -13% / -15% / -15%; MPA-0 medium
  fp64 1080 -17%, 102k -17%; MACE-OFF23 small fp32 100k -14%.
- Results change at rounding level (the sum order): OMAT-0 forces 2.6-3.2e-15 eV/A in fp64 and 1.2-1.7e-6 eV/A in
  fp32 against `TM_CONV_GHBUF=0`, energies identical. Tests: `tests/backends/cuda/test_cuda_conv_ghbuf.py`
  (eight variants incl. attention and the exact radial MLP, both precisions, forced and automatic, receiver
  blocks, graph replay, tiles, checkpoint fallback).
- `TM_CONV_GHBUF=0` keeps the sender kernels, `1` uses the buffer whenever allowed without checking the room;
  `TM_CONV_GHBUF_MIN=n` only from n atoms.

### Small systems: edge-split conv forward, forces and virial kernels (W3 round 4)

Measured on an A100-80 (MACE-OMAT-0 medium, rattled SrTiO3 / Si, energy + forces + virial on a prepared graph,
GPU ms per call from 200 queued calls; MD: NVT Langevin 1 fs, skin 0.5 A, ms per step), before -> after on the same
node (job 61210288):

| case | call fp32 | call fp64 | MD step fp32 | MD step fp64 |
| --- | --- | --- | --- | --- |
| Si 64 | 0.799 -> 0.725 (-9.3%) | 0.864 -> 0.765 (-11.5%) | 0.997 -> 0.933 (-6.5%) | 1.149 -> 1.041 (-9.4%) |
| SrTiO3 135 | 1.317 -> 1.180 (-10.4%) | 1.663 -> 1.497 (-10.0%) | 1.715 -> 1.567 (-8.6%) | 2.112 -> 1.926 (-8.8%) |
| 8 x 60 SrTiO3 | 2.176 -> 2.058 (-5.4%) | 3.453 -> 3.433 (-0.6%) | 2.629 -> 2.505 (-4.7%) | 4.102 -> 4.073 (-0.7%) |
| Si 512 | 1.659 -> 1.597 (-3.7%) | 2.574 -> 2.552 (-0.9%) | | |
| SrTiO3 1080 | 3.758 -> 3.640 (-3.1%) | 6.416 -> 6.400 (-0.2%) | | |
| SrTiO3 10985 | 27.31 -> 26.87 (-1.6%) | 54.45 -> 54.16 (-0.5%) | | |
| SrTiO3 98415 | 238.7 -> 235.2 (-1.5%) | 490.8 -> 488.6 (-0.5%) | | |

- **The NVRTC conv forward splits each node's edges over J warps on small graphs** (`CConv::fwd_split`; `TM_FWD_J=1|2|4`
  forces J, `TM_FWD_JW` sets the warps per SM the graph may fill, default 40 in fp32 and 32 in fp64). The forward ran
  one warp per (node, 32-channel slab), each walking all ~45-75 edges of its node: 256-540 warps at 64-135 atoms on
  108 SMs, so the two forward launches were 120-220 us of a 0.8-1.3 ms call at a few warps per SM. Now J warps
  (consecutive in one block) take every J-th edge and add their sums in warp order through shared memory; J doubles
  while the graph's warps times 2J stay within `TM_FWD_JW` per SM (J = 4 at 64-135 atoms, 2 for 8 x 60 atoms in fp32,
  1 from ~500 atoms in fp64 and ~1000 in fp32). J is chosen from the whole graph's node count, so tiles, checkpoint
  replays and graph replay use the same J; J = 1 is the previous kernel's arithmetic (same bits), J > 1 sums each
  node's edges as J partial sums (fp64 forces 1e-15 eV/A, fp32 3e-6 eV/A from J = 1). Sweep (ms per call, J = 1 / 2 /
  4, job 61207771): Si 64 fp32 0.791 / 0.746 / 0.725, fp64 0.858 / 0.798 / 0.765; SrTiO3 135 fp32 1.284 / 1.202 /
  1.181, fp64 1.646 / 1.525 / 1.499; 8 x 60 fp32 2.129 / 2.045 / 2.046, fp64 3.429 / 3.399 / 3.357; Si 512 fp64
  2.552 / 2.586 / 2.558. Test: `tests/backends/cuda/test_cuda_fwd_split.py`.
- **`k_forces` and `k_sys_virial_part` issue their loads ahead** (same bits): forces run one thread per (node,
  component) and load 8 edges before adding them in the old order (one 128-thread block at 64 atoms took 14-44 us);
  the virial partial sums load 4 of a thread's edges before their products. SrTiO3 1080 fp32 kernels "other"
  318 -> 284 us per call.
- Tried and not kept: op-level streams (see `TODO.md`).

### Per-edge spline locations for the conv passes (W3 round 4)

- **The NVRTC conv passes read each edge's spline location from a buffer** (`TM_CONV_LOC=0` for the old kernels):
  `k_conv_loc` writes the row index and (t, 1/h) of every edge of the call or tile before the forward pass and
  once before the receiver and sender passes, so the sender's species gather, the pair/segment record and the
  interval arithmetic leave the passes' per-edge loop. One engine buffer (12 B/edge fp32, 20 B fp64), graph-sized
  untiled and tile-sized tiled, sized before the plan and counted by the tile chooser. Bit-identical.
  MACE-OMAT-0 medium, A100-80, call ms TM_CONV_LOC=0 -> default (job 61206853): 10k atoms fp32 30.2 -> 28.9, fp64
  55.4 -> 52.7; 102k fp32 268.0 -> 256.0, fp64 533.6 -> 508.2; 1M (tiled) fp32 2662 -> 2533, fp64 5373 -> 5127;
  MPA-0 102k fp32 269.0 -> 256.5, fp64 535.0 -> 509.8; OFF23 small 10k fp32 12.4 -> 12.0, fp64 18.0 -> 17.6.
  Device time per call also lower at 135-1080 atoms (job 61207284: 1080 fp64 6.53 -> 6.19 ms, 135 fp32 1.58 ->
  1.55 ms).

### Reproducible batched relaxation and MD on CUDA

- **Per-system sums have a fixed order on CUDA** (`turbomace._segsum.Segments`; `TM_DET_SUM=0` restores the old sums
  for A/B). The optimisers (`Layout.ssum`/`sdot`, line searches, precon), the MD integrators, thermostats and barostats
  (`integrators.system_sum`, `MDState.sum`) and the constraints summed per system with `index_add_`, whose float64
  atomics on CUDA add in a varying order; relaxations and trajectories then drifted apart between identical runs. Two
  identical runs of the 256-structure benchmark (MACE-OMAT-0 medium, L-BFGS, ExpCell; job 61206655) differed in 100
  (fp32) and 151 (fp64) final energies, by up to 1842 eV in a collapsing structure, and 400 MD steps by 1e-7 A; with the
  fixed-order sums the fp32 runs, both MD runs and the fp64 runs with `refill="eager"` are bit-identical across
  processes. On CUDA a plan sorts the rows by system once (on the host for the relax driver's rows, from the host
  offsets in MD; the graphed L-BFGS step takes it as graph inputs) and `torch.segment_reduce` sums each system's rows
  without atomics; no host sync, so the L-BFGS step and cell algebra still replay as CUDA graphs. The CPU keeps
  `index_add_`, so CPU results (and the golden trajectories) are unchanged bit for bit.
- `refill="auto"` still decides from measured step times, so on CUDA the batches can differ between runs; a structure
  that never converges (here F18Zn18 collapsing to -450 eV/atom) can then end elsewhere (one structure of 256 in fp64).
  `refill="eager"` or a fraction repeats bit for bit (`docs/guide/relax.md`).
- Cost (A100-80, MACE-OMAT-0 medium). Fixed work (128 structures in one batch, 150 steps, same rebuild counts,
  `TM_DET_SUM=0` vs default, job 61210986), ms per step: L-BFGS ExpCell 13.31 -> 13.46 (fp32, +1.1%), 17.67 -> 17.82
  (fp64, +0.8%); FIRE ExpCell +0.6% / +0.1%; NoCell 0 to +0.9%. MD (job 61210362, before -> after): 64 atoms fp32
  1.044 -> 1.014 ms, fp64 1.148 -> 1.150; 8x60 atoms fp32 2.643 -> 2.647, fp64 4.112 -> 4.115. `bench.suite` cuda.json
  within +-1.4%. The 256-structure throughput runs (same job) moved by -1.9% to +0.4% except L-BFGS ExpCell fp32
  (2410 -> 2318 structure steps/s, -3.8%), whose now fixed trajectory needs 160 neighbour-list rebuilds instead of
  125-134 (a different rounding path, not the cost of the sums).
- Tests: `tests/relax/test_relax_determinism.py` (CPU plan is `index_add_`; CUDA sums fixed-order, within float64
  rounding of exact `math.fsum` sums, graph-capturable, independent of the other systems; two CUDA relaxations
  bit-identical) and `tests/md/test_md.py::test_cuda_trajectories_repeat_bit_for_bit`.

### Small and mid-size systems on CUDA (W3/W4)

Measured on an A100-80 (MACE-OMAT-0 medium, rattled SrTiO3, energy + forces + stress, same node type, before and
after in separate jobs; `compute()` builds a new neighbour list every call).

- **The internal graph is built on the GPU from 4096 edges (was 2^18), and the device build keeps its scratch.**
  The host build copied the edge arrays to the host, sorted them there and uploaded about 14 arrays with blocking
  copies (about 2 ms of host time at 1080 atoms). The device build allocated and freed about 20 scratch buffers per
  build (each `cudaFree` synchronises the device); graphs up to 2^19 nodes and edges now keep that scratch in
  engine-owned grow-only buffers and the transpose and per-system edge lists no longer synchronise
  (`TM_GRAPH_SCRATCH=0` and `TM_DEVICE_GRAPH_EDGES=262144` for the old behaviour; same graph, so results are
  bit-identical). `compute()` per call: 1080 atoms fp32 6.85 -> 5.74 ms, fp64 10.22 -> 8.79 ms; 8 x 60 atoms
  fp32 4.82 -> 4.42 ms, fp64 6.10 -> 5.81 ms; 64 x 60 atoms fp64 24.96 -> 23.93 ms (fp32 within noise);
  135 atoms fp32 3.36 -> 3.17 ms; 60 atoms, 135 atoms fp64, 11k and 100k atoms within 2%.
- **CUDA graph replay is automatic below 1280 atoms (was 256; `TM_GRAPH_MAX`).** With the current kernels the host
  launches are the limit up to about a thousand atoms. A loop with a fixed graph version (MD with a skin list):
  320 atoms fp32 2.10 -> 1.94 ms, 8 x 60 atoms fp32 2.31 -> 2.10 ms and fp64 3.50 -> 3.33 ms, 1080 atoms fp32
  3.84 -> 3.71 ms and fp64 6.56 -> 6.39 ms; with a rebuild every 10 calls (capture included) 2-5% faster at the
  same sizes; 3840 atoms no change. `compute()` with a new neighbour list every call never captures (the first
  call of a graph version runs directly), so it is unaffected. Benchmark suite: `cuda-512-*`, `cuda-64-batch8*`
  and `cuda-1000-*` 14-21% faster, the other cases within 1.1%.
- Tried and not kept (TODO.md): cuBLAS grouped GEMM (`cublas<t>gemmGroupedBatched`) for the linear and
  element-dependent linear layers; the per-atom embedding (already gathered from per-system rows by default).

### Batched relaxation throughput (W4 round 3)

Measured on an A100-80 (MACE-OMAT-0 medium, 256 mixed 2-40-atom structures, fmax 0.05, refill auto), before -> after
in one job (61205476), structure steps per second, mean of two runs (GPU utilisation from `nvidia-smi`):

| case | fp32 | fp64 |
| --- | --- | --- |
| L-BFGS, ExpCell | 1906 -> 2413 (1.27x; GPU 63-66% -> 77-79%) | 1574 -> 1933 (1.23x; 64-78% -> 82-83%) |
| FIRE, ExpCell | 4771 -> 5118 (1.07x) | 3694 -> 3822 (1.03x) |
| L-BFGS, NoCell | 2620 -> 3181 (1.21x) | 2207 -> 2563 (1.16x) |
| FIRE, NoCell (unchanged path) | 6161 -> 6128 | 4376 -> 4349 |
| BFGS / FIRE2, ExpCell | 4201 -> 5003 (1.19x) / 4472 -> 4803 (1.07x) | |

- **The unconstrained `ExpCell` (and `FrechetCell`) cell algebra replays as CUDA graphs** (`filters._exp_geometry`,
  `_exp_forces`: the per-system `expm`, cell, Frechet-derivative gradient and volume, about 150 tiny kernels per step).
  A strain mask or constraint runs op by op as before (its projection builds tensors from host data). The replay
  gives the bits of the same operations on the padded batch; against the unpadded batch the cell forces agree to
  rounding (1e-13 relative is tested), since the batch size can change the order of torch's per-system 3x3
  reductions, as any other batch composition does (`tests/relax/test_relax_graphed.py`).
- **Graphed relaxation calls are padded to bucket shapes** (`TM_PY_GRAPH_PAD=0` for A/B). Every refill changes the
  batch's rows and systems, so each refill used to capture new graphs (117-125 captures per 256-structure L-BFGS run,
  ~20 ms of host time each refill). The L-BFGS step now runs on rows padded to 2 buckets per octave and systems to a
  power of two (`_graphed.bucket`, `pad0`; the padding rows form one extra system that is never live), the cell
  algebra on systems padded with identity cells; outputs are cut back. A run captures ~15-20 graphs, a later run in
  the same process almost none. The L-BFGS step is bit-identical to the unpadded call (CUDA test).
- Tried and not kept: pipelining the relaxation step (engine call queued before the status is read, undone when a
  rebuild was due). Correct, but slower with a variable cell, where 29% of the steps ask for a rebuild; see TODO.

### Path-integral MD: isotope free energies by free-energy perturbation and water fractionation (#142)

- **`turbomace.pimd.isotope_fep`** (and `IsotopeFEP`): `F(m1) - F(m0)` from one run at `m0` by the
  scaled-coordinate estimator of Ceriotti and Markland (2013): the changed atoms' beads are scaled about their
  centroids by `sqrt(m0/m1)` and `-kB T ln <exp(-beta dV)>` is added to the classical
  `-(3/2) kB T sum ln(m1/m0)`; the same target as `isotope_free_energy`. `run_dir` restarts as in #144.
  `isotope_free_energy`'s module gains `bead_energies` (energies of bead frames through `BeadForces`).
- **Tested:** two trapped H -> D at P = 8 within four standard errors of the exact finite-P value and of TI; P = 1
  exact; bit-for-bit resume.
- **`per_atom=True`:** every changed atom is also substituted on its own (`delta_f_atoms`, `error_atoms`, and the
  per-replica `delta_v_atoms` for errors of site averages), so one run gives every site of a liquid.
- **`examples/pimd/water_fractionation.py`:** liquid-vapour D/H fractionation of water from one run per phase with
  MACE-OFF23 small (P = 32, 32 molecules, 298 K): `1000 ln alpha = 95 +- 10` against 76 from experiment. With
  #144's TI restarts this closes #142.
- **Found:** `init="free"` (the isotope drivers' default) can put a light atom's bead onto another atom in a dense
  system with an ML potential; the liquid-water walker blew up within three steps (a 10^6 eV/A force), and since
  the forces stayed finite the run failed in the neighbour list instead of marking the walker. The guide says to use
  `init="classical"` there; the example does.

### Path-integral MD: BCOCB splitting and RPMD with the Cayley step (#139)

- **`pimd(..., splitting="bcocb")`** (also through `rpmd`, `rpmd_rate`, `isotope_free_energy`, `isotope_fep`,
  `umbrella`): B(dt/2) C(dt/2) O(dt) C(dt/2) B(dt/2), with the free ring step over half steps and the O step over a
  full one; recorded in the configuration (a restart refuses the other); centroid constraints project after each
  half drift. The default stays `"obabo"`.
- **Measured** (water molecule, MACE-OFF23 small, P = 32, 300 K, A100, `examples/pimd/cayley_bcocb_water.py`):
  with the Cayley step, `K_cv` against exact OBABO at 0.25 fs is -0.1%, +0.2%, +0.7% and +1.6% at 0.5, 0.75, 1.0
  and 1.25 fs (OBABO +1.6%, +4.2%, +8.7%, +14.7%): within errors where the exact step already drifts (0.75 fs) and
  within 2% where it diverges (1.25 fs). RPMD centroid correlation functions with the Cayley step are within errors
  of the exact step's at 0.25 and 0.5 fs. With the `free_ring="cayley"` of 17c8e1e, this closes #139.

### Path-integral MD: liquid-water qualification (#146)

- **`examples/pimd/liquid_water.py`** and a "Liquid water" section of `docs/accuracy.md` (raw results in
  `bench/baselines/pimd-water-2026-11/`): 32 molecules, 300 K, MACE-OFF23 small fp64, classical and P = 32, 64,
  P = 32 at 0.5 fs, D2O. K_cv per H 155.0 (P = 32) and 157.8 meV (P = 64) against 143 +- 3 meV from neutron
  scattering and 148 meV from q-TIP4P/F PIMD; per O 55 meV; quantum nuclei soften the O-O and H-bond peaks, D2O is
  more structured; 0.84 M atom-steps/s at P = 32 on an A100, about 55 times i-PI with `turbomace-ipi` clients.

### Path-integral MD: runaway walkers stop as failed (#47)

- A walker whose largest bead force passes 1e4 eV/A (`turbomace.pimd.driver.RUNAWAY_FORCE`) now stops and is marked
  `failed`, like one with a non-finite value, and the others continue; at the first evaluation it is a clear
  `ValueError` suggesting `init="classical"`. Before, a finite runaway (a free-ring bead on top of another atom in
  liquid water, 10^6 eV/A) grew until the neighbour list failed the whole run. No host sync is added: the check
  rides on the existing non-finite probe.

### Path-integral MD: i-PI socket client (#145)

- **`turbomace-ipi`** (`turbomace.ipi.serve`, `python -m turbomace.ipi`): answers an i-PI server's force requests
  with a TurboMACE model through ASE's implementation of i-PI's socket protocol (UNIX or TCP; virial for periodic
  structures), so i-PI's NPT, GLE/PIGLET, PIGS and replica exchange run with TurboMACE forces.
- **Tested:** i-PI's step-0 potential is the model energy; a water molecule at P = 32 from i-PI served by four
  clients matches `turbomace.pimd` (the i-PI comparison test now uses the client, at P = 32 instead of 16).
- **Throughput** (water, P = 32, A100 node): i-PI with clients 400-1,283 bead evaluations/s (its server loop is the
  limit; more GPU clients do not help), `turbomace.pimd` 28,869 (one walker) to 575,118 (64 walkers) on the GPU.

### Path-integral MD: TRPMD water spectra (#141)

- **`examples/pimd/water_spectra.py`:** TRPMD (P = 32) and classical MD of liquid water with MACE-OFF23 small (32
  molecules, 298 K, 8 x 2 ps): the O-H stretch of the H power spectrum is red-shifted by 129 +- 15 cm^-1 at the
  maximum and 140 +- 6 cm^-1 in band mean, against about 50 cm^-1 for q-TIP4P/F (Rossi, Liu, Paesani, Bowman and
  Ceriotti, J. Chem. Phys. 141, 181101 (2014)), a model fitted to quantum infrared frequencies. With the harmonic
  test below this closes #141; infrared spectra move to #140 (they need the centroid dipole).
- **`rpmd(..., init=...)`:** the equilibration's starting paths (`"free"`, the default, or `"classical"` for dense
  systems with an ML potential). The water box builder is shared by the examples (`examples/pimd/_common.py`).

### Path-integral MD: power spectra from RPMD and TRPMD correlations (#141, part)

- **`turbomace.pimd.spectrum(times, correlation, temperature=None, window="hann")`:** the windowed cosine transform
  of a Kubo-transformed autocorrelation such as `RPMDCorrelation.velocity` (the power spectrum), in cm^-1, with the
  area `int I dw / pi = C(0)` kept for any window and, with `temperature`, the quantum line-shape factor
  `beta hbar w / (1 - exp(-beta hbar w))`.
- **Tested:** an exact cosine (line within one grid step, area to 0.2%, the line-shape factor) and a TRPMD harmonic
  trap (line at the trap frequency, area `kB T / m`). The guide covers TRPMD against RPMD for spectra.
- **Left (#141):** the water O-H stretch against published TRPMD spectra, and infrared spectra (need #140).

### Path-integral MD: RPMD rates along general collective variables (#66)

- **`CartesianCV` and `DistanceCV`** (`turbomace.pimd`): collective variables of the centroid, the same atoms in every
  walker. `DistanceCV(pairs, coefficients)` is `sum_k c_k |q_c[j_k] - q_c[i_k]|`, which covers one distance and the
  bond-distance difference of a transfer reaction.
- **`pimd(..., constrain_centroid=(cv, at))`:** RATTLE on the centroid. The centroid momentum along `M^-1 grad xi` is
  removed after every kick and thermostat step, and after each free ring-polymer step three Newton steps move the
  centroid back onto `xi = at` (no host sync; the half steps stay CUDA graphs). The starting paths are moved onto the
  surface; a restart refuses another `cv` or `at`. Isolated structures, not with `freeze_centroid`.
- **`rpmd_rate(..., cv=...)`:** the reaction coordinate can be a `DistanceCV`. Averages in the constrained ensemble are
  reweighted by `Z^(-1/2)` (blue moon, `Z = sum_i |grad_i xi|^2 / m_i`); the mean force is den Otter's
  `<f_c . b + kB T div b>` with `b = grad xi / |grad xi|^2` (the divergence is the Jacobian term); the flux factor is
  `(2 pi beta)^(-1/2) <Z^(1/2)>` on the dividing surface; `kappa` uses `d xi / dt` with the same weights. A
  `CartesianCV` takes the existing coordinate path, bit for bit. `atom`, `axis`, `x_reactant`, `x_barrier` and `beads`
  now default to `None` (the last three are still required).
- **Tested** (`tests/pimd/test_pimd_cv.py`): derivatives against finite differences; `CartesianCV` constraint equal
  to `freeze_centroid` to rounding; a bond-distance difference held to 1e-9 with `d xi / dt` below 1e-12; in
  harmonic traps (exact Gaussian centroids), the distance mean force with its `2 kB T / r` Jacobian term and the
  exact `k_QTST`; along a bond-distance difference with the H trap off the O-N axis, the constrained runs give
  `<Z^(-1/2)>_c = 1 / <Z^(1/2)>` on the surface to 2% where it changes by 36% along the variable (the blue-moon
  weight that the reweighting relies on); and (slow) that variable's profile and `k_QTST` against a Monte Carlo
  reference of the exact centroid density. On CUDA (`tests/pimd/test_pimd_cuda.py`) the constraint runs inside the
  captured half steps and speculative chunks, resumes from checkpoints and follows the CPU engine; with MACE-OFF23
  small on water (P = 8) a bond-distance difference stays within 1e-15 for 400 steps.
- **Limitation found:** near the end of a distance difference's range (`|s| -> r_ON`, the surface pinching around the
  acceptor) the `1/r` term of the Jacobian makes the mean force heavy-tailed; a node at `s = r_ON` was 0.15-0.25
  kB T high in three runs. Keep the nodes clear of it (documented in the guide).
- **Closes #66** with the RPMD rate parts of 10 November. Ring-polymer instantons are #143.

### Path-integral MD: Cayley-modified free ring-polymer step (#139, part)

- **`pimd(free_ring="cayley")`** (also through `rpmd`, `rpmd_rate`, `isotope_free_energy` and `umbrella`) replaces
  the exact rotation of each internal mode by its Cayley transform (Korol, Bou-Rabee and Miller 2019). For a
  harmonic mode that is the exact rotation of the same oscillator by `2 atan(omega_k dt/2)` instead of
  `omega_k dt`, so each mode keeps its energy, the conserved quantity is unchanged and the PILE O step needs no
  change. The configuration records the step, and a restart refuses the other one. The default stays `"exact"`.
- **Measured on water** (MACE-OFF23 small, P = 32, 300 K, A100; `docs/accuracy.md`): with PILE the exact step
  diverges at 1.25 fs and at constant `H_P` at 1.0 fs, while the Cayley step stays stable. Its `K_cv` bias is
  smaller at every timestep (at 1.0 fs, +8.5% against the exact step's +12.3%, relative to 0.25 fs).
- **Left (#139):** at those timesteps the remaining bias comes from the physical O-H stretch, so the issue's
  "static averages match small-timestep runs" is not met. Also left: the BCOCB ordering and RPMD correlation
  functions for water with the Cayley step.

### Path-integral MD: restartable stage 4 drivers (#144)

- **`isotope_free_energy`, `rpmd` and `rpmd_rate` take `run_dir`:** every stage checkpoints in its own
  subdirectory (`sampling`; `equilibration`, `dynamics`; `profile`, `surface`, `shooting`). Called again, a driver
  restores finished stages and resumes the unfinished one. `run_dir/driver.json` refuses other arguments, except
  the analysis-only `discard`, `max_lag` and `select`. Tests crash each driver in every stage (a model that raises
  after N force calls) and get the uninterrupted result bit for bit.
- **`pimd(freeze_centroid=..., checkpoint_dir=...)`** is allowed. The configuration records digests of the masks
  and of `initial_beads`, so a restart refuses other ones.
- **Fix:** a run that died before its first checkpoint left `log.csv` rows (and, since #102, frames) that the
  fresh restart appended to. A fresh start in a checkpoint directory now clears them.

### Path-integral MD: frames on disk across restarts, a callback, replica averages (#102)

- **Frames on disk:** with `checkpoint_dir` and `trajectory_interval`, every walker's frames go to raw files under
  `walker_<id>/trajectory/` (positions, `rgyr`, `kinetic_cv_atoms`, `centroid_momenta`, `centroid_forces`,
  steps) instead of host memory. The checkpoint records their sizes, and a restart cuts them back, as for
  `log.csv`. `PIMDResult`'s per-frame arrays then cover the whole run across restarts (they held only the last
  call's frames), read from disk at the end. `read_trajectory(checkpoint_dir, structure_id)` reads them, and with
  `mmap=True` maps them without loading.
  `beads_in_trajectory` is now a field a restart must keep.
- **`pimd(callback=)`** is called with a `PIMDFrame` (step, input indices, structure ids, log rows, centroids) at
  every log step, as `md`'s callback. It adds no host sync; on CUDA a speculative chunk's frames arrive when it is
  verified.
- **`replica_mean(results, field, discard)`** combines a log field over replica walkers, adding their
  correlation-aware errors in quadrature. The examples use it.
- **Guide:** the options table lists `beads_in_trajectory`, `callback` and `return_stats`.
- **Tested:** a checkpointed run interrupted at step 25 returns the uninterrupted run's frames bit for bit, the
  callback cadence and rows match the log, and on an A100 the chunked CUDA path gives the same callback steps and
  on-disk frames.

### Path-integral MD: umbrella runs resume and analyse from the run directory (#99)

- **`windows.json` stores the template**, so `UmbrellaWindows.load(run_dir)` returns windows that `umbrella` can
  resume. Before, `write()` failed on the missing template. The example resumes this way.
- **The run is recorded:** the first `umbrella` call writes the temperature, beads, timestep and checkpoint
  directory into `windows.json`, and a later call with other values raises. `umbrella_pmf(windows,
  temperature=None)` uses the recorded temperature and refuses a different one, which used to rescale the
  profile silently.
- **`umbrella_pmf(..., decorrelate=)`** is passed to `free_energy_profile`.

### Path-integral MD: restarts after a failed walker (#96)

- **Per-walker biases after a failure:** a restart told the bias only the surviving walkers, so per-walker data
  were matched by position. A `DistanceRestraint` with one `at` per walker raised `ValueError`, and `PlumedBias`
  raised `IndexError`. Biases now get an `alive` mask over the call's walkers on `setup` and `restore`, so every
  survivor keeps its own value or input.
- **Reusable `PlumedBias`:** `drop` changed the caller's `inputs` and `logs`, so a `PlumedBias` could not drive
  another call after a walker failed. It now keeps per-run copies.
- **Failed walkers across restarts:** the checkpoint stores a failed walker's last bead positions and momenta. After
  a restart its `beads` and `bead_momenta` are the failure state, not the input positions and zeros. Its `atoms`
  carry the masses used, with or without a restart.

### Path-integral MD: argument checks (#98)

- **`masses`:** one array is accepted for a single `ase.Atoms`. A wrong number of arrays raises a `ValueError`
  naming the expected count (it was an `IndexError`, or extra entries were ignored). An unknown dict key raises a
  `ValueError` naming the valid keys (it was a `KeyError` for `"D"`). An element that no structure contains raises
  too, since a typo would silently keep the light isotope. `isotope_free_energy` checks its dicts the same way.
- **`pimd`:** `temperature` must be one value or one per structure, as in `md`. `max_atoms` must be a positive
  integer or `None` (the md/relax contract). `checkpoint_interval` and `keep` need `checkpoint_dir`. A checkpoint
  beyond `steps` raises, instead of returning more steps than asked. `beads_in_trajectory` and `return_stats` must
  be booleans. The docstring has a Raises section, like `md`'s.
- **`DistanceRestraint`** takes integer atom indices only (`1.5` was truncated), and positive, finite `at`.
- **`UmbrellaWindows`** needs a positive integer `stride` and finite centres. `write()` checks that `cv` is one of
  the `ARG` of the template's `PRINT` to `{DIR}/COLVAR`, instead of failing in `umbrella_pmf` after the run.

### Path-integral MD: ASE constraints and input momenta (#97)

- **Constraints:** `pimd` raises `NotImplementedError` for a structure with ASE constraints, naming the structure
  and the constraint classes and pointing to `atoms.set_constraint()`. It used to ignore them, so a `FixAtoms`
  atom moved.
- **Momenta:** input momenta are still ignored, because classical momenta do not determine the internal modes.
  `pimd` now says so with one `TurboMACEWarning` when any structure carries non-zero momenta. The docstring and the
  guide state the behaviour.

### Path-integral MD: the top-level namespace is the user API (#101)

- **`turbomace.pimd.__all__`** keeps 24 names: the drivers (`pimd`, `umbrella`, `isotope_free_energy`, `rpmd`,
  `rpmd_rate`), their results, `PILE`, the biases, `UmbrellaWindows`, the PMF and log readers, and the statistics
  helpers. `subsample` joins its siblings `mean_and_error` and `statistical_inefficiency`.
- **Building blocks** stay importable from their submodules only: `state` (`RingPolymerState`, `resolve_masses`),
  `forces`, `normal_modes`, `thermostats` (`thermostat_from_dict`), `config` (`PIMDConfig`), `checkpoint`
  (`latest`, which was also exported as `latest_checkpoint`), `analysis` (`mbar`, `wham`, `overlap_matrix`,
  `harmonic_bias`), `umbrella` (`PROTON_TRANSFER_TEMPLATE`), `estimators` (`FIELDS`, the same as
  `LOG_DTYPE.names[2:]`), `isotopes` (`mass_path`) and `rpmd` (`autocorrelation`). The reference page lists them
  in a separate "Building blocks" section. No shims, since `pimd` is unmerged.

### Path-integral MD: distinct default PLUMED logs (#100)

- **`PlumedBias` default logs:** each input's log is its own path with the suffix `.log` (`w0.dat` gives `w0.log`;
  an input ending in `.log` gets `.log` appended). Inputs in one directory no longer collide on `plumed.log`, which
  `pimd` refused. `plumed.dat` still gives `plumed.log`, so umbrella windows keep their file names.

### Path-integral MD: conventions aligned with `turbomace.md` (#95)

The `pimd` branch is not merged, so these renames have no deprecation shims. The guide's new "Conventions"
section records the decisions.

- **Ids:** `pimd(walker_ids=)` is now `structure_ids=`, as in `md` and `MultiGPU.md`. The configuration record's
  `walker_ids` is `structure_ids`, and `read_log(checkpoint_dir, structure_id)` follows.
- **Method selection:** `pimd` keeps `thermostat=PILE(...)|None`, and `rpmd` keeps `method="rpmd"|"trpmd"`. PILE
  acts on normal modes, so it does not join `md`'s component registry. The unused `PIMDConfig.method` field is
  removed.
- **Results:** `PIMDResult.energy` holds the final potential estimator (eV, NaN if failed), like `MDResult.energy`.
  `trajectory`, `trajectory_steps` and the per-frame arrays are `None` without frames, not empty arrays. A failed
  walker's `atoms` is its input geometry, while `beads` keeps the failure positions. `atoms.calc` stays `None`,
  because the model is never evaluated at the centroid.
- **`discard` is a time in fs everywhere:** `PIMDResult.mean(name, discard)` (it was log rows),
  `isotope_free_energy` (default 1000 fs, was 2000 steps) and `rpmd_rate` (default 250 fs, was 1000 steps), as
  `umbrella_pmf` already was. `mean_and_error(x, skip)` counts samples under its own name.
- **`analysis.wham(x_k, bias, temperature, bins)`** takes a temperature in K, as `free_energy_profile` does (it took
  `kT` in eV).
- **`log_interval` must be at least 1**, as in `md` (0 meant "never log"). `rpmd` and `rpmd_rate` log only the
  first and last steps of their stages.
- **Seeds:** the later stages of `rpmd` and `rpmd_rate` take seeds hashed from `seed` (`noise.stage_seed`), not
  `seed + 1` and `seed + 2`, so calls with neighbouring seeds share no noise.

### Path-integral MD: RPMD rates for bound reactants (#66, part)

- **`rpmd_rate(..., reactant="bound")`:** the constrained runs cover a uniform grid from inside the reactant's wall
  to the dividing surface. The centroid free-energy profile is their cumulative trapezoid integral (`RPMDRate.profile`),
  and `k_QTST = (2 pi beta m)^(-1/2) / int exp(-beta (F - F_b)) dx` (1/fs), with errors propagated through the
  integral.
- **Tested** on a double well `V0 ((x/b)^2 - 1)^2`:
  - One bead reproduces the classical profile and TST rate (to the grid's trapezoid error).
  - With P = 32 at 300 K the centroid barrier drops from 0.25 to 0.17 eV and the rate rises about 15-fold (slow test).

### Path-integral MD: RPMD rate constants (#66, part)

- **`turbomace.pimd.rpmd_rate`:** Bennett-Chandler RPMD rates along one Cartesian component of one atom's centroid.
  - `k_QTST` comes from the centroid free-energy profile, integrating the mean centroid force with the coordinate
    frozen over Gauss-Legendre nodes. It assumes a reactant unbound along the coordinate.
  - The transmission coefficient comes from RPMD shooting trajectories released from the constrained dividing
    surface.
  - Returns `RPMDRate`.
- **`pimd(..., freeze_centroid=...)`:** keeps selected centroid coordinates fixed by removing their centroid
  momentum after every kick and thermostat step, so the internal modes and the other coordinates sample the
  constrained ensemble. Not combined with checkpoints yet.
- **`PIMDResult.centroid_forces`:** bead-averaged potential forces at the trajectory frames.
- **Tested on the symmetric Eckart barrier** (H, V0 = 0.425 eV, a = 0.388 A, crossover 283 K), against the exact
  quantum rate from the analytic transmission probability:
  - One bead reproduces classical TST.
  - RPMD/exact is 0.97 at 600 K (P = 16) and 0.77 at 200 K (P = 48), where the exact rate is 113 times the
    classical one.
  - In a harmonic trap, frozen coordinates stay fixed to 1e-12 with the exact mean force.
- **Docs:** restores the guide's "Checkpoints and restarts" heading, which the RPMD section had replaced.
- **Left (#66):** bound reactants (the reactant partition function from the profile over the well), general
  collective-variable dividing surfaces, and ring-polymer instantons.

### Path-integral MD: RPMD and TRPMD (#63)

- **`turbomace.pimd.rpmd`:** Kubo-transformed centroid position and velocity autocorrelations from RPMD (constant
  `H_P`) or TRPMD (`PILE(tau=None, pile_lambda=0.5)`). Two batched `pimd` calls: thermostatted equilibration of
  every trajectory's walker from free ring-polymer paths, then the dynamics from those paths with momenta drawn
  fresh at `P T` with the physical masses. Each trajectory averages over its time origins; the errors are standard
  errors over trajectories. Returns `RPMDCorrelation`.
- **`pimd(..., initial_beads=...)`:** start every walker from given bead paths with fresh momenta.
- **`PIMDResult.centroid_momenta`:** centroid momenta `(frames, N, 3)` at the trajectory frames.
- **`autocorrelation`:** the time-origin averaged autocorrelation (FFT).
- **Tested:**
  - In a harmonic trap, RPMD follows the exact `cos(omega t)` correlations within four standard errors at every
    lag, and TRPMD gives the same centroid trajectories.
  - For the quartic oscillator of Craig and Manolopoulos (2004) at `beta = 1` and 8, against an exact DVR Kubo
    correlation: exact at `t = 0`, within 5% of `C(0)` up to `t = 1.5`, and damped at long times at `beta = 1`.
- **Docs:** the FAQ now points to `rpmd` for quantum dynamics.

### Path-integral MD: isotope free energies by mass thermodynamic integration (#64)

- **`turbomace.pimd.isotope_free_energy`:** integrates `dF/dm_i = -<K_i>/m_i` (Ceriotti and Markland 2013) from the
  initial to the target masses with Gauss-Legendre quadrature. The path is linear in `m^(-1/2)`, which makes the
  integrand `2 <K_i> sqrt(m_i) (m1_i^(-1/2) - m0_i^(-1/2))` nearly constant. Every (point, replica) is a walker of
  one batched `pimd` call.
- **`IsotopeTI`:** `delta_f` and its standard error, the exact classical term `delta_f_classical`,
  `quantum_excess`, and the integrand per node with errors. The target is the substitution free energy of one system;
  exchange and fractionation are differences of two substitutions (documented in the guide).
- **`mass_path`:** the masses along the path.
- **Tested against the exact harmonic result:**
  - The finite-P formula is classical at P = 1, converges to the quantum limit and has the derivative `-<K>/m`.
  - The quadrature errors are 6e-5 with 2 points and 5e-7 with 3.
  - Sampled H -> D at P = 8 and 16 matches within 4 standard errors (about 0.1% here); P = 1 is exactly classical.
- **Rejected:** a bias and a checkpoint directory.

### Path-integral MD: per-atom centroid-virial kinetic energy (#64)

- **`PIMDResult.kinetic_cv_atoms`:** the centroid-virial kinetic energy of every atom `(frames, N)` (eV) at the
  trajectory frames, from the potential's own forces. Each frame's atoms sum to the log's `kinetic_cv` at that step
  (`kinetic_cv` is now computed as that sum). It is the integrand of isotope free energies by mass thermodynamic
  integration, `dF/dm_i = -<K_i>/m_i`, and tells isotopes in one walker apart.
- **`turbomace.pimd.estimators.kinetic_cv_atoms`:** the per-atom estimator on the device.
- **Tested:** H and D alternating in the same walkers of a harmonic trap (P = 8) each match the exact finite-P kinetic
  energy of their mass within 2.5%.

### Path-integral MD: umbrella analysis no longer fails on a singular matrix (#61)

- **The bug:** `mbar` solved its Newton step with a plain linear solve, so `umbrella_pmf` and
  `free_energy_profile` stopped with numpy's `LinAlgError: Singular matrix` when the windows' samples left the
  Hessian singular. Short runs did this (`examples/pimd/umbrella_restart.py --synthetic --steps 40`).
- **The fix:** the step now falls back to least squares.
- **New errors:** `free_energy_profile` raises `ValueError` naming the windows when they fall into groups with no
  overlap, whose relative free energies are then undetermined, or when a window has no samples left after the
  equilibration is discarded. Tested with two groups of windows far apart and with an empty window.

### Path-integral MD: untested paths, memory report, docs (#58, #59, #60, #61, #67)

- **Run configuration:** it records PLUMED's Python binding version beside the kernel version
  (`PlumedBias.describe()`), as the plan asks.
- **Newly tested paths:**
  - Dispersion-corrected models (D3, and D4 with a charged walker): batched beads match each bead evaluated alone,
    so every bead system gets its walker's cell, periodicity and total charge.
  - `DistanceRestraint(pbc=True)` in a triclinic cell, against a search over neighbouring images, with
    finite-difference forces and strain derivative.
  - `PILE(tau=None)`: centroid momenta stay put to 1e-11, and internal modes reach `3 P kB T/2` per atom.
  - A CUDA out-of-memory error in the middle of a PLUMED-biased run is retried before PLUMED sees the step: one
    update per step, and the trajectory and COLVAR of a run without the error.
- **`bench/pimd.py` memory:** it reports the CUDA engine's buffers (`engine_device_bytes`, from `memory_report()`)
  and the device-wide change since before the model was loaded, besides torch's allocator peak, which misses the
  engine. MACE-OFF23 small fp32, 64 waters x 32 beads: engine 264 MiB, torch 61 MiB, device 664 MiB.
- **Docs:** the guide says Metal is not supported and dispersion-corrected models are. The examples README links
  the guide with a Markdown link instead of a Sphinx role, which GitHub does not render.

### Path-integral MD: CUDA-graph half steps, speculative chunks, one PLUMED transfer per step (#67)

MACE-OFF23 small fp32 water on an RTX 4080 SUPER, best of three 200-step runs. Before: the previous commit with a
0.5 A skin; after: these changes with the new 1.0 A default. ms per step:

| Case | Before | After | Host syncs per step |
| --- | --- | --- | --- |
| 32 molecules x 8 beads | 2.19 | 1.52 (1.44x) | 2 -> 0.56 |
| 32 x 32 | 5.48 | 4.19 (1.31x) | 2 -> 0.76 |
| 64 x 8 | 2.83 | 1.97 (1.44x) | 2 -> 0.50 |
| 64 x 32 | 7.67 | 5.66 (1.35x; classical MD on the same atoms 6.41) | 2 -> 0.72 |
| 32 x 8, PLUMED restraint | 2.90 | 1.52 (1.91x) | 3 -> 1.17 |
| 32 x 32, PLUMED restraint | 6.10 | 3.98 (1.53x) | 3 -> 1.25 |

- **CUDA graphs.** The half steps before and after the force call (O B A, then B O; about 200 kernel launches per
  step) are captured once as two CUDA graphs and replayed (`_StepGraphs`; `TM_PIMD_GRAPH=0` for A/B).
  - The graphs work in place on the run's persistent tensors, including the force adapter's output buffers, which
    every call now writes into.
  - The thermostat's noise tag is computed on the device from a step counter (`noise.counter_tag`), with the same
    bits as the host computation.
- **Speculative chunks** (`TM_PIMD_SYNC`, default 16 on CUDA, 1 on the CPU) for runs without a host-side bias.
  - Each step's skin bound and a non-finite probe stay on the device and are read once per chunk. Logs and frames
    are kept as device tensors until then.
  - A chunk keeps one copy of its starting state instead of copies per step. If step j needed a rebuild or met a
    non-finite value, the run goes back to the start, retakes steps 1..j-1 (the same numbers: counter-based
    noise, the same list, a deterministic engine) and runs step j with its checks.
  - Chunks end on checkpoint steps, and their length is planned from the skin margin and the bound's growth.
  - `DistanceRestraint` runs inside chunks (`CentroidBias.on_device`).
- **PLUMED, one transfer per step.** The centroids, the non-finite probe and (when the bound's growth predicts no
  rebuild) the skin bound reach the host in a single copy. A list found stale re-evaluates the model at the same
  positions before PLUMED runs. Biases take `evaluate(..., centroids=)` for the host copy.
- **No per-step snapshots.** A walker that fails now keeps the positions at which the model returned the
  non-finite value, instead of a copy of the state before the step.
- **Default skin 1.0 A** (was 0.5). Bead momenta have variance `m P kB T`, so beads move about `sqrt(P)` times
  faster than atoms. A 0.5 A skin rebuilt the list every 4-6 steps; 1.0 A rebuilds every 10-15. It was 3-14% faster
  in every case measured, and equal at 128 molecules x 32 beads.
- **`PIMDStats`:** new `host_syncs`, `chunks`, `replays` and `replayed_steps` fields.
- **`bench/pimd.py`:** it times the best of `--repeat` runs without `return_stats`. Before, its wall time included
  the per-stage syncs of `return_stats`. Its stage-time run now passes the bias, and it takes `--skin`.
- **Tests:** chunked and single-step runs agree bit for bit on the CPU (LJ crystal with many rebuilds and
  replays, device restraint, a walker failing mid-chunk at a geometry, chunked checkpoint restart), and on CUDA
  with graphs and chunks against neither. A CUDA PLUMED run follows the device restraint through rebuilds, using
  about one transfer per step at a 1.0 A skin.

### Path-integral MD: one force call per step by default, faster noise, CUDA tests (#59, part of #67)

- **One force call by default.** `pimd` and `BeadForces` now evaluate every bead of every walker in a single
  engine call unless `max_atoms` is given. The engine owns its graph and tiles large calls itself, and a CUDA
  out-of-memory error still halves the microbatch. Before, the conservative device budget of `turbomace.md`
  split 6144 bead atoms into three microbatches with explicit edges.
- **Faster noise:** the counter-based draws hash the keys once per run and compute the six uniforms of a key as
  one tensor. A draw is about 20 kernels instead of about 110, 0.11 ms instead of 0.51 ms on the RTX 4080 SUPER,
  and gives the same numbers.
- **Thermostat heat** is accumulated per atom and reduced per walker only when logged, with both parts
  checkpointed, so restarts stay bit for bit.
- **Speed:** MACE-OFF23 small fp32 water, RTX 4080 SUPER, ms per step before -> after:

  | Case | Before | After |
  | --- | --- | --- |
  | 64 molecules x 32 beads | 12.02 | 6.59 (equal to classical MD of 32 replicas, 6.57) |
  | 32 x 32 | 8.13 | 4.99 |
  | 32 x 8 | 3.20 | 2.27 |

  The fixed ring-polymer cost per step fell from 1.58 to 0.55 ms. `bench/pimd.py` times it.
- **Fixes:** isolated walkers with a zero ASE cell no longer fail when the model inputs are wrapped (cell
  inversion is skipped for them). A restart with `DistanceRestraint` now sets the restraint up again.
- **CUDA tests:** CPU and fp64 CUDA runs agree step by step (crystal and molecule, P = 4, with a restraint), a
  CUDA restart continues the run, and fp32 stays within 1e-4 A of fp64.

### Path-integral MD: restricted well-tempered metadynamics with coordinated restart (#62, part of #47)

- **METAD subset:** `PlumedBias` accepts `METAD` with a fixed `SIGMA`, `HEIGHT`, `PACE` and `BIASFACTOR` (> 1),
  an absolute per-walker `FILE`, and `TEMP` only if it equals the physical temperature.
  - Rejected: `ADAPTIVE`, grids, multiple or shared walkers, `ACCELERATION`, `CALC_WORK`, `CALC_RCT`, `INTERVAL`,
    `TAU` and any other keyword.
  - The run configuration records whether a METAD history is present.
- **Coordinated checkpoints:** every checkpoint stores a snapshot of each HILLS file (flushed by `doCheckPoint`)
  beside the atomic state. A restart replaces the live HILLS with it, so newer live history is never combined
  with an older checkpoint. A non-propagating bootstrap update at the checkpoint step must not change the
  HILLS file, which PLUMED 2.10.2's first-update rule guarantees; otherwise the run raises.
- **Validation:**
  - A fresh run deposits at steps `PACE, 2 PACE, ...` (none at step 0), with first height
    `HEIGHT gamma/(gamma - 1)`.
  - Checkpoints just before, on and after a deposition step (PACE = 3), and at PACE = 1, restart to the
    uninterrupted run's hill times and counts exactly. Centres, heights, biases and trajectories agree to 1e-12,
    because PLUMED re-reads the hills from text.
  - Resuming an older checkpoint after the run went on deposits the same hills as the uninterrupted run.
  - Well-tempered metadynamics widens the sampled centroid distance in a trap.

### Path-integral MD: batched umbrella windows and the centroid PMF (#61, part of #47)

- **`UmbrellaWindows`:** writes one PLUMED input per window from a template (`{AT}`, `{KAPPA}`, `{DIR}`,
  `{STRIDE}`), with absolute per-window paths. It refuses to overwrite other windows in the same `run_dir`.
  `UmbrellaWindows.proton_transfer` builds the `d(D-H) - d(A-H)` coordinate.
- **`umbrella`:** runs every window as a walker of one batched `pimd` call, with checkpoints; calling it again
  resumes.
- **`umbrella_pmf` and `free_energy_profile`:**
  - methods: MBAR (Shirts and Chodera 2008; Newton's method on the convex objective, equal to pymbar 4.0.3 to
    1e-6) or histogram WHAM (Kumar et al. 1992);
  - each window's series is thinned by its statistical inefficiency, and errors are a bootstrap over the thinned
    samples;
  - the MBAR overlap matrix is returned;
  - the result is labelled a centroid PMF.
- **Validation:** an analytic double well (17 windows) is recovered to 0.01 eV with covering errors. A toy
  donor-H-acceptor run with PLUMED, interrupted and resumed, gives the expected harmonic profile.
- **Examples** (`examples/pimd/`):
  - `classical_vs_pimd.py`: water with MACE-OFF23 small, P = 32. K_cv is 0.350 eV against the classical 0.116, and
    the H radius of gyration is 0.17 A.
  - `isotope_substitution.py`: D2O gives K_cv 0.280 eV.
  - `umbrella_restart.py`: malonaldehyde proton transfer, 13 windows x 16 beads on one RTX 4080 SUPER, 3000 steps
    in 39 s including the restart. The centroid barrier is 0.12 +- 0.01 eV.

### Path-integral MD: PLUMED and other biases on the centroid (#60, part of #47)

- **`pimd(..., bias=...)`:** the bias enters as `H_P + P B(centroid)`. The full centroid force goes to every bead
  (not divided by P). The physical `B` and `P B` are logged separately, and the configuration records the bias.
  `DistanceRestraint` is a device-side harmonic restraint on one centroid distance, with one centre per walker
  for umbrella windows.
- **`PlumedBias`:** one PLUMED context per walker, with persistent float64 host buffers. Units go through
  `setMD*Units` (Å, eV, fs, amu), using PLUMED's own eV (96.48530749925792 kJ/mol) so that eV in an input is eV
  here. PLUMED gets the physical `kB T`.
- **Input subset:** a whitelist parser (comments, `...` blocks, labels, `ENDPLUMED`) accepts `UNITS`, `DISTANCE`,
  `COMBINE`, `RESTRAINT` and `PRINT`. Every other action or keyword raises, every `FILE` must be absolute, and no
  file may be shared between walkers. `isEnergyNeeded` is checked.
- **Lifecycle:** `performCalcNoUpdate` once per step after the model's forces; one `update` after the step is
  complete; `doCheckPoint` on checkpoint steps.
- **Restart:** PLUMED's outputs are truncated to their checkpoint sizes, then a non-propagating bootstrap
  evaluate/update runs at the checkpoint step. Its forces are discarded and its record is listed in
  `<file>.continuation.json`, which `read_colvar` skips.
- **Versions:** the kernel version is read from PLUMED's log; a kernel other than 2.10.2 warns.
- **Build:** `build_tools/install_plumed.sh` builds PLUMED 2.10.2 from the release tarball (SHA-256 checked) with
  the system compiler. conda-forge's package would switch `.conda/dev` to LLVM's OpenMP.
- **Validation:**
  - Finite-difference centroid forces.
  - Harmonic centroid restraint on two free particles: the centroid-distance mean and variance are those of
    `r^2 exp(-beta B)` at P = 1, 4, 8 (device restraint) and at P = 1, 4 (PLUMED).
  - PLUMED and the device restraint give the same trajectory to 1e-12.
  - PLUMED's virial is `+dB/dstrain` (strain finite differences, periodic minimum image).
  - Shared files are refused.
  - An interrupted and restarted run follows the uninterrupted one bit for bit, and its COLVAR is identical once
    the bootstrap record is dropped.

### Path-integral MD: PILE-L sampling, estimators, isotopes and checkpoints (#59, part of #47)

`turbomace.pimd.pimd(structures, model, beads, ...)` runs batched path-integral MD on the model's device
(`docs/guide/pimd.md`).

- **Integrator:** PILE-L (Ceriotti et al. 2010) as O(dt/2) B(dt/2) A(dt) B(dt/2) O(dt/2): the exact free
  ring-polymer flow, kicks by the physical force only, and an exact Ornstein-Uhlenbeck step per normal mode
  (`gamma_k = 2 lambda omega_k`, centroid `1/tau`; `PILE(tau=None)` for an unthermostatted centroid,
  `thermostat=None` for constant `H_P`). P = 1 is classical dynamics.
- **Estimators per walker:** potential, centroid-virial and primitive kinetic energies, total energy, spring and
  fictitious kinetic energies, physical-scale temperature, the conserved `H_P + heat`, and the radius of gyration
  (per atom in the trajectory frames). `PIMDResult.mean` gives correlation-aware errors
  (`turbomace.pimd.statistics`).
- **Isotopes:** `masses={"H": 2.014}` (or per-atom arrays) change the springs, propagation, momenta and noise,
  but not the potential.
- **Checkpoints** (`checkpoint_dir`): versioned, atomic (complete step directory before `latest`), with the cached
  forces, image counters, thermostat heat and the run's versioned `PIMDConfig` (model SHA-256, beads,
  temperatures, timestep, masses, thermostat, seed, walkers). A restart refuses changes to any of these, cuts
  per-walker logs back to the checkpoint, and continues bit for bit (no neighbour list) or to rounding (LJ crystal
  with rebuilds).
- **Failures:** a non-finite walker stops alone at its last finite state.
- **Validation:**
  - The harmonic trap matches the exact finite-P values within the 2-4% test tolerances: bead variance,
    potential, both kinetic estimators, energy, centroid variance and radius of gyration at P = 1, 4, 16, and
    deuterium.
  - P = 1 without a thermostat equals ASE's VelocityVerlet to 1e-10. The `H_P` fluctuation scales with `dt^2`.
  - Noise and trajectories do not depend on microbatching (bit for bit) or on the other walkers (rounding).
  - i-PI 3.3.1 (black box, ASE socket client), hydrogens in a trap at P = 8: K_cv 0.22572 +- 0.00024 eV
    (exact 0.22575) against i-PI's 0.22430 +- 0.00069; potential 0.2240 +- 0.0016 against 0.2246 +- 0.0065.
  - i-PI, water with MACE-OFF23 small at P = 16 and 300 K: K_cv 0.3288 +- 0.0008 eV against 0.3281 +- 0.0022
    (classically 0.116); potential -2080.8612 +- 0.0012 against -2080.8608 +- 0.0028 eV.

### Path-integral MD: units, ring-polymer state and bead force adapter (#58, part of #47)

- **`turbomace.units`:** one units module in ASE's convention (Angstrom, eV, amu, ASE time; CODATA 2014), with
  `hbar` in eV x internal time and `eV_to_kJmol` for PLUMED. It equals `ase.units` (bit for bit except `ps`, 1e-16).
  `turbomace.md` keeps importing `ase.units`, so its golden trajectories cannot change.
- **`turbomace.pimd` contracts:** ring polymers of `P` beads stored as `q, p [P, A, 3]` (bead-major, the atoms of all
  walkers concatenated, so walkers may differ in size); `q.view(P * A, 3)` is already in (bead, walker, atom) order,
  so each (bead, walker) pair is one engine system and no edge joins beads or walkers. Real orthonormal normal modes
  (`Q_0 = sqrt(P) centroid`, `omega_k = 2 omega_P sin(pi k/P)`) and the exact free ring-polymer step (checked
  against the matrix exponential of the flow). Counter-based noise keyed by (walker id, mode, atom, step), so it does
  not depend on packing and its state is the step counter.
- **`BeadForces`:** energies `[P, W]`, forces `[P, A, 3]` and optional `dE_dstrain [P, W, 3, 3]` in request order;
  microbatches of whole bead systems under the atom budget, one skin list each, the engine-owned graph when one
  microbatch holds everything (`_driver_graph.graph_inputs(..., own=False)` passes edges explicitly otherwise).
  Model inputs are wrapped per ring polymer (one lattice translation per atom, chosen at rebuilds), so bead paths stay
  continuous. A CUDA out-of-memory error halves the microbatch and evaluates the same coordinates again. Batched,
  microbatched and independent per-bead evaluation agree to 1e-10 across rebuilds, re-wrapping and reordered walkers
  (synthetic MACE model, CPU); CUDA untiled and with 32-row receiver tiles agree with the CPU engine.

### Constraints: FixSymmetry in MD, constraints with supported barostats and with `domains=` (all opt-in)

- `FixSymmetry` works in `md`: velocities are averaged over the group after every kick and thermostat stage
  (equal masses within each orbit are required, `ValueError` otherwise); the temperature counts `3n` less the
  rank of the group average and, with `fix_com`, only the translations every rotation keeps
  (`Constraint.free_translations`). New options `angle_tolerance` and supplied fractional
  `rotations`/`translations`; `repr`/`to_dict` are unchanged when they are not set.
- `turbomace.constraints.symmetrize` (onto the exact symmetric structure: group-averaged metric, nearest lattice,
  Reynolds-averaged positions) and `space_group` (moyopy, optional extra `turbomace[symmetry]`). `MDResult` and
  `RelaxResult` get `symmetry_kept`, `space_group_start`, `space_group_end`, filled only for runs with
  `FixSymmetry`.
- Position and bond constraints with supported barostats: after a barostat stage `MDStepper` averages the cell deformation over
  `FixSymmetry`'s group and moves the positions back onto the constraints from the old ones carried affinely
  (position constraints in the cell frame, bonds by SHAKE); bond constraints add their virial to the pressure
  the barostat sees. `CRescale(anisotropic=True)` noise is symmetrised under `FixSymmetry`.
- Every constraint with `domains=`: `domain_decomposition.md.DomainConstraints` gathers the field by atom id on
  every rank and applies the single-device constraints (an `N x 3` all-reduce per call), in MD and relax.
- `MD(model, log_stress=True).run(...)`: the stress tensor in the log (`LOG_STRESS_DTYPE`), off by default.
- Ported onto the reusable `MD`/`Relaxation` configuration API, retaining deterministic CUDA sums and Monte Carlo
  retries. Constraints with `MonteCarloBarostat`, restraints with barostats and symmetry with incompatible
  per-axis barostat state still raise `NotImplementedError`. Runs without these options are unchanged.

### Per-step overhead of batched MD and relaxation (W4)

Measured on an A100-80 (MACE-OMAT-0 medium; MD: NVT Langevin, 1 fs, skin 0.5 A, log every 10 steps; relaxation:
256 mixed 2-40-atom structures, ExpCell, fmax 0.05, refill auto). MD before -> after on the same node in one job
(61199857), ms per MD step (ns/day at 1 fs or atom-steps/s):

| case | fp32 | fp64 |
| --- | --- | --- |
| 64 atoms (Si) | 1.297 -> 1.030 (66.6 -> 83.9 ns/day, 1.26x) | 1.374 -> 1.152 (62.9 -> 75.0, 1.19x) |
| 135 atoms (SrTiO3) | 1.996 -> 1.720 (43.3 -> 50.2 ns/day, 1.16x) | 2.247 -> 2.058 (38.4 -> 42.0, 1.09x) |
| 8 x 60 atoms | 2.784 -> 2.649 (1.72e5 -> 1.81e5 atom-steps/s, 1.05x) | 4.185 -> 4.055 (1.03x) |
| 64 x 60 atoms | 11.30 -> 11.17 (3.40e5 -> 3.44e5, 1.01x) | 21.69 -> 21.51 (1.01x) |

Relaxation with L-BFGS (structure steps per second, before job 61199857, after job 61200431): ExpCell fp32 1649 -> 1897
(1.15x), fp64 1521 -> 1699 (1.12x), NoCell fp32 2303 -> 2569 (1.12x); FIRE 1.00-1.01x (sync-bound, see TODO).

- **MD steps run ahead of the host** (`TM_MD_SYNC`, default 16 on CUDA, 1 on the CPU). The skin-rule rebuild check
  and the non-finite check stay on the GPU for up to k steps (the bound of each step, `energy.sum() +
  forces.sum()` of each evaluation, and a device copy of the state before each step) and are read back once; if
  step j failed, the state before step j comes back and step j runs as a single synced step. Trajectories, logs,
  trajectories frames and callbacks are those of a sync after every step bit for bit (the golden trajectories
  pass with chunks forced on the CPU; CUDA fp32/fp64 checked against `TM_MD_SYNC=1`). k is planned from the skin
  margin and the bound's growth. `MDStats.replays` counts the undone chunks.
- **One captured graph per MD batch:** on CUDA the driver asks for the virial of periodic systems on every step;
  switching it on at log steps changed the engine's graph key and re-captured the graph twice per log interval
  (+0.09 ms per step at 64 atoms). Forces and energies are bit-identical with and without the virial.
- **Cheaper skin check at a fixed cell:** `skin_bound(..., fixed_cell=True)` keeps the affine reference positions and
  the strain term (the same values) instead of recomputing them every step (MD at fixed cell, relaxation with
  `NoCell`).
- **The L-BFGS step replays as a CUDA graph** (`turbomace._graphed.graphed`, a small helper for pure tensor
  functions; `TM_PY_GRAPH=0` for A/B): with 20 stored pairs the step was about 400 tiny kernel launches, 5.1 ms of host
  time per relaxation step at ~2000 atoms. L-BFGS now keeps its history newest first instead of a rotating head (the
  same arithmetic), so its step is the same computation every time. Same kernels, same bits (CPU golden relaxations
  unchanged; CUDA op-by-op vs replay checked bit for bit). Each new batch shape (every refill) pays one capture.

### Speed of tiled runs (W2, #34)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; `compute()` with jittered
positions and a new neighbour list every call; switches A/B in the same job).

- **The engine's workspace survives neighbour-list rebuilds when the list fits beside it.** From 2^20 atoms
  `compute()` and the MD/relax rebuilds released the workspace before every GPU neighbour list, so every call
  allocated the node arena again (1.2 s at 12M atoms). Now they release it only when the list (64 bytes per edge,
  estimated from the last graph; the search peaks at 25) would not fit (`model._release_for_list`,
  `TM_NL_RELEASE=1` for the old rule): 2.0M atoms 6.88 -> 5.40 s per call (2.95e5 -> 3.75e5 atom-steps/s),
  4.0M atoms with 8k-row tiles 13.39 -> 12.32 s; from about 10M atoms the list does not fit and nothing changes.
- **Larger tiles when the margin alone held them small** (`TM_TILE_GROW=0` for A/B). The tile chooser grows tiles
  that its 15% margin held under 32k rows within half the headroom above 2 GiB, and once more from the free memory
  measured after the first call, as it already did near the capacity limit: 12.0M atoms 4k -> 32k rows, 45.5 s
  (later calls 48.3 s) -> 43.5 s per call. 10.0M atoms already ran 32k rows (36.4 s, 2.75e5 atom-steps/s; the
  3.5e5 target is not reached: the replayed conv forward is about a fifth of a call there).
- Capacity unchanged: 25.0M atoms run with the automatic plan (host offload, lazy lists, 8k-row tiles regrown to
  16k), 118 s for the first call and 95 s for later ones.
- `TM_PROFILE` prints a `cuda host:` line splitting the host time before the forward pass (graph, choosers,
  tiles and sender lists, plan with the arena allocation).
- Tried and not kept (TODO.md): keeping the conv chain's output of as many leading tiles as memory allows
  (partial keep, 0.4% at 4.0M atoms; bit-identical but little memory is left over).

### fp64 spline rows in two planes (W3)

- **CUDA fp64 spline rows are stored as two planes** (`TM_SPLINE_PLANES=0` for the old layout; `cuda_radial.cu`
  fills them, `DeviceSpline::coef` reads them through `cstride`/`cdoff`): each row holds the (a, b) pairs of
  all columns, then the (c, d) pairs, instead of [n_out][4]. A warp's two 16-byte loads of a column then each
  read one contiguous 512-byte span instead of half of every 32-byte sector of a 1 KB span. Same values and
  arithmetic, so results are bit-identical; fp32 keeps its one float4 per column. MACE-OMAT-0 medium fp64 on
  SrTiO3 (A100-80, E+F+S, steady-state `compute()`, alternating A/B in one job): 1080 atoms device time 6.76 ->
  6.51 ms (-3.5%), 102k atoms 558.9 -> 541.9 ms (-3.0%, three pairs), 1.01M atoms 5627 -> 5458 ms (-3.0%, two
  pairs); with the fp64 rule of PR #68 (`TM_RECV_CPT=1`, split sender only) 541.5 -> 528.0 ms (-2.5%) and 5445
  -> 5328 ms (-2.1%). fp32 unchanged.
- Measured and not kept (TODO.md): spline-coefficient load cache hints, edge-loop pipelining of the spline
  location and L2 prefetch of the next edge's coefficient lines.

### Faster fp64 conv backward passes: split sender, one receiver channel per thread (W3)

- **The NVRTC conv receiver and sender passes can run as one kernel per group of paths** (`TM_CONV_SPLIT`,
  `cuda_conv.cu`: `path_groups`, `gen_*` with a path subset). Each kernel then holds only its paths' dE/dout,
  weights and accumulators; the per-edge spline location, harmonics and the receiver's reduction are repeated
  per group. Paths are grouped by output l (receiver, forward) or by input block (sender), balanced by CG
  entries, two groups by default (`TM_CONV_SPLIT_K`). The forward pass, and the sender pass of a layer with
  several input blocks, stay bit-identical (each
  output component keeps one writer and its summation order); the receiver pass adds each group's dE/dY and
  dE/dr in turn (fp64 forces within 3e-15 eV/A of the one-kernel path, energies identical).
- **Default (auto): fp64 only** (measured on MACE-OMAT-0 medium, MPA-0 medium, MACE-OFF23 small and medium and
  OMAT-0 with `radial="exact"`; SrTiO3 or a water box, A100-80, energy + forces + stress, steady-state
  `compute()`):
  - the receiver pass runs one channel per thread where it ran two (C a multiple of 64): layer 2 of OMAT-0
    medium 255 registers with spills -> 254 without, layer 1 214 -> 128; receiver 131.3 -> 118.5 ms at 102k
    atoms. The split receiver was slower than this (about 125 ms), and on MACE-OFF23 small (C = 96, three channels
    per thread) both the split receiver (+24%) and one channel per thread (+35%) were slower, so it keeps three;
  - the sender pass is split (by input block when there are several, else by output l) from 4096 receiver rows
    per call or tile (`TM_CONV_SPLIT_MIN`; `TM_CONV_SPLIT_REGS`, default 0, can restrict it to kernels with many
    registers): OMAT-0 layer 2 (174 registers) 143.6 -> 130.0 ms at 102k atoms, MACE-OFF23 small (70) 25.8 ->
    22.2 ms; at 135-1080 atoms the split sender was slower (+1% to +46%), so small calls keep one kernel.
  - Whole call against the previous kernels (`TM_CONV_SPLIT=0`), ms: OMAT-0 10k 56.1 -> 53.1, 102k 535.9 ->
    509.4, 1.01M 5389 -> 5143; MPA-0 10k 56.3 -> 53.7, 102k 538.7 -> 511.0, 1.01M 5427 -> 5162; OFF23 medium
    (water) 10k 42.7 -> 40.0, 100k 390.5 -> 366.4, 1M 3975 -> 3737; OFF23 small 100k 134.5 -> 130.2, 1M 1323 ->
    1294 (10k: device time 14.06 -> 13.66 ms); OMAT-0 exact radial 1080 15.0 -> 13.3, 10k 103.7 -> 96.0. At
    135-1080 atoms the device time is equal or lower (the calls are dominated by host time). fp64 forces move by
    at most 6e-14 eV/A (1M atoms), energies are identical; against the fp64 CPU engine 5.12e-13 eV/A as before.
  - The first version of this default (split receiver and sender passes of kernels with 160 or more registers)
    made MACE-OFF23 small 7% slower from 10k atoms (its three-channel receiver, 252 registers, was split) and
    gained less elsewhere (OMAT-0 102k atoms 518.5 ms).
  fp32 builds no split kernels and keeps its channels per thread (outputs bit-identical to before): split,
  every pass was slower (OMAT-0 102k atoms 265.6 -> 297.4 ms with all passes, three groups 321.9 ms), as was
  the fp64 forward pass (80.4 -> 94.8 ms for layer 2), although registers fell (fp32 layer-2 receiver 168 ->
  127/130).
- `TM_CONV_SPLIT=0` restores the previous kernels (one per pass, two receiver channels per thread), `1` splits
  the passes in `TM_CONV_SPLIT_PASSES` (default `frs`) in both precisions (A/B); `TM_RECV_CPT` still forces the
  receiver's channels per thread. `TM_DEBUG=1` prints each conv kernel's registers and local memory.

### Speed near the tiled capacity limit (host offload follow-up)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; calls with jittered
positions, as `bench.plan.capacity` probes; before/after on the same node type).

- **The host offload's row fetch overlaps the previous tile** (prefetch; `TM_H_PREFETCH=0` restores the serial
  fetch for A/B). Before tile t computes, tile t+1's sender lists and regenerated edges are built into a second set
  of tile buffers (about 32 bytes per tile edge), its missing rows get cache slots that tile t does not read, and
  their copy from pinned host memory runs on the offload stream (highest priority) beside tile t; the compute
  stream waits for it only before tile t+2's assignment and tile t+1's compute. Same host syncs per tile; the
  first tile's copy is not overlapped. The copy kernel now runs one warp per miss over a fixed grid of 16 blocks
  (`TM_H_COPY_BLOCKS`): with a block or two on every SM the copy overlapped but slowed the kernels sharing those
  SMs by about as much as it took (1M atoms, torch.profiler: 3.90 s per call either way), with 8-16 blocks the
  call took 3.63-3.64 s. Bit-identical outputs at a fixed tile size (fp32 and fp64; kept lists with CUDA graph
  replay, lazy lists with regenerated edges).
- Cost of the offload forced at a fixed tile size: 12.0M atoms, 8192-row tiles, 45.6 s without it, 49.2 -> 46.0 s
  with it (+7.9% -> +0.9%); 4.0M atoms device time +6.6% -> +1.1% (TM_PROFILE).
- **Larger tiles near the limit.** The tiled-plan estimate no longer counts the per-atom force and virial buffers
  a fully tiled plan does not allocate (forces go into the caller's array; per-system virial sums when the tile
  lists will be lazy and there are at most 64 systems): 96 B/atom, 2.2 GiB at 24M atoms. When a tile size fits
  the margin only with the automatic offload, the tiles grow by the same rule as when nothing fits (half of what
  is left above a 2 GiB reserve). Near the limit a choice now stands while Ne stays within 0.1% of the Ne it was
  made for, so jittered calls and MD steps reach `regrow_tiles` (before, each call had a new Ne and re-chose from
  the estimate). Arenas from 1 GiB are placed by the best of four first-fit orders: 3.07 -> 3.01 KB/atom at the
  limit, the peak of live buffers.
- Speed per call (calls after the first; tile rows): 22.05M atoms 88.0 s (32k) -> 82.7 s (32k); 24.1M 146.5 s
  (1k) -> 90.3 s (32k, 267k atoms/s); 25.0M 151.8 s (1k) -> 95.2 s (16k, 263k atoms/s). First calls: 22.05M
  107.6 -> 102.0 s; 24.1M 167.3 -> 112.8 s (16k rows); 25.0M 173.4 -> 120.7 s (8k rows). 24.1M with 32k rows
  forced on the old build ran with 1.5 GB free; 25.0M with 16k rows forced ran out of memory there.
- Capacity: 25.0M atoms still run (83.8 of 85.1 GB in use with 16k-row tiles); 25.59M atoms now run too (1k-row
  tiles, 153.7 s per call; not probed further).
- The CUDA benchmark matrix (17 cases) is within -1.1% to +1.3% of the h-offload build (medians compared by hand;
  `compare` calls the reports incomparable over provenance). A first version placed every arena by the four orders
  and made `cuda-e2e-64` 10% slower (small graphs re-plan every call); hence the 1 GiB threshold.
- New test `test_host_offload_prefetch_is_bit_identical` (fp32 and fp64: serial fetch, prefetch and no offload give
  the same bits with kept lists and graph replay, and with lazy lists, regenerated edges, per-tile geometry and
  per-system virials).


### Host offload of tiled layers' inputs (W1 follow-up)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; three calls with jittered
positions, as `bench.plan.capacity` probes).

- **Tiled layers' conv inputs wait in pinned host memory during their backward pass** (`engine.host_offload`,
  default `-1`: only when no tile size fits under the tile chooser's estimate and margin and host memory has
  room, so nothing changes below that; `0` never, `1` always; `TM_H_OFFLOAD=0/1` sets the initial mode;
  `engine.host_offload_active` says what the last call did). A tiled layer's input is copied to host memory after
  its last forward reader, beside the rest of the forward pass on a second stream, and its device buffer ends
  there; each tile of the layer's backward fetches its senders' rows into a device cache whose slots persist from
  tile to tile, so each row crosses PCIe about once per species block of tiles (3.0 rows per atom, about 24 GB/s),
  and the conv reads them through remapped senders. Layer 1's input (the embedding projection) is offloaded
  instead of recomputed. Bit-identical outputs at a fixed tile size, fp32 and fp64. If host memory is short or
  the pinned allocation fails, the call plans without it (out of memory as before). Not used with a domain halo.
- Node arena at the limit 4.57 -> 3.07 KB/atom (peak device memory 3.36 KB/atom at 25.0M atoms, everything
  included), for 2.5 KB/atom of pinned host memory (64 GB at 25.0M atoms). Tiled capacity 17.10M -> 25.0M atoms
  (25.0M ran with 83.9 of 85.1 GB in use; larger sizes not probed).
  22.05M atoms take 88 s per call with 32k-row tiles (the old limit, 17.1M atoms, took 97 s with 1k-row tiles);
  24.1M atoms 147 s and 25.0M atoms 152 s with 1k-row tiles. fp64: 12.0M atoms in 95 s (8192-row tiles, 6.6 KB/atom
  device peak, 5 KB/atom host).
- Cost where it is forced at a fixed tile size: 12.0M atoms with 8192-row tiles 45.7 -> 49.3 s per call
  (+7.7%), 4.0M atoms +6.7% of device time (the row fetch, not overlapped with compute). The CUDA benchmark matrix
  is within 1.2% of the unchanged build (no case uses the offload).
- The device graph build peaks at 16 instead of 32 bytes per edge (the edge sort in CUB's double-buffer mode,
  its inputs freed before the senders are allocated; the same stable sort). With the caller's neighbour list
  (20 bytes per edge) it had limited the graphs `prepare_graph` could build to about 19M atoms of SrTiO3.
- With the offload, the tile chooser counts the graph arrays a fully tiled plan frees before it allocates
  (receivers, sender transpose, and the senders and image shifts when they are regenerated): 32k-row instead of
  1k-row tiles at 18-22M atoms.
- New tests `test_host_offload_is_bit_identical` (three variants, fp32 and fp64, replaying and keeping layers,
  graph replay) and `test_host_offload_capacity_configuration` (with lazy tile lists and regenerated edges).

### CUDA memory per atom (W1 capacity)

Measured on an A100-80 (MACE-OMAT-0 medium, SrTiO3, fp32, energy + forces + stress; slope of the peak device
memory between two sizes).

- **Untiled calls checkpoint when they do not fit** (`engine.auto_checkpoint`, default `-1`; `0` never, `1`
  always; `TM_AUTO_CKPT=0/1` sets the initial mode; `engine.checkpoint_active` says what the last call did). A
  call that runs untiled (for example with `auto_tile = False`) and whose plan does not fit under the same
  estimate and margin the tile chooser uses replays layer 1's internals before its backward (#24) instead of
  holding them: node arena 49.0 -> 33.0 KB/atom, 70.4 -> 54.0 KB/atom in total (200k-400k atoms), below
  Symmetrix-XL's published 62 KB/atom. Untiled capacity (`bench.plan.capacity --package tm`) 1.23M -> 1.62M atoms. Results are those of `checkpointing` (bit-identical outputs at 400k
  atoms); the call is about 8% slower, but only calls that would otherwise not fit take this path.
- **Smaller fixed buffers of tiled runs:** the neighbour search's cell list (kept for edge regeneration) keeps
  its int64 atom, system, bin and bin-start indices as int32 and no longer copies the unwrapped positions
  (never read), 105 -> 68 B/atom; tiled forces go straight into the caller's array at the user-order rows
  instead of an internal-order buffer and a scatter (same additions in the same order), 31 -> 0.6 B/atom.
  Tiled capacity-limit plan 4.93 -> 4.88 KB/atom, outputs bit-identical at 2M and 4M atoms. Tiled
  capacity 16.99M -> 17.10M atoms (17.33M runs out of memory). The CUDA benchmark matrix is within 3% of the
  unchanged build.
- New regression test `test_capacity_limit_configuration` (tiled, the switches chosen at the capacity limit)
  and automatic checkpointing in `test_planned_buffers_are_bit_identical`.

### On-disk cache of the NVRTC kernels

- CUDA: the model-specialised kernels compiled with NVRTC (conv receiver/forward/sender, symmetric
  contraction parts) are cached on disk as cubins (`cpp/src/cuda/cuda_kernel_cache.hpp`, in front of
  `compile_nvrtc`). `TM_KERNEL_CACHE=dir` sets the directory (default `$XDG_CACHE_HOME/turbomace/kernels`,
  else `~/.cache/turbomace/kernels`, created 0700), `TM_KERNEL_CACHE=0` disables it. Entries are named by the
  SHA-256 of the source, header, every NVRTC option (including the architecture), the NVRTC version and a
  cache-format version, carry a checksum of the cubin, and are written to a unique temporary file and renamed,
  so concurrent processes, MPI ranks and the parallel symcon compiles are safe. A short, corrupt or unreadable
  entry is a miss; a cached cubin that the driver rejects is recompiled and overwritten; the cache never fails
  the engine. Results are bit-identical with and without it.
- MACE-OMAT-0 medium, fp32, SrTiO3, A100, fresh processes: the first call drops from 9.8 s to 7.2 s at 40
  atoms and from 12.4 s to 9.6 s at 975,560 atoms once the cache is warm (NVRTC was 2.6 s of wall time;
  6 programs, 4.0 s of compile time, the symcon parts in parallel). The rest of the first call is the spline
  table build (7.0 s), which ran on one thread because BlueBEAR jobs start with `OMP_NUM_THREADS=1`. With
  `OMP_NUM_THREADS=16` the tables take 0.6 s and the first call is 3.4 s cold / 0.7 s warm at 40 atoms and
  6.0 s cold / 3.4 s warm at 975,560 atoms (2.6 s of which is the steady-state call itself).
- `TM_PROFILE=1` prints one `nvrtc` line per program (cache hit or compiled, milliseconds).
- Tests: `tests/backends/cuda/test_cuda_kernel_cache.py`.

### Polar models: atomic charges and dipoles

Polar models return mace-torch's `charges`, the atomic dipoles of its `density_coefficients` and its `dipole`
(`docs/guide/polar.md`, "Outputs").

- Engines: `add_output(value)` makes the lifetime planner keep a node value's data to the end of the call (CPU
  `Engine::plan`, CUDA `CudaEngineImpl::plan`, where such a value is never tile-local), and `node_output` copies
  it out as float64 rows in user atom order, all columns or a list of them in any order (`node_columns`; CUDA:
  one launch into a device array on the caller's stream). Reading after `release_workspace` or a graph-only call
  raises. CUDA `system_sums`: per-system sums of a user-order device array,
  one block per system and column (fixed order, unlike `index_add_`). Programs without outputs plan exactly as
  before: the 24 variants (CPU and CUDA, fp64 and fp32, spline and exact) and the polar energies, forces and
  virials are bit-identical to the previous build.
- Python: polar models keep `meta["polar"]["rho"]` (`[q, p_y, p_z, p_x]` per atom); `compute`, `compute_graph`
  and `compute_torch` return `charges` `(N,)`, Cartesian `dipoles` `(N, 3)` and `dipole` `(S, 3)` =
  `sum_i (q_i r_i + p_i)` with the positions as given; the ASE calculator stores `charges` and `dipole` (listed in
  its `implemented_properties` for polar models only); `MultiGPU.compute` scatters the per-atom ones back.
- Tests: `tests/parity/test_polar.py::test_charges_and_dipoles_against_mace` (every configuration and structure,
  CPU and CUDA, fp64 and fp32, energy-only and with gradients, batch against single, `compute_torch` run to run),
  the large CUDA batch, `compute` and the ASE calculator, and MACE-POLAR-1-S against mace-torch's calculator.
  Agreement with mace-torch: about 1e-13 of the magnitudes in fp64, 1.2e-5 in fp32.
- Cost: the charges and dipoles are written straight into their arrays (columns `[0]` and `[3, 1, 2]`), so the
  outputs add about 14 us of host time and four small kernels per CUDA call, plus about 21 us of copies when
  `compute`/`compute_graph` return NumPy (about 1% of a 64-atom MACE-POLAR-1-S call, 2.8 ms on the RTX 4080
  SUPER); nothing measurable on the CPU. Measured piece by piece: the GPU was shared during this work, so an
  end-to-end A/B on an idle machine is still to do.

### Polar models (MACE-POLAR)

mace-torch's `PolarMACE` (MACE-POLAR-1) is exported and evaluated natively on the CPU (fp64, fp32) and CUDA
(fp64, fp32), forward and backward, with energies, forces, stress and per-atom energies
(`docs/guide/polar.md`).

- Exporter (`turbomace/export/polar.py`): the per-layer multipole sources, the layer mixer, the Fukui source
  readout, the field-update blocks (potential embedding, the two sparse `uvu` tensor products, the
  LayerNorm MLP, the gated readout) and the post-field readout become ordinary linear/act/gate ops plus six new
  ones: `fukui` (charge and spin equilibration), `dot_uvu`, `scale_uvu`, `node_mlp`, `lr_feat` (GTO potential
  features: k-space, or graph_longrange's displaced point charges for open systems; slab dipole correction,
  external field, normalisation) and `lr_energy` (per-atom Coulomb energy plus the field times the dipole).
  GTO constants, self-interaction integrals and the field matrix are read from graph_longrange's buffers.
  `PolarMACE` evaluates its edge harmonics on `(y, z, x)`: the program says so (`meta["sh_frame"] = "yzx"`)
  and every engine does the same. `emit_gate` handles a gate with nothing gated (an activation).
- Engines: per-system inputs (`set_system_inputs`: cells, pbc, total charge, spin multiplicity, external
  field), atom positions in internal order for the long-range ops, which add dE/dpos and their whole strain
  derivative (k-space: `-sum_k k (x) dE/dk` at fixed phases plus the volume term) to the forces and the
  symmetrised virial. The electrostatics are float64 in both precisions; all sums are fixed-order. CPU: phase
  tables kept per call up to `TM_LR_MB`. CUDA: k-space sums one block per k-vector and, per atom, threads over
  atoms and chunks of the k-vectors; real-space pair sums one block per atom; per-system inputs uploaded only
  when they change; polar programs run untiled, without checkpointing or graph replay. Shared GTO and
  real-space maths in `cpp/src/polar_common.hpp`.
- k-space phases from power tables: every k-vector is `n1 b1 + n2 b2 + n3 b3`, so `exp(i k.r)` is a product
  of powers of `exp(i b_a.r)`. `polar::kvectors` also returns the integer triplets and the per-axis extents
  (`KCell`); each call tabulates `(cos, sin)(m b_a.r)` per atom (CUDA `k_pow_tab`, CPU `phase_row`), and a
  phase costs at most two complex products instead of a float64 sine and cosine (one while `n1, n2` repeat).
  CUDA also reorganises the k-space sums. The per-atom sums used one thread per atom (27 blocks for 1728
  atoms); they now run over atoms x chunks of k-vectors, with lanes over atoms so coefficients are broadcast
  and table reads coalesced, and the chunks are added in order. Charges and feature gradients are converted
  once into float64 columns instead of once per (k-vector, atom) pair (the gradient path divided by the
  norms for every pair). MACE-POLAR-1-S on the RTX 4080 SUPER, energy, forces and stress, medians of six
  alternated runs: NaCl 1728 fp32 42 -> 16 ms per step (2.6x; polar kernels 32 -> about 5 ms of GPU time), NaCl
  512 fp32 2.4x, NaCl 1728 fp64 198 -> 160 ms; small and real-space cases unchanged within noise. Memory: +19 MiB
  at 1728 atoms (the power tables and one partial-sum buffer shared by the ops, at most 2^17 x values x 8 bytes
  whatever the atom count). Results stay deterministic; fp64 forces differ from the sincos kernels by at most
  8e-14 eV/Å on NaCl 1728, and energies are identical.
- Python: `turbomace.polar` reads `total_charge`/`charge`, `total_spin`/`spin` and `external_field` from
  `atoms.info` (mace-torch's keys and defaults); `compute`, the ASE calculator (which recomputes when they
  change), `compute_graph`/`compute_torch`/`torch_op.energy` (`total_charges`, `total_spins`,
  `external_fields`, required `cells` and `pbc`), `relax`, `md`, `search`, `MultiGPU` and the torch-sim model
  pass them. Each structure gets the periodic handling it has alone in mace-torch (`auto`); mace-torch decides
  per batch. The reference executor implements every new op.
- Rejected with an error: Metal, `pair_style turbomace`, domain halos, CUDA tiling and checkpointing,
  molecule-in-box corrections, multipoles above l = 1.
- Tests: `tests/parity/test_polar.py` (synthetic models in five configurations on a crystal, a molecule, a
  slab, a larger crystal and a cell without k-vectors, each with its own charge, spin and field; reference
  executor, CPU and CUDA against mace-torch, finite differences, batch invariance, the ASE calculator,
  contracts; MACE-POLAR-1-S, slow). fp64 agreement with mace-torch: about 1e-12 eV/atom, 2e-10 eV/Å, 3e-12
  eV/Å³ (exact radial MLP). The oracle needs graph_longrange and mace-torch >= 0.3.17.

### Repository layout

Old experiment output and reports moved to a new, frozen `archive/` (see
`archive/README.md`). Every move is a `git mv`, so `git log --follow` keeps the history.

| From | To |
|---|---|
| `build/{corr,dens,emb,nl,review}/` (tracked A/B drivers and logs) | `archive/ab-experiments/` |
| `logs/`, `log.lammps` | `archive/logs/` |
| `bench/plan/` one-off drivers, summarisers, duplicate env scripts and `ref/*.npz` (122 files) | `archive/bench-plan-2026-11/` |
| `bench/plan/envs/{cueq,sx,tm}.sh` | `scripts/cluster/envs/` |
| `bench/cpu_vs_sx/`, `CPU-SPEEDUP.md` | `archive/cpu-vs-sx/` |
| `REPORT-B.md` | `bench/baselines/plan-2026-11/REPORT-B.md` |
| `PERF_NOTES.md` | `archive/PERF_NOTES-2026-10.md` |
| `bench/baselines/consolidation-2026-11/history/` (incl. `first-pass/`) | `archive/consolidation-2026-11-history/` |

- `bench/plan/` keeps only the maintained harness: `common.py`, `drv.py`, `kernels.py`,
  `records.py` (imported by the tests); it now runs the environment scripts from
  `scripts/cluster/envs/`.
- The 13 MB Symmetrix model cache (`bench/plan/sxcache/`) is no longer tracked; it is
  regenerable and ignored.
- `.gitignore`: duplicate line removed; `log.lammps`, `*.out`, `*.stats`, `slurm-*` added;
  `archive/` is exempt from the ignore patterns.
- C++ sources: `engine.cpp`, `engine_f32.cpp`, `neighbors.cpp` and `tmace_reader.cpp` moved to
  `cpp/src/common/`. `cuda_engine.cu` (7700 lines) is split by stage into `cuda_engine.cu`,
  `cuda_plan.cu`, `cuda_graph.cu`, `cuda_node_ops.cu`, `cuda_radial.cu`, `cuda_conv.cu` and
  `cuda_symcon.cu` (each with an `_f32` twin) over the private header `cuda_engine_impl.cuh`;
  the generated kernels are unchanged (identical SASS). `metal_engine.mm` is split into
  `metal_engine.mm`, `metal_pipelines.mm`, `metal_encode.mm` and `metal_device.mm` over
  `metal_engine_impl.h`.
- Finished items moved from `TODO.md` to this file; the backlog sections of `CLAUDE.md`
  ("Qualification backlog", "Research experiments", "STILL NEEDS WRITING") moved to `TODO.md`.

### Python package layout (breaking)

| Old | New |
|---|---|
| `turbomace.dd` (3-D domain decomposition) | `turbomace.domain_decomposition` |
| `turbomace.dd.md` (MD on a caller-built `DomainSystem`) | `turbomace.domain_decomposition.run_md` |
| `turbomace.md.domains`, `turbomace.relax.domains` | `turbomace.domain_decomposition.md`, `.relax` |
| `turbomace.domain.init_from_slurm` | `turbomace.domain_decomposition.init_from_slurm` |
| `turbomace.domain.DomainDecomposition` (slab decomposition, #38) | removed: use `md(domains=)` / `relax(domains=)` or `DomainSystem` |
| `turbomace.multi` | `turbomace.multi_gpu` (`MultiGPU` is still exported from `turbomace`) |
| `turbomace.model.lower`, `fuse_nl_gate`, `ACT_CODES`, `RESERVED` | `turbomace.lowering` |
| `turbomace/constraints.py` | the package `turbomace.constraints` (`base`, `atoms`, `bonds`, `internals`, `symmetry`, `ase`, `batch`); every public name still imports from `turbomace.constraints` |

- `md(domains=)` and `run_md` share one refresh step (skin rule, migration, rebuild, rebalance).
  `run_md` now uses the strain-aware skin rule (`2u >= skin`) and migrates per-atom component
  state.
- Shared helpers: argument checks in `turbomace._validation` (`finite`, `positive`, `number`,
  `optional`, `count`, `plain`, `as_float`); batch admission, atom budget, out-of-memory
  back-off and element groups in `turbomace._batching`, used by the md, relax and search
  drivers.
- `turbomace.export` and `turbomace.reference` export their entry points (`export_model`,
  `Exporter`, `UnsupportedModelError`; `ReferenceExecutor`, `compute`), imported lazily.

## November

### Batched MD and relaxation (#41, #43, #44)
- NpT MD (#41): isotropic and anisotropic (full-cell) stochastic cell rescaling in
  `turbomace.md`, on one GPU and with `domains` (cell, grid and domains follow). Average
  pressure, volume fluctuations and the E20 pressure across rebuilds checked
  (`docs/workflow/md.md`).
- `turbomace.dd` load balancing by work (#43): cut planes per axis weighted by edges or
  measured time (`DomainSystem.rebalance`, `imbalance`, `md(balance=)`).
- Multi-GPU through `turbomace.md` / `turbomace.relax` (#44): `domains=` runs one structure
  over a `torch.distributed` job with `turbomace.dd` (NVE, Langevin, Bussi; FIRE, FIRE 2.0,
  ABC-FIRE, L-BFGS at fixed cell), with counter-based noise (`noise="hash"`) so runs agree
  with one GPU to rounding. Follow-ups: NpT, variable-cell relax, BFGS (gathered, within the
  dense budget), checkpoints with automatic resume, per-rank trajectories and load balancing
  through `md(...)`.

### LAMMPS (#40)
- `pair_style turbomace` as a LAMMPS plugin (`lammps/`): CUDA engine, per-layer ghost
  exchange (images on the GPU, other ranks by MPI), native `.tmace` reader in
  `libturbomace_lammps.so` (no Python), KOKKOS device-resident `turbomace/kk`
  (`docs/workflow/lammps.md`).
- CPU engines (`device cpu`, CPU engine halo) and GPU-aware MPI exchange (`gpu_aware`,
  `turbomace/kk` with `gpu/aware on`; OpenMPI needs `pml ucx`).

### Kernel optimisation (#23)
- Corr: depth-first union-walk symmetric contraction on CUDA (4.5x faster for correlation 4,
  neutral for correlation 3) and CPU (channel chunks, 5-13% faster); NVRTC fallback for large
  monomial sets tested. Slower and reverted: `TM_SYMCON_NB`, `TM_SYMCON_NODES=2`.
- Residual: CPU conv sender pass fused into the receiver pass through reverse edges
  (`TM_CONV_FUSE`, 3-4% faster complete call); CUDA variant opt-in only (`TM_CONV_FUSE=1`,
  not faster on any model). CPU conv node-loop chunk 16 -> 4 (`TM_CONV_CHUNK`, 5-7%).
  Together OMAT-0 1080 atoms CPU fp32 80.0 -> 72.1 ms, fp64 130.2 -> 115.4 ms. Tried and
  reverted: CPU software prefetch (`TM_CONV_PF`), edge-blocked conv forward (`TM_FWD_EB`),
  CUDA grouped small-GEMM kernel (`TM_GLINEAR`).
- CPU parity with CUDA: engine-owned graph (`prepare_graph`, int32 image shifts with cells)
  used by md/relax on CPU, `release_workspace`/`memory_report`, lifetime-planned value arena
  (3x less value memory), first-writer gradient overwrite (~1%), CPU fp32 against mace-torch
  on all 24 variants (spline and exact). Tried and not kept: non-leaf-only and node-blocked
  symcon.
- Readout: fused CUDA readout kernel tried and reverted (readouts < 2% of the CUDA call);
  CUDA graph replay above 256 atoms gives nothing (limit kept); `cudaGraphExecUpdate` kept on
  neighbour-list rebuilds under graph replay (`TM_GRAPH_UPDATE`, 0.13-0.19 ms per rebuild).
- NonLinear block: `nl_gate` fuses node_div -> add -> gate and narrows `linear_res` to the
  blocks it writes (CPU and CUDA, `TM_NL_FUSE=0` A/B; CUDA 5-8%, CPU 2-7% faster).
- Exact radial mode on CUDA: `radial="exact"` and the over-budget fallback with a notice,
  fp64 and fp32; NVRTC conv kernels for materialised weights (Att block and exact radial,
  1.2-1.7x); chunked forward scratch, per-edge weights in the tile planner and an up-front
  out-of-memory error when they cannot fit.
- Attention: AttResidual block benchmarked; lean edge MLP and the first block as an
  element-pair spline.
- D3(BJ)/D4 dispersion with ATM and EEQ on CPU models: host OpenMP float64 contexts in every
  CPU ISA module, checked against the pinned simple-dftd3/dftd4 fixtures and the CUDA
  contexts.

## October

### Many structures and batched drivers
- `TurboMACE.compute` for many structures on CUDA: GPU neighbour list from 128 atoms per
  call, chunks under the automatic atom budget with out-of-memory back-off, any iterable of
  `ase.Atoms`.
- Batched relaxation (`turbomace.relax`): FIRE, FIRE 2.0, ABC-FIRE, L-BFGS, BFGS; fixed and
  variable cell; in-flight refill with a cost model (`refill="auto"` within 1.1% of the best
  fixed policy); batching never slower than serial (A100 and CPU), so `serial_atoms` is
  opt-in; element groups when spline tables exceed the budget; A100 benchmarks against
  torch-sim, mace-torch and ASE.
- Batched MD (`turbomace.md`): A100 benchmark against torch-sim and ASE (jobs 59752850,
  59798317): 2-10x faster than torch-sim with the same engine, about 30x faster than
  torch-sim with mace-torch. Bussi's 318.6 K over the second 0.5 ps of the strained-set
  benchmark is cells still releasing energy (`bench/diagnose_md_thermostat.py`); after 4 ps,
  or with `tau` 20 fs, it is 300-301 K.

### Audits and qualification (27-30 October)
- 30 October audit: atomic numbers and element preselection validated; program weights kept
  when adding tensors; invalid MD/relax batch controls rejected; exact CUDA allocations
  guarded against byte-count overflow. CPU fp32 benchmarks and CPU ISA/arena-setting
  provenance covered by regressions.
- E16 for FP64 CPU/CUDA: double spline coefficients retained and sampled error measured after
  storage.
- E17: undefined geometry rejected on every entry point (CPU engines, Metal host and
  zero-copy). On CUDA `compute_graph` checks automatically; `compute_torch` stays
  asynchronous by default, with `check_geometry=True` or an explicit engine check for
  recoverable errors.
- CUDA runtime failures invalidate the engine and require reload (out of memory resets it
  and leaves it usable); capture and resource cleanup are exception-safe and
  allocation-failure injection is tested.
- fp32 total energies with large atomic offsets: CPU/CUDA and Metal host outputs preserve
  double offsets.
- Scale test above 10k atoms on CPU and Metal (27k atoms in `tests/test_scale.py`, 64k
  checked by hand).

### Documentation
- Metal and the comparison benchmarks documented in `README.md`, `docs/` and
  `bench/README.md`.
