# Changelog

Finished work, newest first. Open work is in `TODO.md`; design notes are in `CLAUDE.md`.
Dates are 2026. Measurements quoted here are from the issue's own runs; the detailed
notes up to early November are in `archive/PERF_NOTES-2026-10.md`.

## Unreleased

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
