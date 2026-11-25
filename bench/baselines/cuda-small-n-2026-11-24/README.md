# CUDA small systems: launches, tails and the neighbour list (#502)

The items of #502 as one bundle, each behind its own switch, against main `e96bb84b` (one build of each, alternated
in the same job and on the same node).

**Merged gate** (job 62879679, `bench.suite compare` against main `71828db5`): every engine case faster (64 fp32
-4.1%, 64 fp64 -3.8%, 216 fp32 -4.0%, 512 fp32 -3.7%, 1000 fp32 -2.6%, batch8 fp32 -3.1%, rebuild -3.7%, ASE -1.0%,
att -1.8%, density -2.7%; 64 energy-only +1.4%, within noise) and `cuda-e2e-64` +19% from the expected-edges list
rule, which was then removed (below).

- **Hardware:** one A100-SXM4-80GB, 8 cores of an Ice Lake node (BlueBEAR, 24 November 2026; A/B jobs 62873208 and
  62873209 on one node, 62873210 on another; profiles 62854037, 62856780, 62856835).
- **Model:** MACE-OMAT-0 medium exported to `.tmace`, spline radial functions.
- **Structures** (`common.py`, from `cuda-host-calls-2026-11-16/` with Si cells added): rattled Si 64 and SrTiO3 135,
  320 and 1080 atoms; SrTiO3 clusters, slabs and C60 for the neighbour-list threshold.
- **Procedure** (`ab.sh`, `meas.py`): per round, one process per side and precision in the order main, branch, branch
  with every #502 switch at `0` ("off"), branch with `TM_SYMCON_BLOCK=32`; in each process 9 rounds of 60 calls of
  every variant after 15 warm-up calls, median of the rounds. `engine` is `compute_torch` on a prepared graph timed with
  CUDA events (graph replay), `compute` is `tm.compute(atoms)`, `ase` the calculator on unchanged atoms, `ase_getf` a
  1e-3 A move and `get_potential_energy()` + `get_forces()`. Three rounds (three jobs); the tables give the median of
  the three and the per-round changes are in `raw/ab-round*/`.

## Bundle A/B (ms per call, change against main; every round agrees in sign)

| Case | Precision | `engine` main | branch | `compute` main | branch | ASE main | branch |
|---|---|---|---|---|---|---|---|
| Si 64 | fp32 | 0.389 | 0.377 (-3.1%) | 1.208 | 1.203 (-0.4%) | 0.651 | 0.627 (-3.7%) |
| SrTiO3 135 | fp32 | 0.676 | 0.658 (-2.7%) | 1.512 | 1.480 (-2.1%) | 0.950 | 0.927 (-2.5%) |
| SrTiO3 320 | fp32 | 1.074 | 1.053 (-1.9%) | 1.945 | 1.913 (-1.7%) | 1.362 | 1.339 (-1.7%) |
| SrTiO3 1080 | fp32 | 2.725 | 2.704 (-0.8%) | 3.658 | 3.619 (-1.1%) | 3.068 | 3.040 (-0.9%) |
| Si 64 | fp64 | 0.526 | 0.516 (-1.9%) | 1.273 | 1.274 (0.0%) | 0.773 | 0.761 (-1.5%) |
| SrTiO3 135 | fp64 | 0.967 | 0.947 (-2.0%) | 1.794 | 1.775 (-1.1%) | 1.254 | 1.232 (-1.8%) |
| SrTiO3 320 | fp64 | 1.734 | 1.719 (-0.9%) | 2.600 | 2.580 (-0.8%) | 2.063 | 2.041 (-1.1%) |
| SrTiO3 1080 | fp64 | 4.743 | 4.713 (-0.6%) | 5.748 | 5.723 (-0.4%) | 5.205 | 5.173 (-0.6%) |

The branch with every switch off is main within -1.4 to +0.8% on every variant (engine within +0.3%): the switches
carry the change. Kept: the bundle clears 3% on the 64-atom fp32 engine call and ASE step (-3.1%, -3.7%; `ase_getf`
-6.2%, a noisier variant) and is 0.4-2.7% faster everywhere else, with no regression.

Kernel profile of one graph-replayed call (`prof.py engine`, nsys, fp32; main `raw/main-engine-*`, branch
`raw/branch-engine-*`): Si 64 65 -> 57 launches, 423 -> 411 us of kernels; SrTiO3 135 65 -> 57, 731 -> 711 us. Of the
8 `k_zero_multi` 4 are left (the zeroing before conv and the two `node_div` backward passes, and the backward pass's
first launch, which now also sums the energies and seeds the energy gradient: `TM_ZERO_FOLD`, `TM_TAIL_FOLD`);
`k_sys_virial_fin` (3.9 / 7.0 us), `k_sys_energy` and `k_fill` are gone (`k_forces_virial_small` 6.3 -> 8.8 us at 64
atoms with the chunk sums inside); the two width-1 readouts are four `k_lin_narrow` (11.7 us) instead of five cuBLAS
launches (15.4 us; `TM_LIN_NARROW`); ZBL 6.2 -> 5.9 us at 64 atoms and 15.6 -> 10.1 us at 135 (`TM_ZBL_DV` and
`TM_ZBL_TABLE`).

**Tried and not kept:** `TM_SYMCON_BLOCK=32` (the NVRTC symcon kernels in 32-thread blocks on graphs up to 512 nodes,
so the 64 blocks of 128 threads at 64 atoms spread over all 108 SMs; bit-identical; patch `symcon-block.tried.patch`):
against the branch fp32 Si 64 engine +0.2%, SrTiO3 135 -0.2%, 320 -0.2%, fp64 0.0 / -0.4 / -0.8%. Each (node,
channel) thread is a serial chain, so spreading the warps does not shorten it; under 1%, reverted.

## Persistent per-layer kernel: bound (`launch_floor.cu`, job 62856780)

78 dependent launches of an almost empty kernel in a replayed CUDA graph against one cooperative kernel with 78
`grid.sync()`, at the grid sizes of the small-N call:

| Blocks x threads | Graph kernel boundary | Cooperative grid sync | Bound for 78 boundaries |
|---|---|---|---|
| 32 x 128 | 1.51 us | 1.50 us | +0.9 us |
| 64 x 256 | 1.55 us | 1.57 us | -1.5 us |
| 108 x 128 | 1.62 us | 1.47 us | +12.0 us |
| 108 x 256 | 1.45 us | 1.43 us | +1.5 us |
| 216 x 128 | 1.63 us | 1.71 us | -6.0 us |

A grid-wide sync costs what a kernel boundary costs in graph replay, so a persistent kernel would save at most
~12 us of a 390 us call (3%) at one grid shape and nothing at the others, before reimplementing the GEMMs and the
NVRTC kernels inside it. Not built.

## Conv sender pass at small N

`TM_CONV_GHBUF` (default on) already replaces the one-warp-per-(sender, slab) pass of the TODO record (112 / 212 us at
64 / 135 atoms) by `k_conv_gh_sum`: 11.9 us at Si 64 and 29.7 us at SrTiO3 135 fp32 on main (`raw/main-engine-*`).
Nothing left to split.

## Host side of `compute()` (GPU list; `prof.py stages`, job 62856558, us per call, branch fp32)

| Case | setup | release | neighbour list | prepare graph | cell list | engine | results | sum |
|---|---|---|---|---|---|---|---|---|
| Si 64 | 115 | 24 | 274 | 169 | 10 | 678 | 62 | 1333 |
| SrTiO3 135 | 94 | 20 | 286 | 175 | 8 | 986 | 53 | 1622 |

(Synchronised marks, so each stage includes the GPU work it waits for.) The engine stage of a `compute()` call runs
its kernels directly (a new graph version per call); eager launches are ~4 us of host time each (main: 76 at 64
atoms), so the bundle's 8 fewer launches shorten that stage as well.

## Graph build: the index check's synchronisation (`graphsync.py`, job 62856835, `raw/graphbuild-*`)

Builds of more than 2^19 edges allocate their scratch per build: 10-11 `cudaMalloc` and 10-11 `cudaFree` per stored
build (0.64M and 10M edges: 0.7 and 1.75 ms of those calls) and 9 + 9 for a counts-only build of 1.08M atoms (1.2 ms),
and every `cudaFree` synchronises the device. The check's own read is 2 x ~4 us (stored) and ~30 us (counts-only),
under 1% of the build's API time and not a separate stall. Folding it into the final copy (as `TM_GRAPH_CHECK` does
for scratch-keeping graphs) was not built.

## Neighbour list

- **Multi-block extent** (`nlbench.py`, job 62856780; search ms, the kernel against the torch chain that main uses above
  4096 atoms; same edges): 256 C60 1.11 -> 0.79, 1024 C60 2.34 -> 1.97, 16 x 1080-atom clusters 1.44 -> 0.94,
  64 x 1080 3.26 -> 2.54. Kept (`TM_NL_EXTENT_MB`).
- **Bin table of a non-periodic structure** (`nlprof.py`, job 62856780, cProfile): the search of a 90-atom cluster
  spends ~80 us of host time against ~46 us for a 90-atom periodic cell; the difference is the host extent (13 us),
  the frames (7 us), the table (7 us) and its upload (6 us). Only the frames could be cached for a moving structure
  (the table depends on the extent), so a cache saves under 1% of the 1.28 ms call. Not built.
- **GPU-list threshold** (`meas.py`, `compute_gpunl` against `compute_cpunl`, 7 rounds of 40 calls, two alternating
  rounds of main and the branch, job 62877948 `raw/nl-crossover-*`, and job 62873207 `raw/nl-threshold-*`; ms per call,
  branch, GPU / host list):

  | Structure | Expected edges | fp32 | fp64 |
  |---|---|---|---|
  | Si 8 | ~360 | 1.010 / 0.826 (+22%) | 1.038 / 0.856 (+21%) |
  | Si 16 | ~720 | 1.027 / 0.893 (+15%) | 1.065 / 0.934 (+14%) |
  | Si 32 | ~1450 | 1.053 / 1.049 (+0.4%) | 1.115 / 1.110 (+0.5%) |
  | SrTiO3 20 | ~1500 | 1.104 / 1.073 (+2.9%) | |
  | Si 64 | ~2900 | 1.098 / 1.203 (-8.7%) | 1.229 / 1.263 (-2.7%) |
  | SrTiO3 40 | ~3000 | 1.147 / 1.194 (-3.9%) | 1.261 / 1.241 (+1.6%) |
  | SrTiO3 60 | ~4500 | 1.230 / 1.306 (-5.8%) | |
  | SrTiO3 90 | ~6800 | 1.352 / 1.539 (-12%) | 1.562 / 1.740 (-10%) |
  | Si 128 | ~5800 | 1.294 / 1.500 (-14%) | |
  | SrTiO3 135 | ~10000 | 1.475 / 1.858 (-21%) | 1.762 / 2.145 (-18%) |

  Main gives the same picture 1-2 points less in favour of the GPU list (Si 64 fp32 -6.3%, SrTiO3 40 -0.9%). Round 10
  of #104 had the lists cross near 7000 edges (SrTiO3 90, Si 155), so the 128-atom threshold now keeps cells of
  33-127 atoms on the slower list for MACE-OMAT-0 medium. A rule by expected edges (GPU list from 2500,
  `nl-edges.tried.patch`) was **tried and not kept**: in the merged gate (job 62879679) the bench's `cuda-e2e-64`
  (`compute()` with the small 16x0e+16x1o model on a 64-atom diamond-lattice cell, which the rule sends to the GPU
  list) went 0.923 -> 1.100 ms (+19%); the crossover depends on the model's cost, not on the edges alone, so the rule
  stays at 128 atoms. A threshold from the model's measured engine time would be the next step. Structures with a non-periodic axis (branch fp32): C60 1.252 / 1.017, clusters
  of 40 atoms 1.199 / 0.845, 90 atoms 1.313 / 1.149, 135 atoms 1.487 / 1.361, 200 atoms 1.600 / 1.633, 320 atoms
  1.889 / 2.285, a 90-atom slab 1.476 / 1.269, four 40-atom clusters 1.507 / 1.283: they cross near 200 atoms, so the
  rule by atoms (half of 128) stays, and `_CUDA_NL_MIN_ATOMS` is not lowered for them.
