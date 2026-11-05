# Accuracy against mace-torch

`tests/test_parity_mace_torch.py` evaluates the same structures with mace-torch (float64, the reference) and with
TurboMACE on every execution path: precision, radial mode, each CUDA engine switch, domain decomposition and the
LAMMPS pair style. It checks energy per atom, forces, stress and, where the path returns them, per-atom energies.
Paths that only rearrange the same arithmetic are also compared with the engine's default path, because the
spline error that both share would otherwise hide a path error. This page lists the measured errors, the
tolerance each test uses and where each error comes from.

## Running it

```bash
# GPU node; optional inputs are skipped when unset
export TM_MACE_OFF_DIR=/path/to/dir/with/MACE-OFF23_{small,medium}.model
export TM_OMAT_MODEL=/path/to/mace-omat-0-medium.model
export TM_LAMMPS_PLUGIN=$PWD/build/lammps/turbomaceplugin.so
export TM_LAMMPS_RUN="$PWD/scripts/cluster/lammps_env.sh mpirun --oversubscribe -np {n} lmp"
python -m pytest -q -W ignore tests/test_parity_mace_torch.py            # about 13 min on one A100
python -m pytest -q -W ignore tests/test_parity_mace_torch.py -m "not cuda"  # CPU rows only
```

The tests are marked `cuda`. The CPU-engine rows are unmarked, and the real-checkpoint rows are also marked `slow`.
Every comparison appends a JSON line to `build/parity/errors.jsonl` (`TM_PARITY_LOG` overrides the path).
`TM_PARITY_MEASURE=1` records without asserting, which is how the numbers below were taken. After an engine
change, re-measure and update this page and the `TOL` table in the test file together.

The decomposition tests need only one GPU. `turbomace.domain` runs with one NCCL rank, or with two gloo ranks
on the same device, and `turbomace.dd` runs 2 and 8 gloo ranks on one device. The LAMMPS tests oversubscribe
one GPU with one or two MPI ranks.

## How errors are measured

- **E**: max over systems of |ΔE| / atoms (eV/atom). **F**: max |ΔF| (eV/Å). **S**: max |Δσ| over fully periodic
  systems (eV/Å³). **NE**: max |Δ per-atom energy| (eV).
- **Synthetic models** (`tests/helpers.make_model`, H/C/O, randomised weights; `residual`, `three_layers`,
  `agnesi_zbl` with ZBL pair repulsion, `att` with attention blocks). These are checked on
  error / max(1, largest reference magnitude). That is absolute for outputs of order one and relative for large
  outputs, as `tests/model_cases.check` does. The randomised `att` model has energies of order 1e5 eV/atom and
  forces of order 1e4 eV/Å, so its absolute errors look large while its relative errors are at rounding level.
  It has its own tolerance where its cancellations amplify float rounding.
- **Real checkpoints** are checked on absolute errors.
- **Path** columns give the largest relative difference from the same engine's default path (each quantity
  divided by its largest magnitude). "identical" means equal bits.
- Structures:
  - Small batch (`sample_structures`): a rattled, strained 16-atom periodic cell, a 2-atom triclinic cell shorter
    than the cutoff (periodic self-images) and a 4-atom molecule with an isolated atom (non-periodic).
  - Large batch (134 atoms): the 16-atom cell ×(2,2,2) plus the other two systems.
  - Decomposition and LAMMPS: a rattled 432-atom and a 216-atom periodic H/C/O cell.
- The engine-path and decomposition tests run fp64 with `spline_tol=1e-10`, so the remaining spline error
  (about 2e-10 eV/Å) is far below what a path bug would cause. fp32 runs at the default `1e-7`.

Measured on an A100-SXM4-80GB (CUDA 12.6, torch 2.7.1, mace-torch 0.3.16) on 2 November 2026.

## Precision and radial evaluation (synthetic models)

| Path | Precision | E (eV/atom) | F (eV/Å) | S (eV/Å³) | NE (eV) | Tolerance E / F / S / NE | Where the error comes from |
|---|---|---|---|---|---|---|---|
| CPU, `radial="exact"` | fp64 | 5.5e-15 | 9.2e-15 | 5.2e-15 | 1.1e-14 | 1e-13 all | Same arithmetic as mace-torch; only summation order differs (about 1e-15 relative). |
| CPU, splines `spline_tol=1e-7` (default) | fp64 | 1.1e-10 | 1.9e-7 | 2.2e-8 | 5.7e-10 | 5e-10 / 6e-7 / 1e-7 / 5e-9 | Cubic Hermite interpolation of the radial basis × MLP, accurate to about 1e-7 of each column's maximum. Forces carry the derivative error, which is larger than the value error. |
| CUDA, splines `1e-7` (default) | fp64 | 1.5e-10 | 2.1e-7 | 2.2e-8 | 1.1e-9 | 5e-10 / 6e-7 / 1e-7 / 5e-9 | As CPU (same tables). |
| CPU, splines `1e-10` | fp64 | 1.1e-13 | 1.3e-10 | 1.8e-11 | 1.3e-13 | 5e-13 / 1e-9 / 1e-10 / 5e-13 | The interpolation error falls with the tolerance: about 1e-10 relative in the forces. |
| CUDA, splines `1e-10` | fp64 | 1.1e-13 | 1.3e-10 | 1.9e-11 | 1.2e-13 | 5e-13 / 1e-9 / 1e-10 / 5e-13 | As CPU. |
| the same (`1e-7` and `1e-10`), `att` model | fp64 | 5.3e-9 / 6.1e-14 | 3.1e-7 / 1.5e-10 | 3.6e-7 / 3.1e-10 | 7.0e-9 / 3.7e-13 | 2e-8 / 1e-6 / 1.2e-6 / 2.5e-8; 5e-13 / 1e-9 / 1e-9 / 1.5e-12 | Relative errors. Since #23 the first attention block's radial MLP (a function of r and the two species there) is an element-pair spline like any radial; the model's cancellations amplify the spline error. `radial="exact"` stays at rounding level; `TM_ATT_PAIR=0` at export keeps the per-edge MLP. |
| CPU exact / CPU and CUDA splines `1e-7` | fp32 | 3.2e-7 | 1.8e-6 | 3.3e-7 | 8.4e-7 | 1e-6 / 5e-6 / 1e-6 / 3e-6 | float32 features (ε = 6e-8) through about 10 layers of GEMMs, tensor products and sums: 1e-7 to 1e-6 relative. The spline error (1e-7) is below that. Energies are assembled in double. |
| the same, `att` model | fp32 | 3.1e-6 | 1.8e-6 | 3.2e-6 | 5.8e-6 | 1e-5 / 5e-6 / 1e-5 / 2e-5 | Relative errors. Randomised attention weights give outputs of about 1e5 eV with cancellation, which amplifies float rounding. |
| CUDA, `engine.tf32 = True` | fp32 | 1.1e-4 | 6.5e-4 | 2.5e-5 | 5.2e-4 | 5e-4 / 2e-3 / 1e-4 / 2e-3 | TF32 tensor-core GEMMs round their inputs to a 10-bit mantissa (ε = 4.9e-4); the error is about 1e-3 relative. |
| the same, `att` model | fp32 | 2.8e-2 | 9.6e-3 | 3.4e-3 | 2.1e-2 | 1e-1 / 3e-2 / 1e-2 / 1e-1 | Relative errors. TF32 rounding amplified by the same cancellation as the fp32 row (about 60 ε). |
| `engine.tf32 = True` | fp64 | identical | identical | identical | identical | equal bits | TF32 applies only to float32 GEMMs. |

Notes:

- The `att` model has no radial operation, so it has no spline tables (`spline_error == 0`). Its fp64 errors are
  2.6e-14 relative at every `spline_tol`.
- `agnesi_zbl` has ZBL forces of order 1e3 eV/Å at short range (the triclinic cell). Its absolute spline force error
  at `1e-7` is 1.2e-4 eV/Å, which is 1e-7 relative.
- The exact-versus-spline comparison above is CPU only; the CUDA exact radial mode (#23) is checked against the CPU
  exact engine and mace-torch in `tests/test_cuda_exact_radial.py`.

## CUDA engine execution paths (synthetic models, large batch)

Against mace-torch every path below gives the same error as the default path to the digits shown:

- fp64 (`spline_tol=1e-10`): F 2.2e-10, S 1.9e-11, E 1.2e-13, NE 1.4e-13.
- fp32: as the fp32 rows above.

The table compares each path with the engine's default (untiled, stored edges, host graph build, JIT kernels,
planned arena) path. Tolerances: fp64 5e-15 relative (`att` 3e-14), fp32 2e-6 relative (`att` 2e-5, `agnesi_zbl` 5e-6), or equal bits where the
arithmetic is the same. Models: `residual`, `three_layers`, `agnesi_zbl` and `att` for tiling; the subsets named
in the test for the others.

| Path | fp64 vs default | fp32 vs default | Where the difference comes from |
|---|---|---|---|
| Receiver tiling: `tile_rows` 7 and 40 × `checkpointing` × `keep_tiles` 0/1 × `tile_geometry` 0/1 | F 1.2e-15, S 1.1e-15, E/NE ≤ 1e-16 | F 5.2e-7, S 4.7e-7, E 2.8e-9, NE 6.7e-8 | Per-receiver arithmetic is unchanged. The conv sender pass adds dE/dH per tile, and forces and virials are accumulated per tile, so the summation order changes (rounding only). Keep vs replay, and geometry per tile vs graph-sized, are bit-identical at a fixed tile size (`tests/test_cuda_tiling.py`). |
| `checkpointing = True`, untiled | identical | identical | The replayed ops are pure, so the replay recomputes the same bits. |
| `lazy_tile_lists`, `keep_narrow`, `recompute_inputs`, `node_virial` (tiled, all 16 combinations) | F 9.0e-16, S 7.7e-16, E/NE identical | F 1.9e-7, S 4.7e-7, E 2.8e-9 | Differences come from tiling against untiled. The switches are bit-identical to each other except `node_virial`: per-system virial sums per tile change the stress at rounding level. |
| `sender_chunk_rows` 7 and 64 (untiled) | F 5.7e-16, S 5.5e-16, E/NE identical | F 2.8e-7, S 4.5e-7, E/NE identical | Only the backward conv sender pass is summed per receiver block. Energies are untouched. |
| `regen_edges = 1` (tiled, 762 atoms, GPU neighbour list) | identical to stored edges | identical | Edges are rebuilt per tile in the stored order with the neighbour search's own rounding. |
| Batched (3 systems) vs one system per call | 4.1e-16 | NE 1.6e-7 (`att` 5.2e-6) | Another graph size changes GEMM blocking and reduction order. Systems do not interact. |
| `TM_DEVICE_GRAPH_EDGES=1` (graph built on the GPU) | identical | identical | CUB stable sorts give the host build's order. |
| `TM_GRAPH=0` / `TM_GRAPH=1` (CUDA graph replay off/on) | identical | identical | The same kernels, launched differently. |
| `TM_PLAN=0` (each value in its own buffer) | identical | identical | Only buffer placement changes. |
| `TM_JIT=0` (generic kernels instead of NVRTC-specialised) | F 8.3e-16, NE 4.6e-16 (`att`: F 3.4e-15, NE 7.8e-15) | F 1.3e-7, NE 3.2e-7 | The generic kernels sum the tensor-product paths in another order. Since #23 the attention conv (materialised weights) is specialised too, so `att` now differs at this level as well. |

An fp32 path and the default path each carry their own float32 rounding error, so the gap between them can reach
the sum of the two errors. How close it gets depends on the GPU. cuBLAS chooses GEMM kernels by matrix shape and
device: on an RTX 4080 SUPER the untiled graph runs split-K `sgemm` kernels and tiles of 16 rows or fewer run
small-N `gemmSN` kernels, which sum in a different order. The split-K factor also depends on the SM count. On that
GPU (CUDA 12.6 and 13.3 give identical bits), `agnesi_zbl` forces differ from fp64 by 1.4e-6 untiled and
0.9-1.2e-6 tiled over `tile_rows` 3 to 96, so no tile size is less accurate than the untiled path. The two errors
add up to a tiled-versus-default gap of 1.7-2.3e-6 for tiles of up to 16 rows and 0.6-1.1e-6 above that. Hence the
5e-6 override, which equals the fp32 force tolerance against mace-torch. On the same GPU the other models stay
below 3.1e-7 (`att` 7.4e-7).

## Domain decomposition and LAMMPS (synthetic `residual` model, against mace-torch on the whole system)

| Path | Precision | E (eV/atom) | F (eV/Å) | S (eV/Å³) | Tolerance | Where the error comes from |
|---|---|---|---|---|---|---|
| `turbomace.domain` 1 rank (NCCL) and 2 slabs (gloo), `tile_rows` 0 and 32 | fp64 (`1e-10` tables) | 3.6e-15 | 4.0e-10 (2e-10 rel) | 1.2e-12 | as `cuda/fp64/spline1e-10` | Spline error only. Halo exchange, owned/ghost row ordering and ghost-row skipping in tiled layers (`set_owned_rows`) add nothing above rounding. |
| `turbomace.dd` 2 ranks (1×1×2) and 8 ranks (2×1×4), `tile_rows` 0 and 32 | fp64 | 3.6e-15 | 4.0e-10 | 1.2e-12 | as above | As above. Per-rank owned forces gathered by id; energy and virial summed over ranks. |
| `turbomace.domain` / `turbomace.dd`, same layouts | fp32 | 4.8e-8 | 7.3e-7 | 7.2e-9 | as `cuda/fp32/spline1e-7` | float32 rounding; summation order differs per rank layout. |
| LAMMPS `pair_style turbomace`, 1 and 2 MPI ranks | fp64 (default `1e-7` tables) | 1.2e-10 | 3.3e-7 | 3.6e-9 | as `cuda/fp64/spline1e-7` | Spline error. The thermo output prints 15 significant digits, enough for these values. |
| LAMMPS `pair_style turbomace`, 1 and 2 MPI ranks | fp32 | 4.1e-8 | 6.0e-7 | 4.6e-9 | as `cuda/fp32/spline1e-7` | float32 rounding. |

## Real checkpoints (absolute errors)

Each model gets one batched call:

- **MACE-OFF23 small and medium:** a 192-atom water box, periodic organics with H C N O S F P Cl, and the same
  molecules as a non-periodic cluster.
- **MACE-OMAT-0 medium:** SrTiO3 3×3×3 (135 atoms, rattled and strained), rutile TiO2 (72 atoms) and a
  non-periodic 40-atom SrTiO3 cluster.

| Model | Path | E (eV/atom) | F (eV/Å) | S (eV/Å³) | NE (eV) | Where the error comes from |
|---|---|---|---|---|---|---|
| OFF23 small | fp64 CPU = CUDA = CUDA tiled (64 rows, checkpointing, replay) | 1.7e-11 | 2.6e-7 | 1.2e-9 | 8.0e-10 | Spline tables (`spline_tol=1e-7`). |
| OFF23 medium | fp64, same three paths | 4.4e-12 | 1.8e-7 | 5.4e-10 | 4.4e-10 | Spline tables. |
| OMAT-0 medium | fp64, same three paths | 9.2e-11 | 1.7e-7 | 1.8e-9 | 5.5e-10 | Spline tables. |
| OFF23 small | fp32 CUDA, untiled and tiled | 4.8e-8 | 2.1e-6 | 2.4e-9 | 1.9e-6 | float32 rounding. |
| OFF23 medium | fp32 CUDA, untiled and tiled | 8.7e-8 | 1.7e-6 | 2.2e-9 | 1.2e-6 | float32 rounding. |
| OMAT-0 medium | fp32 CUDA, untiled and tiled | 1.1e-7 | 2.8e-6 | 1.0e-8 | 1.8e-6 | float32 rounding. |
| OFF23 small | fp32 + TF32 | 8.0e-5 | 3.2e-3 | 2.3e-6 | 1.6e-3 | TF32 GEMM inputs (10-bit mantissa). |
| OFF23 medium | fp32 + TF32 | 6.9e-5 | 2.4e-3 | 3.3e-6 | 9.2e-4 | TF32. |
| OMAT-0 medium | fp32 + TF32 | 4.6e-4 | 3.3e-3 | 3.6e-5 | 2.1e-3 | TF32. |

Tolerances, the same for the three models:

| Precision | E (eV/atom) | F (eV/Å) | S (eV/Å³) | NE (eV) |
|---|---|---|---|---|
| fp64 | 5e-10 | 1e-6 | 1e-8 | 5e-9 |
| fp32 | 5e-7 | 1e-5 | 5e-8 | 1e-5 |
| fp32 + TF32 | 2e-3 | 1e-2 | 2e-4 | 1e-2 |

The real-model test fails if the CPU silently falls back to the exact radial MLP, which would hide the spline
error. MACE-OMAT-0's radials depend on the element pair, so its tables grow with the square of the element count.
A nine-element batch needs 7.8 GB of fp64 tables. That exceeds the 4 GiB CUDA cap, so CUDA raises an error, and
it exceeds 2 GiB on the CPU, so the CPU falls back to the exact radial MLP with a warning. The test therefore uses
three elements.

## Not covered

- **Exact radial evaluation on Metal.** It does not exist; Metal requires splines (CUDA has it since #23).
- **Metal.** No device on the cluster.
- **NCCL with two GPUs.** The decomposition tests use one GPU (NCCL with one rank, gloo with 2 or 8 ranks).
  `tests/test_domain.py` and `tests/test_dd.py` cover two devices against a single-GPU evaluation.
- **`MultiGPU`, the ASE calculator and torch-sim.** These front ends call the paths above and are not repeated
  here.
- **`regen_edges` on other models.** It is checked on the `residual` model only.
