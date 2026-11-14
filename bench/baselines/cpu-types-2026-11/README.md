# CPU types other than Ice Lake (#315)

The CPU engine measured on every CPU type the BlueBEAR account `scanlodo-sse-workflows` can reach: Ice Lake
(the reference), Sapphire Rapids and Emerald Rapids. One exclusive node per type, one socket pinned, main c6f5b6b
built on that node type with its own software tree. Measurement only: no engine or selection change came out of it
(see "Decision").

## Which CPUs were measured

| Set | CPU | Partition, node | Timing job | Tests job |
|---|---|---|---|---|
| `icelake-8360y/` | Intel Xeon Platinum 8360Y (Ice Lake), 2 x 36 cores, 1.25 MB L2/core, 54 MB L3/socket | `icelake-shared`, bear-pg0207u04b | 61720039 | 61720434 |
| `sapphire-rapids-8480cl/` | Intel Xeon Platinum 8480CL (Sapphire Rapids), 2 x 56 cores, 2 MB L2/core, 105 MB L3/socket | `sapphire-shared`, bear-pg0202u25a | 61730658 | 61720432 |
| `emerald-rapids-8570/` | Intel Xeon Platinum 8570 (Emerald Rapids), 2 x 56 cores, 2 MB L2/core, 300 MB L3/socket | `emerald-shared`, bear-pg0201u19b | 61720038 | 61720433 |

Not measured (no such hardware is reachable from this account; nothing below is estimated):
- **AMD** (Zen 2, 3, 4 or 5). BlueBEAR's only AMD nodes (Genoa) are in `genoa-build` and the H100 partition
  `genoa-gpuh100_80-shared`/`genoa-all`; `sbatch --partition=genoa-all` and `genoa-build` are refused ("Invalid
  partition name specified") and `genoa-gpuh100_80-shared` is "not allowed for qos bbgpu" (test submissions,
  14 November). So `_isa.py`'s choice of `v4` on Zen 4 and of `v3` on Zen 2/3 is still unmeasured.
- **AVX2-only x86** (no AVX-512): every node type here has AVX-512, so the `v3` default on such a CPU (where
  OpenBLAS has no AVX-512 either) is still unmeasured; here `v3` was only timed by forcing it.
- **aarch64 servers** (Graviton, Ampere) and **Apple Silicon** CPUs: none available. The 16-byte vector width and
  `-mcpu` builds the issue asks for were therefore not tried.

How the reachable types were found (from inside jobs, never on the login node): `scontrol show partition` (job
61719346) lists `icelake-*`, `sapphire-*`, `emerald-*` and `genoa-*` partitions; `sacctmgr show assoc` shows the
account with QOS `bbdefault,bbgpu,bbondemand,bbportalgpu,bbshort` and no partition restriction; probe jobs on
`sapphire-shared` (61719455) and `emerald-shared` (61719559) with `--qos=bbdefault` ran, `sbatch --test-only
--exclusive` was accepted for both, and the Genoa submissions were refused as above. The `bbshort` QOS of
`short.sbatch` lands on Sapphire Rapids too, but bbdefault gives exclusive Sapphire and Emerald Rapids nodes with
the normal time limits, so no short-queue measurement was needed.

## Method

`scripts/cpu_matrix.sbatch <spr|emr|icl> time` on an exclusive node:
- **Software.** `scripts/env_node.sh` loads the node type's own BEAR 2024a tree: GCC 13.3.0, CMake 3.31.8,
  OpenBLAS 0.3.27, Python 3.12.3 (+ Python-bundle-PyPI, SciPy-bundle, sympy, networkx, PyYAML, matplotlib). The
  PyTorch module of `scripts/cluster/env.sh` exists only in the Ice Lake tree (EL8-ice), so it is loaded on no node
  type here; torch, mace-torch, ase and nanobind come from the shared pip environment `wt/.venv-deps-2026-11` after
  the tree in `PYTHONPATH`. The Emerald Rapids tree (`EL8-emr`) loads the same builds as Sapphire Rapids
  (`EBROOT*` under `EL8-spr`). Pitfall: with `sbatch --export=ALL` a job inherits the login node's
  `BB_APPS_BASE=EL8-ice` and silently loads the Ice Lake tree on any node, so the script takes its settings as
  arguments instead.
- **Builds.** CMake directly (not pip), CPU only, LAMMPS library off, into `build/cpu-<type>` of the worktree;
  the extensions are staged with a copy of `python/turbomace` per run. Two extra builds of `_core_v4` only, with
  `scripts/w512cc.sh` as compiler launcher: `w512` (`-mprefer-vector-width=512 -DTM_SIMD_BYTES=64`, i.e. 512-bit
  auto-vectorised loops and 64-byte explicit SIMD) and `s64` (64-byte explicit SIMD, auto-vectorisation still
  256-bit). `polar_gemm.cpp` keeps 32-byte vectors in both (it asserts 4 doubles per vector; polar models were not
  timed). `objdump` counts 3,269 zmm instructions in `_core_v4`, 64,562 in `w512` and 48,942 in `s64`.
- **Variants.** `v4`, `v3`, `base` (`TM_ISA`), `v4lin0` (`TM_ISA=v4 TM_LIN_KERNEL=0`), `v4chk` (`TM_ISA=v4` with
  the other symmetric-contraction chunk width: `TM_SYMCON_CHUNK=32` in fp64, 16 in fp32), `v4s64`, `v4w512`.
- **Timing.** MACE-OMAT-0 medium (`omat.tmace`) on rattled cubic SrTiO3, 40 / 320 / 1080 / 10985 atoms, graph mode
  (energy, forces, virial on a prebuilt graph; `cpu_case_bench.py` of the supervisor folder, repeats 50 / 20 / 10 /
  4), fp64 and fp32, 1 and 16 threads, `numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores
  OMP_PROC_BIND=close`, `OPENBLAS_NUM_THREADS=1`. Three rounds, a fresh process per variant, precision, thread
  count and round, the variant order rotated each round; the tables give the median of the three round medians.
- **Correctness.** Before timing, each variant's energy, forces and virial at 320 atoms against `v4`
  (`scripts/variant_dump.py`, `compare_dumps.py`): `v3` and `v4chk` are bit-identical to `v4` in both precisions;
  `v4lin0`, `v4s64`, `v4w512` and `base` differ at rounding level (fp64 forces at most 5e-13 eV/A; fp32 forces
  `v4w512` 5.5e-7, `v4lin0` 3.1e-6, `base` 3.4e-6 eV/A). Same numbers on all three CPU types.
- **Tests on each type** (`MODE=prep`, shared node, the same builds): `test_isa.py`, `test_cpu_linear_tasks.py`
  (native kernel test compiled for base/v3/v4) and `test_cpu_activations.py` under the default (`v4`), `test_cpu_activations.py`
  under `TM_ISA=v3` and `base`, `test_cpu_symcon.py`, `test_cpu_fp32.py`: 65 + 41 + 41 + 21 + 54 passed on each of
  the three types (`*/tests-log.txt`).

Files per set: `summary.md` (tables), `timing.jsonl` (every `RESULT` line, with its provenance), `timing-log.txt`
(the whole job log: node, CPU flags, governor, THP, loaded software, builds, the correctness comparison, every
round, the summary and per-op profiles of v4/v3/base/v4lin0 at 1080 atoms), `tests-log.txt`; `manifest.json` at
the top lists them.

## Results

Ratios are variant / `v4` time (above 1: slower); `*`: the round ranges do not overlap. Full tables, including
atom-steps/s and every size, in each `summary.md`.

**Sapphire Rapids 8480CL** (job 61730658), `v4` ms, then ratios:

| prec | atoms | thr | v4 ms | v3 | base | v4lin0 | v4chk | v4s64 | v4w512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp64 | 40 | 1 | 37.08 | 1.069* | 1.709* | 1.028* | 1.002 | 0.972* | 0.998 |
| fp64 | 40 | 16 | 3.17 | 1.034* | 1.688* | 1.104* | 0.995 | 0.963* | 0.968* |
| fp64 | 1080 | 1 | 1037.3 | 1.085* | 1.690* | 1.018* | 1.005 | 0.985* | 0.982* |
| fp64 | 1080 | 16 | 67.76 | 1.054* | 1.677* | 1.023* | 0.994 | 0.974* | 0.967* |
| fp64 | 10985 | 16 | 696.6 | 1.072* | 1.660* | 1.009* | 1.002 | 0.966* | 0.959* |
| fp32 | 40 | 1 | 20.35 | 1.058* | 1.633* | 1.030* | 1.032* | 1.232* | 1.345* |
| fp32 | 40 | 16 | 1.91 | 1.042* | 1.607* | 1.140* | 1.014 | 1.149* | 1.230* |
| fp32 | 1080 | 1 | 572.0 | 1.051* | 1.614* | 1.011* | 1.031* | 1.157* | 1.252* |
| fp32 | 1080 | 16 | 38.84 | 1.057* | 1.587* | 1.033* | 1.031* | 1.194* | 1.279* |
| fp32 | 10985 | 16 | 387.6 | 1.038* | 1.576* | 1.001 | 1.024* | 1.156* | 1.240* |

**Emerald Rapids 8570** (job 61720038), `v4` ms, then ratios:

| prec | atoms | thr | v4 ms | v3 | base | v4lin0 | v4chk | v4s64 | v4w512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp64 | 40 | 1 | 33.26 | 1.083* | 1.782* | 1.028* | 0.999 | 0.944* | 0.918* |
| fp64 | 40 | 16 | 2.81 | 1.061* | 1.749* | 1.105* | 0.999 | 0.940* | 0.938* |
| fp64 | 1080 | 1 | 953.8 | 1.093* | 1.716* | 1.014* | 1.002 | 0.963* | 0.944* |
| fp64 | 1080 | 16 | 60.39 | 1.095* | 1.757* | 1.028* | 1.000 | 0.937* | 0.928* |
| fp64 | 10985 | 16 | 626.2 | 1.091* | 1.706* | 1.011* | 0.999 | 0.939* | 0.933* |
| fp32 | 40 | 1 | 18.16 | 1.073* | 1.697* | 1.026* | 1.038* | 1.160* | 1.262* |
| fp32 | 40 | 16 | 1.75 | 1.049* | 1.597* | 1.093* | 1.019* | 1.124* | 1.218* |
| fp32 | 1080 | 1 | 522.8 | 1.078* | 1.648* | 1.008* | 1.023* | 1.137* | 1.230* |
| fp32 | 1080 | 16 | 34.66 | 1.077* | 1.654* | 1.032* | 1.031* | 1.137* | 1.228* |
| fp32 | 10985 | 16 | 343.8 | 1.083* | 1.635* | 1.016* | 1.027* | 1.136* | 1.223* |

**Ice Lake 8360Y on main c6f5b6b** (job 61720039, the reference row):

| prec | atoms | thr | v4 ms | v3 | base | v4lin0 | v4chk | v4s64 | v4w512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fp64 | 40 | 1 | 36.95 | 1.035* | 1.882* | 1.030* | 1.014* | 1.053* | 1.077* |
| fp64 | 40 | 16 | 3.37 | 0.939* | 1.842* | 1.148* | 1.028* | 0.944* | 0.969* |
| fp64 | 1080 | 1 | 1053.8 | 1.075* | 1.806* | 1.025* | 1.006 | 1.086* | 1.105* |
| fp64 | 1080 | 16 | 72.75 | 1.046* | 1.738* | 1.025* | 1.008 | 1.022* | 1.046* |
| fp64 | 10985 | 16 | 747.4 | 1.063* | 1.716* | 1.029* | 1.004 | 1.036* | 1.058* |
| fp32 | 40 | 1 | 21.42 | 1.010 | 1.799* | 1.029* | 1.026* | 1.313* | 1.430* |
| fp32 | 40 | 16 | 2.16 | 0.887* | 1.674* | 1.109* | 1.009* | 1.094* | 1.183* |
| fp32 | 320 | 16 | 13.09 | 0.970* | 1.688* | 1.041* | 1.029* | 1.193* | 1.299* |
| fp32 | 1080 | 1 | 588.8 | 1.065* | 1.723* | 1.015* | 1.028* | 1.341* | 1.459* |
| fp32 | 1080 | 16 | 41.14 | 1.024* | 1.698* | 1.040* | 1.039* | 1.249* | 1.367* |
| fp32 | 10985 | 16 | 413.1 | 1.055* | 1.671* | 1.030* | 1.028* | 1.265* | 1.382* |

**`v4` per call across the CPU types** (ms, 16 threads on one socket / 1 thread):

| prec | atoms | Ice Lake 8360Y | Sapphire Rapids 8480CL | Emerald Rapids 8570 |
|---|---:|---:|---:|---:|
| fp64 | 40 | 3.37 / 36.95 | 3.17 / 37.08 | 2.81 / 33.26 |
| fp64 | 320 | 22.24 / 304.1 | 20.62 / 304.6 | 18.65 / 282.6 |
| fp64 | 1080 | 72.75 / 1053.8 | 67.76 / 1037.3 | 60.39 / 953.8 |
| fp64 | 10985 | 747.4 / 11322 | 696.6 / 11341 | 626.2 / 10256 |
| fp32 | 40 | 2.16 / 21.42 | 1.91 / 20.35 | 1.75 / 18.16 |
| fp32 | 320 | 13.09 / 173.4 | 12.09 / 168.8 | 10.97 / 155.2 |
| fp32 | 1080 | 41.14 / 588.8 | 38.84 / 572.0 | 34.66 / 522.8 |
| fp32 | 10985 | 413.1 / 6305 | 387.6 / 6012 | 343.8 / 5445 |

**fp32 / fp64 time ratio** (`v4`): Ice Lake 0.553-0.641, Emerald Rapids 0.531-0.621, Sapphire Rapids 0.530-0.604; the ratio is highest
at 40 atoms on 16 threads and lowest at 10985 atoms (fp32 1.6-1.9x as fast as fp64).

## Findings

1. **The automatic choice (`v4` on all three types) is the fastest shipped module on Sapphire and Emerald Rapids**
   in every case: `v3` is 3-10% slower there (the per-op profiles put most of it in the linear layers, whose packed
   kernel uses 64-byte vectors in `v4`, and the symmetric contraction), `base` 1.6-1.8x slower. On Ice Lake `v4`
   is also the fastest except at 16 threads on small cells: `v3` is 6% faster at 40 atoms in fp64, 11% at 40 atoms
   and 3% at 320 atoms in fp32 (ranges apart), while `v4` wins by 1-8% everywhere else. The module is chosen per
   CPU, not per call size, so the default stays `v4` (open item in `TODO.md`).
2. **The packed linear kernel** (`TM_LIN_KERNEL`, on in `v4`) is faster than OpenBLAS on every type and case:
   switching it off costs 0.1-15% (most at 40 atoms on 16 threads). Default confirmed.
3. **Symmetric-contraction chunk width** (16 channels in fp64, 32 in fp32): the other width (bit-identical either
   way) is no faster anywhere: fp64 -0.6 to +0.5% on Sapphire and Emerald Rapids and +0.4 to +2.8% on Ice Lake, fp32 1-4% slower
   on every type. Default confirmed.
4. **512-bit vectors** (`v4` built with them; this needs a rebuild, there is no run-time switch): **fp64 is faster
   on Emerald Rapids by 4-8%** (`w512` 5.6-8.2%, `s64` 3.7-6.3%; ranges apart in every case) **and on Sapphire
   Rapids by 0-4%** (`w512` -4.1% to +0.2%, `s64` -3.7% to -0.2%; under 3% in most cases, within the noise at 40
   atoms on 1 thread and 320 atoms on 16), while **fp32 is 12-35% slower** on both. On Ice Lake both precisions are slower (fp64 +2 to +11%, fp32 +9 to
   +46%), except fp64 at 40 atoms on 16 threads (-3 to -6%). Results change at rounding level (fp64 forces 4e-16
   eV/A, fp32 up to 5.5e-7 eV/A).
5. **Ice Lake on this main** (the docs' Ice Lake numbers are from older mains): `v4` at 320 atoms on 16 threads
   is 22.2 ms in fp64 and 13.1 ms in fp32 (the #283 baseline on 43d2fdf had 28.3 and 16.5 ms); `base` is now
   1.67-1.88x slower than `v4`, not the 1.13-1.35x of `v3` quoted in #315 (the `v3`/`v4` modules gained the
   explicit-SIMD kernels of waves 1 and 2). This job's builds are CMake builds with the module set of
   `env_node.sh`, not the pip builds of `timing.sbatch`; the compiler and flags are the same.

## Decision

No change to `_isa.py` or to the vector width:
- the automatic choice is already the fastest shipped module on the two new types;
- 512-bit vectors would pay only in fp64 and clearly only on Emerald Rapids (4-8%; Sapphire Rapids 0-4%), and
  cost 12-35% in fp32 there and up to 11% in fp64 on Ice Lake. A whole `v4` module with 512-bit vectors cannot be the default anywhere. Taking
  the fp64 gain needs either a fourth module chosen for the fp64 engine only on such CPUs (the fp64 engine class
  would have to come from another module than `_isa.cpu`, and `bench.suite` provenance would record two
  modules), or fp64 and fp32 translation units with different `TM_SIMD_BYTES` in one module, which first needs the
  shared inline SIMD helpers keyed on the width (an ODR hazard otherwise). Both are recorded as an open item in
  `TODO.md` for a decision; the launcher in `scripts/w512cc.sh` reproduces the builds.

## Reproduce

```
S=<this folder>/scripts   # copy to a folder on RDS; adjust P, W and S at the top of cpu_matrix.sbatch
sbatch --partition=sapphire-shared --exclusive --cpus-per-task=112 --mem=100G cpu_matrix.sbatch spr time
sbatch --partition=emerald-shared  --exclusive --cpus-per-task=112 --mem=100G cpu_matrix.sbatch emr time
sbatch --partition=icelake-shared  --exclusive --cpus-per-task=72  --mem=100G cpu_matrix.sbatch icl time
sbatch --partition=<p> --cpus-per-task=16 --mem=40G cpu_matrix.sbatch <type> prep   # builds, correctness, tests
```
`summarize.py <run>/timing.jsonl <title>` writes the `summary.md` tables. The time-mode jobs 61720038 and
61720039 stayed in state RUNNING for hours after printing `DONE` and were cancelled by hand (their results were
complete); the script now closes its output and exits explicitly.
