# CPU settings measured on main 30d33575 (#318)

The measurements behind the advice in `docs/performance.md` ("Choosing settings for speed", "Running across two
sockets", "Order of the atoms in the input"), `docs/guide/lammps.md` and `docs/guide/dispersion.md`, repeated on the
present engine with the archived harness of the issue that first measured each one. Main at e8e33df8 has the same
CPU engine sources (`git diff 30d33575 e8e33df8 -- cpp/src/cpu cpp/src/common cpp/include python/turbomace bench` is
empty); the only later change to them, made after these runs, is the cost text of the exact-radial fallback notice
(`kExactCostCpu`, #372), which steers nothing.

Common to every job: BlueBEAR, one exclusive node with two Intel Xeon Platinum 8360Y (Ice Lake) sockets of 36 cores,
no SMT; the clean worktree of main 30d33575 (`scripts/mkwt.sh`, built by `setup_wt_thin.sbatch`), BEAR 2024a (GCC 13.3,
OpenBLAS 0.3.27, Python 3.12.3, PyTorch 2.7.1); MACE-OMAT-0 medium (`omat.tmace`) on rattled cubic SrTiO3 unless
stated; nodes bear-pg0203u27a and u28b excluded (they ran two-socket jobs about 30% slow on 15 Nov). Every job prints
the node's load average at its start (`scripts/common_icl.sh`); none showed other work on the node. Paths in the
files are replaced by `<project>`, `<worktree>`, `<bear-apps>`.

| Folder | What | Job | Harness (unchanged) | Tables |
|---|---|---|---|---|
| `small-systems/` | 3-200 atoms (SrTiO3 5-200, ZnO 4 and 32, H2O, C6H6), 1/2/4/8/16 threads, graph, `compute()` and ASE scope, 5 fresh processes (3 at 1-2 threads); `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT` at 4 and 16 threads, 3 rounds | 61846959 | `bench/baselines/cpu-small-systems-2026-11/small_bench.py` (#286), stages A and C | `small-tables.md` (`analyze.py` of that set) |
| `threads/` | 1-36 threads on one socket, 36 (spread), 48, 64, 72 threads over both sockets with membind 0 / interleave / local memory, `OMP_WAIT_POLICY=passive`; 1080, 10985, 98415 atoms; two rounds | 61846960 | `bench/baselines/cpu-thread-scaling-2026-11/scaling_case.py` (#285), parts A, B, D | `threads-tables.md` (`analyse.py` of that set) |
| `numa/` | one process over both sockets (72 and 64 threads) with local, interleaved and membind-0 memory, `TM_CONV_NUMA=0` against the default, two processes one per socket; 1080-98415 atoms, three interleaved rounds | 61846961 | `bench/baselines/cpu-numa-2026-11/numa_case.py` (#298) | `numa-tables.md` (`analyse_numa.py`) |
| `lammps/` | `pair_style turbomace` on the CPU (x86-64-v4 and portable library, BEAR LAMMPS 22Jul2025) against the bare engine, 1x16 / 2x8 / 4x4 / 8x2 ranks x threads on socket 0, 1080 and 10985 atoms, three interleaved rounds | 61846962 | `bench/baselines/cpu-lammps-2026-11/inputs` (#312: `in.tmpl`, `rankpin.sh`, `mkdata.py`) and `cpu_case_bench.py` | `lammps-tables.md` (`analyse_lmp_disp.py`) |
| `dispersion/` | host D3/D4 with and without ATM beside the MACE step, 40 / 320 / 2560 atoms, 1 and 16 threads, three rounds | 61846963 | `bench/dispersion_cpu.py` (#317) | raw rows only: the table `docs/_generated/cpu_dispersion.md` was measured again on current code, see `../icelake-cpu-dispersion-2026-11-24/` |
| `order/` | atoms in shuffled, block, natural and Morton order, 10985 and 98415 atoms, 1 and 16 threads, three rotated rounds | 61847093 | `scratch/2026-11/cpu-wave1/cpu-301-node-order/node_order_bench.py` and `analyse.py` (#301), copied here | `order-tables.md` |

The job scripts are in each folder; `scripts/` holds the shared prelude, the setup of the clean worktrees and the
`cpu_gate.slurm` wrapper used for the controlled sets (`icelake-cpu-controlled-2026-11-15/`).
`cpu_case_bench.py` and `node_order_bench.py` live in the project's scratch folder (`<project>/scratch/2026-11/...`).
