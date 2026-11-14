# LAMMPS CPU pair style against the bare engine (#312)

`pair_style turbomace ... device cpu` (the plain plugin, `lammps/pair_turbomace.cpp`, and the CPU glue
`cpp/bindings/lammps_cpu.cpp`) against the bare CPU engine, on one exclusive Ice Lake node of BlueBEAR (Xeon
Platinum 8360Y, 2 x 36 cores, `icelake-shared`), all runs on socket 0. MACE-OMAT-0 medium (`omat.tmace`),
SrTiO3 from `cpu_case_bench.srtio3` (5 n^3 atoms, a = 3.905 A, rattled 0.02 A, seed 1): 1080 and 10985 atoms,
fp32 and fp64, energy + forces + virial.

- Job 61719924 (node bear-pg0203u12b, 14 Nov 2026), main c6f5b6b plus this branch's glue experiment. Libraries
  and plugins from job 61719920 (`inputs/build_lmp.sbatch`), under `cache/cpu-312-lammps/` on the project
  folder (25 MB in all).
- LAMMPS: the BEAR Apps build `LAMMPS/22Jul2025-foss-2024a-kokkos` (22 Jul 2025, used without `-k on`), OpenMPI
  5.0.3, GCC 13.3.0, plugin headers from `wt/lammps_src` (22 Jul 2025).
- LAMMPS input `inputs/in.tmpl`: `neighbor 0.5 bin`, `neigh_modify every 1 delay 0 check yes`, NVE at 300 K,
  1 fs; a warm-up `run` (5 steps at 1080 atoms, 2 at 10985) then the timed `run` (40 and 10 steps): its `Loop
  time` gives ms per step. One neighbour-list rebuild in the 1080-atom runs, none in the 10985-atom runs.
- Ranks x threads = 16 (1x16, 2x8, 4x4, 8x2): every rank pinned to its own cores of socket 0 with `numactl
  --physcpubind` (`inputs/rankpin.sh`), `OMP_PLACES=cores OMP_PROC_BIND=close`, `OPENBLAS_NUM_THREADS=1`,
  `mpirun --bind-to none` inside the job's allocation.
- Bare engine: `scratch/2026-11/supervisor/cpu_case_bench.py` on 16 pinned cores, `--mode graph` (cached
  graph at the model cutoff, the engine call only) and `--mode compute` (`model.compute`, neighbour list every
  call). `TM_ISA` default (`v4` on this CPU).
- Libraries: `v4` = `libturbomace_lammps.so` built with `-DTURBOMACE_LAMMPS_MARCH=x86-64-v4` (the same flags as
  the Python `_core_v4` module), `portable` = the default build (no `-march`, as `pip install` makes it).
- Three interleaved rounds (bare, then each layout for the main-branch and the experimental glue, then the
  portable libraries); each number below is the median of the three rounds.

## 1. LAMMPS against the bare engine, 16 cores (atom-steps/s)

Main's glue (`base-v4`), ratio to the bare engine's cached-graph call in brackets.

| Precision | Atoms | Bare, graph | Bare, compute | LAMMPS 1x16 | 2x8 | 4x4 | 8x2 | LAMMPS 1x16, portable library |
|---|---|---|---|---|---|---|---|---|
| fp32 | 1080 | 26,123 | 25,336 | 15,493 (0.59) | 15,631 (0.60) | 15,210 (0.58) | 13,947 (0.53) | 11,372 (0.44) |
| fp32 | 10985 | 26,499 | 26,029 | 19,641 (0.74) | 19,609 (0.74) | 19,404 (0.73) | 18,625 (0.70) | 13,365 (0.50) |
| fp64 | 1080 | 14,866 | 14,658 | 9,465 (0.64) | 9,104 (0.61) | 8,497 (0.57) | 7,420 (0.50) | 6,492 (0.44) |
| fp64 | 10985 | 14,686 | 14,519 | 11,234 (0.76) | 11,019 (0.75) | 10,601 (0.72) | 9,758 (0.66) | 7,343 (0.50) |

ms per step (medians; round ranges in `logs/timing_lmp-61719924.txt`, all within 1.5%): fp32 1080: bare 41.34,
LAMMPS 69.71 / 69.09 / 71.01 / 77.44, portable 94.97; fp32 10985: bare 414.55, LAMMPS 559.28 / 560.19 / 566.12 /
589.79, portable 821.91; fp64 1080: bare 72.65, LAMMPS 114.10 / 118.63 / 127.10 / 145.56, portable 166.36; fp64
10985: bare 748.00, LAMMPS 977.88 / 996.92 / 1036.21 / 1125.70, portable 1495.94.

- At one rank LAMMPS reaches 59-64% of the bare engine at 1080 atoms and 74-76% at 10985 atoms.
- Process scaling at a fixed 16 cores: 2x8 is level with 1x16 (fp32 within 1%, fp64 2-4% slower), 4x4 costs
  1-10%, 8x2 5-22% (more ghosts per owned atom; see section 3).
- The default (portable) library is 36-53% slower than the `x86-64-v4` one, while the Python package picks its
  `v4` module by itself. Build the library with `-Ccmake.define.TURBOMACE_LAMMPS_MARCH=x86-64-v4` (or `native`)
  for CPU runs.

## 2. 36 cores (socket 0), 10985 atoms

One round, the experimental glue (`cand-v4`; section 4: within noise of main's).

| Precision | Bare, graph (36 threads) | 1x36 | 2x18 | 4x9 | 6x6 | 9x4 |
|---|---|---|---|---|---|---|
| fp32 | 45,992 | 31,974 (0.70) | 32,360 (0.70) | 32,445 (0.71) | 31,051 (0.68) | 29,895 (0.65) |
| fp64 | 23,499 | 17,525 (0.75) | 17,347 (0.74) | 16,798 (0.71) | 15,824 (0.67) | 14,866 (0.63) |

## 3. Where the gap goes (one rank, 16 threads; before the follow-up of section 5)

Two measurements: the engine's own time record inside LAMMPS (`TM_LAMMPS_PROFILE=1`, added by #312; `PROF`
lines of the job log, rank 0, every call after the first) and a replay of the LAMMPS graph on the bare engine in
Python (`inputs/breakdown.py`, `BREAK` lines: A = periodic graph at the cutoff, B = periodic graph at cutoff +
0.5 A skin, C = B with the periodic images as explicit ghost rows and the halo of image peers, as the glue
builds it; also with `TM_CONV_FUSE=0`).

At one rank every periodic image within cutoff + skin is a ghost row: 1080 atoms carry 3,349 ghosts (4,429
rows), 10985 atoms 11,896 (22,881 rows). Edges: 107,128 and 1,108,390 (the bare engine at the cutoff: 79,920 and
812,890).

| ms per call | fp32 1080 | fp32 10985 | fp64 1080 | fp64 10985 |
|---|---|---|---|---|
| Bare engine (A, profiled total) | 41.4 | 416.2 | 72.6 | 749.5 |
| Engine inside LAMMPS (profiled total) | 68.3 | 555.3 | 113.7 | 973.7 |
| Gap | 26.9 | 139.1 | 41.1 | 224.2 |
| Unfused conv (A with `TM_CONV_FUSE=0` minus A) | 4.6 (17%) | 42.6 (31%) | 7.5 (18%) | 70.0 (31%) |
| Rest of the conv: ghost senders, skin pairs | 4.9 (18%) | 26.6 (19%) | 8.7 (21%) | 45.0 (20%) |
| Halo exchange (engine stage `halo`) | 12.6 (47%) | 45.3 (33%) | 15.3 (37%) | 58.2 (26%) |
| Gradient zeroing (stage `zero_grad`) | 3.6 (13%) | 20.8 (15%) | 8.0 (19%) | 43.2 (19%) |
| Other ops on ghost rows (first layer) | 1.2 (4%) | 2.0 (1%) | 1.6 (4%) | 5.5 (2%) |
| Graph rebuilds | < 0.1% | 0 | < 0.1% | 0 |
| Glue outside the engine call | 0.02 | 0.02 | 0.02 | 0.02 |

- **Halo exchange** is the largest share at 1080 atoms. At one rank it moves no MPI data: it is the engine's
  pack, the glue's `memcpy` and the unpack, and the reverse pass (gradients back to the owners, `Engine::
  halo_exchange` in `engine.cpp`) packs, zeroes and adds its rows in serial loops with a per-element block
  search. On several ranks the stage also holds the MPI waits (load imbalance).
- **Unfused conv**: with ghost senders the conv's fused sender pass is off for the whole graph. Its share
  is what the bare engine loses with `TM_CONV_FUSE=0` (replay C is unchanged by it: already unfused). #293 is
  making the fusion survive on halos.
- **Gradient zeroing**: with a halo the planner turns first-writer overwrite off (`plan()`, "never with a halo"),
  so every gradient is zeroed, over 2-4x the rows.
- **Graph rebuilds** cost 0.2-0.6 ms (1080 atoms) and 2-5 ms (10985 atoms) per rebuild in the glue and the
  engine; at 300 K with a 0.5 A skin LAMMPS rebuilt once in 45 steps (1080) and not at all in 12 steps
  (10985). LAMMPS's own `Neigh` and `Comm` times are under 0.1% of the loop.
- **Skin pairs** alone (B against A) cost 0.7-1.1%: the CPU conv is cheap on edges past the cutoff.
- The replay C puts the ghost shell at the senders only (2,190 and 8,800 ghosts), so it shows the same parts
  (halo 7.7-41 ms, zero_grad 2.6-38 ms per call) at smaller sizes than LAMMPS does; the table uses the in-LAMMPS
  record and the replay only for the unfused share.

## 4. The glue change of the issue: not measurable, reverted

The issue asked to remove the zero shift array of 3E doubles the engine reads every step and the per-step
copy of the per-atom energies. Tried (patch `inputs/glue-owned-graph-312.patch`): the engine-owned graph
(`prepare_graph` with zero image indices at each rebuild, then `compute` without edge arrays and a zero cell),
and per-atom energies only on steps that tally energy (the pair style passing NULL, C table v6). Bit-identical
to main's glue (energies, per-atom energy sums, virial and forces at `%.17g` over 40 NVE steps with rebuilds,
fp64 and fp32, 1 and 2 ranks; job 61719920).

| ms per step, 1x16 | main's glue | owned graph | change |
|---|---|---|---|
| fp32 1080 | 69.71 (69.07-70.07) | 68.53 (68.53-68.80) | -1.7% |
| fp32 10985 | 559.28 (558.96-560.39) | 556.85 (556.72-558.24) | -0.4% |
| fp64 1080 | 114.10 (113.63-114.21) | 115.18 (114.78-115.19) | +0.9% |
| fp64 10985 | 977.88 (976.25-978.50) | 973.60 (973.23-976.49) | -0.4% |

On 2-8 ranks the changes are -0.6 to +0.1%. The engine's own record inside LAMMPS, the same library with the old
path (`TM_LAMMPS_GLUE=0` in the patch), was 0.1-1.1% lower with the old glue. The signs disagree and the size is
at the noise of the rounds, as expected from what the change saves (24 bytes per edge read once per step, and
copying nlocal doubles): no measurable gain. Since it also needed a C table version bump and a new contract
(NULL energies), it is not a clear simplification, so it was reverted. Kept from #312: the `TM_LAMMPS_PROFILE`
diagnostic (results unchanged at `%.17g` with it on and off, 1 and 2 ranks, fp64 and fp32: `tests/interfaces/test_lammps.py::test_lammps_cpu_profile_bit_identical`, job 61731529).

## 5. Follow-up: parallel halo exchange and overwrite under a halo (kept)

The two largest parts of the gap that are not the conv (section 3), removed in this issue at the maintainer's
request. Job 61739218 (node bear-pg0203u03b), the same node type, inputs and pinning as above (`inputs/
timing_halo.sbatch`), the candidate `x86-64-v4` library; three interleaved rounds of four settings per case:
off (`TM_HALO_PAR=0 TM_HALO_OVW=0`, main's code), `par` (`TM_HALO_OVW=0`), `ovw` (`TM_HALO_PAR=0`), both (the
defaults).

- **`TM_HALO_PAR`** (`Engine::halo_exchange` in `cpp/src/common/engine.cpp`, and the glue's image copy): the
  forward pack and unpack were already parallel; now the reverse pass is too. The ghost rows are packed in
  parallel (reads), zeroed once per distinct ghost row (`Halo::recv_uniq`), and the returned rows are added per
  distinct owned row (`own_row`/`own_ptr`/`own_k`, built once per graph in `halo_map` by a counting sort that
  keeps the slot order), so every owned row receives its additions in the serial loop's peer order at any
  thread count. Element addresses come from a per-chunk column table instead of a block search per element. The
  glue copies image rows in blocks of 64 rows over the threads.
- **`TM_HALO_OVW`** (`Engine::plan`): why overwrite was off with a halo. When the ghosts are skipped after the
  first conv, a row-local first writer there (linear, symcon, act, ...) writes the owned rows only, and with
  overwrite the gradient is not zeroed, so its ghost rows keep whatever the arena held (#297: the arena is not
  zero-filled). Those rows are read in two places: by the halo's reverse pass, for exchanged values (the conv
  and edge_mlp sender inputs of the layers after the first, `halo_values`), and by the producer's backward when
  it runs on every row (any op before the first conv, `first_conv_` of #307). So overwrite is now kept for a
  gradient exactly when (a) its first writer writes every row (an op before the first conv, or a conv, whose
  sender pass writes rows 0..N-1), or (b) the value is not exchanged and its producer is a row-local op at or
  after the first conv, or a conv (whose receivers are owned rows only, the halo contract), so nobody reads the
  ghost rows. Edge values have no ghost rows. Everything else is zeroed as before. Without skipped ghosts
  (`TM_SKIP_GHOSTS=0`) every op writes and reads all rows, as without a halo. The plan is also keyed on
  `owned_rows` now.

**Byte identity.** `tests/backends/cpu/test_cpu_halo.py::test_cpu_halo_switches_byte_identical` (4 models x fp64/fp32,
each run after a larger periodic call has left the arena stale, so a ghost row that is neither written nor zeroed
would show): the SHA-256 of energy, forces, virial and per-atom energies over two calls is the same for off, `par`,
`ovw` and both, at 1, 4 and 16 threads, and with `TM_SKIP_GHOSTS=0`; default ISA, `TM_ISA=v3` and `TM_ISA=base`
(jobs 61738047, 61739216). The halo bench's output digests are the same in all four settings for every case
(job 61739218). One finding that is not from this change: under `TM_ISA=base` the att test model's serial path
(both switches off, main's code) already gives different bytes at 1 thread than at 2-16 threads (job 61739157,
`diag_att.sh`); v3, v4 and the residual model are thread-independent.

ms per LAMMPS step (median of 3 rounds, range in brackets) and change against off:

| prec, atoms, layout | off | `par` | `ovw` | both |
|---|---|---|---|---|
| fp32 1080 1x16 | 67.79 (67.70-68.11) | 56.84 (-16.2%) | 63.81 (-5.9%) | 52.78 (-22.1%) |
| fp32 1080 2x8 | 67.81 (67.73-68.15) | 60.41 (-10.9%) | 62.71 (-7.5%) | 55.29 (-18.5%) |
| fp32 1080 4x4 | 70.46 (70.36-70.46) | 64.94 (-7.8%) | 62.93 (-10.7%) | 57.53 (-18.4%) |
| fp32 10985 1x16 | 554.62 (554.35-554.68) | 514.57 (-7.2%) | 533.98 (-3.7%) | 492.10 (-11.3%) |
| fp32 10985 2x8 | 555.72 (555.55-556.67) | 530.06 (-4.6%) | 531.42 (-4.4%) | 503.82 (-9.3%) |
| fp32 10985 4x4 | 564.51 (563.29-564.72) | 547.76 (-3.0%) | 533.06 (-5.6%) | 516.00 (-8.6%) |
| fp64 1080 1x16 | 113.71 (113.66-114.07) | 100.89 (-11.3%) | 105.05 (-7.6%) | 91.76 (-19.3%) |
| fp64 1080 2x8 | 117.97 (117.81-118.19) | 109.74 (-7.0%) | 106.87 (-9.4%) | 98.48 (-16.5%) |
| fp64 1080 4x4 | 126.85 (126.31-126.95) | 121.88 (-3.9%) | 111.42 (-12.2%) | 105.98 (-16.5%) |
| fp64 10985 1x16 | 973.22 (973.03-975.42) | 922.10 (-5.3%) | 927.01 (-4.7%) | 878.19 (-9.8%) |
| fp64 10985 2x8 | 994.51 (992.44-994.73) | 962.92 (-3.2%) | 940.46 (-5.4%) | 910.06 (-8.5%) |
| fp64 10985 4x4 | 1037.09 (1034.85-1037.70) | 1017.60 (-1.9%) | 972.71 (-6.2%) | 955.65 (-7.9%) |

Every candidate range is clear of the off range. The bare engine on a halo graph (`inputs/halo_bench.py`, #293's
script with an output digest; periodic images as explicit ghosts, 16 threads), ms per call: fp32 1080 55.65 ->
49.74 (`par`, -10.6%) / 53.80 (`ovw`, -3.3%) / 47.66 (both, -14.4%); fp32 10985 506.11 -> 483.08 / 489.20 /
466.50 (-4.6 / -3.3 / -7.8%); fp64 1080 94.99 -> 89.32 / 90.13 / 84.21 (-6.0 / -5.1 / -11.3%); fp64 10985
893.80 -> 867.82 / 857.12 / 832.35 (-2.9 / -4.1 / -6.9%). The same engine on the periodic graph (no halo) is
unchanged: same digests, off against both within 0.4% with overlapping ranges.

LAMMPS against the bare engine with both on (atom-steps/s, ratio to this job's bare periodic graph call):

| prec, atoms | bare | 1x16 | 2x8 | 4x4 |
|---|---|---|---|---|
| fp32 1080 | 26,106 | 20,462 (0.78) | 19,533 (0.75) | 18,773 (0.72) |
| fp32 10985 | 26,455 | 22,323 (0.84) | 21,804 (0.82) | 21,289 (0.80) |
| fp64 1080 | 14,851 | 11,770 (0.79) | 10,967 (0.74) | 10,191 (0.69) |
| fp64 10985 | 14,698 | 12,509 (0.85) | 12,071 (0.82) | 11,495 (0.78) |

The gap at one rank after the change (in-LAMMPS record, both on, against the bare engine of section 3):

| ms per call | fp32 1080 | fp32 10985 | fp64 1080 | fp64 10985 |
|---|---|---|---|---|
| Engine inside LAMMPS (was) | 52.5 (68.3) | 491.2 (555.3) | 91.3 (113.7) | 873.0 (973.7) |
| Gap to the bare engine (was) | 11.1 (26.9) | 75.0 (139.1) | 18.7 (41.1) | 123.5 (224.2) |
| Unfused conv | 4.6 (41%) | 42.6 (57%) | 7.5 (40%) | 70.0 (57%) |
| Rest of the conv: ghost senders, skin pairs | 4.9 (44%) | 25.4 (34%) | 8.6 (46%) | 41.8 (34%) |
| Halo exchange (was) | 0.9 (12.6) | 3.3 (45.3) | 1.5 (15.3) | 6.1 (58.2) |
| Gradient zeroing above the bare engine's (was) | 0.1 (3.6) | 0.5 (20.8) | 0.2 (8.0) | 1.2 (43.2) |
| Other ops on ghost rows | 0.7 | 1.1 | 1.0 | 1.8 |

What is left is the conv: the fused sender pass on ghost senders (#293, measured there at 3.0-7.4% per LAMMPS
step on its own branch; the two should add, inferred until both are merged) and the conv work on the ghost shell.

## Not measured

Two sockets (72 cores), more than one node, the KOKKOS and CUDA plugins (unchanged), runs with frequent
neighbour-list rebuilds (hot or diffusive systems), models other than MACE-OMAT-0 medium, the bare engine's
profile at 36 threads.
