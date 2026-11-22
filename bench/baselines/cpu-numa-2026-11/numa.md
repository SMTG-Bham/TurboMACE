# NUMA placement and scheduling over two sockets (#298)

Issue #298 asked for NUMA-aware first touch of the arena, the graph arrays and the spline tables, for CPU runs that
use both sockets of a node. The thread-scaling study (#285, `../cpu-thread-scaling-2026-11/thread-scaling.md`) had
found local first touch equal to interleaved memory and had inferred, not measured, a bound of 5-10% for full
owner-local placement. This study measures that bound first, then tries the placement and scheduling steps one at a
time. Outcome: one change is kept, a NUMA-split schedule of the convolution's node loops (`TM_CONV_NUMA`), which is
bit-identical and 2-8% faster at 10k-100k atoms over two sockets; first touch by owner gives nothing and is not kept.

Terms: a **NUMA node** is a socket with the memory attached to it; a core reads memory on the other socket more
slowly than its own. **First touch**: Linux puts each page of memory on the node of the thread that writes it first,
unless `numactl` sets another policy.

## Setup

- Nodes: BlueBEAR `icelake-shared`, exclusive, 2 x Intel Xeon Platinum 8360Y (36 cores each, no SMT), two NUMA nodes
  (CPUs 0-35 and 36-71, 256 GB each); every job checks `numactl --hardware` and stops without two nodes.
- Code: main 5e70d9d7 (baseline worktree `cpu-w4-base`) and the branch; GCC/libgomp, default ISA module (`v4`).
- Model and cases: MACE-OMAT-0 medium; cubic SrTiO3 supercells (1080, 10985, 98415 atoms), rattled 0.02 A, seed 1;
  `compute_graph` on a cached graph, energy, forces and virial; fp64 and fp32.
- Each process: `numa_case.py` (graph build, first call, one warm-up, 10/8/3 timed calls at 1080/10985/98415 atoms,
  optionally the engine time record, the resident pages per node from `/proc/self/numa_maps`, a sha256 of the
  outputs). Times are the median of a process's calls; tables give the median over 3 interleaved rounds and the range
  of the round medians.
- Threads over both sockets: `OMP_PLACES` = node 0's cores then node 1's, `OMP_PROC_BIND=close` (64 threads are
  36 + 28). One socket: `numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores`.

## 1. Quick test: how much can placement matter? (job 61810041, `quick.sbatch`, `quick-61810041-tables.md`)

Variants, each at 72 and 64 threads (one process) or 36 and 32 threads per process (two processes):

- `1p-loc`, `1p-il`, `1p-m0`: one process over both sockets, memory by local first touch (default),
  `--interleave=all`, or all on node 0 (`--membind=0`, the worst placement);
- `2p-L`, `2p-I`, `2p-R`: two processes started together, one per socket (`--cpunodebind=N`), each computing the
  whole system, with memory on their own node (all local: ideal placement), interleaved (half remote, as in one
  process over both sockets), or on the other node (all remote). A file barrier makes both time their calls
  together, and each keeps calling until the other has finished.

| prec | atoms | 1p-il / 1p-loc | 1p-m0 / 1p-loc | two processes, per system, against 1p-loc | 2p-L against 2p-I | 2p-R / 2p-L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp64 | 10985 | -0.1% | +16.4% | 12.1% less time | 5.8% less | +31.9% |
| fp64 | 98415 | -0.4% | +22.6% | 16.8% less | 7.2% less | +40.3% |
| fp32 | 10985 | +4.1% (rounds -0.3 to +9.1) | +8.4% | 10.2% less | 3.4% less | +14.5% |
| fp32 | 98415 | -0.4% | +14.8% | 12.9% less | 5.4% less | +23.6% |

(72 threads; at 64 threads the two-process gain is 10.3-16.9% and 2p-L against 2p-I 3.5-6.9%.)

- Binding the memory to one node costs 8-23%: that is the case the issue described, and it is not the default.
- Local first touch and interleave are equal, as #285 found.
- The two-process emulation bounds everything a single process over two sockets could gain from working like two
  separate ones: 10-17%. Of that, placement alone (all local against half remote, with the same work split) is
  3.4-7.2%: above the 3% bar, so the study went on.
- Pages under the default (throwaway engine dump of the address ranges, read back with `move_pages`): the arena and
  the spline tables lie 50/50 on the two nodes; the graph arrays and the edge geometry (0.8 GB at 98415 atoms) lie
  all on node 0 (written by the calling thread).
- Time record, 2p-I against 2p-L (fp64): conv backward +6.4 to +7.5%, conv forward +2.9%, linear +4 to +11%,
  node_div +20 to +22%. The conv backward holds most of the difference in milliseconds.

## 2. Steps tried

| step | job | result |
| --- | --- | --- |
| static schedule of the conv node loops (each thread one contiguous block, so each socket owns half of the rows) | 61811055 | 19-31% slower at 10985 and 98415 atoms (3.5-16.5% at 1080), on one socket as much as on two; conv backward +34-54%. Not kept |
| NUMA-split dynamic schedule: one contiguous share of rows per NUMA node, each node's threads take chunks of their own share first, then steal | 61811763 | 72 threads: fp64 -1.2 / -2.4 / -5.5% (1080 / 10985 / 98415), fp32 -1.0 / -1.8 / -3.4%; 64 threads fp64 98415 -8.3%. One socket unchanged. Interleaved memory as fast as local: the gain is socket-coherent cache use, not placement |
| split schedule + first touch of the fresh arena by the threads of the node owning each row share (buffers largest first) | 61813731, 61815368 | owner-share bytes on the owner's node 63-69% -> 81-85%; time -0.8% to +1.8% against the split alone. Not kept |
| split schedule with the loop body as a lambda (one node: the old `omp for`) | 61821462 | 0.7-1.7% slower on one socket, also at one thread. Not kept |
| split schedule, chunks numbered and handed out by `omp for schedule(dynamic, 1)` | 61822804 | kept (below) |

The static schedule shows why row ownership alone does not pay here: with the dynamic schedule all threads walk the
same part of the atoms at once and share the neighbour rows in cache; the static blocks lose that, on one socket too.
The split keeps the shared walk inside each socket and stops the two sockets from walking the same atoms.

Per-socket copies of the spline tables were not tried: in the two-process emulation the conv forward pass, which
reads the tables most, differs by only 1.8-2.9% between interleaved and local memory, and it is about a fifth of the
call, so copies are bounded (inferred) at about 1% of a call.

## 3. The kept change (job 61822804, `final.sbatch`, `final4-61822804-tables.md`)

`TM_CONV_LOOP` in `cpp/src/cpu/conv_numa.hpp` runs the conv's forward, receiver and sender node loops. The chunks
are numbered and handed out by an OpenMP `schedule(dynamic, 1)` loop. Without a split (one NUMA node, or
`TM_CONV_NUMA=0`) chunk q is rows [q c, (q + 1) c), the loop as before. With the split (default when the OpenMP places,
or the affinity mask without places, cover CPUs of more than one node), each thread registers its node with
`getcpu`, the rows are cut into one share per node in proportion to the node's threads, and the thread that gets a
chunk number takes its rows from its own node's share (or another's, once its own is done).

Median of 3 interleaved rounds, change against main (round ranges do not overlap unless noted):

| prec | atoms | 72 threads | 64 threads | 16 threads, one socket | 36 threads, one socket |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp64 | 1080 | +0.0% (overlap) | -0.2% (overlap) | -0.5% (overlap) | -0.5% (overlap) |
| fp64 | 10985 | -2.4% | -2.7% | -0.3% (overlap) | -0.6% |
| fp64 | 98415 | -6.1% | -8.2% | -0.2% (overlap) | +0.1% (overlap) |
| fp32 | 1080 | +1.4% (overlap) | +0.3% (overlap) | +0.5% | -0.3% (overlap) |
| fp32 | 10985 | -1.4% | -1.7% | +0.6% | +0.0% (overlap) |
| fp32 | 98415 | -2.6% | -3.9% | +0.5% | +0.1% (overlap) |

- Against the same build with `TM_CONV_NUMA=0`: fp64 10985 -3.3 / -3.3%, 98415 -5.1 / -8.0%; fp32 10985 -2.0 /
  -2.0%, 98415 -2.6 / -3.8% (72 / 64 threads).
- One socket: the baseline timed twice in the same job differs by -0.9% to +0.6%; the change is -0.6% to +0.6%
  at 1, 16 and 36 threads and 40-98415 atoms, inside that spread. On one node the code is the old loop.
- Byte identity: the sha256 of energy, forces, virial and per-atom energies is the same for `TM_CONV_NUMA=0`, the
  default and `=2` (two shares by thread number) at 1080 atoms on 1, 16 and 72 threads, 10985 atoms on 16 and 72,
  98415 atoms on 72, fp64 and fp32.

## 4. With the edge-tiled forward kernel (#316, job 61837666)

The kept split measured again on main with #316 merged (`TM_CONV_TILE` on), two Ice Lake 8360Y sockets, MACE-OMAT-0
medium on SrTiO3, three interleaved rounds, round ranges not overlapping (`combo-61837666-tables.md`). The split
against `TM_CONV_NUMA=0`: fp64 -3.2% / -4.1% at 10985 atoms (72 / 64 threads) and -6.3% / -6.7% at 98415; fp32 -2.6%
/ -3.5% and -4.3% / -5.1%. Tiled forward and split together against main 5e70d9d7: -7.8% to -16.3%. On one socket
(1 and 16 threads), where the split runs the old loop, the round ranges overlap except fp32 at 1080 atoms on 16
threads (+6.3%, rounds 37.7-40.8 against 37.6 ms; one slow round, the same code path). Absolute times on that job's node were about 30% above those of the
earlier jobs (for example fp64 10985 atoms on 72 threads, main: 334 ms against 254 ms in job 61822804), so only the
ratios carry over.

## Not measured

- Other CPUs (AMD, Sapphire Rapids, sub-NUMA clustering with more nodes per socket), other models and structures,
  `compute()` and ASE front ends over two sockets, unbound threads (no `OMP_PLACES`), 48 threads.
- One node per job type; node-to-node spread not known.
- The CPU driver's workspace release at neighbour-list rebuilds from 1M atoms (an item of the issue) was not
  looked at.

## Files

- `numa_case.py`: one process of a case (timing, time record, pages per node, two-process barrier, output hash).
  It needs `$TM_PROJECT/scratch/2026-11/supervisor/cpu_case_bench.py` (SrTiO3 builder, statistics).
- `quick.sbatch`, `static.sbatch`, `split.sbatch`, `firsttouch.sbatch`, `placement.sbatch`, `final.sbatch`: the jobs
  (the middle four ran throwaway prototypes that are not in the engine; their patch is named in the #298 entry of `../todo-records-2026-11-22/RECORDS.md`).
- `analyse.py` (quick test), `analyse_proto.py` (the others): tables from the `CASE` lines.
- `*-tables.md`: the tables of each job; `quick-61810041.jsonl`, `final4-61822804.jsonl` and the two `.log` files:
  the records and logs of the decisive jobs.
