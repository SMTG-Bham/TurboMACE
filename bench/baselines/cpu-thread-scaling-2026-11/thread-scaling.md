# CPU thread scaling beyond 16 threads (#285)

Why does the CPU engine get much less than twice as fast when the threads go from 16 to 32, 36, 64 and 72? This
is a measurement study: there are no engine changes. Every number below comes from one exclusive-node job
(61650069). The tables are in `tables.md`; the records are in `results.jsonl` (one `CASE` line per process and
size). Where a statement is a conclusion rather than a measurement, it says "inferred".

## Setup

- Node: BlueBEAR `bear-pg0207u39b`, 2 x Intel Xeon Platinum 8360Y (Ice Lake, 36 cores per socket, no SMT,
  54 MB L3 per socket), 2 NUMA nodes (CPUs 0-35 and 36-71, 256 GB each). Governor `performance`, turbo on.
- Code: main at 007aaee (worktree `wt/cpu-285-thread-scaling`, no changes), default ISA (`v4`), GCC/libgomp.
- Model and cases: MACE-OMAT-0 medium (`omat.tmace`). Cubic SrTiO3 supercells with 1080, 10985 and 98415
  atoms (79920, 812890 and about 7.3M edges), rattled by 0.02 A with seed 1. Each call computes energy, forces
  and virial. Precision fp64 and fp32. Two call modes:
  - graph mode: `compute_graph` on a cached graph;
  - `compute()` mode: `model.compute([atoms])`, which includes the native neighbour list and the Python front
    end.
- Each process runs `scaling_case.py` in this order:
  1. the first call (graph build and spline tables), profiled;
  2. warm-up calls (3 below 5000 atoms, else 1);
  3. 10, 4 or 3 timed calls without the time record (1080, 10985, 98415 atoms). Wall time and process CPU time
     (getrusage) are taken per call;
  4. the same number of calls with the engine's time record on (`Engine.set_profiling`, per op and per stage);
  5. the resident pages per NUMA node, from `/proc/self/numa_maps`.
- Clock and power: during step 4, `clock_sampler.py` reads every CPU's "cpu MHz" from `/proc/cpuinfo` every
  0.5 s. It reports the mean over the CPUs that are more than 50% busy in `/proc/stat`, and package power from
  `intel-rapl` (readable on these nodes). `perf` is not installed, so there are no hardware counters.
- Thread placement:
  - one socket: `numactl --cpunodebind=0 --membind=0`, `OMP_PLACES=cores OMP_PROC_BIND=close`;
  - two sockets: the places list node 0's cores and then node 1's, so with close binding 48 threads are 36 + 12
    and 64 threads are 36 + 28. 36 threads across both sockets use `spread` (18 + 18).
- Memory policies on two sockets:
  - `--membind=0`: every page on socket 0;
  - `--interleave=all`;
  - `--localalloc`: the default first-touch placement.
- Order of the job (`sweep.sbatch`), parts A-F:
  - A: one socket, 1-36 threads;
  - B: two sockets, 36-72 threads, the three memory policies;
  - C: one socket's cores with all memory on the other socket;
  - D: `OMP_WAIT_POLICY=passive`;
  - E: 64 threads with `spread` binding, and with `TM_CONV_CHUNK=1` / `16`;
  - F: `compute()` mode;
  - then A and B again as a second round, without the time record.
- How a time is reported: each process gives the median of its timed calls; the tables take the lower of the
  two rounds.
  - Between the rounds, the medians agree within 0-1% in most cases and within 3% in all but one.
  - That one process was disturbed: fp32, 98415 atoms, 64 threads, local, round 2 measured 1977 ms against
    1447 ms in round 1, with a 37% spread inside the process.
- Commands: `sweep.sbatch` (submitted with `sbatch`) runs everything. `scaling_case.py` imports the SrTiO3
  builder and the statistics from the project's `scratch/2026-11/supervisor/cpu_case_bench.py`, as
  `cpu-profile-2026-11/profile_cases.py` does. `analyse.py results.jsonl > tables.md`
  regenerates the tables.

## Main table: graph mode, atom-steps/s and efficiency

Efficiency is against the one-thread run of the same size and precision. For 98415 atoms there is no
one-thread run, so it is against 16 threads (marked *rel16*). Two-socket rows use local first touch.

| case | 1 | 16 | 36 one socket | 36 = 18+18 | 48 | 64 | 72 |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp64 1080 atom-steps/s | 942 | 13752 | 22596 | 26810 | 29247 | 35481 | 36722 |
| fp64 1080 efficiency | 100% | 91.2% | 66.6% | 79.1% | 64.7% | 58.9% | 54.1% |
| fp64 10985 atom-steps/s | 907 | 13616 | 22527 | 27319 | 29654 | 36694 | 38534 |
| fp64 10985 efficiency | 100% | 93.9% | 69.0% | 83.7% | 68.1% | 63.2% | 59.0% |
| fp64 98415 atom-steps/s | | 13306 | 22111 | 26721 | 28094 | 34123 | 36651 |
| fp64 98415 efficiency (rel16) | | 100% | 73.9% | 89.3% | 70.4% | 64.1% | 61.2% |
| fp32 1080 atom-steps/s | 1669 | 23824 | 42002 | 46356 | 52058 | 61313 | 62318 |
| fp32 1080 efficiency | 100% | 89.2% | 69.9% | 77.2% | 65.0% | 57.4% | 51.9% |
| fp32 10985 atom-steps/s | 1586 | 24167 | 43321 | 50034 | 56887 | 72508 | 76349 |
| fp32 10985 efficiency | 100% | 95.2% | 75.9% | 87.6% | 74.7% | 71.4% | 66.9% |
| fp32 98415 atom-steps/s | | 23800 | 41940 | 48340 | 54082 | 68003 | 72016 |
| fp32 98415 efficiency (rel16) | | 100% | 78.3% | 90.3% | 75.7% | 71.4% | 67.2% |

At 64 threads, 1080 atoms, fp64, efficiency is now 58.9% in graph mode. The 44% quoted in the issue came from
main 43d2fdf through the `bench.suite` sweep. Wave 1 changed the host path since then, and the setups differ,
so the two numbers are not directly comparable.

## What the loss is made of

### 1. Clock and package power: one full socket runs about 13% slower per core

- Package 0's power grows with the busy cores: 135 W at 1 thread, 215-233 W at 16, and 249-264 W from 24 to
  36 threads. That is at or above the 8360Y's 250 W TDP. (The idle package 1 draws 127 W.)
- At 32-36 threads on one socket, the busy cores' clock falls:
  - 10985 and 98415 atoms: from 3040-3070 MHz (1-16 threads) to 2660-2860 MHz at 36 threads;
  - 1080 atoms: to 2840-2850 MHz.
- With 18 cores busy on each socket, each package draws 221-245 W and the clock stays at 2920-3070 MHz.
- As a result, the same 36 threads are 9-18% faster as 18 + 18 than as one full socket:

| prec | atoms | 36 one socket | 18 + 18 | change |
|---|---:|---:|---:|---:|
| fp64 | 1080 | 47.80 ms, 2841 MHz | 40.28 ms, 2968 MHz | -15.7% |
| fp64 | 10985 | 487.63 ms, 2659 MHz | 402.09 ms, 3042 MHz | -17.5% |
| fp64 | 98415 | 4450.93 ms, 2685 MHz | 3683.12 ms, 3073 MHz | -17.3% |
| fp32 | 1080 | 25.71 ms, 2846 MHz | 23.30 ms, 2924 MHz | -9.4% |
| fp32 | 10985 | 253.57 ms, 2856 MHz | 219.55 ms, 3033 MHz | -13.4% |
| fp32 | 98415 | 2346.59 ms, 2744 MHz | 2035.87 ms, 3053 MHz | -13.2% |

- In the time record (fp64, 10985 atoms), the conv's core-time is 26% higher on one full socket than at
  18 + 18. The clock ratio, 3042 / 2659 = 1.14, accounts for about half of that. The other half is inferred to
  come from 36 cores sharing one L3 and one set of memory channels. The node ops differ by -4 to +8%.
- With 64-72 threads on both sockets, both packages sit at about 250 W and the clock is 2740-2930 MHz, 4-11%
  below the one-thread clock.

### 2. Idle threads: serial stages, load imbalance and barriers

- `OMP_WAIT_POLICY=passive` makes waiting threads sleep, so process CPU time / (wall x threads) is the share of
  thread time spent working (part D).

| prec | atoms | 16 | 36 (one socket) | 64 | 72 |
|---|---:|---:|---:|---:|---:|
| fp64 | 1080 | 4.8% idle | 7.6% | 18.3% | 21.0% |
| fp64 | 10985 | 2.1% | 3.4% | 5.5% | 6.3% |
| fp32 | 1080 | 5.6% | 10.0% | 25.0% | 28.6% |
| fp32 | 10985 | 2.2% | 4.1% | 7.2% | 8.1% |

- Passive waiting itself is slower:
  - 1080 atoms, 64-72 threads: +9 to +12% (fp64), +17 to +20% (fp32);
  - 10985 atoms: 0-3.5%.
  So the default (spinning) stays the right choice, and these idle shares are an upper bound for the active
  run. The active run's CPU time is 99.5-100% of the threads by construction.
- The stages outside the ops are geometry, harmonics, zero_grad, dE_dvec, forces, virial and energy.
  - Together they take 4.1-5.7% of the call's wall time at 1080 atoms and 64-72 threads (1.4-1.9% at 16).
  - At 10985 and 98415 atoms they take 2.0-3.8% at 72 threads.
  - Their wall time stops falling after 16 threads. The virial grows: at 10985 atoms fp64 it is 0.33 ms at 16
    threads and 0.88 ms at 72. zero_grad and harmonics flatten.
- The Python front end outside the engine is 0.06-0.08 ms per call: negligible.
- No stage is fully serial any more: the graph build is 0.001 ms in graph mode.

### 3. Memory placement (the question for #298)

- Local first touch already spreads the pages over both nodes. The arena is uninitialised since #297 and first
  written by the op threads.
  - At 64-72 threads: 55/45 to 54/46 (0.92 / 0.73 GB at 1080 atoms, 7.1 / 6.2 GB at 98415, fp64).
  - At 48 threads (36 + 12 cores): about 2:1.
- Local and interleaved placement give the same time:
  - within -2.9% to +3.1% everywhere;
  - within ±1% at 1080 atoms;
  - interleave is best by at most 2.9% (fp64, 98415 atoms, 48 threads) and 2.4% (same case, 64 threads);
  - at 72 threads the two are within 1% except fp64 10985, where local is 3% faster.
- Binding all memory to socket 0 (`--membind=0`) costs:
  - +0.5 to +1.5% at 1080 atoms;
  - +2 to +14% at 10985;
  - +4 to +23% at 98415 (fp64 72 threads: 3298 against 2685 ms).
  So "all pages on one socket", the situation #298 describes, would matter. It is not the present behaviour.
- Sensitivity to remote memory (part C: one socket's cores, all memory on the other socket):

  | atoms | 16 threads | 36 threads |
  |---:|---:|---:|
  | 1080 | +1.5% (fp32) / +4.2% (fp64) | +2.3% / +4.6% |
  | 10985 | +6.9% (fp32) / +10.7% (fp64) | +9.4% / +22.0% |

  Large graphs are memory-sensitive, fp64 about twice as much as fp32 (twice the bytes).
- Inferred bound for NUMA-aware placement: interleaved and local placement both leave about half the accesses
  remote. Making all accesses local could recover at most about half of the all-remote penalty. That is up to
  about 5-10% at 10985 atoms and above in fp64 (less in fp32), and under 2% at 1080 atoms. This only applies if
  each thread kept working on the same rows across ops. The conv uses a dynamic schedule over chunks of 1-4
  nodes, so a static first-touch partition would not match which thread reads each row.
- Also inferred: the spline tables are read by every thread and have no owner. Duplicating them per socket is
  the only placement that makes their reads local.

### 4. Cross-socket and memory contention (the largest share)

- How lost core-time is computed:
  - Lost core-time = T x t(T) - t(1), the work done in excess of the one-thread run.
  - idle = from the passive busy share;
  - clock = busy core-time x (1 - MHz(T) / MHz(1));
  - placement = local against the best policy;
  - rest = what remains (`tables.md`, last tables).

| prec | atoms | threads | efficiency | idle | clock | placement | rest |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp64 | 1080 | 36 one socket | 66.6% | 23% | 18% | 0% | 59% |
| fp64 | 1080 | 64 | 58.9% | 45% | 10% | 0% | 45% |
| fp64 | 1080 | 72 | 54.1% | 46% | 8% | 0% | 46% |
| fp64 | 10985 | 36 one socket | 69.0% | 11% | 41% | 0% | 48% |
| fp64 | 10985 | 64 | 63.2% | 15% | 12% | 3% | 70% |
| fp64 | 10985 | 72 | 59.0% | 15% | 13% | 0% | 71% |
| fp32 | 1080 | 64 | 57.4% | 59% | 11% | 0% | 30% |
| fp32 | 1080 | 72 | 51.9% | 60% | 9% | 2% | 30% |
| fp32 | 10985 | 64 | 71.4% | 25% | 15% | 1% | 59% |
| fp32 | 10985 | 72 | 66.9% | 24% | 9% | 0% | 66% |

- The "rest" is longer busy time per unit of work at a similar clock. It is inferred to be memory-system
  contention: bandwidth, latency, shared L3 and cross-socket coherence traffic. Without `perf`, cache misses
  could not be counted. The evidence:
  - it grows with system size and is larger in fp64 than in fp32;
  - the same runs are sensitive to remote memory (part C);
  - the busy time grows most in the streaming node ops.
- Where the lost core-time goes, by op (time record; 72 threads, local):

| prec | atoms | conv | node ops (linear, elem_linear, node_div, symcon, ...) | stages |
|---|---:|---:|---:|---:|
| fp64 | 1080 | 40% | 49% | 8% |
| fp64 | 10985 | 62% | 33% | 5% |
| fp64 | 98415 | 65% | 30% | 4% |
| fp32 | 1080 | 28% | 52% | 10% |
| fp32 | 10985 | 53% | 37% | 9% |
| fp32 | 98415 | 58% | 32% | 8% |

- Per op, at fp64, 10985 atoms, core-time at 72 threads against 1 thread:
  - conv forward and backward together: 1.52x;
  - symcon: 1.37x;
  - linear: 2.6x;
  - elem_linear: 2.5x;
  - node_div: 6.0x;
  - harmonics: 10x, zero_grad 9x, virial 14x (small absolute times).
  The node ops are the worst scalers per unit of work, and they already lose at 16 threads: linear 1.4x,
  node_div 2.0x. The conv is close to perfect up to 16 threads (1.00-1.02x), then loses on the full socket
  (1.37x at 36, part clock) and across sockets (1.52x at 72).
- From one full socket (36 threads, 2659 MHz) to two full sockets (72, 2885 MHz), the conv's core-time rises
  another 11% even though the clock is 8% higher. Interleave does not change it. This is the cross-socket part
  of the contention: sender feature rows and gradient rows of neighbours handled on the other socket, and
  shared tables (inferred).

### 5. What does not matter

- OpenMP binding: `spread` against `close` at 64 threads changes the time by -2.2% to +0.1%.
- Conv chunk size: `TM_CONV_CHUNK=1` at 64 threads gives -1.6% to +1.6%. A chunk of 16 is 6-25% slower, so the
  default (N / (16 T), clamped to 1-4) is right, and load balance in the conv is fine at the default.
- `compute()` mode: the native neighbour list and the front end add 0.7-1.8 ms per call at 1080 atoms and
  3.7-9.1 ms at 10985 atoms (16-72 threads).
  - At 64-72 threads that is 1.3-3.9% of the call at 10985 atoms and 5-8% at 1080 atoms.
  - Efficiency in `compute()` mode is 0-4 points below graph mode at 64-72 threads.
  - The host path (#299, #311) is no longer a scaling limiter.
- First call: spline-table preparation takes 5.9 s at 1 thread, 0.45 s at 16, 0.29 s at 36 and 0.21 s at 72
  (both precisions).

## Ranked causes at 64-72 threads (two sockets, local)

Shares are of the lost core-time. They come from the split above; the rest is inferred, as described.

1. **Memory and cross-socket contention** ("rest"): 45-46% at 1080 atoms fp64 and 30% fp32; 59-71% at 10985
   atoms. Of this, the conv is the largest consumer at 10985 atoms and above (53-65% of all lost core-time).
   The node ops scale worst per unit of work.
2. **Idle threads** (imbalance, barriers, non-scaling stages): 45-60% at 1080 atoms; 15-25% at 10985 atoms. The
   stages outside the ops are 4-6% of the wall time at 1080 atoms.
3. **Clock and package power**: 8-15% at 64-72 threads. On one full socket at 36 threads it is 18-41% (41% at
   10985 atoms fp64), and 36 threads as 18 + 18 avoid most of it.
4. **Memory placement**: 0-3% against the best policy (local first touch is already as good as interleave).
   Binding to one node would cost up to 23%.
5. OpenMP binding and conv chunking: under 2%. The `compute()` host path (neighbour list and front end): 1-2.5%
   of the call at 10985 atoms and 5-8% at 1080 atoms, at 64-72 threads.

## Recommendations for the follow-up issues

- **#298 (NUMA-aware first touch)**: its premise no longer holds. Since #297 the arena is uninitialised and
  first-touched by the op threads, so its pages are already split 55/45 over the sockets.
  - Local first touch equals interleave within ±3% (usually ±1%).
  - A first-touch partition alone is expected to gain under 3%, because the conv's dynamic schedule does not
    keep row ownership.
  - Inferred bound for full owner-local placement: 5-10% at 10985 atoms and above in fp64, under 2% at 1080
    atoms. Getting it needs a static, spatially coherent work partition (with #301) and per-socket copies of
    the spline tables.
  - Recommendation: close or narrow it to (a) documentation: never `--membind` to one node, default or
    `--interleave=all` are equivalent; (b) an optional experiment with per-socket table copies after #301.
- **#300 (fewer OpenMP regions)**: this study supported it (inferred); #300 then measured it and it did not pay.
  - Idle time is 18-29% of the thread time at 1080 atoms on 64-72 threads (45-60% of the lost core-time), and
    5-10% at 16-36 threads.
  - The stages (zero_grad, harmonics, virial) and the small node ops are where wall time stops falling.
  - Inferred here, from the idle share: up to about 10% at 1000 atoms on 64-72 threads, a few percent at 16
    threads, little at 10k atoms and above.
  - Measured afterwards by #300 (job 61661985, same node type, 36, 64 and 72 threads on two sockets): size
    thresholds that open fewer regions change 1080 and 10985 atoms by -1.0% to +0.3% (round ranges overlap in
    every case), and 320 atoms by -0.3% to -2.1%. The inferred 10% was not found. So the idle time at 64-72 threads is (inferred)
    not recovered by opening fewer small regions; #300 was not kept (see `../todo-records-2026-11-22/RECORDS.md`).
  - The virial stage grows with the thread count (0.33 -> 0.88 ms, fp64 10985 atoms). #300's component split of
    the virial saves 0.1-0.2 ms at 64-72 threads, under 1% of a 1080-atom call.
  - Keep `OMP_WAIT_POLICY` and `GOMP_SPINCOUNT` unset (passive is 9-20% slower at 1080 atoms on 64-72 threads here,
    14-62% slower at 5-40 atoms on 16 threads in #286, and `active` is within about 1% in #300 and #286).
- **#301 (spatial node order)**: indirectly supported.
  - The largest loss at 10k-100k atoms is memory and cross-socket contention in the conv and the node ops.
  - Remote memory costs +11-22% (fp64, 10985 atoms, 16-36 threads).
  - The conv's core-time rises 11% from one to two full sockets at a higher clock.
  - These SrTiO3 supercells are already in cell order (`ase` repeat, then the species sort), so this sweep
    cannot measure the bound. #301's shuffled / natural / space-filling-curve experiment is still needed,
    preferably also at 64-72 threads.
- **Documentation (no issue yet)**: on a two-socket node, use both sockets even below 36 threads. 36 threads as
  18 + 18 are 9-18% faster than one full socket, because a full socket runs at its power limit.
  - Example settings: places over both nodes with `OMP_PROC_BIND=spread`, memory local or interleaved.
  - A one-socket-pinned gate at 16 threads is not power-limited (225-233 W, about 3050 MHz), so the gate's
    16-thread numbers stay valid.
- **Possible new item**: the node ops (linear 2.6x, node_div 6.0x core-time at 72 threads) and the conv's
  cross-socket growth. This is inferred to be bandwidth-bound streaming over node arrays of 0.2-1.5 GB. Fusing
  node ops, to make fewer passes over the node arrays, would address both the idle and the bandwidth shares.

## Not measured or not verified

- No hardware counters (`perf` is absent): cache misses, bandwidth and UPI traffic are inferred from the
  placement and precision contrasts, not counted.
- Clock: `/proc/cpuinfo` MHz is sampled every 0.5 s during the profiled calls only. With the record on, the
  calls took 0.2-0.4% longer than the unprofiled calls (1080 atoms at 1 thread, 10985 atoms at 72 threads,
  fp64), so the clock is read under nearly the same load.
- The passive-wait idle share is measured in a run that is itself 0-20% slower; it is applied to the active
  run's time.
- The split assumes clock-bound work scales with frequency. Memory-bound parts do not, so the clock share is an
  upper bound and "rest" a lower bound.
- Not covered:
  - 98415 atoms below 16 threads, so its efficiency is relative to 16 threads;
  - `compute()` mode at 98415 atoms;
  - OMP_PROC_BIND=spread at 48 threads;
  - other structures (water, molecules), other models, other CPUs (AMD, Sapphire Rapids);
  - SMT;
  - more than one process per node (for example two 36-thread MD runs, one per socket).
- One node and one job. Round-to-round agreement was within 1% for most cases, but the node-to-node spread is
  not known.
