# Edge-tiled forward kernel of the CPU convolution: prototype outside the engine (#316)

Status, 14 November 2026: **go.** On the roadmap's timing case the tiled, fused kernel is 1.42-1.44x faster than
the present per-edge kernel in fp64 and 1.68-1.72x in fp32 at 16 threads (bar: 1.3x), and a variant with the
present summation order is bit-identical to the present kernel at 1.37-1.38x and 1.60-1.62x. Two cases are below
or at the bar and are listed under "Where the gain shrinks". Nothing in the engine was changed.

This folder is a frozen experiment. It is not built, imported or tested by anything else.

## Files

| File | What it is |
|---|---|
| `conv_tiles_bench.cpp` | the benchmark: data, the present forward loop, the tiled kernels, checks and timing |
| `present_kernel.hpp` | the present kernel, copied from main c6f5b6b (`fwd_block`, `plan_fwd`, `pair_T`, the spline loops, `send_group`, `send_instr`); the only additions are three fields of `FwdBlock` that the printed plan reads |
| `layer_instr.txt` | the instruction list of MACE-OMAT-0 medium's second conv layer (`conv1` of `omat.tmace`) |
| `dump_layer.py` | writes `layer_instr.txt` and the edge list of the timing case with the spline row of every edge (`graph1080.bin`, 1.3 MB, not committed) |
| `build.sh`, `timing_job.sbatch` | the build and the exclusive-node job as they ran (paths of the BlueBEAR scratch folder) |

## Build and run

Compiler and flags of the engine's default (`v4`) extension, read from `build/cpu/build.ninja` (GCC 13.3.0):

```
g++ -O3 -DNDEBUG -std=gnu++20 -fPIC -fvisibility=hidden -fno-stack-protector -Os -O3 -Wall -Wno-unknown-pragmas \
    -march=x86-64-v4 -mprefer-vector-width=256 -ffunction-sections -fdata-sections -fopenmp \
    conv_tiles_bench.cpp -o bench_v4_fp64          # add -DTM_CPU_F32 for the fp32 engine
python dump_layer.py --model omat.tmace --out data --atoms 1080      # in a job, with the worktree's Python
OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close numactl --cpunodebind=0 --membind=0 \
    ./bench_v4_fp64 --instr=layer_instr.txt --graph=data/graph1080.bin
```

Without `--graph` the benchmark makes a synthetic edge list (`--nodes`, `--deg`, `--rows`, `--hot`). It first
checks every kernel against the present one on all outputs and against a long-double sum on 6 nodes, and times
nothing if they disagree.

## The layer and the data

- Layer 2 of MACE-OMAT-0 medium: 128 channels, input 128x0e + 128x1o (4 components), 10 instructions that each
  write their own output block (40 components), 76 (M, m1) pairs, 86 triples, weight columns 513..1793 of a
  1794-column radial function. Instruction shapes (input x output components): 1x1, 3x1, 1x3, 3x3 (3 pairs),
  3x3 (9), 1x5, 3x5 (11 of 15 pairs), 3x5 (15), 1x7, 3x7 (19 of 21). The present plan runs 15 `fwd_block`
  calls per edge.
- The edge list is the real one of the timing case (SrTiO3, 1080 atoms, 0.02 A rattle, 79920 edges, 62-86 per
  node), in the engine's node and edge order, with the spline row each edge reads. The engine builds 6 element-pair
  tables with per-pair grids: 8478 rows of 57408 bytes (464 MB in fp64, 232 MB in fp32). The case reads 336
  distinct rows (13.1 MB of this layer's columns in fp64); 64 rows hold 68% of the edges.
- Per edge the present kernel reads 40 KB of spline coefficients (fp64), writes and reads a 10 KB weight row,
  reads 4 KB of sender features, and loads and stores the node's 40 KB of accumulator rows. L1 is 48 KB and L2
  1.25 MB per core; L3 is 54 MB per socket.
- Features, harmonics, spline coefficients and dE/dout are random numbers. Only the access pattern is real.

## Headroom of the present kernel

Exclusive Ice Lake 8360Y node, socket 0 pinned, job 61730766. The engine's own profile of the same call was taken
in the same job (`wt/cpu-w3-base`, main c6f5b6b, `TM_PROFILE`, layer-2 conv forward):

| | fp64, 16 threads | fp64, 1 thread | fp32, 16 threads | fp32, 1 thread |
|---|---|---|---|---|
| engine, layer-2 conv forward, ms | 14.59 | 223.2 | 7.92 | 120.4 |
| engine, ns per edge (thread time) | 2921 | 2792 | 1585 | 1506 |
| stand-alone present kernel, ms per pass | 13.73 | 216.4 | 7.41 | 114.4 |
| stand-alone, ns per edge | 2749 | 2707 | 1484 | 1432 |
| stand-alone, weights only, ns per edge | 1488 | 1210 | 550 | 476 |
| stand-alone, products only, ns per edge | 1415 | 1390 | 859 | 827 |
| stand-alone, one spline row and one sender (cache-resident), ns per edge | 2086 | 2068 | 1191 | 1140 |
| counted floating-point operations per edge | 5216 | 5216 | 2608 | 2608 |
| the same at 2 operations per cycle and the estimated clock, ns | 845 | 845 | 422 | 422 |

- The stand-alone kernel takes 94-97% of the engine op's time, so it stands for the engine's forward pass. The
  engine op also locates the spline row, tests the cutoff and opens its parallel region.
- The clock is an estimate: a dependent chain of 256-bit FMAs on every thread ran at 3.09 GHz (1, 16 and 36
  threads). At that clock the present kernel takes 8480 cycles per edge in fp64 against 2608 for its
  floating-point operations alone (counted from the loops, two FMA ports): a factor 3.25. In fp32 the factor is
  3.5.
- The time is not the table. With every edge on one cached row the kernel still takes 76% (fp64) and 80% (fp32)
  of its time; with 8 rows 79% and 89%. The products alone cost 1300-1400 ns per edge in fp64 whatever the
  table does: the 40 KB of accumulator rows and the 10 KB weight row do not fit in L1 together, so every edge
  moves the accumulators between L1 and L2.

## Result

Job 61730766: exclusive Ice Lake 8360Y node (bear-pg0105u34a), socket 0 pinned (`numactl --cpunodebind=0
--membind=0`, `OMP_PLACES=cores OMP_PROC_BIND=close`), the engine's node schedule (dynamic, 4 nodes), `v4` flags,
real edge list. Three fresh processes per case, each with 5 interleaved rounds of 3 passes per kernel; the table
gives the median of the three process medians in ms per pass and the speed against the present kernel. The three
process medians agree within 1% everywhere; the speed ratios of the three processes are within 0.02 of each
other.

| kernel | fp64 t16 ms | speed | fp64 t1 ms | speed | fp32 t16 ms | speed | fp32 t1 ms | speed |
|---|---|---|---|---|---|---|---|---|
| present | 13.73 | 1.00 | 216.4 | 1.00 | 7.41 | 1.00 | 114.4 | 1.00 |
| fused1 (fusion, no tiling) | 12.99 | 1.06 | 205.6 | 1.05 | 7.55 | 0.98 | 118.6 | 0.96 |
| tile8 (tiling, weights through scratch) | 11.92 | 1.15 | 175.9 | 1.23 | 5.35 | 1.39 | 82.0 | 1.40 |
| tile4f | 9.75 | 1.41 | 147.4 | 1.47 | 4.79 | 1.55 | 73.1 | 1.57 |
| **tile8f** | 9.63 | **1.42** | 141.3 | 1.53 | 4.39 | **1.69** | 67.4 | 1.70 |
| tile12f | 9.54 | 1.44 | 141.3 | 1.53 | 4.41 | 1.68 | 67.7 | 1.69 |
| **tile16f** | 9.55 | **1.44** | 142.2 | 1.52 | 4.31 | **1.72** | 66.0 | 1.73 |
| tile32f | 10.72 | 1.28 | 173.5 | 1.25 | 4.42 | 1.68 | 69.0 | 1.66 |
| tile96f (the whole node) | 10.57 | 1.30 | 172.4 | 1.25 | 4.76 | 1.56 | 76.7 | 1.49 |
| **tile8f:order** (bit-identical) | 10.03 | **1.37** | 149.2 | 1.45 | 4.65 | **1.60** | 71.9 | 1.59 |
| tile16f:order (bit-identical) | 9.95 | 1.38 | 150.2 | 1.44 | 4.60 | 1.62 | 70.7 | 1.62 |
| tile8f:allpairs (no pattern kernels) | 9.83 | 1.40 | 146.1 | 1.48 | 4.54 | 1.63 | 70.2 | 1.63 |
| tile8f:nv11 (one vector per chunk) | 10.81 | 1.27 | 166.3 | 1.30 | 5.15 | 1.44 | 80.1 | 1.43 |
| tile8f:pf-next (prefetch the next tile's rows) | 10.02 | 1.37 | 153.1 | 1.41 | 4.60 | 1.61 | 72.8 | 1.57 |
| tile8f:pf-ahead (prefetch 4 lines ahead) | 9.61 | 1.43 | 140.7 | 1.54 | 4.41 | 1.68 | 67.1 | 1.71 |

An earlier version of the benchmark gave the same picture on another exclusive node (job 61720328: tile8f 1.43x
and 1.67x, tile16f 1.44x and 1.69x at 16 threads).

What the numbers say:

- **Tiling and fusion each need the other.** Fusion alone gains 5% in fp64 and loses in fp32. Tiling with the
  weights through a scratch block gains 15% in fp64 and 39% in fp32. Together they gain 42-44% and 69-72%.
- **Tiles of 8 to 16 edges.** A tile keeps its edges' spline rows live: 40 KB per edge in fp64, so 32 edges no
  longer fit in L2 next to the accumulators. 16 edges are best in fp32, 8-16 in fp64, 4 are 2-11% slower.
- **Two channel vectors per chunk.** One vector per chunk loses a third of the gain (a coefficient broadcast per
  FMA, and short dependency chains through the accumulators).
- **Kernels for the instruction's own pair pattern are worth 2-4%** over kernels that take every pair of the shape
  with zero coefficients for the absent ones (88 pairs instead of 76).
- **Software prefetch does not help**, as in the present kernel (#282): the next tile's rows into L2 cost 4-8%,
  four lines ahead is within 1%.
- The best tiled kernel still runs at 2.9 times its counted floating-point floor in fp64 (1910 ns per edge against 663).
  With cache-resident data it reaches 1.7 times (tile32f, 1123 ns): the rest is the table and feature traffic.

### Where the gain shrinks

Same job, 16 threads unless stated, one process each (15 passes per kernel):

| case | fp64 tile8f | tile16f | tile8f:order | fp32 tile8f | tile16f | tile8f:order |
|---|---|---|---|---|---|---|
| real edge list, 36 threads (every core of the socket) | 1.29 | 1.30 | 1.25 | 1.46 | 1.49 | 1.42 |
| real edge list, `v3` flags (16 vector registers) | 1.34 | 1.37 | 1.33 | 1.57 | 1.57 | 1.54 |
| one spline row, one sender (cache-resident) | 1.71 | 1.83 | 1.56 | 1.88 | 1.99 | 1.72 |
| 8 spline rows (the table in L2) | 1.53 | 1.64 | 1.41 | 1.81 | 1.93 | 1.68 |
| synthetic, random senders, 64 rows | 1.48 | 1.50 | 1.41 | 1.70 | 1.74 | 1.61 |
| synthetic, 253 rows (10 MB of this layer's columns in fp64) | 1.37 | 1.40 | 1.36 | 1.50 | 1.58 | 1.47 |
| synthetic, 944 rows (37 MB) | 1.36 | 1.36 | 1.35 | 1.45 | 1.54 | 1.42 |
| synthetic, 2174 rows (85 MB) | 1.34 | 1.16 | 1.33 | 1.41 | 1.38 | 1.39 |
| synthetic, any row of the table (5368 rows, 210 MB) | 1.22 | 1.08 | 1.22 | 1.27 | 1.12 | 1.24 |

- **36 threads on the 36-core socket: fp64 is at the bar, not above it** (1.25-1.30x; the present kernel itself
  slows from 2749 to 3793 ns per edge there, and single passes vary by 10-25%).
- **When the spline rows come from memory instead of L3, the fp64 gain falls to 1.22x** and tiles of 16 edges
  lose most of it. The roadmap's timing case reads 336 rows. A liquid or an amorphous structure spreads its
  distances over many more rows; where such a case lies between 336 and 5368 rows was not measured.
- In the `v3` build the 1x7, 3x5 and 3x7 kernels spill 5 to 30 vector moves to the stack with two vectors per
  chunk, and still beat one vector per chunk (1.34x against 1.25x in fp64).

## Numerical agreement

- The default tiled kernels add the terms of an output element in another order than the present kernel (one pair
  at a time). Against the present kernel the largest difference is 1.2e-15 (fp64) and 7.6e-7 (fp32) of the
  largest output, and against the long-double sum 8.4e-16 and 3.5e-7 (present kernel: 4.6e-16 and 2.5e-7).
- The `:order` kernels form the sum of an output row's 2 or 3 pairs first, as `fwd_block` does, and add it. Their
  outputs are **identical to the present kernel's bit for bit** on all 5.5 million outputs in every run of the job
  (the benchmark prints a difference of exactly 0): fp64 and fp32, tiles of 4, 8 and 16 edges, fused and through
  scratch, 1 and 16 threads with `v4` flags; tile8f:order also with `v3` flags and on 36 threads. So the fused
  cubic and the tile's vectorised `pair_T` give the same bits as the present code with this compiler. The cost is
  one more addition per such row: 4-7% of the pass.
- Results do not depend on the thread count: a tile is a fixed run of a node's edges.

## Decision

Go for the forward pass. At 16 threads the gain is 1.42-1.44x (fp64) and 1.68-1.72x (fp32), and 1.37x and 1.60x
with bit-identical results. If the engine kernel gains what the prototype gains (inferred, not measured), a
1080-atom call on 16 threads loses about 4.3 of 73.8 ms in fp64 (6%) and 3.2 of 41.7 ms in fp32 (8%) from the
second layer alone. The first layer's forward (3.9 and 2.2 ms, four instructions with one input component) was
not prototyped.

## Design for the engine

### Forward

1. **Kernel family.** `tile_instr<D1, D2, MASK, NV, WSRC>` as in `conv_tiles_bench.cpp`: one kernel per instruction
   shape (D1 input by D2 output components, each 1, 3, 5 or 7 for l up to 3) with every pair, plus kernels for
   the pair patterns worth having (three for this layer). An instruction whose shape has no kernel keeps
   `fwd_block`. Two vectors per chunk need 2 (D1 + D2) + 4 registers: every shape up to 7x7 fits the 32 registers
   of `v4`; `v3` spills from D1 + D2 = 8.
2. **Plan, per op:** per instruction its mask and kernel, and the offset of its D1 x D2 coefficients in the tile's
   T block; T is stored pair-major, `T[pair][edge]`, so `pair_T` runs over the tile's edges as vectors.
3. **Node loop:** the node's active edges (the cutoff test stays) in tiles of 8 (fp64) or 16 (fp32), chosen so
   that a tile's spline columns take at most about a quarter of L2. Per tile: sender row pointers, spline row
   pointers and fractions, the tile's T, then one kernel call per instruction. The first kernel that touches an
   accumulator block starts it from zero, so the per-node zero fill goes.
4. **Weight sources.** The spline path uses the fused kernels. This needs the row location of `spline_eval`
   split from its evaluation. Materialised weights (attention, exact radial MLP) use the same kernels with the
   scratch source pointed at the edge value: no copy, which is what #291 asks for.
5. **Switch and tests.** `TM_CONV_TILE=0` keeps `fwd_block`. With the `:order` kernels the new path is
   bit-identical, so the existing `test_cpu_conv_fwd_blocks_bit_identical` pattern applies and no accuracy case
   has to be requalified. The faster order is a second switch, worth 4-7% of the pass, for a later decision.
6. Not covered by the prototype and needed in the engine: channel counts that are not a multiple of two vectors
   (tail code), halos (`Graph::NA`), the `base` build (it should keep `fwd_block`: a 32-byte vector is two SSE
   registers there), and the shared-header rule (the kernels are CPU-only code in `conv_host.hpp`, no layout
   that CUDA, HIP or Metal host code reads changes).

### Backward

The backward of the second layer is 33.1 ms of a 73.8 ms call in fp64 and 19.4 of 41.7 ms in fp32 (16 threads,
job 61730766), 2.3 to 2.5 times the forward. Per edge it evaluates the weights and their derivative (two 10 KB
rows), runs the receiver kernels (they read the node's 40 dE/dout rows and the sender's 4 feature rows and write
a 10 KB dE/dweights row), contracts dE/dweights with the derivative, and runs the fused sender kernels (they
read the 40 dE/dout rows of the edge's sender and add into the node's 4 dE/dH rows).

**Fused sender part: the mirror of the forward kernel (measured as a pass on its own).** `tile_send` keeps the
D1 rows of dE/dH of the node in registers across the tile and evaluates the weights in the kernel. Against the
engine's `send_instr` with its own weight evaluation, job 61730766:

| | fp64 t16 | fp64 t1 | fp32 t16 | fp32 t1 |
|---|---|---|---|---|
| send:present, ms per pass | 22.16 | 306.5 | 11.62 | 162.2 |
| send:tile8f | 1.16x | 1.28x | 1.27x | 1.42x |
| send:tile16f | 1.20x | 1.16x | 1.29x | 1.37x |
| send:tile8f, cache-resident data | 1.86x | 1.79x | 1.93x | 1.94x |

It gains less than the forward because the accumulators are 4 rows instead of 40, and because each edge reads
40 KB of another node's dE/dout rows (42 MB for 1080 atoms in fp64). This pass is the engine's separate sender
pass (asymmetric lists, halos; #293). In the fused path the sender kernels share the edge's weights with the
receiver, so the measured gain is an upper bound there. The mirrored kernel differs from `send_group` at rounding
level (9.4e-16, 5.7e-7); the cause was not looked for.

**Receiver part: fuse per edge first, tile second (not measured).** Its outputs are per edge (dE/dT of each pair,
dE/dr), so tiling gives its outputs no shared registers.
- R1, per edge: evaluate the weights and their derivative in registers from the table row inside the kernel, and
  contract dE/dweights with the derivative chunk by chunk (one register accumulates dE/dr). The three scratch
  rows go (30 KB written and read back per edge in fp64). This needs all pairs of an instruction against one
  weight evaluation: one kernel per instruction where the registers allow (pairs + D1 + D2 + 6; the 3x7
  instruction needs two halves), as `recv_block` does today in blocks of 10 pairs.
- R2, per tile and chunk: keep the node's D2 dE/dout rows in registers across the tile's edges and hold the pair
  accumulators of the tile in an L1 block (tile x pairs vectors, one load and store per pair and chunk). This
  removes the 40 KB per edge of dE/dout traffic, the analogue of what the forward gained, at the price of about
  1200 accumulator loads and stores per edge in fp64.
- Rejected on operation counts, not tried: vectorising across the tile's edges with the channels as the
  reduction loop. Every table and feature row would have to be transposed (62 row vectors per edge and vector
  position through shuffles or gathers).

**Expected gain per pass (inferred from the forward's parts and the sender experiment, not measured):**

| pass | share of the conv backward (#284 profile, main before #287 and #289) | expected |
|---|---|---|
| spline evaluation (weights and derivative) | 17-28% | most of it overlaps with the kernels once fused, as in the forward, where fusion on top of tiling took the pass from 1.15x to 1.42x |
| receiver kernels | 37-46% | R1: 0-10% of the part (fusion alone gave -4% to +6% in the forward); R2: unknown, could be the larger step |
| fused sender | 18-27% | 1.15-1.3x of the part (measured bound above) |
| dE/dY scatter, `pair_T` | 2-4% | vectorised over the tile, small |

Together: 1.1-1.25x on the conv backward with R1, that is 3-7 ms of a 73.8 ms fp64 call. This is an estimate with
a wide margin, and the receiver decides it. The next step should be the receiver in this benchmark (`recv_block`
and `plan_recv` extracted the same way, R1 and R2 against them, 16 threads on an exclusive node) before any
backward work in the engine.

### Open risks

- The gain depends on the spline rows staying in L3: 1.22x in fp64 when they come from memory, and at the bar
  with all 36 cores busy. A disordered structure and the 10985-atom case should be timed in the engine change.
- Fewer bytes per spline column (#294) and the tile kernel act on the same bytes; their gains will not add.
- The first layer, other channel counts and higher l (#292) need their own kernel shapes; 7x7 uses every
  register of `v4`.
- The forward's bit identity was observed with GCC 13.3 and these flags. It rests on the compiler contracting
  the same products into FMAs in both kernels and has to be a test in the engine, per ISA build.
- Thread scaling past 16 threads was only sampled at 36.

## In the engine (added after the engine change, 15 November 2026)

The forward design above is in the engine as `TM_CONV_TILE` (`ConvOp::forward_tiled`, `tile_instr` in
`cpp/src/cpu/conv_host.hpp`; CHANGELOG #316). Where it differs from the design:

- The default is the bit-identical (`:order`) kernel, `TM_CONV_TILE=1`; the faster order is `TM_CONV_TILE=2`, opt-in
  (0.1-1.4% of a call in the engine).
- The fp64 spline path reads the packed rows of #294 (double A, B; float C, D) and converts C and D with one
  `vcvtps2pd` from memory. `__builtin_convertvector` there cost 17% per call in the v3 build.
- Patterns: the dense kernel of every shape up to 7 x 7, the three sparse kernels above, and a run-time pattern kernel
  per shape for every other pattern (same sums, so also bit-identical). l = 4 blocks, channel counts that are not two
  whole vectors and two instructions on one output block keep `fwd_block`.
- Materialised weights are read in place; blocked exact radial rows are copied into the tile's scratch.
- The base build keeps `fwd_block` by default in fp64 only (in fp32 the tiles were 4% faster there).
- Measured in the engine (job 61814599): conv forward 1.3x (fp64) and 1.6x (fp32) at 1080 atoms, 16 threads; per call
  -5.0 to -7.1% (fp64) and -8.5 to -11.3% (fp32) against main.

## Jobs

| Job | What |
|---|---|
| 61719955 | `dump_layer.py`: instruction list, edge list, spline grids (61719675: first attempt, wrong grid guess) |
| 61720088, 61720348, 61720474, 61720595, 61730687, 61730765 | builds, agreement checks and trial timings on shared nodes (not evidence) |
| 61720328 | first exclusive-node run, earlier version of the benchmark (same conclusion) |
| 61730766 | the exclusive-node run of this version: every number above |

Logs: `scratch/2026-11/cpu-wave1/cpu-316-edge-tiles/` on the BlueBEAR project folder
(`tm-cpu-316-edge-tiles-61730766.out`).

## Not verified

- Nothing was run in the engine: no model-level result, no whole-call timing with a tiled kernel.
- One CPU (Ice Lake 8360Y), one compiler (GCC 13.3), one layer, one structure (plus synthetic edge lists).
- The first conv layer, the `base` build, channel counts other than 128, attention or exact-radial weights.
- The receiver pass of the backward (design only) and the sender kernel inside the fused backward loop.
- The clock under the kernels (estimated with an FMA chain; `perf` is not installed on the nodes).
- Sizes other than 1080 atoms: at 10985 atoms the features and dE/dout no longer fit in L3.
