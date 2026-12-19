# One CPU domain per socket (#577): design and first measurements

#577 step 1 showed that on a two-socket CPU node, one LAMMPS rank per socket beats one rank over both sockets by
4–8% (fp64) and 11–13% (fp32) at 11k–1M atoms, with the halo exchange at 0.2–2.5% of a call. This is the first
increment of the Python side: `DomainSystem` (`turbomace.domain_decomposition`) on the CPU.

## What runs now
- **One process per domain**, typically one per socket, in a `gloo` group:
  `init_from_slurm("gloo", device="cpu")`, a CPU model (`load(..., device="cpu")`), then
  `DomainSystem(tm, DistributedAtoms.from_replicated(at, Grid(cell, P, r_max + skin), rank, "cpu"), Comm())`.
  `compute()` and the lower-level MD loop `run_md(dom, ...)` work as on CUDA.
- **Launch:** for example on a 2 × 48-core node, `srun -n 2 -c 48 --cpu-bind=cores -m block:block`, with
  `OMP_NUM_THREADS=48 OMP_PLACES=cores OMP_PROC_BIND=close`. Each process's threads, and so its first-touch
  memory, stay on its socket.
- **Results** equal one process on the whole structure to rounding: energy, forces and stress to 1e-11 relative
  in fp64, and an NVE run with migrations to 1e-8 Å (`tests/domain_decomposition/test_domains_cpu.py`).
- **Not yet:** polar and MACELES models (the CPU engine's long-range all-reduce, `Engine::set_halo_allreduce`,
  has no Python binding), `md(domains=)` / `relax(domains=)` / the capability table (they still say "needs CUDA"),
  and Metal.

## Design
- **Process per socket, not domains in one process.** The issue left this open. One process per socket reuses
  everything the CUDA path already has: `Grid`, `DistributedAtoms`, migration, rebalancing, checkpoints and the
  MD and relaxation drivers. It also gets NUMA placement from the OS, with no NUMA-aware allocator: each process's
  threads are bound to its socket, so its pages are first touched there. Two domains in one process would need
  two engines run concurrently from one process, a second OpenMP pool, and a shared-memory halo. That is more
  work, and it is only worth it if the gloo exchange turns out to cost too much.
- **The halo is the one LAMMPS drives (`Engine::set_halo`)**, through its existing Python binding: the engine
  packs each layer's owned rows into its own buffer and calls back with NumPy views. Column chunks use the same
  `halo_buffer_mb` rule as CUDA, so every rank runs the same message rounds.
- **Transport: shared memory when every rank is on one node** (`domain_decomposition/shm.py`, the default), else
  `Comm.exchange` through gloo. Through gloo each message is a TCP round trip over loopback, and the exchange cost
  5-10% of a call (first measurements below).
  - Each rank maps one outbox file in `/dev/shm` and every peer's. A rank copies the segments its peers need into
    its outbox (at the engine buffer's offsets), publishes the exchange's sequence number in the file's header,
    waits for its neighbours' numbers, and copies its segments straight out of their outboxes. One `torch` copy on
    each side, on the rank's own threads.
  - Two buffers alternate, so no acknowledgement is needed: a rank rewrites a buffer only after every neighbour has
    published the next exchange, which each does only after reading the previous one.
  - Segments pair as in `Comm.exchange` (the k-th non-empty segment one rank sends to another is the k-th that one
    receives), checked with sizes at each build.
  - The ordering argument (data copies, then the header store; the reader loads the header, then the data) relies on
    x86-64 TSO, so the transport is off elsewhere. Each file is unlinked as soon as every rank has mapped it, so
    nothing is left in `/dev/shm`, even after a crash.
  - `TM_DD_SHM=0` keeps gloo. Ranks on several nodes always use gloo (no mixed transport yet).
- **Engine change: `set_halo` and `clear_halo` keep a graph they do not invalidate.**
  - On CUDA the driver installs its halo for each call and clears it after, so the model can be used elsewhere in
    between. On the CPU both calls dropped the engine-owned graph (`prepare_graph`), which would mean rebuilding
    it on every call.
  - The graph's node order depends on the halo only when the ghosts are split off (`TM_SKIP_GHOSTS`, on by
    default), and then only on the receive rows. So the engine now drops it only if the split changes or the
    receive rows differ from those it was built with.
  - `compute()` already refuses an owned graph whose split does not match the installed halo, so a foreign call
    with the halo cleared still cannot use it. The LAMMPS paths call `set_halo` only with a new graph version, so
    they are unaffected.
- **CPU neighbour list:** the CPU search has no `receiver_limit`, so the driver keeps only edges into owned atoms
  itself, and converts the image shifts to int32 for `prepare_graph`.
- **`init_from_slurm(device="cpu")`** is opt-in. The default still selects this process's GPU, even with `gloo`.

## Remaining steps
1. ~~Expose `md(domains=)` and `relax(domains=)` on the CPU.~~ Done: `execution._device` / `_model`, the capability
   table, and a guide section ("Run domains on the CPU sockets").
2. ~~Polar and MACELES models.~~ Done: `Engine.set_halo_allreduce` is bound for the CPU engine.
3. ~~Measure at 1M atoms and decide the small-system default.~~ Done (below). Ice Lake is still unmeasured.
4. ~~Cut the exchange.~~ Done with the shared-memory halo (below). What is left at small sizes is on the compute
   side: the ghost rows (2,746 per 5,488 owned at 11k atoms) cost more than the second socket gains. Overlap of the
   exchange with interior work would now save at most the remaining 1-2% (the "spin" column is mostly imbalance).

## Measurements
Job 1007566, `ncr-cpu` (2 × 48-core Xeon Platinum 8568Y+, 2 NUMA nodes), FCC Cu, `~/models/mp-0-medium.tmace`,
`bench/domain/cpu_sockets.py`. Each value is the mean of two interleaved repeats of the median time of one
`compute(forces, stress)` (the slowest rank's), with the graph reused.
- **one:** 1 process, 96 threads.
- **two:** 2 processes × 48 threads, one per socket (`srun -n 2 -c 48 --cpu-bind=cores -m block:block`).
- **halo:** rank 0's time in the exchange callbacks, including any wait for the other rank.

| atoms | precision | one (ms) | two (ms) | one/two | halo (ms, % of two) | one/(two − halo) | ghosts/rank |
|---|---|---|---|---|---|---|---|
| 10,976 | fp64 | 140.4 | 164.8 | 0.85 | 16.7 (10%) | 0.95 | 2,746 |
| 10,976 | fp32 | 71.6 | 80.9 | 0.89 | 8.1 (10%) | 0.98 | 2,746 |
| 100,800 | fp64 | 1280.3 | 1270.2 | 1.01 | 70.8 (5.6%) | 1.07 | 11,778 |
| 100,800 | fp32 | 624.0 | 618.1 | 1.01 | 34.7 (5.6%) | 1.07 | 11,778 |

- The energies of one and two agree exactly in fp64 and to 1.1e-5 eV (2.5e-10 relative) in fp32.
- **Without the exchange, the compute side gains what step 1 measured** (1.07 at 100k atoms; LAMMPS got
  1.04–1.08 in fp64). The gloo exchange, however, costs 5–10% of a call, against 0.2–2.5% in LAMMPS. So two
  sockets only break even at 100k atoms and lose at 11k. Step 4 is therefore needed before this mode is useful.
- fp32 does not repeat step 1's 11–13% gain at the compute side (1.07). This needs a look at 1M atoms.
- Per call, one Python process is faster than LAMMPS's step-1 runs: 140 ms against 163 ms per step at 11k fp64,
  and 1280 ms against 1449 ms at 100k fp64. LAMMPS also rebuilds neighbours.
- **Trap:** with `MKL_NUM_THREADS=1` in the environment, torch sets the main thread's OpenMP count to 1, so the
  CPU engine ran single-threaded: 10.2 s for the 11k fp64 call instead of 0.14 s. The benchmark now stops if the
  engine's thread count differs from `OMP_NUM_THREADS`.

### Shared-memory halo (job 1008875)
Same node type, script and method (`logs/bench577b.sh` in the worktree: one, two through gloo and two through
shared memory interleaved, twice). **halo:** rank 0's time in the exchange callbacks; for shared memory, **spin**
is the wait for the other rank to publish (mostly imbalance) and **copy** the copies in and out.

| atoms | precision | one (ms) | two, gloo (ms) | one/two | halo (ms) | two, shm (ms) | one/two | halo (ms) | spin / copy (ms) |
|---|---|---|---|---|---|---|---|---|---|
| 10,976 | fp64 | 140.6 | 163.2 | 0.86 | 17.1 | 149.1 | **0.94** | 1.4 | 0.4 / 1.0 |
| 10,976 | fp32 | 71.7 | 81.0 | 0.89 | 9.1 | 75.6 | **0.95** | 1.6 | 1.1 / 0.5 |
| 100,800 | fp64 | 1281.1 | 1272.0 | 1.01 | 72.5 | 1234.1 | **1.04** | 16.3 | 13.2 / 3.0 |
| 100,800 | fp32 | 623.0 | 614.3 | 1.01 | 35.4 | 593.1 | **1.05** | 4.6 | 3.1 / 1.4 |

- The exchange itself (copies) is now 0.5-3 ms a call, against 9-72 ms through gloo: 0.1-0.7% of a call.
- Energies equal the gloo run's exactly (fp64, and fp32 to the same 1.1e-5 eV as one process).
- **100k atoms:** two sockets now beat one by 4% (fp64) and 5% (fp32), close to the 1.07 the compute side allowed.
- **11k atoms:** still 5-6% slower than one process. The halo is no longer the cause: two minus its halo is about
  148 ms against one's 141 ms, so the ghost work outweighs the second socket here. A small-system default of one
  process (step 3) stands.

### Sizes and the small-system default (job 1008918)
One against two (shared memory), same node type and method (`logs/bench577c.sh` in the worktree); 1M atoms is
63 x 63 x 63 cells, one warm-up and three timed calls.

| atoms | precision | one (ms) | two (ms) | one/two | halo (ms) | ghosts/rank |
|---|---|---|---|---|---|---|
| 32,000 | fp64 | 401.9 | 392.5 | 1.02 | 1.3 | 5,591 |
| 32,000 | fp32 | 192.9 | 189.4 | 1.02 | 0.8 | 5,591 |
| 55,296 | fp64 | 703.2 | 683.4 | 1.03 | 1.8 | 8,046 |
| 55,296 | fp32 | 339.5 | 328.7 | 1.03 | 1.0 | 8,046 |
| 1,000,188 | fp64 | 12,710 | 12,302 | 1.03 | 13.2 | 55,569 |
| 1,000,188 | fp32 | 6,329 | 5,993 | 1.06 | 7.0 | 55,569 |

- With the 11k and 100k points above, two sockets win from about 20k atoms (10k per rank) and gain 2-6% above it.
  LAMMPS's step 1 gained 4-8% (fp64) and 11-13% (fp32) at the same sizes; the halo is no longer the difference
  (0.1-0.4% of a call here), so the rest is in the per-call Python work and the compute side. Not pursued further.
- Peak memory at 1M atoms in fp64: 121 GB for one process, 65 GB per rank for two (`sacct` MaxRSS).
- **Small-system default:** a process cannot hand its work to another one, so the default is a warning:
  `md`/`relax(domains=)` on CPU ranks warn on rank 0 below `CPU_MIN_ATOMS_PER_RANK` (10,000) atoms per rank
  (`domain_decomposition/execution.py`); the guide says to run one process over all cores below that.
- Not measured: Ice Lake (the issue's node). NCR has only 8568Y+ CPU nodes.
