# Intel Gaudi2 (in development)

TurboMACE has a native backend for Intel Gaudi2 cards (HPUs). The whole network, the edge geometry, the
forces and the virial run on one card as model-specialised TPC kernels and MME GEMMs, in float32; the host
builds the neighbour list and assembles energies in float64. It is in development: it runs MACE-MP-0 medium,
MACE-MH-1, MACE-OFF23 small and MACE-OMOL-0 extra large, and the open work is tracked in GitHub issues #150 (backend) and #187 (models).

## Using it

```python
import turbomace as tm
from turbomace.ase import TurboMACECalculator

model = tm.load("model.tmace", device="hpu", precision="fp32")   # a turbomace.gaudi.GaudiModel
res = model.compute(atoms)                     # energy, forces, stress, as on the other devices
res = model.compute([a, b, c], node_energy=True)   # a batch, with atomic energies
atoms.calc = TurboMACECalculator(model)        # ASE, with the calculator's Verlet-skin list

from turbomace.md import MD, NVE
from turbomace.relax import NoCell, Relaxation
runs = MD(model, ensemble=NVE()).run([atoms], temperature=300, steps=1000)   # TurboMACE's batched drivers
relaxed = Relaxation(model, cell=NoCell()).run(structures, fmax=0.02)
```

By default, the batched drivers and the torch-sim wrapper call `GaudiModel.compute_torch`, which takes CPU tensors:
positions, velocities and the integrator stay in host memory, and each step sends the neighbour graph to
the card (the grouping is reused until the skin list is rebuilt). Skin lists of fewer than 2^17 listed edges
(about 1,500 atoms of a dense solid with MP-0 medium) keep their edges on the card from one rebuild to the
next and form each step's edge vectors and spline locations there from the atoms' displacements, so a step
uploads only the displacements (`TM_GAUDI_DGEO=0`, or `model.device_geometry = False`, turns this off). Larger
lists send only the edges inside r_max, compacted on the host.

For these larger lists a rebuild stalls one step on the host. At 97,556 atoms (MP-0 medium, ASE velocity Verlet,
0.5 Å skin, 8.4M listed edges, step 0.41 s) it costs 0.26–0.35 s extra (gaudi001, 24 November). That is the
neighbour search, the grouping in `graph_prep_edges` (~0.1 s) and the per-edge gathers into the stored order. The
gathers move rows as opaque items and run on up to 8 threads from 2^20 rows (`take_rows`); with numpy's fancy
indexing the `(E, 3)` image shifts alone took 0.36 s, and the stall was 0.70–0.99 s. `SkinGraphBuilder` keeps the
native search's int32 indices and image shifts instead of copying them to int64/float64 and back. Through ASE the stall
remains; the device-resident loops below build the next list in the background on this path too (#168).

To try the card integrator through the regular MD driver, opt in on one model (#168).

```python
from turbomace.md import Bussi, MD, NVT

model.resident_md = True
md = MD(model, ensemble=NVT(Bussi(tau=20.0)), noise="hash", skin=0.5,
        timestep=1.0, log_interval=10, trajectory_interval=50, seed=5)
results = md.run(structures, steps=1000, temperature=300.0)
```

This experimental switch defaults to `False` pending card qualification. It applies to fixed-cell NVE and
constant-temperature Langevin or Bussi NVT with `noise="hash"`, positive skin and one positive temperature
per batch. MD retains its initial force calculation, absolute step numbers, structure IDs, logging, stress,
trajectory and result objects. Positions and velocities on the card use float32 displacements and velocities,
so trajectories can differ from host integration by rounding. The driver stages output until the batch succeeds.
If it detects a runaway or non-finite result, it retries from the initial state with the host integrator.
Unsupported requests use the regular host integrator, including constraints, heat tracking, biases, ramps,
callbacks, replica exchange, dispersion, charge or spin features, host force terms and harmonic mapping.

The direct methods below mutate the input structures. `MD.run` leaves them unchanged.

`model.md_nve(atoms, steps, timestep=1.0, skin=0.5, log_interval=0)` runs velocity Verlet (NVE) with the
displacements and velocities resident on the card. Each step does:
- the kicks and drift as small kernels;
- a 16-byte-per-atom read-back for the exact skin check;
- the force step as a replayed launch plan.

It updates `atoms` in place and returns `(step, E_pot, E_kin)` entries. It follows ASE's `VelocityVerlet` to 2e-7 Å
over 100 steps and is 8–22% faster per step (864 and 108 atoms). Lists that do not use the device geometry (above
`DGEO_MAX_EDGES` listed edges, or with it switched off) take the host-geometry path: u and the velocities stay on the
card and the integrator runs there. The host uses the same displacement download for the skin check, the live edges
from x0 + u and the trajectory. Bussi reuses its velocity download for logging. FIRE takes the pinned force rows
returned by the force calculation. It raises `ValueError` for dispersion, charge/spin features and host terms (ZBL,
density sums), whose forces are not all in the card's force buffer.

`md_nve` also takes a list of structures (#168): they run as one block-diagonal skin list, each with its own cell
and periodicity, every list is rebuilt when any atom has moved half the skin, and one log per structure comes back. A
batch follows each structure run alone to 1e-7 Å and 1e-6 eV over 30 steps at 1500 K, on both geometry paths. On
gaudi002 (MP-0 medium, 300 K, 0.5 Å skin, time per step of the batch against the sum of separate runs): 8 × 108
atoms 7.0 against 10.4 ms (device geometry), 32 × 108 atoms 16.9 against 41.1 ms and 8 × 864 atoms 33.3 against
39.4 ms (host geometry). `relax_fire` takes a list too: each structure keeps its own FIRE state and stops on its own
(a live mask), taking the steps of its run alone (rattled 108-atom cells to 0.05 eV/Å: 8 in 0.26 against 0.45 s
run one at a time, 32 in 0.84 against 1.76 s). `md_nvt` takes a list as well and follows `MD(model, NVT(...),
noise="hash")` on the same list with Langevin and with Bussi (each structure's atoms keyed by its index in the batch,
the centre-of-mass motion removed per structure, Bussi's factor per structure; 2e-7 Å over 40 steps). With
torch-sim,
wrap the model as usual (`TorchSimModel(model)`) and keep the state on `device="cpu"`; a 20-step torch-sim NVE
run follows the CPU engine's to 1e-5 Å.

`model.md_nvt(atoms, steps, thermostat, temperature_K, timestep=1.0, skin=0.5, log_interval=0, seed=0,
fix_com=True, step0=0)` does the same with `turbomace.md.Langevin` (BAOAB) or `turbomace.md.Bussi`. Its random numbers
are `turbomace.md`'s counter-based ones (`noise="hash"`), so it follows `MD(model, NVT(thermostat), seed=seed,
noise="hash")` step for step (1.5e-7 Å over 40 steps across rebuilds); `step0` continues a run with the numbers an
unbroken one would draw. A continued run takes the supplied velocities as they are. With `fix_com=True`, Langevin
removes the centre-of-mass motion in its thermostat step, including any supplied momentum and force impulse.
Per step it costs 0.1–0.3 ms more than `md_nve` (108 atoms 1.39 / 1.43 ms, 864 atoms 4.93 /
5.09 ms for Langevin / Bussi, against 2.7 and 7.2 ms through `turbomace.md.MD`). Other thermostats and barostats
still go through `turbomace.md.MD`.

`model.relax_fire(atoms, fmax=0.01, steps=1500, optimizer=None, skin=0.5)` relaxes one structure at fixed cell
with `turbomace.relax.FIRE`, the displacements resident on the card. It takes the same steps as
`Relaxation(model, optimizer=FIRE(), cell=NoCell())` (positions agree to 1.5e-7 Å) at 1.82 against 2.73 ms per
step for 108 atoms and 4.90 against 8.15 ms for 864.

The three device-resident loops prepare the next skin list on a background thread once an atom has moved 0.6 of
half the skin and swap it in at 0.8 of it (waiting for the thread if needed, so runs repeat bit for bit), so a
rebuild (about 12 ms at 864 atoms) no longer stalls a step:
`md_nve` at 864 atoms takes 4.8 ms per step against a card step of about 4.1 ms (`model.resident_async_rebuild =
False` rebuilds in line; `model.last_resident_stats` counts rebuilds and swaps). On the host-geometry path the thread
only groups the next list (`GaudiModel.group_skin_list`, which writes no model state) and the grouping is installed
at the swap. Measured on gaudi002 (2 December, one card, 18 CPUs, MP-0 medium, NVE at 300 K, 1 fs, 0.5 Å skin), extra
time of a list step over the median step:

| Atoms | Median step | In-line rebuild | Asynchronous swap | Mean step, async / in-line |
|---|---|---|---|---|
| 864 (device geometry) | 4.5 ms | +41–72 ms | +1.5–26 ms (mostly < 2) | 4.82 / 6.73 ms |
| 2,916 | 16.3 ms | +57–62 ms | ≤ +2.4 ms | 16.8 / 17.6 ms |
| 10,976 | 55.4 ms | +214–242 ms | +0–3 ms (two at +17–19) | 62.9 / 67.3 ms |
| 97,556 | 442–461 ms | +583–717 ms | +1–54 ms | 468 / 486 ms |

One or two steps per build run slower while it runs, all of it in their host preparation of the live edges (at
10,976 atoms 4–10 ms rising to up to 87 ms). Neither capping the build's threads nor a shorter GIL switch interval
changes this. About half of it at 10,976 atoms was the runtime starting new threads for every threaded host phase:
each start maps a stack under the address-space lock, which queues behind the build's page faults. The host phases
now run on persistent workers, one set per calling thread (`TM_GAUDI_POOL=0` for the old behaviour). In one process,
alternating blocks of 300 steps at 10,976 atoms, the slowest overlapped host preparation fell from 83–91 to 32–38 ms
(slowest step 128–136 to 84–91 ms), and the idle steps' host preparation from 5.2–5.4 to 3.5–3.8 ms. At 97,556 atoms
every step's host preparation fell from 42 to 26 ms (median step 415 to 400 ms), but the overlapped steps' excess is
unchanged there (host preparation up to ~110 ms against 26 ms idle, about 85 ms extra per build). At that size the build
holds the GIL for part of it: with `tune_host_malloc` on, as in `md_nve`, a ticker on the main thread waits 12–15 ms
about three times per build (13 waits over 10 ms in four builds, roughly 45 ms per build; under 5 ms at 10,976 atoms).
The waits near the end of the skin-list phase are NumPy work in `SkinGraphBuilder.__call__` after the native list, and
they remain when every allocation comes from the main heap (`mallopt`, a control only). Those at the end of the
grouping are frees of temporaries that glibc mapped outside the heap, and they vanish in that control. The rest of the
excess is not identified. At 97k the swap step also frees the previous list, about 28 ms: the thread
allocated its large arrays, and glibc maps those outside the heap, which `tune_host_malloc` does not change.
`MALLOC_ARENA_MAX=1` avoids that (swap 7 ms) but slows every step's host preparation from 36 to 76 ms, so it does not
pay. At 97k the host preparation also varies between processes on a shared node (36–95 ms): compare only within one
process. Swapping at 0.8 of half the skin also makes lists shorter-lived (13 against 8 lists in 120 steps at 97k).

`relax_fire` updates `atoms` and returns a dict (energy, forces, fmax, steps, converged, rebuilds), or one per
structure for a list. Other optimisers and variable cells still go through `turbomace.relax`.

`device="hpu"` needs `precision="fp32"` and the default spline options (`radial="spline"`, default
`spline_tol`); it raises `ValueError` otherwise, and `NotImplementedError` at load for programs it cannot
run yet, with the reason.

## Requirements

- An Intel Gaudi2 card with the Habana driver and SDK (tested with 1.24.2): `libSynapse.so`, the headers
  in `/usr/include/habanalabs/`, and `tpc-clang` (the `habanalabs-tools` package), which compiles the
  model's kernels when it is loaded.
- No PyTorch-HPU bridge is needed; the backend uses the Synapse C API directly.
- The runtime libraries: `TURBOMACE_GAUDI=ON pip install .` installs them in `turbomace/gaudi/lib`; in a
  checkout, `bash bench/gaudi/build.sh` builds them into `build/gaudi/` (the most recently built copy is
  used, or `$TM_GAUDI_LIB_DIR`).

On ASU Sol, inside a `gaudi` allocation:

```bash
salloc -p gaudi -q public -N1 -n1 --gpus=1 -c 18 -t 4:00:00
source scripts/cluster/sol_gaudi_env.sh        # environment, Habana logs on scratch, reports the card
bash bench/gaudi/build.sh
python -m pytest tests/backends/gaudi          # marker "gaudi"; skipped without a card
```

The card is chosen from `HABANA_VISIBLE_MODULES`, or from Slurm's `SLURM_JOB_GPUS` mapped to module ids
through `/sys/class/accel/accelK/device/module_id`; all cards of a node are visible to every job, so the
backend never assumes module 0. `device="hpu:N"` (or `TM_GAUDI_CARD=N`) takes the job's N-th card; one
process serves one card, so use one process per card.

### Several cards: batches of structures

`turbomace.gaudi.MultiHPU` spreads a batch over the job's cards, like `MultiGPU` on CUDA. It starts one worker
process per card, each loading the model once, splits the batch by estimated card work (largest first) and returns
the results in input order. It works wherever `MultiGPU` does:

```python
from turbomace.gaudi import MultiHPU
from turbomace.md import NVE

with MultiHPU("model.tmace") as pool:           # every assigned card; or cards=[0, 1]
    res = pool.compute(structures)              # the TurboMACE.compute layout
    relaxed = pool.relax(structures, steps=200)
    traj = pool.md(structures, ensemble=NVE(), temperature=300.0, steps=1000)
```

- **How it talks to the workers.** The workers are subprocesses (`python -m turbomace.gaudi._hpu_worker`) that talk
  to the caller over socket pairs. A script that uses MultiHPU needs no `if __name__ == "__main__"` guard.
- **Pickling.** Structures, options and results are pickled. A `callback` must be picklable, and it runs in the
  worker. An unpicklable option raises `TypeError`.
- **Split.** A batch is split by estimated card work, not atom count (#408): atoms plus 1/13 per expected edge
  within r_max (`turbomace.gaudi.multi.work_estimate`, from the density). On one card an atom costs about 1.04 µs
  and an edge 0.082 µs, so the weight is 1/13 per edge. On 2 cards, 4 bulk Cu and 4 sparse gas cells of 864 atoms, interleaved, ran one-shot
  `compute` in 21.5–22.6 ms instead of 27.1–28.1 ms (the atom split gave one card every bulk cell), with bitwise
  the same results. `pool.balance = "atoms"` splits by atoms as before.
- **Relaxations from a shared queue** (#408, opt-in). With `pool.relax_chunks = c` (c > 1), a relaxation is split
  into c work-balanced chunks per card, handed out largest first. A card that finishes takes the next chunk, and
  `return_stats` merges each card's chunks. Each chunk is a smaller batch, so this pays only when convergence is
  very uneven. On 2 cards (job 2085836), 3 chunks per card changed these:

  | Batch | Fixed split (`relax_chunks=1`, default) | 3 chunks per card |
  |---|---|---|
  | 8 × 864 Cu cells, alternating 0.3 Å and 0.005 Å rattles | 793–800 ms | 715–734 ms |
  | 20-step relaxation of 24 mixed Cu cells | 1103–1173 ms | 1404–1520 ms |
- **Pipelined workers** (#405, opt-in). With `pool.pipeline_atoms = n`, each worker runs its share of a `compute`
  in chunks of about n atoms through `GaudiModel.compute_pipelined`: one chunk's host work (neighbour list, graph
  arrays) overlaps the card's work on the previous one. Results keep the batch layout; they are bitwise those of one
  call per share unless a chunk holds a single structure (rounding level, about 2e-6 eV). The second copy of the
  model has its own buffers, so a worker needs about twice the device workspace of one chunk: keep n well below
  the share that fits one card. It needs CPUs: the two threads of a worker both do host work. Measured (gaudi008, job 2094305, MP-0 medium, fresh rattles per call):

  | Batch | Cards, CPUs per worker | `pipeline_atoms=0` | 3456 | 1728 |
  |---|---|---|---|---|
  | 64 × 864 Cu | 1, 9 | 437–466 ms | 280–284 ms | 282 ms |
  | 24 mixed Cu cells | 1, 9 | 288–317 ms | 203–252 ms | 171–176 ms |
  | 64 × 864 Cu | 2, 4 | 226–227 ms | 340–379 ms | 469–484 ms |
  | 24 mixed Cu cells | 2, 4 | 161–166 ms | 203–229 ms | 95–97 ms |
  | 64 × 864 Cu | 2, 8 (siblings) | 219–220 ms | 195–203 ms | |
  | 24 mixed Cu cells | 2, 8 (siblings) | 165–169 ms | 109–112 ms | |

  So set it when each worker has about 8 or more CPUs (a full node gives each of 8 workers 9 cores), and not on a
  small allocation split over several cards. The default stays 0.
- **Cards.** The calling process must not hold one of the pool's cards (no `GaudiModel` on that card in the caller).
- **Overhead.** On one card, measured against a `GaudiModel` in the caller: about 2 ms per batch of 16 × 108 atoms
  (10.5 against 8 ms), and nothing measurable at 4 × 864 atoms. `compute` sends each share as a few contiguous
  arrays instead of pickled `ase.Atoms` (#406): the caller's pickling of a 16 × 108 share takes 0.03 instead of
  0.33 ms. That is serial on the caller's thread, so it matters most on 8 cards; on 2 cards the wall time is the
  same either way.
- **CPU shares.** Each worker gets a disjoint share of the caller's physical cores, one CPU per core
  (`turbomace.gaudi.multi.cpu_shares`): its affinity, and `OMP_NUM_THREADS` and the BLAS thread counts set to the
  share's size (`split_cpus=True`). Hyperthread siblings are never split between workers: Slurm on Sol hands out
  whole cores, and siblings are numbered apart (`i` and `i + 76` on the Gaudi nodes), so the earlier contiguous
  cut of the CPU numbers gave one worker the siblings of another's cores. Against that cut, the core split is
  11–27% faster on 2 cards, 4–12% on 4 and 0–6% on 8 (gaudi003, job 1762763). Adding each core's second
  hyperthread to its worker was never faster (level on uniform batches, 5–11% slower on relaxations). The
  siblings left free also give the calling process room: confining the caller to the workers' CPUs made one-shot
  `compute` of mixed cells 1.5–3.6× slower (24 mixed Cu cells on 8 cards 43 → 145 ms), whatever its own thread
  counts, so do not pin the caller to exactly the workers' CPUs. When the shares would cover every CPU the caller
  may use (no hyperthreading, or a booking of one thread per core), `MultiHPU` holds the last core back for the
  caller (`reserve_caller=True`, `turbomace.gaudi.multi.caller_reserve`; the held CPUs are in `caller_cpus`). On
  Sol's default bookings the siblings stay free and nothing is held back. On 2 cards with the caller on 9 cores,
  one thread each, holding a core back changed neither one-shot `compute` nor a relaxation of 12 mixed Cu cells
  beyond the node's noise (213–238 against 218–269 ms; 814–864 against 789–908 ms; job 2085836). The slow case
  above was seen with 8 workers. Without any shares, two workers running every host thread pool on all of a
  16-CPU job made 2 cards 1.3–3.2× slower than one (job 1657667). One card stops gaining CPUs at about 19 cores.
- **Scaling** (MP-0 medium, gaudi001, all 8 cards and 152 CPUs, job 2348116, 24 November, `gaudi_dev` cb21adad,
  after #404 and #406; medians of 8 calls, relaxations of 3; against one card with 19 cores, whose repeat in a
  second pool agreed within 2%; `build/gaudi/multi/multi_hpu_scale.py`):

  | Batch | 1 card | 2 cards | 4 cards | 8 cards |
  |---|---|---|---|---|
  | 64 × 864 atoms | 373 ms | 2.00× | 3.73× | 6.21× (60 ms) |
  | 16 × 864 | 92.8 ms | 1.91× | 3.46× | 4.87× |
  | 256 × 108 | 92.1 ms | 1.93× | 3.50× | 5.24× |
  | 32 × 108 | 14.4 ms | 1.66–1.77× | 2.36× | 2.81× |
  | 24 mixed Cu cells (one-shot) | 232 ms | 1.82× | 3.36× | 5.24× |
  | 20-step relaxation, 24 mixed Cu | 1.72 s | 1.83× | 2.77× | 4.51× |
  | 20-step relaxation, 12 mixed Cu | 0.87 s | 1.57× | 2.75× | 2.89× |

  Shares give bitwise the one-card results, or differ at rounding level as described under "Results". With 9
  cores, as each of 8 workers gets, one card takes 399 ms for 64 × 864, so 8 cards reach 6.6× of a card with the
  same CPUs. Twice the work per card does not change this: 128 × 864 atoms (16 cells per card) take 201 ms on 4
  cards and 117 ms on 8 (1.71×), about 6.35× of one 19-core card's 373 ms per 64 cells. What is left is host work
  per card with half the cores, not the caller. The caller's serial work on 8 cards (pack, send, unpickling replies, reassembly) is 1.0 ms of a 6.9 ms
  call for 32 × 108 and 1.7 ms of 31.6 ms for 32 × 864 (`build/gaudi/s1121/t_caller406.py`). The 2-card 32 × 108 figure is from a
  rerun in two warm pools (8.1–8.7 ms); the node run's first pool, still compiling recipes, gave 13.0 ms.
- **Scaling before #404** (gaudi003, all 8 cards and 152 CPUs, job 1762763, 17 November; medians of 8 calls,
  relaxations of 3; against one card with 19 cores). Batches of equal structures: 64 × 864 atoms 2.03× on 2 cards, 3.79× on 4,
  8.04× on 8 (478 → 60 ms); 16 × 864 2.30×, 4.23×, 6.26×; 256 × 108 2.28×, 3.93×, 5.68×; 32 × 108 1.74×, 2.37×,
  3.10× (14 → 5 ms). 20-step relaxations of 24 mixed Cu cells (256–4,000 atoms, 34k atoms) 1.96×, 3.46×, 6.09×;
  of 12 mixed cells 1.98×, 3.81×, 3.99× (the largest cell is a quarter of the atoms, so 4 cards is the limit).
  With 9 cores per card (an `-c 18`-per-card booking) the figures are within ~10% of these. One-shot `compute`
  of the 24 mixed cells: 2.00×, 2.24×, 6.04× (292 → 48 ms); repeated calls on the same single structure reuse its
  list, so one-structure shares (12 mixed cells on 8 cards) are not a fair measure.
- **Why more than N× on N cards (measured before #404's fix).** One card's time was not proportional to the
  batch: for 864-atom cells, 8 took 46 ms, 16 took 113 ms, 32 took 213 ms and 64 took 455–473 ms. A pool whose
  shares were 8 such cells gained from that, so 64 × 864 on 8 cards was 8.04× and 16 × 864 on 2 cards 2.30×. The
  cause was host memory: glibc gave each call's large temporaries back to the system and the next call
  page-faulted them in again. Since #404 one card runs these batches in proportion to their size (see "Speed and
  accuracy"), so the scaling figures above, all measured before it, overstate the multi-card gain for batches of
  more than about 8 such cells. Rechecked after it (job 2085836, 9 cores for the pool): 16 × 864 atoms 1.61–1.64× on
  2 cards, 64 × 864 1.68–1.72×, bitwise the one-card results. The full-node recheck is the first table above.
- **Results.** Each card's share gives bitwise the result it gives on one card when it takes the same paths as the
  whole batch. They differ at rounding level (up to 5e-6 eV, 7e-7 eV/Å) when a share is a single structure (the
  one-structure graph path), falls below `R1_MIN_EDGES` (radial path R0 instead of R1) or below `DGEO_MAX_EDGES`
  in a relaxation (device geometry).
- **Memory.** Device buffers grow to the largest batch a worker has seen and are kept. A worker that ran 64 × 864
  atoms (86 GiB) then ran out of memory on 48 mixed Cu cells (68k atoms), which fit alone in a fresh process
  (57 GiB). Since #403 such a call releases the kept workspace and is repeated once (see "Out of device memory"
  below). `MultiHPU.release_workspace()` frees every worker's workspace, and `MultiHPU.memory_report()` lists
  each worker's buffers.

### Several cards: one structure (domain decomposition)

`turbomace.domain_decomposition.DomainSystem` (see {doc}`large-systems`) runs one periodic structure over several
cards, one process per card, with a `GaudiModel` per process and gloo for the exchanges (#178):

```python
import os
from turbomace.gaudi.multi import pin_rank

rank, size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
pin_rank(rank, size)                                 # first: this rank's cores, thread pools sized to them

import torch.distributed as dist
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid
from turbomace.gaudi import GaudiModel

dist.init_process_group("gloo")                      # one process per card (RANK, WORLD_SIZE, MASTER_*)
tm = GaudiModel("model.tmace", card=rank)
grid = Grid(atoms.cell.array, size, tm.r_max)
own = DistributedAtoms.from_replicated(atoms, grid, rank, "cpu")
res = DomainSystem(tm, own, Comm()).compute()      # energy (all ranks), forces on this rank's atoms, stress
```

- **Default host exchange.** Each rank holds its domain's atoms and ghosts (atoms of the neighbouring domains within one cutoff).
  Edges go into owned atoms only. Before every conv whose input is not an element embedding, `GaudiModel`
  downloads that input, sends the owned rows the neighbours hold as ghosts, and uploads the ghost rows it
  receives (`GaudiModel.set_halo`). After that conv's backward, the ghost rows' gradients go back to their
  owners and are added. Only owned atoms get an energy seed (`set_owned_rows`); forces on ghosts go back to
  their owners at the end, as on CUDA.
- **Pin each rank to its own cores.** `turbomace.gaudi.multi.pin_rank(rank, size)` binds the process to its
  share (`cpu_shares`, one CPU per core) and sizes OpenMP, BLAS and torch thread pools to it. Without it, eight
  ranks each ran thread pools over all 152 CPUs. A call on 131k atoms then took 1.8 s, 1.4 s of it in
  oversubscribed copies in the gloo exchange, against 0.28 s pinned.
- **Accuracy.** Domain decomposition matches one card on rattled Cu cells, 2,048 atoms on 2, 4 and 8 cards
  and 131,072 atoms on 2, 4 and 8. The worst cases over all runs are 6e-9 eV/atom, 2.5e-6 eV/Å and
  2e-9 eV/Å³ (gaudi003, MP-0 medium).
  - **Other cases** (gaudi004, 2 cards):
    - a Cu/Ni alloy with 30% Ni, at 2,048 and 131,072 atoms: ≤4e-9 eV/atom and ≤2.3e-6 eV/Å; on 8 cards
      (gaudi001, 131,072 atoms) 2.3e-10 eV/atom, 5.3e-7 eV/Å and 3.8e-10 eV/Å³;
    - the exchange in column chunks (`halo_buffer_mb=0.05`): 2.2e-9 eV/atom and 2.5e-6 eV/Å;
    - models with host terms over the call's edges: density normalisation, and Agnesi radials with ZBL
      (`test_gaudi_domains.py`, synthetic 64-channel models against the same model on one card).
- **Not supported.** `set_halo` refuses models with dispersion, because D3 would run over owned atoms and ghosts
  alike.
- **Speed** (Cu fcc, energy, forces and stress per call, maximum over ranks, steady calls; gaudi001, job 2348116,
  24 November, `gaudi_dev` cb21adad; 1.05M atoms from gaudi003, job 1762763, 17 November):

  | Atoms | 1 card | 2 cards | 4 cards | 8 cards |
  |---|---|---|---|---|
  | 131,072 | 0.69 s | 0.49 s (1.41×, 71%) | 0.33 s (2.07×, 52%) | 0.25 s (2.73×, 34%) |
  | 442,368 | does not fit | | 0.94 s | 0.64 s (1.47× of 4 cards) |
  | 1,048,576 | does not fit | | | 1.68 s (6.2e5 atoms/s) |

  Percentages are parallel efficiency against one card. On 17 November the same runs gave 0.53, 0.35 and 0.28 s at
  131k atoms and 1.09 and 0.75 s at 442k. The efficiency is low mainly because the exchanges are staged through
  host memory (below); on-card exchange through HCCL is #433.

  A domain also holds its ghosts. At 131k atoms on 8 cards that is 13k ghosts for 16k owned atoms; at 1M it is
  48k for 131k. So small structures on many cards gain less.
- **Capacity.** One card's limit is about 256k atoms of a dense metal (#176). Eight cards run 1.05M atoms with
  179k atoms per card, ghosts included.
- **Current limits.**
  - Exchanges go through pinned host memory, with a sync before each.
    - **Forward:** one download of the conv input, then an upload of only the ghost rows (one contiguous run
      per element).
    - **Backward:** one download and one full upload.
    - **Share of the call:** at 1.05M atoms on 8 cards, host staging takes about 0.55 s of a 1.61 s call (row
      gathers 0.18 s, copies 0.28 s, gloo 0.12 s), and waiting for the card about 0.67 s.
    - **On 2 cards at 131k atoms** (gaudi004, `DD_PROFILE=1`): rank 0's 0.50 s call spends 0.245 s waiting for
      the card. Staging takes about 0.26 s: gloo 0.144 s, downloads 0.058 s, uploads 0.038 s, row indices
      0.021 s.
  - **HCCL, evaluated (#178 step 3).** HCCL works from TurboMACE's own Synapse runtime, without
    `habana_frameworks`: `libSynapse.so` exports `hcclGetUniqueId`, `hcclCommInitRank` and `hcclSend`/`hcclRecv`
    on a Synapse stream. The unique id goes through gloo (`build/gaudi/dd/hccl_smoke.py`).
    - **Measured** (two cards of gaudi004): data arrives intact at 33.7 GB/s from 16 MB up, and communicator
      setup is negligible.
    - **Grouped two-way exchange** (gaudi001, 24 November, `build/gaudi/dd/hccl_group.py`): every rank posts a
      send and a receive in each direction in one `hcclGroupStart`/`hcclGroupEnd`, in `Comm.exchange`'s direction
      order. On 2 cards both directions go to the same peer, as in the periodic 1×1×2 grid, so each pair carries
      two messages each way; HCCL matches them by posting order. Messages of 29 + 13 MB arrive intact in 1.27 ms
      on 2 cards (32 GB/s per rank) and 0.92 ms on an 8-card ring (44.5 GB/s); 1 + 0.25 MB take 0.09 ms. Two
      separate group rounds, one per direction, cost the same.
    - **What it would save.** One exchange of MP-0 medium's conv input (512 floats per atom) for 14k ghosts is
      29 MB, about 0.9 ms. Gathering and scattering the rows on the card and sending them through HCCL would
      remove most of the 0.26 s of staging, at most about 1.9× on 2 cards at 131k atoms. That is an upper
      bound: the gloo time includes waiting for the peer, and the on-card gather and scatter add card time.
      The experimental [direct exchange](#direct-domain-exchange) implements this design. The measurements
      above cover the underlying link. The end-to-end gain is still unknown.
  - Launch plans are off while a halo is set; they only apply below 2^17 edges anyway.
- **MD and relaxation.** `run_md(DomainSystem, ...)` and the public entry points take a `GaudiModel` once
  `torch.distributed` (gloo) is initialised and each rank is pinned. The entry points are
  `MD(model, ensemble=..., domains="auto").run(...)` and `Relaxation(model, ..., domains="auto")`; tensors stay
  on the host.
  - **Checks** (rattled Cu, NVE 2 fs, 0.5 Å skin): 40 steps on 2 and 8 cards follow the one-domain run to
    1.1e-7 Å, with the same energy drift (1.5e-6 eV/atom). Both runs rebuild their lists 3 times, so the
    agreement covers rebuilds and migration. 20 MD steps and a 15-step FIRE relaxation through the entry
    points on 2 cards agree with 1 card to 8e-8.
  - **Variable cell:** a FIRE relaxation with `ExpCell` from a 2% compression, where the domain virial drives
    the cell, follows the one-card run on 2 cards to within 1e-5 (`test_gaudi_domains.py`).

### Direct domain exchange

The experimental HCCL transport (#433) keeps convolution feature rows and their gradients on the cards.
The default `"host"` path above remains available with either build. To try HCCL, build with
`-DTURBOMACE_GAUDI=ON -DTURBOMACE_GAUDI_HCCL=ON` or run
`TURBOMACE_GAUDI_HCCL=ON bash bench/gaudi/build.sh`. This requires `hccl.h` and a `libSynapse` that
exports the HCCL group, communicator, send and receive functions. Restart all rank processes after rebuilding.

In the example above, replace the final call on every rank with the following block.

```python
domains = DomainSystem(tm, own, Comm(), halo_transport="hccl")
try:
    res = domains.compute()
finally:
    domains.close()  # on every rank, before destroying the Gloo group
```

A Gloo subgroup broadcasts the communicator ID. All ranks must request the same transport. The communicator
survives list rebuilds. The card gathers owned rows, exchanges them on the compute stream and writes them to
ghost nodes. In the backward pass each direction adds its share to the owner in order. A layer uses host
staging when any of its block widths is not a multiple of 64 floats or the common buffer budget fits fewer
than 64 columns. Gloo still carries atom data, final forces and small reductions. Communication errors propagate
to the caller. A failed transfer cannot safely switch protocols mid-call.

For qualification on an idle node, run the two-card parity test, then compare the same prepared Cu graph with
both transports on 2, 4 and 8 cards. The example uses the MP-0 medium fixture and 131,072 and 1,048,576 atoms.
Adjust `--nproc-per-node` for the allocation and omit the larger size if it does not fit.

```bash
python -m pytest -m gaudi tests/backends/gaudi/test_gaudi_domains.py -k two_domains_match_cpu
torchrun --standalone --nproc-per-node=2 bench/gaudi/ab.py --halo-cells 32 64 --calls 20
```

The benchmark alternates which mode runs first in each pair. Check that both tests ran before timing.
For every warm-up and timed pair, each rank must have one force vector per owned atom and a full stress
matrix in both modes. Empty domains contribute zero force rows. The host path must use no HCCL calls.
The card path must make a positive, consistent number of HCCL exchanges on every rank. Layers that use
host staging throughout may still be present. Check `hccl_exchanges_per_call` alongside the model layout.

Read `rank_stats` in rank order. Each entry gives the module ID, owned and ghost counts and named device
buffers retained after both modes. These bytes include reusable allocations from earlier sizes and
exclude recipe workspaces and binaries. Use a separate invocation per size to isolate the allocations.
Peak host RSS covers the whole process across both modes.

The report keeps both lists of slowest-rank times in seconds, median throughput, the maximum errors over all
pairs and ranks, and a paired bootstrap interval for the time ratio. An invalid measurement, parity failure,
slowdown or inconclusive timing returns nonzero. With fewer than two pairs or an interval crossing the 3%
slowdown limit, rerun the comparison with more pairs on an idle allocation. These commands still need
to be run on Gaudi2.

## Environment variables

| Variable | Effect |
|---|---|
| `TM_GAUDI_LIB_DIR` | Directory of `libtm_gaudi_rt.so` and the kernel glue library (default: the newest of `turbomace/gaudi/lib` and the checkout's `build/gaudi`) |
| `TM_TPC_CLANG` | The TPC compiler (default `tpc-clang` on `PATH`) |
| `TM_GAUDI_KCACHE` | Compiled-kernel and bundle-count cache (default `build/gaudi/kcache` for a checkout build, else `~/.cache/turbomace/gaudi/kcache`) |
| `TM_GAUDI_RCACHE` | Recipe disk cache directory; `0` turns it off (default next to the kernel cache) |
| `TM_NL_TIMING=1` | Print the phases of the host neighbour search |
| `TM_GAUDI_CARD` | Index of the job's card to use (what `device="hpu:N"` sets; default 0) |
| `TM_GAUDI_DGEO=0` | Skin lists: edge geometry on the host for every list size (default: on the card below 2^17 listed edges, #167) |
| `TM_GAUDI_D3=host` | Evaluate D3(BJ) dispersion on the host (float64, overlapped with the step) instead of on the card (A/B) |
| `TM_GAUDI_POOL=0` | Start new threads for every threaded host phase (neighbour list, graph preparation, live edges), as before #168, instead of persistent workers per calling thread. `Runtime.thread_pool(on)` switches it within a process (A/B) |
| `TM_GAUDI_MALLOC=0` | Leave glibc's malloc settings alone. By default a `GaudiModel` keeps freed host memory in the process heap from its first step of 2^18 edges (`M_MMAP_MAX=0`, `M_TRIM_THRESHOLD=INT_MAX`), so large batches stop page-faulting their temporaries on every call (#404). Any `MALLOC_*_` variable or `glibc.malloc` tunable set by the user also skips it |
| `TM_GAUDI_MEM_LIMIT=<GiB>` | Testing: cap the device bytes the runtime allocates; an allocation past it raises `GaudiOutOfMemory` as a full card does (#403) |
| `TM_GAUDI_POISON`, `TM_GAUDI_POISON_ONLY`, `TM_GAUDI_RCACHE_LOG` | Debugging: fill new device buffers with a value (all, or the named ones); print each recipe's cache key |

## Speed and accuracy

MACE-MP-0 medium, float32 on one card, against the fp64 CPU engine: 3–5e-8 eV/atom and at most 1.3e-6 eV/Å.
Warm `compute()` calls (gaudi001, 11 November 2026): 108 atoms 1.76 ms, 864 atoms 5.35 ms, 10,976 atoms
49.4 ms, 97,556 atoms 0.42 s (233k atom-steps/s). The first call at a new structure size compiles about 60
device recipes (cached on disk for later processes).

Host memory (#404): at its first step with at least `GaudiModel.MALLOC_MIN_EDGES` (2^18) edges, a `GaudiModel`
sets glibc's `mallopt(M_MMAP_MAX, 0)` and `mallopt(M_TRIM_THRESHOLD, INT_MAX)` for the process
(`turbomace.gaudi.runtime.tune_host_malloc`; `model.host_malloc_tuned` says whether it applied).
- **Why only from a large step.** Applied from the start, it made a process computing a 32-atom molecule run
  0.60 → 1.26 ms per call under `bench.suite`, reproducibly. A process that only runs small structures keeps
  glibc's defaults. Once applied, it stays on for the process.
- **Why.** By default glibc maps every large array with a fresh `mmap` and returns freed heap memory to the
  system. Every call then page-faults its neighbour-list and graph temporaries in again: 4 KB pages, since
  transparent huge pages are off on Sol.
- **Before.** Batches of 864-atom cells cost 6.5 ms per cell up to about 13 cells and 8.0–8.4 ms from 16 cells on.
  The point where it switched depended on the heap's history, so it varied between processes.
- **With the setting:** 6.3–6.5 ms per cell from 8 to 64 cells (job 2085836, gaudi003, MP-0 medium, one card, 18
  CPUs, medians of 5 calls):

  | Cells (atoms) | glibc default | heap kept |
  |---|---|---|
  | 8 (6,912) | 51.7 ms | 51.7 ms |
  | 16 (13,824) | 128.4 ms | 101.3 ms |
  | 32 (27,648) | 261.6 ms | 205.0 ms |
  | 64 (55,296) | 536.1 ms | 414.8 ms |

- **Unchanged:** 108 atoms (1.64 ms), 864 atoms (5.20 ms), 32 × 108 atoms (15.0 ms) and the single 97,556-atom
  structure (0.42 s).
- **Cost.** The process keeps memory it frees: host RSS 2.30 against 1.82 GiB after a 64-cell batch.
- **Turning it off.** It is process-wide. It is skipped when the user sets any glibc malloc variable
  (`MALLOC_MMAP_MAX_`, `MALLOC_MMAP_THRESHOLD_`, `MALLOC_TRIM_THRESHOLD_`, `MALLOC_TOP_PAD_` or `glibc.malloc`
  tunables). `TM_GAUDI_MALLOC=0` turns it off.

MACE-MH-1 (omat_pbe head), MACE-OFF23 small and MACE-OMOL-0 extra large (neutral, charged and open-shell
molecules) agree with the fp64 CPU engine to at most 6e-7 eV/atom and 4e-6 eV/Å. MH-1 runs 404 atoms in 8.1 ms
and 7,212 atoms in 110 ms per call (66k atom-steps/s): its density normalisation, ZBL and element-pair radial tables are evaluated on the host in float64. MACE-OFF23 small:
98,304 water atoms in 150 ms (655k atom-steps/s). MACE-OMOL-0 extra large: 1,536 atoms in 107 ms (14k
atom-steps/s).

## Experimental MACE-POLAR evaluation

`GaudiPolarModel` is an explicit opt-in for checking single-head MACE-POLAR programs on one card (#190).
The usual `tm.load(..., device="hpu")` path still refuses polar programs. Start with small systems
and compare to the CPU engine before using the results. Parity on a Gaudi2 is pending.

```python
from turbomace.gaudi import GaudiPolarModel

polar = GaudiPolarModel("polar-1-s.tmace")
result = polar.compute(atoms, node_energy=True)
print(result["charges"], result["dipole"])
print(polar.last_polar_stats)
```

The local network runs in float32 on the card. Its hidden states cross to the host once, in
element order with the same channel padding as the device kernels. The host restores the input order
and evaluates the field readouts and long-range terms in float64 using the PyTorch reference executor.
For forces or stress it sends the hidden-state derivatives back to the card. The card adds them to
the local energy derivatives before differentiating through the network. The direct position and strain
derivatives of the electrostatic stage are added on the host.

`compute` and the ASE calculator read the usual [polar inputs](polar.md) from `atoms.info`.
Pass `cells`, `pbc`, `total_charges`, `total_spins` and `external_fields` to `compute_graph` or
`compute_torch` (CPU tensors). The latter three default to zero charge, singlet and zero field.
The host stage uses autograd even inside inference mode. It runs synchronously for the whole batch.
Split large batches yourself. Recorded plans, domain decomposition, dispersion and resident MD are
unavailable on this path.

`last_polar_stats` records `host_seconds` from the completed downloads through the host calculation,
plus `download_bytes` and `upload_bytes` for the hidden states and their derivatives. Energy-only
calls have no derivative uploads. These counts exclude the card's ordinary input and output arrays.
To exercise the crystal, slab, open molecule and tiny-cell cases on a card, run the following after
building the Gaudi runtime. Omit the environment variable to use the synthetic program.

```bash
TM_GAUDI_POLAR_MODEL=polar-1-s.tmace python -m pytest -q -m gaudi tests/backends/gaudi/test_gaudi_polar.py
```

## Limits

- Programs: one radial op (Bessel, Gaussian or Chebyshev basis; no distance transform, Agnesi or Soft;
  element-pair radial inputs), harmonics up to l = 3, any correlation order, hidden irreps up to l = 2, any
  number of layers, element-dependent or agnostic contractions, density normalisation, ZBL, NonLinear (gate)
  blocks with scalar and gate counts that are multiples of 64, linear biases (also on element-dependent linears), joint (charge/spin) embeddings
  (features from `atoms.info`, or `features=` in `compute_graph`/`compute_torch`). Convs wider than their
  kernel's on-chip budget (512 channels for l = 0 inputs, 64 for l <= 2 inputs) run as channel groups.
  `check_program()` lists what a program needs that is missing.
- Channel counts that are not a multiple of 64 run zero-padded to the next multiple (exact; MACE-OFF23 small
  computes 128 channels for its 96), except in gates.
- Unsupported by the standard loader are attention blocks, polar models, harmonics above l = 3 and per-atom embedding features (`per: node`, read
  from `atoms.arrays` on the CPU and CUDA engines since #431; `check_program` lists them and loading raises
  `NotImplementedError`, because the rows come in input order and the card's nodes are sorted by element). Element-pair radials run on
  the R0 path only (no factorised hidden layers).
- D3(BJ)/D4 dispersion: `tm.load(path, device="hpu", precision="fp32", dispersion=tm.Dispersion(model="d3",
  method="pbe"))` (or `GaudiModel(program, dispersion=...)`) adds it to the card's results in `compute`, the ASE
  calculator and the MD/relax drivers.
  - **D3(BJ) without the three-body term runs on the card** (`turbomace/gaudi/d3.py`): coordination numbers,
    the pair term and the CN-mediated gradient as TPC kernels over 64-atom clusters and per-element site
    lists (kept until an atom moves by half the dispersion skin, allowing for cell strain), with no host round
    trip. It matches the host engine to about 1e-7 eV/atom and 2e-7 eV/Å.
  - D4, and D3 with the three-body (ATM) term, are evaluated on the host in float64 (the CPU engine's native
    code) on a thread while the card runs the network. `GaudiModel(..., dispersion_on_card=False)` or
    `TM_GAUDI_D3=host` keeps D3 on the host too.
  - Cost per `compute` call, MP-0 medium + D3(BJ) with the default cutoffs, Cu fcc (gaudi002, shared node):
    108 atoms 5.2 ms on the card against 10.5 ms on the host (2.4 ms without D3); 864 atoms 14.6 against
    42.6 ms (6.6 ms without); 6,912 atoms 67.3 against 274.2 ms (34.0 ms without). With the default 60 bohr (31.8 Å) pair cutoff every atom has about 11,000
    pairs in a dense metal, so D3 costs about as much as the network at these sizes; a shorter
    `cutoff={"disp2": ...}` cuts it with the cube of the radius.
- One card per process (`MultiHPU` for several). `memory_report()` lists the device buffers and `release_workspace()` frees the
  workspaces.
- Not planned for the card on its own: per-atom virials (`compute(atom_virial=True)` returns them on CPU, CUDA
  and Metal) and `radial="exact"` (both radial paths read spline tables, which agree
  with the exact radial MLP to 4e-8 eV/atom and 9e-7 eV/Å on the G0 fixtures).
- Size: MACE-MP-0 medium fits 256,000 atoms of a dense metal on one 96 GB card (Cu fcc 40³, 20M edges:
  89.5 GiB, 1.41 s per step), while 275,684 atoms (41³) run out of memory (#176). A structure that does not fit raises `turbomace.gaudi.runtime.GaudiOutOfMemory`
  (a `MemoryError`); the model stays usable, and the batched drivers retry with smaller batches.
- **Out of device memory** (#403). Buffers never shrink. The first call of each launch-plan key also keeps
  the buffers that grew while it recorded. So after larger or differently shaped calls, a call that fits on its
  own can run out of memory.
  - **Retry.** `compute`, `compute_graph`, `compute_torch` and the ASE calculator then release the workspace
    (`release_workspace`: buffers, launch plans, stored skin-list grouping) and repeat the call once. They emit a
    `TurboMACEWarning` once per model.
  - **No retry when the release frees nothing held before the call.** A call too large for the card fails
    at once, and the drivers' back-off takes over.
  - **Other cases without a retry:** under a domain-decomposition halo (the other ranks are mid-exchange) and in
    `md_nve`, `md_nvt` and `relax_fire` (device-resident state).
  - **Off:** `model.oom_retry = False`.
  - **Testing:** `TM_GAUDI_MEM_LIMIT=<GiB>` (or `model.rt.mem_limit` in bytes) caps the bytes the runtime
    allocates, so these paths can be tested on small systems.

Design notes, measurements and the experiments behind the kernels are in the
[Gaudi report](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/archive/reports/gaudi.md); the ranked speed-up ideas are in a
[separate list](https://github.com/SMTG-Bham/TurboMACE/blob/b884fcb5/archive/reports/gaudi-ideas.md). Both are kept at the commit that last contained them.
