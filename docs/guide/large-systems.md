# Simulate very large systems

Use this page for one structure that is too large or too slow for an ordinary run. One NVIDIA GPU can evaluate millions of atoms: the CUDA engine splits the calculation into tiles when it does not fit in device memory. For a structure that is larger still, or to make one large run faster, distribute it across several GPUs with domain decomposition. For batches of independent structures, use [Split independent structures across GPUs](multi-gpu.md).

## Run millions of atoms on one GPU

On B200 the mixed scalar and vector projection can use compensated TF32
on a full multispecies graph. A tiled evaluation keeps the previous
kernel. Check numerical differences when changing the tiling budget.

SM80 can overlap replacement of a CUDA graph with a force and stress
calculation for 2,048–4,096 atoms. Tiled calls keep the existing schedule.

For single-species fp32 spline models with density scaling, A100 can use
compensated TF32 in eligible linear layers before tiling. A change in graph
size or neighbour count can change rounding. See [accuracy](../accuracy.md).

Tiling is automatic on CUDA. Before each call the engine estimates the memory the whole structure needs. If that does not fit on the device, it evaluates the interaction layers in blocks of atoms (tiles). When device memory is still short, a large cell runs with [host tiling](#host-tiling), and other calls keep the tiles' inputs in pinned host memory (host offload). Your script does not change: `compute`, the ASE calculator, `MD` and `Relaxation` all use it.

```python
import turbomace as tm
from ase.build import bulk

model = tm.load("model.tmace", device="cuda", precision="fp32")
atoms = bulk("Cu", cubic=True) * (100, 100, 100)  # 4 million atoms
res = model.compute(atoms)
print(model.engine.memory_report()["tile_rows_active"])  # atoms per tile; 0 if untiled
```

Measured on one 80 GB A100 (SrTiO₃, MACE-OMAT-0 medium, energy, forces and stress):

| Precision | Untiled | Tiled |
| --- | --- | --- |
| fp32 | 1.60 million atoms | 25.7 million atoms |
| fp64 | 0.85 million atoms | 13.1 million atoms |

Later versions run wide layers in blocks of atoms, and make the spherical harmonics block by block where memory is short. The largest untiled cell is then 60 to 67% larger than before on a B200 and on a 40 GB A100 with MACE-MPA-0. The table has the older numbers for untiled calls.

Near the limit, a tiled call can keep about 2.6 KB per atom in pinned host memory (65.9 GB at 25.7 million atoms), so the node needs that much free RAM as well. Large cells of CUDA models use [host tiling](#host-tiling) instead where the model allows it, which takes less time and little host memory. Smaller cells in tiles usually need none. With MACE-MPA-0 on a B200 (183 GB), these are cells of up to 34.3 million atoms in fp32 and 18.3 million in fp64. 43.1 and 22.5 million atoms then needed 88 and 92 GB of host memory. See [Performance](../performance.md#single-gpu-capacity-and-multi-gpu-scaling) for the protocol.

- Only CUDA tiles automatically. On AMD GPUs, set a positive `model.engine.tile_rows`; see [Run on AMD GPUs with HIP](hip.md). CPU and Metal engines do not tile.
- Polar models tile up to the long-range stage, which handles the whole structure at once.
- Alchemical composition scans run untiled.
- To check or override the choice, use `auto_tile`, `tile_rows`, `keep_tiles` and `host_offload` in [Engine settings](../reference/configuration.md#engine-settings).

### Leave GPU memory for other work

A cell that fits on the GPU without tiles can run in tiles too. It then leaves most of the memory to other programs and takes 11 to 33% longer:

```python
model.engine.tile_rows = 32768  # atoms per tile
model.engine.keep_tiles = 0     # compute the first layer again instead of keeping it
```

Measured on a B200 (SrTiO₃, MACE-MPA-0 medium, energy, forces and stress, a new neighbour list in every call):

| Settings | fp32, 486,680 atoms | fp64, 196,520 atoms |
| --- | --- | --- |
| Default, without tiles | 195 ms, 19.9 GiB | 134 ms, 17.9 GiB |
| `tile_rows = 32768` | 225 ms, 10.7 GiB | 149 ms, 10.2 GiB |
| `tile_rows = 32768`, `keep_tiles = 0` | 236 ms, 6.8 GiB | 158 ms, 7.0 GiB |
| `tile_rows = 8192`, `keep_tiles = 0` | 260 ms, 5.7 GiB | 166 ms, 5.0 GiB |

The memory is the peak of the whole GPU, with what CUDA itself takes. Energies are equal, and forces differ by rounding: at most 1.2 × 10⁻⁶ eV/Å in fp32 and 7 × 10⁻¹⁵ eV/Å in fp64.

### Host tiling

Tiles keep the features of every atom on the GPU. When a cell of 131,072 atoms or more does not fit that way, the call keeps the cell in host memory and cuts it into boxes, the host tiles. Each host tile is evaluated on its own with the atoms around it, as many cutoffs deep as the model has layers, and its energy is that of its own atoms. The sums over all host tiles are the energy, forces and stress of the whole cell. Nothing is approximated, and results agree with an ordinary call to rounding.

Only the host tile in work is on the GPU. Everything else stays in host memory with about 35 bytes per atom beside the structure, most of them the forces, so host memory and time limit the size of the cell, not the GPU. Host offload is different: it computes the whole cell layer by layer and moves the features of its atoms to host memory, 2.2 to 2.6 KB per atom.

```python
atoms = bulk("Cu", cubic=True) * (292, 292, 292)  # 100 million atoms
res = model.compute(atoms)                        # host tiling, where a B200 cannot hold the tiles
model.host_tiling = 0                             # never: host offload instead, as far as that goes
model.host_tiling = 200_000                       # always, with at most 200,000 atoms in a host tile and its surroundings
model.host_tiling = "auto"                        # the default
```

`compute`, the ASE calculator, `MD` and `Relaxation` all do this. MD and relaxations then keep their state in host memory, take one structure at a time and use no skin, since every host tile finds its neighbours anew. The model remembers the size that did not fit, so only the first call tries the tiles. Where not even the features of one layer would fit, the first call skips them too.

Measured on a B200 (183 GB; SrTiO₃, MACE-MPA-0 medium, energy, forces and stress, a new neighbour list in every call):

| Precision | Atoms | Host tiles | Time per call | Peak GPU memory |
| --- | --- | --- | --- | --- |
| fp32 | 43.7 million | 12 | 16.0 s | 135 GiB |
| fp32 | 100.6 million | 27 | 38.1 s | 133 GiB |
| fp32 | 1,001 million | 1,872 | 390 s | 27 GiB |
| fp64 | 43.7 million | 20 | 31.6 s | 132 GiB |

They took 6, 10, 62 and 6 GiB of host memory, the structure included, with 12 CPU threads for the host work. The 1.0 billion atoms ran while only 31 GiB of the GPU were free. With host offload, the 43.7 million atoms in fp32 take 29.8 s and 89 GiB of it. The largest cells that fit in tiles without that are between 34 and 43 million atoms in fp32.

- The atoms around a host tile are computed again in others. Small host tiles therefore cost more. By default a host tile takes the GPU memory that is free, which the first one of a call measures.
- Host tiling needs a model without long-range terms, external fields, joint embeddings, several heads or dispersion.
- It also runs on the CPU when `model.host_tiling` is a number, which saves memory there.

## Run distributed dynamics

Domain decomposition runs MD or relaxation of one fully periodic structure on several NVIDIA GPUs. It divides the cell into a grid of regions called domains, one per GPU. Each GPU is driven by its own process, called a rank, which owns the atoms in its domain. A rank also holds ghost atoms: copies of the neighbouring domains' atoms within the cutoff. Ranks exchange ghost data through NCCL, NVIDIA's GPU-to-GPU communication library. Each rank's engine still tiles its own atoms automatically when they do not fit on its GPU.

Save this as `run_md.py`. Every rank runs the same script. `init_from_slurm()` starts the communication and returns this rank's number, the number of ranks and its local CUDA device.

```python
import turbomace as tm
from ase.build import bulk
from turbomace.domain_decomposition import init_from_slurm
from turbomace.md import Langevin, MD, NVT

rank, size, device = init_from_slurm()
model = tm.load("model.tmace", device=device, precision="fp32")
atoms = bulk("Cu", cubic=True) * (40, 40, 40)
md = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0, domains="auto")
result = md.run(atoms, temperature=300, steps=1000)
if rank == 0:
    print(result.log["temperature"][-1])
```

On one four-GPU node, run `torchrun --standalone --nproc-per-node=4 run_md.py`. Under Slurm, `srun` with one task per GPU also works. For several nodes, see [Run a Slurm job](hpc.md).

`domains="auto"` chooses the grid with the fewest ghost atoms. To set it yourself, pass `(px, py, pz)` whose product equals the number of ranks. Each domain must be at least the model cutoff plus the neighbour-list skin (0.5 Å by default) thick along every split axis, so a small cell limits the number of ranks.

Models with `dispersion=Dispersion(...)` run over several ranks too. The correction reaches further than a rank's ghosts, so in every step each rank gathers the positions of all atoms (24 bytes per atom). On CUDA the ranks then share the work: each evaluates the pairs of its own atoms and, for the three-body term, the triangles that start at them, and its neighbour list holds these alone. The charges of D4 are solved on every rank. On the CPU, and below 512 atoms with D4 or the three-body term, every rank evaluates the whole structure and keeps its own atoms, which takes as long as in one process. `FourierD3` raises `NotImplementedError` over several ranks. On one GPU, MD with D3 works without `domains`, also when the engine tiles the atoms.

Every rank returns a result with the same log. By default (`gather="auto"`) the final structure is also gathered into `result.atoms` on every rank when it has at most 20 million atoms.

## Relax across GPUs

To relax instead, replace the last four lines of `run_md.py` with a `Relaxation` that has `domains` set. Every rank calls `run`.

```python
from turbomace.relax import FIRE, Relaxation

relaxed = Relaxation(model, optimizer=FIRE(), domains="auto").run(atoms, fmax=0.02)
```

The default cell filter also relaxes the cell; pass `cell=NoCell()`, also from `turbomace.relax`, to keep it fixed. The supported optimisers are `FIRE`, `FIRE2`, `LBFGS`, `LBFGSLineSearch`, `MDMin`, `BFGS`, `BFGSLineSearch` and `CellAwareBFGS`. The BFGS family collects a dense matrix over all atoms on every rank, so use `FIRE` or `LBFGS` for large structures. `balance=True` moves the domain boundaries to even out the work before relaxing. See [Structure relaxation](relax.md) for the optimisers and cell filters.

## Run domains on the CPU sockets

On a CPU node with several sockets, the same scripts can run one domain per socket, each socket driven by its own process. Every process keeps its threads and memory on its socket. With all ranks on one node, ghost data moves through shared memory; across nodes it moves through gloo. Start the ranks on the CPU and load the model there:

```python
rank, size, device = init_from_slurm("gloo", device="cpu")
model = tm.load("model.tmace", device="cpu", precision="fp32")
```

The rest of `run_md.py`, and `Relaxation` with `domains`, are unchanged. On a two-socket node with 48 cores per socket, bind one task per socket:

```bash
export OMP_NUM_THREADS=48 OMP_PLACES=cores OMP_PROC_BIND=close
srun -n 2 -c 48 --cpu-bind=cores -m block:block python run_md.py
```

Do not set `MKL_NUM_THREADS=1`: PyTorch then limits the engine to one thread. Two sockets beat one process over the whole node only from about 10,000 atoms per socket. On two 48-core Xeon 8568Y+ sockets, one process per socket was 2-6% faster from 32,000 to 1 million atoms and 5-6% slower at 11,000. For smaller structures, run one process without `domains=` and with `OMP_NUM_THREADS` set to all cores; `md` and `relax` warn when a CPU run has fewer than 10,000 atoms per rank. `TM_DD_SHM=0` moves the ghost data through gloo even on one node.

## Keep inputs and outputs distributed

The examples above build the whole structure on every rank. For larger systems, each rank can build only its own atoms from a unit cell and keep its results local. `Grid` takes the cell, the number of ranks and the halo width (cutoff plus skin).

```python
import turbomace as tm
from ase.build import bulk
from turbomace.domain_decomposition import DistributedAtoms, Grid, init_from_slurm
from turbomace.md import Langevin, MD, NVT

rank, size, device = init_from_slurm()
model = tm.load("model.tmace", device=device, precision="fp32")

unit = bulk("Cu", cubic=True)
n, skin = 100, 0.5  # 100 x 100 x 100 unit cells, 4 million atoms
grid = Grid(unit.cell.array * n, size, model.r_max + skin)
local = DistributedAtoms.from_unit_cell(unit, (n, n, n), grid, rank, device)

md = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0,
        domains=grid, skin=skin, gather=False)
result = md.run(local, temperature=300, steps=10000,
                checkpoint_dir="ckpt", checkpoint_interval=1000)
mine = result.domain.atoms  # this rank's atoms; result.atoms is None
```

`mine.ids`, `mine.positions` and `mine.velocities` are tensors on the GPU. Positions are wrapped into the cell.

To start from a large GROMACS or PDB file, convert it once, in a single process, into spatial blocks. In the script above, replace the lines that build `grid` and `local`: each rank then reads only the blocks that overlap its domain. `restart` returns the atoms and the saved step.

```python
from turbomace.domain_decomposition import restart
from turbomace.domain_decomposition.io import convert, read_gro

convert(read_gro("system.gro"), "system.tmd")  # once; read_pdb works the same way

# in the MD script, on every rank (skin = 0.5 as above)
grid = Grid(read_gro("system.gro").cell, size, model.r_max + skin)
local, _ = restart("system.tmd", grid, rank, device)
```

To save trajectories without gathering, set `trajectory_interval` on `MD` and pass `trajectory_dir` to `run`. Each rank writes its own file. `read_frames(directory)` from `turbomace.domain_decomposition.traj` yields `(step, positions, velocities)` with the atoms in ID order, for systems that fit in host memory.

## Checkpoint and balance long runs

If empty regions fall in different places in neighbouring slabs, a single cut
across the entire cell can leave one rank with most of the work. With the
low-level `DomainSystem` API, call `dom.rebalance(by="edges", staggered=True)` on
all ranks at the same time. For a 2 × 2 × 1 grid the two x slabs can then use
different y cuts. The first two split axes are taken in x, y, z order. With
fewer than two split axes, this uses ordinary slab balancing.

The cuts leave at least one halo between successive cut bands, so the same
neighbouring ranks suffice. A shrinking cell can exhaust that clearance.
Checkpoint files preserve the cut rows. Use this version or later to read a
staggered partition. Pass `staggered=False` to restore shared cuts.

When you request balancing, `DomainSystem.rebalance()` can choose either
axis order on four CUDA ranks split two ways along each of two axes. This
includes the initial redistribution for MD and relaxation with balancing
enabled. It does not switch on balancing for simulations that omit it.
Starting from shared cuts, the selector needs at least 16,384 atoms and
a maximum edge count at least 1.2 times the mean. Otherwise it keeps
shared planes. It compares the work per rank, incoming ghost counts and
migration for both alternatives before moving atoms. Both the peak work
and estimated cost must fall by more than 10 percent, with no empty rank.

During MD with a balance threshold, a change from shared cuts after at
least eight timed calls starts a trial. At a later list rebuild with at
least eight calls since the last timing reset, a rise above 3 percent in
the slowest rank's mean engine time (including halo waits) restores shared
cuts and disables further automatic trials for that domain object.
Initial redistribution without a timing baseline uses only the cost estimate.

With `checkpoint_dir`, MD saves every `checkpoint_interval` steps and at the end. Running the same script again with the same directory resumes from the last complete checkpoint and continues to `steps` in total, so one script can be resubmitted as a chain of jobs. The new job can use a different number of ranks.

For MD, set `balance` on `MD` to an imbalance threshold such as 1.1. The domain boundaries then move at the start and whenever the slowest rank's compute time exceeds the mean by that factor.

## Check model and memory limits

- Domain decomposition needs one NVIDIA GPU per rank, or one CPU process per domain in a gloo group (see above), and a single loaded model. `MultiGPU`, `SumModel`, `Committee` and `Electrostatics` are not supported.
- Distributed MD excludes native and PLUMED biases, replica exchange, HMA, the Monte Carlo barostat and molecular barostat scaling. Use `checkpoint_dir` instead of `first_step` to continue a run.
- Constraints gather the positions of the whole structure on every rank at every step. Check [Constraints and restraints](constraints.md) before using them at large scale.
- A replicated ASE input supplies charge and spin from `atoms.info`. A `DistributedAtoms` input uses the defaults: charge 0, spin multiplicity 1.
- Polar and MACELES models are supported, with their long-range sums combined over the ranks, but not with an external field. MACEField models run at the structure's field (`atoms.info["external_field"]`) without a dipole or response. Per-atom embedding inputs are not supported.
- Memory depends on the local atoms, ghosts, two exchange buffers (`halo_buffer_mb`, 256 MB each by default) and available host memory. Use [Performance](../performance.md) for measured capacity and scaling.

## Keep the full edge list out of device memory

From 131,072 atoms, calls, molecular dynamics and relaxations on CUDA make a neighbour list in two steps. The search counts the neighbours of each atom, and the engine writes the list itself from its cells of atoms. That takes 5 bytes per pair of neighbours instead of 36. Where a cell in tiles has no room for it either, every tile finds its own neighbours each time it runs, and `model.engine.memory_report()["regen_active"]` is 1. `engine.regen_edges = 0` or `TM_COUNTS_GRAPH=0` take the list of the search.

With the CUDA neighbour backend and automatic or zero skin, the ASE calculator uses the same search as `compute` above 262,144 atoms, anew for changed coordinates. Set a positive skin explicitly to retain the Verlet list. Dispersion and models with additional system inputs retain their usual paths.

If host offload is already active and the node arena limits capacity, set `TM_H_STREAM_FWD=1` before loading the model. For eligible single-consumer values the preceding tiled layer writes directly to pinned host storage. The next layer gathers only the sender rows required by each tile. The full backward gradient can still limit capacity. Halo exchange, checkpointing, long-range execution and extra output taps exclude this optimisation. Compare `host_offload_streamed`, `host_offload_pinned` and `node_arena_used` in the report. The first counts the bytes of eligible values and can exceed the arena saving because lifetimes overlap.
