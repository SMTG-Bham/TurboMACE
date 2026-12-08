# Very large systems over many GPUs

{mod}`turbomace.domain_decomposition` runs one periodic structure over many NVIDIA CUDA GPUs, one process per GPU. The
cell is split into a 3D grid of domains; each rank owns the atoms in its domain, holds copies (ghosts) of the
atoms within one cutoff of it, and exchanges ghost features with its neighbouring domains at every
interaction layer. Distributed input avoids building the whole structure on each rank. Capacity also depends on halo
size, graph and host memory, communication buffers and any requested gathering.

Before reaching for it: one GPU already handles a lot. With MACE-OMAT-0 medium in fp32, an 80 GB A100
evaluates 25.3 million atoms of SrTiO3 on its own (three consecutive calls; the engine tiles large systems automatically and, near
the limit, keeps each tiled layer's input in pinned host memory during its backward pass, about 2.5 KB of host
memory per atom; see {doc}`compute` and {doc}`../performance`). Use domain decomposition when a structure does not fit on one GPU, or to make one large MD
run faster. For many independent structures, use {doc}`multi-gpu`.

## Requirements

- A CUDA build (HIP and Metal are unsupported), one GPU per rank, and a `torch.distributed` job (NCCL). Start it with
  {func}`~turbomace.domain_decomposition.init_from_slurm` under `srun`, or under `torchrun`.
- A structure periodic in all three directions.
- Every domain must be at least one cutoff plus the skin thick along each split direction; too many ranks for
  a small cell raises `ValueError` naming the domain thickness.
- Constraints are allowed, also with a `DistributedAtoms` input (the structure is gathered once to bind them);
  each constraint call gathers the whole structure's field on every rank, see {doc}`constraints`.
- A model with a joint embedding reads the total charge and spin multiplicity from the `ase.Atoms` input's `info`,
  as `compute` does, and every rank evaluates its atoms with them. A `DistributedAtoms` input has no `info`, so it
  gets the defaults (charge 0, spin multiplicity 1); when resuming from a checkpoint, pass the `ase.Atoms` again to
  keep its charge and spin.
- Polar models (MACE-POLAR) run too (#427): each rank sums the long-range terms over its own atoms and the sums are
  all-reduced over the ranks, a few small all-reduces per layer call. Their total charge and spin come from the
  `ase.Atoms` input as above; an external field is refused (`NotImplementedError`), as its energy depends on how
  each rank wraps its atoms.
- MACELES models run too (#544): the latent Ewald op sums the structure factors of each rank's own atoms and
  all-reduces them over the ranks, as for the polar models. The structure must be fully periodic, as for any model
  under `domains=`.
- On newly allocated nodes the first `import torch` and `import turbomace` from a slow shared file system can take
  minutes. `init_from_slurm` waits up to 30 minutes for every rank to start (`TM_DD_CONNECT_TIMEOUT`, in seconds, or
  `init_from_slurm(connect_timeout_s=...)`); collectives later in the run keep torch.distributed's 10 minutes.

## MD over many GPUs with `MD(..., domains=...).run(...)`

Write a script that every rank runs with the same arguments:

```python
# run_md.py
from ase.build import bulk

from turbomace import load
from turbomace.domain_decomposition import init_from_slurm
from turbomace.md import NVT, Langevin, MD

rank, size, device = init_from_slurm()             # one process per GPU
model = load("model.tmace", device=device, precision="fp32")
atoms = bulk("Cu", "fcc", a=3.61, cubic=True) * (40, 40, 40)   # 256,000 atoms, built on every rank

r = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0, domains="auto", log_interval=100).run(atoms, temperature=300, steps=1000)
if rank == 0:
    print(r.log["temperature"][-1], r.atoms.get_potential_energy())
```

Launch it with one task per GPU, for example on two nodes with four GPUs each:

```bash
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
srun --export=ALL --nodes=2 --ntasks-per-node=4 --gres=gpu:4 python run_md.py
```

(`--export=ALL` keeps the job's environment in the tasks where the site submits with `--export=NONE`; see {doc}`hpc`.)
On one node, `torchrun --nproc-per-node=4 run_md.py` works too. {doc}`hpc` has complete job scripts.

`MD` with `domains=` takes the same ensembles, thermostats and barostats as on one GPU (except `Contour`),
and returns the same `MDResult`. The thermostat noise defaults to `noise="hash"` (drawn from the seed, the
atom and the step), so the trajectory is the same as a one-GPU run with `noise="hash"`, to rounding, on any
number of GPUs.

| `domains=` | Meaning |
| --- | --- |
| `"auto"` | Pick the grid whose domains hold the fewest ghost atoms per owned atom: the halo (cutoff plus skin) counts only on split axes, since an axis with one domain needs no exchange. |
| `(px, py, pz)` | This grid; `px * py * pz` must equal the number of ranks. |
| a {class}`~turbomace.domain_decomposition.Grid` | A grid you built, with its own cut planes. |

`"auto"` gives each domain the fewest ghost atoms, which is not always the fastest grid: which grid is fastest
depends on how much of the step the halo exchange takes, and so on the atoms per GPU, the links between GPUs and
the GPUs per node. On Sulis (three PCIe GPUs per node) a 345k-atom system ran 5-7% faster on 12 and 18 GPUs with a
grid that cut no axis in two (1x3x4, 1x3x6) than on the automatic one, while at 1M atoms per GPU the automatic grid
was as fast or faster ({doc}`../performance`). For a small system over many GPUs, time a few steps on two or three
grids and keep the fastest.

Options that only apply with `domains`:

| Option | Default | Effect |
| --- | --- | --- |
| `gather` | `"auto"` | Gather the final structure and trajectory frames on every rank (`True`), keep only per-rank results (`False`: `result.atoms` is `None`), or gather up to 20 million atoms (`"auto"`). |
| `checkpoint_dir`, `checkpoint_interval` | none, `0` | Checkpoint every `checkpoint_interval` steps and at the end. If the directory already holds a checkpoint, the run resumes from it and runs to `steps` in total. |
| `trajectory_dir` | none | Write frames (every `trajectory_interval` steps) to one file per rank instead of gathering them. |
| `balance` | none | Rebalance the domains by measured work at the start and whenever the imbalance passes this threshold (e.g. `1.1`). |
| `halo_buffer_mb` | `256` | Size of each of the two per-layer exchange buffers; larger layers are exchanged in chunks. |

`result.domain` is this rank's {class}`~turbomace.domain_decomposition.DomainSystem` (its atoms are in
`result.domain.atoms`).

A reusable configuration keeps its own grid settings, and each run has independent cell and cut-plane
metadata. `DistributedAtoms` supplies the run's owned buffers directly, retaining the existing in-place
behaviour; the configuration does not copy large per-rank atom tensors. Supply fresh distributed input
buffers when starting an independent run from the same initial state.

## Relaxation over many GPUs with `Relaxation(..., domains=...).run(...)`

```python
from turbomace.relax import FIRE, ExpCell, Relaxation

r = Relaxation(model, optimizer=FIRE(), cell=ExpCell(), domains="auto").run(atoms, fmax=0.02)
```

Every rank calls `Relaxation(..., domains=...).run(...)` with the same arguments. The optimisers `FIRE`, `FIRE2`, `LBFGS`, `BFGS`,
`CellAwareBFGS`, `MDMin`, `LBFGSLineSearch` and `BFGSLineSearch` run over domains, with the cell filters
`NoCell`, `ExpCell`, `FrechetCell`, `UnitCell` and `StrainCell` (every filter); other optimisers raise. The result is the one-GPU result to rounding. BFGS and its line-search
variant gather a dense matrix, so they are limited to about 5,000 atoms; use FIRE or L-BFGS
for large systems. `balance=True` balances the domains by neighbour counts before relaxing. The batch limits
`max_atoms`, `max_systems` and `serial_atoms` do not apply and raise `ValueError`.

## Structures too large to build on every rank

`MD(..., domains=...).run(...)` with an `ase.Atoms` needs the whole structure in every process. Beyond a few tens of
millions of atoms, give each rank only its own atoms, as a
{class}`~turbomace.domain_decomposition.DistributedAtoms`.

**From a unit cell.** Each rank creates only the atoms it owns:

```python
import numpy as np
from ase import Atoms

from turbomace.domain_decomposition import DistributedAtoms, Grid

unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
             cell=np.eye(3) * 3.905, pbc=True)
reps, skin = 200, 0.5                               # 40 million atoms
grid = Grid(unit.cell.array * reps, size, model.r_max + skin)
atoms = DistributedAtoms.from_unit_cell(unit, (reps,) * 3, grid, rank, device, rattle=0.02, seed=0)

r = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0, skin=skin, domains=grid, gather=False, trajectory_interval=100).run(atoms, steps=1000, trajectory_dir="traj")
```

The grid's halo must be at least the model cutoff plus the MD `skin` (`ValueError` otherwise).

**From a GROMACS or PDB file.** A file of hundreds of millions of atoms cannot be read by `ase.io`. Convert it
once, in one process, into spatial blocks; every rank then reads only the blocks that overlap its domain, on
any number of ranks:

```python
from turbomace.domain_decomposition import Grid, restart
from turbomace.domain_decomposition.io import convert, read_gro   # or read_pdb

summary = convert(read_gro("system.gro"), "system.tmd")   # once; returns atoms, blocks, elements
print(summary)
```

```python
# in the MD script, on every rank
import numpy as np

from turbomace.domain_decomposition.io import read_gro

cell = read_gro("system.gro").cell                     # the box, read from the end of the file
grid = Grid(np.asarray(cell), size, model.r_max + 0.5)
atoms, _ = restart("system.tmd", grid, rank, device)
r = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=1.0, domains=grid, gather=False, balance=1.1).run(atoms, steps=10_000)
```

- `read_gro` converts nm to Å and nm/ps to ASE velocity units, and finds elements from residue and atom
  names (proteins, water, common ions). Map unusual names with `elements={"CA1": "C", ("LIG", "X1"): "S"}`.
- `read_pdb` takes elements from columns 77-78 and the cell from the `CRYST1` record (required).
- Atom ids are the input order. Positions are wrapped into the cell with image counters, so molecules stay
  whole in the unwrapped trajectory.
- Conversion reads the file once and needs about 180 bytes per atom of
  temporary disk space. Masses are the standard ones unless you pass `masses={Z: mass}` (per element) or one mass
  per atom in file order: `read_gro("system.gro", masses=m)`, `read_pdb(..., masses=m)` or
  `convert(source, "system.tmd", masses=m)`, with `m` an array or the path of a `.npy` file (memory-mapped), for
  example the masses of a hydrogen-mass-repartitioned copy (see {doc}`constraints`). They are stored in the blocks,
  so every rank restarts with them. Conversion with per-atom masses uses 8 bytes more per atom of temporary disk.
- Check that the model covers every element in the file before converting.

## Long runs: checkpoints and restarts

Pass `checkpoint_dir` and `checkpoint_interval`, and submit the same command again when a job ends:

```python
r = MD(model, ensemble=NVT(Langevin(friction=0.01)), timestep=2.0, domains="auto").run(atoms, steps=1_000_000, checkpoint_dir="ckpt", checkpoint_interval=5000)
```

- Each rank writes its own part (`ckpt/step<n>/rank<r>/`); `ckpt/latest` is moved only after every rank has
  written, so a job killed while writing resumes from the previous complete checkpoint.
- A resumed run continues to `steps` in total, with the same noise as an unbroken run.
- The next job may use a different number of GPUs: each rank reads only the saved parts that overlap its
  domain.
- The ensemble and its state (thermostat chains, barostat) are saved in `ensemble.json`;
  `turbomace.md.checkpoint_ensemble("ckpt")` returns it. Resuming with a different ensemble warns.
- The temperature schedule is saved there too (a `Ramp`'s start, end, hold and resolved `steps`, or the constant
  temperature). Resuming with another ramp, or a ramp where a constant was saved or the reverse, raises
  `ValueError`; a constant temperature may change. A `Ramp(steps=None)` spans the total `steps`, so a run extended
  past them needs the saved length given explicitly. Checkpoints written before the schedule was stored resume
  unchecked.
- A checkpoint directory is also a structure: `restart("ckpt", grid, rank, device)` returns
  `(DistributedAtoms, step)`.

## Trajectories

With `trajectory_dir`, each rank appends its atoms' ids and unwrapped positions to its own
file, `rank<r>.tmtraj`, every `trajectory_interval` steps. If `gather=False` and a trajectory
interval is set, you must provide `trajectory_dir`. A restart first cuts frames written after
its checkpoint. To read frames for a system that fits in host memory:

```python
from turbomace.domain_decomposition.traj import read_frames

for step, positions, velocities in read_frames("traj"):   # rows ordered by atom id
    print(step, positions.shape)
```

`iter_rank_frames(path)` reads a single rank's file. The high-level `MD` writer stores float32
positions and no velocities; the low-level writer can retain velocities and float64 positions.
These trajectory files contain no cells, species or thermostat/barostat state. Keep checkpoint
metadata for restart, and record changing cells separately if you need complete NPT frames.

## Load balance

Every rank waits for the slowest one at each layer's exchange, so the busiest domain sets the step time.
The grid starts with evenly spaced cut planes, which suits uniform solids and liquids. For interfaces, voids,
or a solute in solvent, set `balance`: the cut planes along each axis are moved so each slab of ranks has the
same work (measured compute time, or neighbour counts before any step), and atoms move to their new owners.
On two A100s, a 192k-atom slab of SrTiO3 filling 60% of the cell took 389 ms per step with even planes and
234 ms balanced.

## Lower-level interface

{class}`~turbomace.domain_decomposition.DomainSystem` evaluates a distributed structure directly, and
{func}`~turbomace.domain_decomposition.run_md` is a minimal NVE or Langevin loop on it (logs, checkpoints,
per-rank trajectories, balancing) for scripts that manage their own restarts:

```python
from turbomace.domain_decomposition import Comm, DomainSystem, run_md

system = DomainSystem(model, atoms, Comm(), skin=0.5)
out = system.compute()            # energy (every rank), forces on this rank's atoms, stress
system.rebalance()                # optional: move the cut planes by work
log = run_md(system, steps=1000, timestep=2.0, ensemble=NVT(Langevin(friction=0.01)), temperature=300.0,
             checkpoint_dir="ckpt", checkpoint_interval=500)
```

`scripts/cluster/dd_md.slurm` in the repository is a complete multi-node job built on this interface.

## Speed and capacity

Results agree with one GPU to rounding (checked on up to eight ranks; on Sulis, runs of one structure agree in potential
energy on every count from 1 to 30 GPUs to 3e-9 eV per atom). On two A100 80 GB GPUs with MACE-OMAT-0 medium in fp32, 10
million atoms of SrTiO3 take 17 s per step and the largest tested system, 31 million atoms, 69 s.

On Sulis (three A100 40 GB per node over PCIe, InfiniBand between nodes; {doc}`../performance` has the tables):

- **Strong scaling** to 30 GPUs over 10 nodes: 98.7% at 6.66M atoms (222k atoms per GPU), 93.5% at 2.03M against
  12 GPUs, but 46% at 345k atoms (11.5k per GPU, where 11-17 ms per step of halo transfer between nodes stays
  exposed whatever the count). Keep at least a few hundred thousand atoms per GPU when the domains span nodes.
- **Weak scaling** at 1M atoms per GPU: 91-96% to 9 GPUs, 87-95% from 12 to 30 GPUs.
- **Capacity** per 40 GB GPU: 6.8M atoms tiled, 8.6M with host offload, 10.5M with host offload and the counts-only
  graph; with more GPUs about 9M per GPU (270M atoms on 30 GPUs). The engine turns tiling, host offload and the
  counts-only graph on by itself when a rank's atoms need them; host offload takes pinned host memory (about
  2.5 KB per atom) shared between the ranks of a node (`TM_HOST_RANKS`).
- **Host offload's cost** at 1M atoms per GPU is 6-8% per step on every count from 6 to 30 GPUs, 15-18% on 2.03M
  atoms over 12-30 GPUs; most of it is the halo overlap, which offload turns off (1-5% against tiled runs with the
  overlap off too). Below the size that needs it the engine does not offload.

**Halo exchange.** Each layer's exchange runs beside the work on the atoms that have no ghost neighbour (on by
default; `TM_HALO_OVERLAP=0`, or `DomainSystem(..., halo_overlap=False)` with the lower-level interface, exchanges
first). It is off while host offload is in use. On nodes whose GPUs are joined by PCIe only, NCCL's copy-engine P2P
(`NCCL_P2P_LEVEL=SYS NCCL_P2P_USE_CUDA_MEMCPY=1`) moved the halo about twice as fast as its default between three
GPUs of a node.
