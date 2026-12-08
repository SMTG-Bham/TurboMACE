# Distribute one structure across GPUs

Use domain decomposition for MD or relaxation of one fully periodic structure on several NVIDIA GPUs. Each MPI-style rank owns atoms in part of the cell and exchanges neighbouring atom features through NCCL. For batches of independent structures, use [Split independent structures across GPUs](multi-gpu.md).

## Run distributed dynamics

Save this as `run_md.py`. Every rank executes the same script and calls `init_from_slurm()` to get its local CUDA device.

```python
from ase.build import bulk
import turbomace as tm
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

On one four-GPU node, run `torchrun --standalone --nproc-per-node=4 run_md.py`. For several nodes see [Run a Slurm job](hpc.md). Each domain must span at least the cutoff plus the skin along each split axis. `domains="auto"` chooses a grid. To specify one, pass `(px, py, pz)` whose product equals the number of ranks.

For relaxation, replace the MD driver with `Relaxation(model, optimizer=FIRE(), domains="auto")` from `turbomace.relax` and call `.run(atoms, fmax=0.02)` on every rank. FIRE and L-BFGS avoid the dense Hessian required by BFGS. See [Structure relaxation](relax.md) for supported optimisers.

## Keep inputs and outputs distributed

The example above constructs the full input on each rank. To generate a crystal using only the local atoms, build a distributed input from a unit cell.

```python
from turbomace.domain_decomposition import DistributedAtoms, Grid

unit = bulk("Cu", cubic=True)
reps = (100, 100, 100)
skin = 0.5
grid = Grid(unit.cell.array * 100, size, model.r_max + skin)
local = DistributedAtoms.from_unit_cell(unit, reps, grid, rank, device)
md = MD(model, ensemble=NVT(Langevin(friction=0.01)), domains=grid,
        skin=skin, gather=False, timestep=2.0)
result = md.run(local, steps=10000, temperature=300, checkpoint_dir="ckpt",
                checkpoint_interval=1000)
```

For a large GRO or PDB file, import `convert` and `read_gro` or `read_pdb` from `turbomace.domain_decomposition.io`. Convert the input to spatial blocks once with `convert(read_gro(path), directory)` or `convert(read_pdb(path), directory)`. Call `restart(directory, grid, rank, device)` on each rank to read only overlapping blocks. With `gather=False` the final local atoms are in `result.domain.atoms`. `trajectory_dir` writes frame data per rank, and `read_frames` in `turbomace.domain_decomposition.traj` gathers frames by atom ID.

Submitting the same checkpoint directory again resumes the last complete step and runs to `steps` in total. The new job can use a different number of ranks. Set `balance` to an imbalance threshold such as 1.1 to move domain boundaries when work becomes uneven.

## Check model and memory limits

- Distributed MD excludes replica exchange, HMA, the Monte Carlo barostat and molecular barostat scaling. Use `checkpoint_dir` for continuation.
- Constraints can require whole-structure gathering. Check [Constraints and restraints](constraints.md) before using them at large scale.
- A replicated ASE input supplies charge and spin from `atoms.info`. A `DistributedAtoms` input uses the neutral singlet defaults.
- Polar models support periodic, field-free domain decomposition. MACELES uses the direct reciprocal sum. MACEField and per-atom embedding inputs are unsupported.
- Memory depends on the local atoms, ghosts, exchange buffers and available host memory. Use [Performance](../performance.md) for measured capacity and scaling.
