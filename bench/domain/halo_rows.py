"""halo_rows.py REPS [--model PATH] -- #120: how many of a domain's ghost rows the halo exchange actually needs.

Builds the DomainSystem of SrTiO3 REPS^3 x 5 atoms (the dd.py set-up: MACE-OMAT-0 medium, skin 0.5 A, rattle 0.02 A)
on this job's ranks (gloo, so several ranks may share a GPU: only lists are built, no MD) and counts per rank:
- ghosts: rows received, i.e. what the exchange moves per layer today;
- used: ghosts that send at least one edge of the local list (cutoff + skin) into an owned atom, i.e. what an exact
  trim at each rebuild would move;
- used_rmax: ghosts with such an edge shorter than the model cutoff itself (no skin), the floor of a per-step trim.
Rank 0 prints one ``HALOROWS {json}`` line with every rank's counts."""
import argparse, json, os

import numpy as np
import torch
from ase import Atoms

from turbomace import load
from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm
from turbomace.neighbors import batched_neighbor_list

ap = argparse.ArgumentParser()
ap.add_argument("reps", type=int)
ap.add_argument("--model", default=os.environ.get("TM_OMAT_TMACE"))
a = ap.parse_args()

rank, size, device = init_from_slurm("gloo")
tm = load(a.model, device=device, precision="fp32")
unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
             cell=np.eye(3) * 3.905, pbc=True)
skin = 0.5
grid = Grid(unit.cell.array * a.reps, size, tm.r_max + skin)
atoms = DistributedAtoms.from_unit_cell(unit, (a.reps,) * 3, grid, rank, device, rattle=0.02, seed=0)
dom = DomainSystem(tm, atoms, Comm(), skin=skin)
dom.build()

# the build's list again (it does not keep the edges): owned receivers, owned and ghost senders
n_own, pos = dom.n_own, dom.pos
system = torch.zeros(pos.shape[0], dtype=torch.int64, device=pos.device)
pbc_t = torch.as_tensor(grid.periodic_local[None], dtype=torch.bool, device=pos.device)
snd, rcv, _, sh = batched_neighbor_list(pos, dom.cell_t, pbc_t, tm.r_max + skin, system, 1, compact=True,
                                        receiver_limit=n_own)
snd, rcv = snd.to(torch.int64), rcv.to(torch.int64)
vec = pos[rcv] - pos[snd] + sh.to(torch.float64) @ dom.cell_t[0]
r = vec.norm(dim=1)
ghost = snd >= n_own
used = torch.unique(snd[ghost])
used_rmax = torch.unique(snd[ghost & (r < tm.r_max)])
rec = dict(rank=rank, owned=int(n_own), ghosts=int(dom.n_gh), sent=int(dom.send_off[-1]), used=int(used.numel()),
           used_rmax=int(used_rmax.numel()), edges=int(snd.numel()), max_r=round(float(r.max()), 4))
out = [None] * size
torch.distributed.all_gather_object(out, rec)
if rank == 0:
    tot = {k: sum(o[k] for o in out) for k in ("owned", "ghosts", "used", "used_rmax")}
    print("HALOROWS " + json.dumps(dict(
        reps=a.reps, atoms=5 * a.reps ** 3, ranks=size, grid=list(grid.dims), cutoff=tm.r_max, skin=skin,
        used_frac=round(tot["used"] / max(tot["ghosts"], 1), 4),
        used_rmax_frac=round(tot["used_rmax"] / max(tot["ghosts"], 1), 4), totals=tot, per_rank=out)), flush=True)
torch.distributed.destroy_process_group()
