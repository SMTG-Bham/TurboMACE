"""One structure over a 3D grid of ranks (#39): DomainSystem against one GPU.

Eight ranks (2x2x2) share the available GPUs through gloo (NCCL needs one GPU per rank), so this runs on two.
"""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4


def _structure():
    from ase import units
    from helpers import sample_structures

    a = sample_structures()[0] * (8, 8, 4)  # a near-cubic cell (about 28.6 A), 2x2x2 domains of 14.3 A
    a.rattle(0.05, seed=3)
    rng = np.random.default_rng(7)
    m = a.get_masses()
    v = rng.normal(size=(len(a), 3)) * np.sqrt(units.kB * 1500.0 / m)[:, None]
    a.set_velocities(v - (m[:, None] * v).sum(0) / m.sum())
    return a


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch
    import torch.distributed as dist

    from turbomace import load
    from turbomace.dd import Comm, DistributedAtoms, DomainSystem, Grid, md
    from turbomace.domain import init_from_slurm

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = _structure()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    assert grid.dims == (2, 2, 2)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    dom = DomainSystem(tm, da, Comm(), skin=SKIN)
    out = dom.compute()
    # the per-layer exchange in column chunks (tiny buffers) gives the same bits as whole rows
    small = DomainSystem(tm, da, Comm(), skin=SKIN, halo_buffer_mb=0.01)
    chunked = small.compute()
    assert small._bufs[0].numel() < small.send_off[-1] * tm.engine.halo_width
    assert chunked["energy"] == out["energy"]
    assert torch.equal(chunked["forces"], out["forces"]) and torch.equal(chunked["stress"], out["stress"])
    N = len(at)
    F = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    F[da.ids] = out["forces"]
    md(dom, 30, timestep=2.0, ensemble="nve", log_interval=30)
    cell = torch.as_tensor(at.cell.array, dtype=torch.float64, device=dev)
    X = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    V = torch.zeros_like(X)
    X[da.ids] = da.positions + da.image.to(torch.float64) @ cell
    V[da.ids] = da.velocities
    comm = Comm()
    for t in (F, X, V):
        comm.allreduce(t)
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), energy=out["energy"], forces=F.cpu().numpy(),
                 stress=out["stress"].cpu().numpy(), x=X.cpu().numpy(), v=V.cpu().numpy(),
                 rebuilds=dom.stats["rebuilds"])
    dist.destroy_process_group()


def test_domain_grid_matches_one_gpu(tmp_path):
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import md

    prog = export_model(make_model())
    path = str(tmp_path / "model.tmace")
    prog.save(path)
    port = 29900 + (os.getpid() % 90)
    mp.start_processes(_worker, args=(8, port, path, str(tmp_path)), nprocs=8, start_method="spawn")
    got = np.load(tmp_path / "dd.npz")
    one = load(path, device="cuda:0", precision="fp64")
    at = _structure()
    ref = one.compute(at)
    assert abs(float(got["energy"]) - float(ref["energy"])) <= 1e-11 * abs(float(ref["energy"]))
    for k in ("forces", "stress"):
        assert np.abs(got[k] - ref[k]).max() <= 1e-11 * (np.abs(ref[k]).max() + 1e-12), k
    traj = md(at, one, ensemble="nve", steps=30, timestep=2.0, fix_com=False, skin=SKIN, log_interval=30)
    assert int(got["rebuilds"]) >= 1  # atoms migrated between domains on the way
    assert np.abs(got["x"] - traj.atoms.positions).max() < 1e-8
    assert np.abs(got["v"] - traj.atoms.get_velocities()).max() < 1e-8


def test_unit_cell_construction_is_decomposition_independent():
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from ase.build import bulk

    from turbomace.dd import DistributedAtoms, Grid

    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    reps = (6, 5, 4)
    cell = unit.cell.array * np.array(reps)[:, None]
    whole = DistributedAtoms.from_unit_cell(unit, reps, Grid(cell, 1, 3.0), 0, "cuda:0", rattle=0.1, seed=2)
    grid = Grid(cell, 8, 3.0, dims=(2, 2, 2))
    parts = [DistributedAtoms.from_unit_cell(unit, reps, grid, r, "cuda:0", rattle=0.1, seed=2) for r in range(8)]
    ids = torch.cat([p.ids for p in parts])
    assert len(ids) == len(whole) == len(unit) * int(np.prod(reps))
    assert torch.equal(torch.sort(ids).values, torch.sort(whole.ids).values)
    order = torch.argsort(whole.ids)
    pos = torch.cat([p.positions + p.image.double() @ torch.as_tensor(cell, device="cuda:0") for p in parts])
    w = whole.positions + whole.image.double() @ torch.as_tensor(cell, device="cuda:0")
    assert torch.allclose(pos[torch.argsort(ids)], w[order], atol=1e-12, rtol=0)
