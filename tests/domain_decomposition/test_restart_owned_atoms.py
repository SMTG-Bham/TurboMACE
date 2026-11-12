"""A checkpoint restored on the same grid keeps every atom (found with a temperature ramp, #127).

Between neighbour-list rebuilds an owned atom may sit up to half a skin outside its domain. ``DistributedAtoms.load``
on the same grid reads only the rank's own saved part, and it used to keep only the rows whose position lies in the
rank's domain, so such an atom was dropped (no other rank reads that part): a resumed water run over two ranks lost
one of its 375 atoms and the final gather failed with a device-side assert. Checked directly on the CPU (save and
load per rank, no communication) and through a resumed ``MD(..., domains=)`` run against the unbroken one.
"""

import os

import numpy as np
import pytest
import torch

from turbomace import _core


def test_same_grid_load_keeps_atoms_outside_their_domain(tmp_path):
    from turbomace.domain_decomposition.grid import Grid
    from turbomace.domain_decomposition.system import DistributedAtoms

    cell = np.eye(3) * 20.0
    grid = Grid(cell, 2, 4.0, dims=(2, 1, 1))
    f64 = torch.float64
    # rank 0 owns x in [0, 10): its atom 1 has drifted to x = 10.3 (inside half a skin), atom 2 sits across the
    # periodic boundary at x = -0.2; rank 1 owns the rest
    parts = {0: ([0, 1, 2], [[2.0, 5.0, 5.0], [10.3, 5.0, 5.0], [-0.2, 5.0, 5.0]]),
             1: ([3, 4], [[12.0, 5.0, 5.0], [18.0, 5.0, 5.0]])}
    d = str(tmp_path / "ck")
    for rank, (ids, pos) in parts.items():
        n = len(ids)
        DistributedAtoms(grid, rank, torch.tensor(ids), torch.tensor(pos, dtype=f64), torch.full((n,), 18),
                         torch.full((n,), 39.95, dtype=f64), velocities=torch.zeros((n, 3), dtype=f64)).save(d, step=7)
    got = {}
    for rank in (0, 1):
        da, step = DistributedAtoms.load(d, grid, rank, "cpu")
        assert step == 7
        got[rank] = sorted(da.ids.tolist())
    # every atom, each on the rank that saved it (the first DomainSystem.build then sends atom 2, wrapped to
    # x = 19.8, to rank 1: test_first_build_after_restart_migrates_and_matches_one_gpu)
    assert got == {0: [0, 1, 2], 1: [3, 4]}
    # on another grid (four slabs along x) the atoms are distributed by position, still each exactly once
    grid4 = Grid(cell, 4, 4.0, dims=(4, 1, 1))
    got4 = {r: sorted(DistributedAtoms.load(d, grid4, r, "cpu")[0].ids.tolist()) for r in range(grid4.P)}
    assert got4 == {0: [0], 1: [], 2: [1, 3], 3: [2, 4]}


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _water(n=5, spacing=3.1, seed=0):
    from ase import Atoms
    from ase.build import molecule

    rng = np.random.default_rng(seed)
    out = Atoms(cell=np.eye(3) * n * spacing, pbc=True)
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                w = molecule("H2O")
                w.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COP")
                w.translate(np.array([ix, iy, iz]) * spacing + spacing / 2 - w.get_center_of_mass())
                out += w
    return out


def _cfg():
    from turbomace.md import NVT, Langevin

    return dict(ensemble=NVT(Langevin(0.02)), timestep=0.5, log_interval=10, seed=1, skin=0.4, noise="hash")


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    ck = os.path.join(out_dir, "ck")
    MD(tm, domains="auto", **_cfg()).run(_water(), temperature=300.0, steps=15, checkpoint_dir=ck,
                                         checkpoint_interval=10)
    r = MD(tm, domains="auto", **_cfg()).run(_water(), temperature=300.0, steps=30, checkpoint_dir=ck,
                                             checkpoint_interval=10)
    assert not r.failed
    if rank == 0:
        np.savez(os.path.join(out_dir, "resumed.npz"), x=r.atoms.positions, v=r.atoms.get_velocities(),
                 step=r.log["step"])
    dist.destroy_process_group()


@pytest.mark.cuda
def test_resumed_run_over_domains_keeps_every_atom(tmp_path):
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and a device")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD

    path = str(tmp_path / "model.tmace")
    export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)).save(path)
    mp.start_processes(_worker, args=(2, _free_port(), path, str(tmp_path)), nprocs=2, start_method="spawn")
    got = np.load(tmp_path / "resumed.npz")
    tm = load(path, device="cuda:0", precision="fp64")
    ref = MD(tm, **_cfg()).run(_water(), temperature=300.0, steps=30)
    assert list(got["step"]) == [20, 30]
    assert got["x"].shape == ref.atoms.positions.shape
    assert np.abs(got["x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["v"] - ref.atoms.get_velocities()).max() < 1e-8


SKIN = 0.4


def _across_face():
    """The water box moved so its leftmost atom sits at x = -0.1: owned by rank 1 of a (2, 1, 1) grid once wrapped
    (x = cell - 0.1), but saved below by rank 0, as an atom that drifted across the periodic face since the last
    rebuild would be."""
    at = _water()
    at.positions[:, 0] -= at.positions[:, 0].min() + 0.1
    return at


def _face_worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = _across_face()
    f64 = torch.float64
    grid = Grid(at.cell.array, size, tm.r_max + SKIN, dims=(2, 1, 1))
    pos = torch.as_tensor(at.positions, dtype=f64)
    owner = grid.owner(torch.remainder(pos @ torch.as_tensor(grid.cinv, dtype=f64), 1.0))
    k = int(np.argmin(at.positions[:, 0]))
    assert int(owner[k]) == 1
    owner[k] = 0  # saved by rank 0
    numbers = torch.as_tensor(at.numbers)
    masses = torch.as_tensor(at.get_masses(), dtype=f64)
    for name, drop in (("ck", None), ("lost", 1)):  # "lost": rank 1's part misses one atom
        ids = torch.nonzero(owner == rank).flatten()
        if rank == drop:
            ids = ids[1:]
        DistributedAtoms(grid, rank, ids, pos[ids], numbers[ids], masses[ids],
                         velocities=torch.zeros((len(ids), 3), dtype=f64)).save(os.path.join(out_dir, name), step=3)
    dist.barrier()
    da, _ = DistributedAtoms.load(os.path.join(out_dir, "ck"), grid, rank, dev)
    dom = DomainSystem(tm, da, Comm(), skin=SKIN)
    out = dom.compute()  # the first build sends atom k to rank 1
    assert bool((grid.owner(da.frac()) == rank).all())  # every owned atom inside this rank's domain
    assert (int(k) in da.ids.tolist()) == (rank == 1)
    N = len(at)
    F = torch.zeros((N, 3), dtype=f64, device=dev)
    F[da.ids] = out["forces"]
    Comm().allreduce(F)
    lost, _ = DistributedAtoms.load(os.path.join(out_dir, "lost"), grid, rank, dev)
    try:
        DomainSystem(tm, lost, Comm(), skin=SKIN).build()
        raised = ""
    except RuntimeError as e:
        raised = str(e)
    if rank == 0:
        np.savez(os.path.join(out_dir, "face.npz"), energy=out["energy"], forces=F.cpu().numpy(), raised=raised)
    dist.destroy_process_group()


@pytest.mark.cuda
def test_first_build_after_restart_migrates_and_matches_one_gpu(tmp_path):
    """An atom restored on the rank that saved it but across the periodic face from that rank's domain is sent to
    its owner by the first build, so energy and forces equal one GPU's; a checkpoint missing an atom raises."""
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and a device")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "model.tmace")
    export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)).save(path)
    mp.start_processes(_face_worker, args=(2, _free_port(), path, str(tmp_path)), nprocs=2, start_method="spawn")
    got = np.load(tmp_path / "face.npz")
    ref = load(path, device="cuda:0", precision="fp64").compute(_across_face())
    assert abs(float(got["energy"]) - float(ref["energy"])) <= 1e-11 * abs(float(ref["energy"]))
    assert np.abs(got["forces"] - ref["forces"]).max() <= 1e-11 * np.abs(ref["forces"]).max()
    assert "exactly once" in str(got["raised"])
