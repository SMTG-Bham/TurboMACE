"""One structure over a 3D grid of ranks (#39): DomainSystem against one GPU.

Eight ranks (2x2x2) share the available GPUs through gloo (NCCL needs one GPU per rank), so this runs on two.
"""

import os

import numpy as np
import pytest

from support.domain_helpers import domain_structure
from turbomace import _core
from turbomace.md import NVE, NVT, Langevin

pytestmark = pytest.mark.cuda

SKIN = 0.4


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = domain_structure()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    assert grid.dims == (1, 1, 1)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    dom = DomainSystem(tm, da, Comm(), skin=SKIN)
    out = dom.compute()
    N = len(at)
    F = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    F[da.ids] = out["forces"]
    run_md(dom, 30, timestep=2.0, ensemble=NVE(), log_interval=30)
    cell = torch.as_tensor(at.cell.array, dtype=torch.float64, device=dev)
    X = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    V = torch.zeros_like(X)
    X[da.ids] = da.positions + da.image.to(torch.float64) @ cell
    V[da.ids] = da.velocities
    comm = Comm()
    for t in (F, X, V):
        comm.allreduce(t)
    # the public entry points on one rank (#120): md(domains=), relax(domains=) at fixed and free cell
    from turbomace.md import MD
    from turbomace.relax import FIRE, ExpCell, NoCell, Relaxation

    r = MD(tm, ensemble=NVT(Langevin(0.01)), domains="auto", **SINGLE_MD).run(domain_structure(), temperature=300.0,
                                                                              steps=20)
    assert r.domain.grid.dims == (1, 1, 1) and not r.failed
    extra = dict(md_x=r.atoms.positions, md_v=r.atoms.get_velocities())
    for name, cell in (("fixed", NoCell()), ("cell", ExpCell())):
        rr = Relaxation._run_with_options(domain_structure(), tm, domains="auto", optimizer=FIRE(), cell=cell,
                                          **SINGLE_RELAX)
        assert not rr.failed
        extra.update({f"relax_{name}_x": rr.atoms.positions, f"relax_{name}_cell": rr.atoms.cell.array,
                      f"relax_{name}_e": rr.energy, f"relax_{name}_steps": rr.steps})
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), energy=out["energy"], forces=F.cpu().numpy(),
                 stress=out["stress"].cpu().numpy(), x=X.cpu().numpy(), v=V.cpu().numpy(), **extra)
    dist.destroy_process_group()


SINGLE_MD = dict(timestep=2.0, skin=SKIN, log_interval=10, seed=3)
SINGLE_RELAX = dict(fmax=0.05, skin=SKIN, steps=15)


def test_domain_grid_matches_one_gpu(tmp_path):
    """A single rank (no neighbours, the 1-GPU baseline of strong scaling, #120) against the plain engine and MD, and
    md(domains=) and relax(domains=) on it against the plain paths (eight ranks against one GPU:
    test_load_balance_moves_cuts_and_keeps_results)."""
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD

    prog = export_model(make_model())
    path = str(tmp_path / "model.tmace")
    prog.save(path)
    port = 29900 + (os.getpid() % 90)
    mp.start_processes(_worker, args=(1, port, path, str(tmp_path)), nprocs=1, start_method="spawn")
    got = np.load(tmp_path / "dd.npz")
    one = load(path, device="cuda:0", precision="fp64")
    at = domain_structure()
    ref = one.compute(at)
    assert abs(float(got["energy"]) - float(ref["energy"])) <= 1e-11 * abs(float(ref["energy"]))
    for k in ("forces", "stress"):
        assert np.abs(got[k] - ref[k]).max() <= 1e-11 * (np.abs(ref[k]).max() + 1e-12), k
    traj = MD(one, ensemble=NVE(), timestep=2.0, fix_com=False, skin=SKIN, log_interval=30).run(at, steps=30)
    assert np.abs(got["x"] - traj.atoms.positions).max() < 1e-8
    assert np.abs(got["v"] - traj.atoms.get_velocities()).max() < 1e-8
    from turbomace.relax import FIRE, ExpCell, NoCell, Relaxation

    ref = MD(one, ensemble=NVT(Langevin(0.01)), noise="hash", **SINGLE_MD).run(domain_structure(), temperature=300.0,
                                                                             steps=20)
    assert np.abs(got["md_x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["md_v"] - ref.atoms.get_velocities()).max() < 1e-8
    for name, cell in (("fixed", NoCell()), ("cell", ExpCell())):
        rr = Relaxation._run_with_options(domain_structure(), one, optimizer=FIRE(), cell=cell, **SINGLE_RELAX)
        assert int(got[f"relax_{name}_steps"]) == rr.steps, name
        assert abs(float(got[f"relax_{name}_e"]) - rr.energy) <= 1e-9 * abs(rr.energy), name
        assert np.abs(got[f"relax_{name}_x"] - rr.atoms.positions).max() < 1e-7, name
        assert np.abs(got[f"relax_{name}_cell"] - rr.atoms.cell.array).max() < 1e-8, name


def _gather(da, N, comm, dev):
    import torch

    cell = torch.as_tensor(da.grid.cell, dtype=torch.float64, device=dev)
    X = torch.zeros((N, 3), dtype=torch.float64, device=dev)
    V = torch.zeros_like(X)
    X[da.ids] = da.positions + da.image.to(torch.float64) @ cell
    V[da.ids] = da.velocities
    comm.allreduce(X)
    comm.allreduce(V)
    return X.cpu().numpy(), V.cpu().numpy()


def _restart_worker(rank, size, port, model_path, out_dir, phase):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import (Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, restart,
                                                run_md)

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = domain_structure()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    ck = os.path.join(out_dir, "ck")
    kw = dict(timestep=2.0, ensemble=NVT(Langevin(friction=0.02)), temperature=900.0, seed=5, log_interval=0)
    comm = Comm()
    if phase == 0:  # 10 steps, checkpoint, 10 more
        da = DistributedAtoms.from_replicated(at, grid, rank, dev)
        dom = DomainSystem(tm, da, comm, skin=SKIN)
        tr = dict(trajectory=os.path.join(out_dir, "traj"), trajectory_interval=5, trajectory_velocities=True,
                  trajectory_precision="fp64")
        run_md(dom, 10, checkpoint_dir=ck, checkpoint_interval=10, **tr, **kw)
        run_md(dom, 10, first_step=10, **tr, **kw)
    else:  # restart from the checkpoint on another grid
        da, step = restart(ck, grid, rank, dev)
        assert step == 10
        dom = DomainSystem(tm, da, comm, skin=SKIN)
        run_md(dom, 10, first_step=step, **kw)
    X, V = _gather(da, len(at), comm, dev)
    if rank == 0:
        np.savez(os.path.join(out_dir, f"restart{phase}.npz"), x=X, v=V)
    dist.destroy_process_group()


def test_checkpoint_restart_on_other_grid(tmp_path):
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    port = 29800 + (os.getpid() % 90)
    mp.start_processes(_restart_worker, args=(8, port, path, str(tmp_path), 0), nprocs=8, start_method="spawn")
    ck = tmp_path / "ck"
    assert (ck / "latest").read_text().strip() == "step0000000010"
    assert len(list((ck / "step0000000010").glob("rank??????"))) == 8
    mp.start_processes(_restart_worker, args=(4, port + 1, path, str(tmp_path), 1), nprocs=4, start_method="spawn")
    a, b = np.load(tmp_path / "restart0.npz"), np.load(tmp_path / "restart1.npz")
    assert np.abs(a["x"] - b["x"]).max() < 1e-9
    assert np.abs(a["v"] - b["v"]).max() < 1e-9
    from turbomace.domain_decomposition.traj import read_frames
    frames = list(read_frames(str(tmp_path / "traj")))
    assert [f[0] for f in frames] == [0, 5, 10, 15, 20]
    assert np.array_equal(frames[-1][1], a["x"]) and np.array_equal(frames[-1][2], a["v"])
    assert np.allclose(frames[0][1], domain_structure().positions, atol=1e-12, rtol=0)


def test_trajectory_restart_cuts_later_frames(tmp_path):
    import types

    import torch

    from turbomace.domain_decomposition.traj import TrajectoryWriter, iter_rank_frames

    cell = np.eye(3) * 10.0
    class Atoms3(types.SimpleNamespace):
        def __len__(self):
            return 3

    at = Atoms3(grid=types.SimpleNamespace(cell=cell), device=torch.device("cpu"), ids=torch.tensor([3, 1, 2]),
                positions=torch.rand(3, 3, dtype=torch.float64) * 10,
                image=torch.tensor([[0, 0, 0], [1, 0, -1], [0, 2, 0]]), velocities=torch.rand(3, 3, dtype=torch.float64))
    w = TrajectoryWriter(str(tmp_path), 7, velocities=True)
    for step in (0, 10, 20, 30):
        w.write(step, at)
    w.close()
    path = tmp_path / "rank000007.tmtraj"
    with open(path, "ab") as f:  # a torn record from a killed job
        f.write(b"\x00" * 40)
    frames = list(iter_rank_frames(str(path)))
    assert [f[0] for f in frames] == [0, 10, 20, 30]
    unwrapped = (at.positions + at.image.double() @ torch.as_tensor(cell)).float().numpy()
    assert np.array_equal(frames[1][2], unwrapped) and frames[1][3].dtype == np.float32
    assert list(frames[0][1]) == [3, 1, 2]
    w = TrajectoryWriter(str(tmp_path), 7, velocities=True, first_step=20)  # restart from the step-20 checkpoint
    w.write(30, at)
    w.close()
    assert [f[0] for f in iter_rank_frames(str(path))] == [0, 10, 20, 30]


def test_unit_cell_construction_is_decomposition_independent():
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from ase.build import bulk

    from turbomace.domain_decomposition import DistributedAtoms, Grid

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


def _blowup_worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = domain_structure()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    if rank == 0:
        da.velocities[0, 0] = float("nan")
    dom = DomainSystem(tm, da, Comm(), skin=SKIN)
    ck = os.path.join(out_dir, "ck")
    try:
        run_md(dom, 5, timestep=2.0, log_interval=0, checkpoint_dir=ck, checkpoint_interval=1)
        msg = "no error"
    except FloatingPointError as exc:
        msg = str(exc)
    with open(os.path.join(out_dir, f"blowup{rank}.txt"), "w") as f:
        f.write(msg)
    dist.destroy_process_group()


def test_md_stops_on_every_rank_when_it_blows_up(tmp_path):
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_blowup_worker, args=(2, 29700 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    for r in range(2):
        msg = (tmp_path / f"blowup{r}.txt").read_text()
        assert msg.startswith("non-finite") and "MD step 1 " in msg, msg
    assert not (tmp_path / "ck" / "latest").exists()  # nothing written after the blow-up


def _voided():
    """The test structure with the atoms beyond 60% of the first axis removed: dense on one side, empty on the
    other, so an even grid puts most of the work on half of the ranks (#43)."""
    at = domain_structure()
    keep = at.get_scaled_positions(wrap=True)[:, 0] < 0.6
    return at[keep]


def _balance_worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = _voided()
    N = len(at)
    comm = Comm()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    dom = DomainSystem(tm, da, comm, skin=SKIN)
    even = dom.compute()
    dom.compute()
    even_stats = dict(dom.stats, **{f"t_{k}": v for k, v in dom.imbalance().items()})
    # the per-layer exchange in column chunks (tiny buffers) gives the same bits as whole rows
    small = DomainSystem(tm, da, comm, skin=SKIN, halo_buffer_mb=0.01)
    chunked = small.compute()
    assert small._bufs[0].numel() < small.send_off[-1] * tm.engine.halo_width
    assert chunked["energy"] == even["energy"]
    assert torch.equal(chunked["forces"], even["forces"]) and torch.equal(chunked["stress"], even["stress"])
    # ranks with different halo rows exchange the same column chunks (#120): sized from each rank's own rows, a rank
    # with fewer rows took wider chunks, so fewer message rounds, and the run hung. A buffer of 2.5 columns of the
    # largest rank's rows gives 2 columns per round on every rank; the old rule would have differed between ranks.
    rows = torch.tensor([max(dom.send_off[-1], dom.recv_off[-1], 1)], dtype=torch.float64, device=dev)
    hi = comm.allreduce(rows.clone(), "max")
    buf = 2.5 * float(hi[0]) * 8
    old = torch.tensor([buf // (float(rows[0]) * 8)], dtype=torch.float64, device=dev)
    assert float(comm.allreduce(old.clone(), "min")[0]) < float(comm.allreduce(old.clone(), "max")[0])
    uneven = DomainSystem(tm, da, comm, skin=SKIN, halo_buffer_mb=buf / 2**20)
    uchunk = uneven.compute()
    assert uneven._halo_cap // int(rows[0]) == 2
    assert uchunk["energy"] == even["energy"]
    assert torch.equal(uchunk["forces"], even["forces"]) and torch.equal(uchunk["stress"], even["stress"])
    # TM_HALO_OVERLAP (#120): owned rows sorted (interior, boundary), the conv's exchanges beside its interior rows.
    # The overlap (1) gives the bits of its node order without it (2), whole and chunked; the order itself changes
    # sums at rounding level against the default (0)
    res = {}
    for mode in ("2", "1"):
        os.environ["TM_HALO_OVERLAP"] = mode
        rep0 = tm.engine.memory_report()
        res[mode] = (DomainSystem(tm, da, comm, skin=SKIN).compute(),
                     DomainSystem(tm, da, comm, skin=SKIN, halo_buffer_mb=buf / 2**20).compute())
        rep1 = tm.engine.memory_report()
        # overlapped exchanges over the ranks (a rank without interior rows has nothing to overlap with)
        ran = torch.tensor([float(rep1[k] - rep0[k]) for k in ("halo_overlap_fwd", "halo_overlap_bwd")],
                           dtype=torch.float64, device=dev)
        comm.allreduce(ran)
        ran = [int(x) for x in ran.tolist()]
        assert ran == [0, 0] if mode == "2" else min(ran) >= 2, (mode, ran)
    os.environ["TM_HALO_OVERLAP"] = "0"
    for a, b in ((res["1"][0], res["2"][0]), (res["1"][1], res["2"][1]), (res["1"][0], res["1"][1])):
        assert a["energy"] == b["energy"]
        assert torch.equal(a["forces"], b["forces"]) and torch.equal(a["stress"], b["stress"])
    o = res["1"][0]
    assert abs(o["energy"] - even["energy"]) <= 1e-11 * abs(even["energy"])
    assert float((o["forces"] - even["forces"]).abs().max()) <= 1e-11 * float(even["forces"].abs().max())
    cuts = dom.rebalance("edges")
    assert not grid.uniform and min(np.diff(c).min() for c, n in zip(cuts, grid.dims) if n > 1) >= grid.halo.min()
    bal = dom.compute()
    edges_bal = dom.stats["edges_imbalance"]
    F1 = torch.zeros((N, 3), dtype=torch.float64, device=dev)  # balanced forces by global id
    F1[da.ids] = bal["forces"]
    comm.allreduce(F1)
    owned = torch.zeros(N, dtype=torch.float64, device=dev)
    owned[da.ids] = 1
    comm.allreduce(owned)  # every atom owned exactly once after the redistribution
    # a checkpoint of the balanced grid restarts on an even grid with every atom
    ck = os.path.join(out_dir, "bal_ck")
    da.save(ck, 0)
    comm.allreduce(torch.zeros(1, dtype=torch.float64, device=dev))  # barrier: every rank has written
    back, _ = DistributedAtoms.load(ck, Grid(at.cell.array, size, tm.r_max + SKIN), rank, dev)
    n_back = torch.tensor([float(len(back))], dtype=torch.float64, device=dev)
    comm.allreduce(n_back)
    # MD with rebalancing at every rebuild (threshold 1): the trajectory of one GPU
    run_md(dom, 30, timestep=2.0, ensemble=NVE(), log_interval=30, balance=1.0)
    X, V = _gather(da, N, comm, dev)
    if rank == 0:
        np.savez(os.path.join(out_dir, "bal.npz"), e_even=even["energy"], e_bal=bal["energy"],
                 f_bal=F1.cpu().numpy(), s_even=even["stress"].cpu().numpy(), s_bal=bal["stress"].cpu().numpy(),
                 owned=owned.cpu().numpy(), n_back=float(n_back.item()), x=X, v=V,
                 edges_even=even_stats["edges_imbalance"], edges_bal=edges_bal,
                 t_even=even_stats["t_time"], rebalances=dom.stats["rebalances"], rebuilds=dom.stats["rebuilds"])
    dist.destroy_process_group()


def test_load_balance_moves_cuts_and_keeps_results(tmp_path):
    """Cut planes weighted by work (#43) on a half-empty cell: the edge imbalance drops, energy, forces and
    stress equal the even grid's and one GPU's to rounding (and the even grid's bit for bit with the halo exchanged
    in column chunks), every atom is owned once, a balanced checkpoint restarts on an even grid, and MD that
    rebalances at every rebuild follows the one-GPU trajectory."""
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_balance_worker, args=(8, 29600 + (os.getpid() % 90), path, str(tmp_path)), nprocs=8,
                       start_method="spawn")
    got = np.load(tmp_path / "bal.npz")
    at = _voided()
    ref = load(path, device="cuda:0", precision="fp64").compute(at)
    print("edge imbalance even", float(got["edges_even"]), "balanced", float(got["edges_bal"]),
          "time imbalance even", float(got["t_even"]), "rebalances", int(got["rebalances"]))
    assert float(got["edges_even"]) > 1.5 and float(got["edges_bal"]) < 1.1
    E = float(ref["energy"])
    for e in (float(got["e_even"]), float(got["e_bal"])):
        assert abs(e - E) <= 1e-11 * abs(E)
    assert np.abs(got["f_bal"] - ref["forces"]).max() <= 1e-11 * np.abs(ref["forces"]).max()
    for k in ("s_even", "s_bal"):
        assert np.abs(got[k] - ref["stress"]).max() <= 1e-11 * (np.abs(ref["stress"]).max() + 1e-12)
    assert np.array_equal(got["owned"], np.ones(len(at)))
    assert int(got["n_back"]) == len(at)
    assert int(got["rebuilds"]) >= 1 and int(got["rebalances"]) >= 1
    traj = MD(load(path, device="cuda:0", precision="fp64"), ensemble=NVE(), timestep=2.0, fix_com=False, skin=SKIN, log_interval=30).run(at, steps=30)
    assert np.abs(got["x"] - traj.atoms.positions).max() < 1e-8
    assert np.abs(got["v"] - traj.atoms.get_velocities()).max() < 1e-8


def _counts_worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm, run_md

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    at = domain_structure()
    N = len(at)
    comm = Comm()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)

    def build(counts, overlap, rows, regen=1, da=None):
        os.environ["TM_DD_COUNTS"] = counts
        os.environ["TM_HALO_OVERLAP"] = overlap
        tm.engine.auto_tile = False
        tm.engine.tile_rows = rows
        tm.engine.regen_edges = regen
        da = da or DistributedAtoms.from_replicated(at, grid, rank, dev)
        return DomainSystem(tm, da, comm, skin=SKIN)

    def overlap_counts():  # overlapped exchanges summed over the ranks (forward, backward)
        rep = tm.engine.memory_report()
        t = torch.tensor([float(rep[k]) for k in ("halo_overlap_fwd", "halo_overlap_bwd")], dtype=torch.float64,
                         device=dev)
        return comm.allreduce(t).tolist()

    checks = {}
    for overlap in ("0", "1"):
        for rows in (0, 32):  # untiled: one tile of the owned rows; tiled: 32-row tiles; edges regenerated per tile
            # (one engine: each system's graph is the engine's from its build, so it is computed before the next; in
            # mode 1 the second call of each system overlaps, the first being the engine's warm-up in this order)
            # the counts-only graph regenerates its edges per tile, which makes the plan lazy (sender lists per tile)
            # and its geometry per tile: the same bits as the stored edges in that plan (regen_edges 1); the default
            # stored plan (kept lists, graph-sized geometry) sums the forces in another order, so agrees to rounding
            res, ran = {}, {}
            for name, counts, regen in (("default", "0", -1), ("stored", "0", 1), ("counted", "1", -1)):
                dom = build(counts, overlap, rows, regen)
                dom.compute()
                c0 = overlap_counts()
                res[name] = (dom, dom.compute())
                c1 = overlap_counts()
                ran[name] = [y - x for x, y in zip(c0, c1)]
            (stored, a), (counted, b), (_, d) = res["stored"], res["counted"], res["default"]
            key = f"overlap{overlap}-rows{rows}"
            fmax = float(d["forces"].abs().max())
            checks.update({
                f"{key}: default plan to rounding": abs(b["energy"] - d["energy"]) <= 1e-11 * abs(d["energy"])
                and float((b["forces"] - d["forces"]).abs().max()) <= 1e-11 * fmax
                and float((b["stress"] - d["stress"]).abs().max()) <= 1e-11 * (float(d["stress"].abs().max()) + 1e-12),
                f"{key}: counts graph used": bool(counted.counts_graph and not stored.counts_graph),
                f"{key}: energy": a["energy"] == b["energy"],
                f"{key}: forces": bool(torch.equal(a["forces"], b["forces"])),
                f"{key}: stress": bool(torch.equal(a["stress"], b["stress"])),
                f"{key}: edges per atom": bool(torch.equal(counted.atom_edges, stored.atom_edges)),
                f"{key}: edge count": counted.stats["edges"] == stored.stats["edges"],
                # the same interior/boundary split: as many overlapped exchanges as with the stored edges
                f"{key}: overlap counts {ran['stored']} {ran['counted']}": ran["stored"] == ran["counted"],
            })
            if rank == 0 and a["energy"] != b["energy"]:
                print(key, "energy", repr(a["energy"]), repr(b["energy"]), flush=True)
    # MD across neighbour-list rebuilds: the same trajectory from either graph
    traj = []
    for counts in ("0", "1"):
        dom = build(counts, "0", 32)
        run_md(dom, 30, timestep=2.0, ensemble=NVE(), log_interval=30)
        traj.append(_gather(dom.atoms, N, comm, dev) + (dom.stats["rebuilds"],))
    if rank == 0:
        import json
        np.savez(os.path.join(out_dir, "counts.npz"), checks=json.dumps(checks), x0=traj[0][0], x1=traj[1][0],
                 v0=traj[0][1], v1=traj[1][1], rebuilds=traj[1][2])
    os.environ["TM_HALO_OVERLAP"] = "0"
    dist.destroy_process_group()


def test_counts_only_graph_matches_stored_edges(tmp_path):
    """A domain's counts-only graph (#120, TM_DD_COUNTS): the search keeps only each atom's receiver degree (owned
    atoms' neighbours, ghosts none) and its ghost neighbours (boundary rows of the halo overlap's node order), and the
    engine regenerates every edge from the cell list. Energy, forces, stress, per-atom edges, overlapped exchanges and
    an MD trajectory across rebuilds equal those of the stored edges in the same plan (edges regenerated per tile,
    regen_edges 1) bit for bit, and the default stored plan to rounding (its forces are summed over the whole graph),
    for one tile of the owned rows and 32-row tiles, without and with the overlap's (interior, boundary, ghost)
    order; eight ranks on two GPUs."""
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_counts_worker, args=(8, 29700 + (os.getpid() % 90), path, str(tmp_path)), nprocs=8,
                       start_method="spawn")
    import json
    got = np.load(tmp_path / "counts.npz")
    checks = json.loads(str(got["checks"]))
    failed = [k for k, ok in checks.items() if not ok]
    print("\n".join(f"{'ok  ' if ok else 'FAIL'} {k}" for k, ok in checks.items()))
    assert not failed, failed
    assert int(got["rebuilds"]) >= 1
    assert np.array_equal(got["x0"], got["x1"]) and np.array_equal(got["v0"], got["v1"])
