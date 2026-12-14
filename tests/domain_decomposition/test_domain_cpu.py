"""CPU domain decomposition (#577): DomainSystem with a CPU model, one gloo process per domain.

Two processes split the structure into two domains (a real halo: ghosts from the other rank, the CPU engine's
per-layer exchange, through shared memory or, with ``TM_DD_SHM=0``, gloo through host memory). Energy, forces and
stress must equal one process on the whole periodic structure; so must a short NVE run of the lower-level MD loop
(atoms migrate between the domains and the lists are rebuilt). The second call reuses the graph prepared for the
first (the engine keeps it while the same halo is installed again). Then the same model evaluates another
structure: the halo is installed for each call only, so that call sees none; the domain rebuilds after it. Runs
without a GPU.
"""

import os

import numpy as np
import pytest
from support.domain_helpers import domain_structure

SKIN = 0.4
STEPS = 12


def _worker(rank, size, port, model_path, precision, out_dir, transport):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="1", TM_DD_SHM="1" if transport == "shm" else "0")
    import torch
    import torch.distributed as dist
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.domain_decomposition import (
        Comm,
        DistributedAtoms,
        DomainSystem,
        Grid,
        init_from_slurm,
        run_md,
    )
    from turbomace.md import NVE

    _, _, dev = init_from_slurm("gloo", device="cpu")
    assert dev == "cpu"
    tm = load(model_path, device="cpu", precision=precision)
    at = domain_structure()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    dom = DomainSystem(tm, da, Comm(), skin=SKIN)
    first = dom.compute()
    assert dom.stats["ghosts"] > 0 and dom.cpu
    assert dom._shm.on == (transport == "shm")
    version = dom.version
    again = dom.compute()  # the graph prepared for the first call
    assert dom.version == version
    other = tm.compute(sample_structures()[0])  # the same model elsewhere: no halo installed
    dom.build()  # (that call replaced the engine's graph)
    N = len(at)

    def gather(rows):
        out = torch.zeros((N, 3), dtype=torch.float64)
        out[da.ids] = rows.to(torch.float64)
        Comm().allreduce(out)
        return out.numpy()

    F, F2 = gather(first["forces"]), gather(again["forces"])
    run_md(dom, STEPS, timestep=2.0, ensemble=NVE(), log_interval=STEPS)
    cell = torch.as_tensor(at.cell.array, dtype=torch.float64)
    X = gather(da.positions + da.image.to(torch.float64) @ cell)
    V = gather(da.velocities)
    if transport == "shm":  # every outbox was unlinked once mapped
        assert dom._shm.n > 0 and not [f for f in os.listdir("/dev/shm") if dom._shm.key in f]
    if rank == 0:
        np.savez(os.path.join(out_dir, f"cpu-{precision}-{transport}.npz"), energy=first["energy"],
                 energy2=again["energy"], forces=F, forces2=F2, stress=np.asarray(first["stress"]),
                 other=other["energy"], x=X, v=V, ghosts=dom.stats["ghosts"])
    dist.destroy_process_group()


@pytest.mark.parametrize("transport", ["shm", "gloo"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_two_cpu_domains_match_one_process(tmp_path, precision, transport):
    import torch.multiprocessing as mp
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.domain_decomposition.shm import shm_wanted
    from turbomace.md import MD, NVE

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    if transport == "shm" and not shm_wanted():
        pytest.skip("no shared-memory halo here (/dev/shm or the architecture)")
    port = 29400 + (os.getpid() % 45) + (0 if precision == "fp64" else 90) + (0 if transport == "shm" else 45)
    mp.start_processes(_worker, args=(2, port, path, precision, str(tmp_path), transport), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / f"cpu-{precision}-{transport}.npz")
    one = load(path, device="cpu", precision=precision)
    at = domain_structure()
    ref = one.compute(at)
    tol = 1e-11 if precision == "fp64" else 2e-5
    assert int(got["ghosts"]) > 0
    for e in ("energy", "energy2"):
        assert abs(float(got[e]) - float(ref["energy"])) <= tol * abs(float(ref["energy"])), e
    for k, r in (("forces", ref["forces"]), ("forces2", ref["forces"]), ("stress", ref["stress"])):
        assert np.abs(got[k] - r).max() <= tol * (np.abs(r).max() + 1e-12), k
    assert abs(float(got["other"]) - float(one.compute(sample_structures()[0])["energy"])) <= tol * max(
        1.0, abs(float(got["other"])))
    if precision == "fp64":  # the MD loop over two domains against one process
        traj = MD(one, ensemble=NVE(), timestep=2.0, fix_com=False, skin=SKIN, log_interval=STEPS).run(at, steps=STEPS)
        assert np.abs(got["x"] - traj.atoms.positions).max() < 1e-8
        assert np.abs(got["v"] - traj.atoms.get_velocities()).max() < 1e-8


def test_cpu_domains_refuse_polar_and_nccl():
    from types import SimpleNamespace

    from turbomace.domain_decomposition import DomainSystem

    model = SimpleNamespace(device="cpu", is_cuda=False, is_metal=False)
    atoms = SimpleNamespace(grid=None)
    with pytest.raises(NotImplementedError, match="polar"):
        DomainSystem(model, atoms, SimpleNamespace(nccl=False), polar={"total_charge": 0.0, "total_spin": 1.0})
    with pytest.raises(ValueError, match="gloo"):
        DomainSystem(model, atoms, SimpleNamespace(nccl=True))
    with pytest.raises(NotImplementedError, match="Metal"):
        DomainSystem(SimpleNamespace(device="mps", is_cuda=False, is_metal=True), atoms, SimpleNamespace(nccl=False))
