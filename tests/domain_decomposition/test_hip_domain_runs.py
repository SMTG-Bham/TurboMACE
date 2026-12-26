"""Rank-local ROCm dispatch, migration, load balancing and cross-grid restart with real Gloo."""
import os
from types import SimpleNamespace

import numpy as np
import pytest


def test_hip_domain_model_selection(monkeypatch):
    import torch
    from turbomace import model as api
    from turbomace.domain_decomposition import _hip, execution
    from turbomace.md import MD

    monkeypatch.setenv("TM_HIP_SIMULATION", "1")
    monkeypatch.delenv("TM_HIP_DOMAINS", raising=False)
    config = MD("test.tmace", domains="auto", device="hip")
    with pytest.raises(NotImplementedError, match="TM_HIP_DOMAINS"):
        execution._device(config)
    monkeypatch.setenv("TM_HIP_DOMAINS", "1")
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="ROCm"):
        execution._device(config)
    monkeypatch.setattr(torch.version, "hip", "6.3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    dev = torch.device("cuda:2")
    assert execution._device(config) == dev
    with pytest.raises(ValueError, match="current device"):
        execution._device(MD("test.tmace", domains="auto", device="cuda:1"))
    with pytest.raises(ValueError, match="current device"):
        execution._model("test.tmace", "hip:1")
    monkeypatch.setattr(_hip, "tensor_device", lambda model: dev)
    calls = []

    def load(path, device, precision, **options):
        calls.append((path, device, precision))
        return SimpleNamespace(is_hip=True, compute_torch=True, device=device)

    monkeypatch.setattr(api, "load", load)
    tm = config._resolve_model(dev)
    assert calls == [("test.tmace", "hip:2", "fp64")]
    assert execution._model(tm, dev) is tm
    assert execution._device(tm) == execution._device(MD(tm, domains="auto")) == dev
    with pytest.raises(ValueError, match="same device"):
        execution._model(tm, "cuda:0")
    monkeypatch.delenv("TM_HIP_DOMAINS")
    with pytest.raises(NotImplementedError, match="TM_HIP_DOMAINS"):
        MD(tm, domains="auto")._resolve_model(dev)


def _structure():
    from ase.build import bulk

    atoms = bulk("C", "diamond", a=3.57, cubic=True) * (4, 1, 1)
    atoms.rattle(0.04, seed=11)
    scaled = atoms.get_scaled_positions()
    scaled[:, 0] += 0.49995 - scaled[0, 0]
    atoms.set_scaled_positions(scaled % 1)
    velocity = np.random.default_rng(12).normal(0, 0.02, size=(len(atoms), 3))
    velocity[0, 0] = 0.6  # crosses the slab cut and forces a migration at the first rebuild
    atoms.set_velocities(velocity)
    return atoms


def _dynamics(model, case, domains=None):
    from turbomace.md import GLE, MD, NPT, NVE, NVT, Langevin, MTK

    ensemble = {"nve": NVE(), "langevin": NVT(Langevin(friction=0.02)),
                "npt": NPT(Langevin(friction=0.02), MTK(pressure=0.3, tau=150.0)),
                "gle": NVT(GLE([[0.1, 0.05], [-0.05, 0.2]], np.diag([300., 400.]), 300.))}[case]
    return MD(model, ensemble=ensemble, domains=domains, seed=402, timestep=0.1, fix_com=False,
              noise="hash", log_interval=1, log_stress=True, trajectory_interval=1, skin=0.01,
              balance=1.0 if case == "langevin" and domains else None, halo_buffer_mb=0.01)


def _check_md(result, ref, resumed=False):
    assert not result.failed and result.steps == ref.steps
    assert result.domain._hip and not result.domain.cpu
    for a, b in ((result.atoms.positions, ref.atoms.positions),
                 (result.atoms.cell.array, ref.atoms.cell.array),
                 (result.atoms.get_velocities(), ref.atoms.get_velocities()),
                 (result.atoms.get_forces(), ref.atoms.get_forces()),
                 (result.atoms.get_stress(), ref.atoms.get_stress())):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    for field in ("step", "energy", "kinetic", "temperature", "pressure", "conserved"):
        np.testing.assert_allclose(result.log[field], ref.log[field][-len(result.log):],
                                   rtol=1e-10, atol=1e-9, err_msg=field)
    if not resumed:
        np.testing.assert_allclose(result.trajectory, ref.trajectory, rtol=0, atol=1e-9)
    result.domain.close()


def _relaxations(model, one, atoms, dims):
    from ase import Atoms
    from turbomace.constraints import FixAtoms
    from turbomace.relax import (BFGS, BFGSLineSearch, CellAwareBFGS, ExpCell, FIRE, FIRE2, FrechetCell,
                                 LBFGS, LBFGSLineSearch, MDMin, NoCell, Relaxation, StrainCell, UnitCell)

    # A nonstationary dimer straddles the cut. Run to convergence as well as checking truncated trajectories.
    pair = Atoms("CC", positions=[[5.15, 3., 3.], [6.85, 3., 3.]], cell=[12., 7., 7.], pbc=True)
    expected = Relaxation(one, optimizer=LBFGS(), skin=0.1).run(pair, steps=20, fmax=1e-5)
    done = Relaxation(model, optimizer=LBFGS(), domains=dims, skin=0.1).run(pair, steps=20, fmax=1e-5)
    assert done.converged and expected.converged and 0 < done.steps == expected.steps
    np.testing.assert_allclose(done.atoms.positions, expected.atoms.positions, atol=1e-9, rtol=0)
    assert np.linalg.norm(done.atoms.get_forces(), axis=1).max() < 1e-5
    done.domain.close()
    cases = [(FIRE(), NoCell()), (FIRE2(), UnitCell(pressure=0.2)), (MDMin(), StrainCell()),
             (LBFGS(), ExpCell(pressure=0.1)), (CellAwareBFGS(), ExpCell()), (BFGS(), NoCell()),
             (BFGSLineSearch(), FrechetCell()), (LBFGSLineSearch(), ExpCell())]
    for opt, cell in cases:
        fixed = isinstance(cell, NoCell)
        options = dict(optimizer=opt, cell=cell, skin=0.01, halo_buffer_mb=0.003,
                       constraints=[FixAtoms([0, 8])] if fixed else None)
        got, stats = Relaxation(model, domains=dims, **options).run(atoms, steps=3, fmax=1e-8, return_stats=True)
        ref = Relaxation(one, **options).run(atoms, steps=3, fmax=1e-8)
        assert not got.failed and (got.steps, got.converged) == (ref.steps, ref.converged)
        assert got.energy == pytest.approx(ref.energy, abs=1e-9, rel=0)
        assert stats.rebuilds >= 1 and got.domain._hip
        dom = got.domain
        assert dom.stats["halo_buffer_bytes"] <= 2 * max(0.003 * 2**20, max(dom.send_off[-1], dom.recv_off[-1]) * 8)
        np.testing.assert_allclose(got.atoms.positions, ref.atoms.positions, rtol=0, atol=1e-8)
        np.testing.assert_allclose(got.atoms.cell.array, ref.atoms.cell.array, rtol=0, atol=1e-8)
        np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=1e-8)
        if fixed:
            np.testing.assert_allclose(got.atoms.positions[[0, 8]], atoms.positions[[0, 8]], rtol=0, atol=1e-10)
        else:
            np.testing.assert_allclose(got.atoms.get_stress(), ref.atoms.get_stress(), rtol=0, atol=1e-8)
        got.domain.close()


def _worker(rank, size, port, out, native):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="1", TM_HIP_DOMAINS="1", TM_HIP_SIMULATION="1")
    import torch
    import torch.distributed as dist
    from support.hip_domains import HostModel, host_runtime
    from support.hip_drivers import CHECKPOINT
    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm

    init_from_slurm("gloo", device="hip" if native else "cpu")
    try:
        with pytest.MonkeyPatch.context() as patch:
            one = load(CHECKPOINT, device="cpu")
            if native:
                model = load(CHECKPOINT, device=f"hip:{rank}")
            else:
                model = HostModel(CHECKPOINT, rank)
                host_runtime(patch)
                patch.setattr(torch.version, "hip", "6.3")
                patch.setenv("TM_HIP_SIMULATION", str(rank))
                with pytest.raises((NotImplementedError, RuntimeError), match="TM_HIP_SIMULATION|another"):
                    _dynamics(model, "nve", "auto").run(_structure(), steps=1)
                patch.setenv("TM_HIP_SIMULATION", "1")
                from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid

                original = _structure()
                grid = Grid(original.cell.array, size, model.r_max)
                local = DistributedAtoms.from_replicated(original, grid, rank, "cpu")
                with pytest.MonkeyPatch.context() as route:
                    if rank == 0:
                        route.setattr(grid, "owner", lambda frac: torch.full((len(frac),), size + 1))
                    with pytest.raises(RuntimeError, match="neighbouring domain"):
                        DomainSystem(model, local, Comm()).build()
            atoms = _structure()
            for case in ("nve", "langevin", "npt", "gle"):
                result = _dynamics(model, case, (2, 1, 1)).run(atoms, steps=4)
                if case == "nve":
                    assert bool((result.domain.atoms.ids == 0).any()) == (rank == 1)
                ref = _dynamics(one, case).run(atoms, steps=4)
                _check_md(result, ref)
            if not native:
                from turbomace.relax import Relaxation

                model.reject = rank == 0
                with pytest.raises((ValueError, RuntimeError), match="injected|another"):
                    Relaxation(model, domains="auto").run(atoms, steps=2)
                model.reject = False
            _relaxations(model, one, atoms, (2, 1, 1))
            part = _dynamics(model, "gle", (2, 1, 1)).run(atoms, steps=2, checkpoint_dir=out, checkpoint_interval=2)
            assert not part.failed
            part.domain.close()
            dist.barrier()
            dist.destroy_process_group()
            if rank == 0:
                # Load both checkpoint shards onto one rank. Atom IDs, images, velocities, bath state and
                # the step counter must be restored before the next counter-based draw.
                dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
                resumed = _dynamics(model, "gle", "auto").run(atoms, steps=4, checkpoint_dir=out)
                assert resumed.domain.grid.P == 1 and list(resumed.log["step"]) == [3, 4]
                _check_md(resumed, ref, resumed=True)
                _relaxations(model, one, atoms, (1, 1, 1))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=pytest.mark.hip)])
def test_hip_domain_runs(tmp_path, native):
    import torch
    import torch.multiprocessing as mp

    if native and (not torch.version.hip or torch.cuda.device_count() < 2):
        pytest.skip("requires two ROCm devices on one host")
    port = 32000 + os.getpid() % 1000
    mp.start_processes(_worker, args=(2, port, str(tmp_path), native), nprocs=2, start_method="spawn")
