"""Exercise host-staged HIP domains with real Gloo and either CPU stand-ins or opt-in ROCm GPUs."""
import os
from types import SimpleNamespace

import numpy as np
import pytest


def test_hip_domain_guards(monkeypatch):
    import torch
    from turbomace import _hip_backend
    from turbomace.domain_decomposition import _hip

    monkeypatch.setenv("TM_HIP_DOMAINS", "1")
    model = SimpleNamespace(dispersion=None, is_field=False, is_polar=False, is_les=False, precision="fp64",
                            engine=SimpleNamespace(halo_width=12))
    comm = SimpleNamespace(backend="nccl", rank=0, size=1)
    dev = torch.device("cuda:1")
    at = SimpleNamespace(rank=0, device=dev, grid=SimpleNamespace(P=1, dims=(1, 1, 1), cutoff=5.))
    monkeypatch.setattr(_hip_backend, "resident_backend", lambda *args: dev)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    def validate(transport=None, overlap=None, budget=1.0):
        _hip.validate(model, at, comm, transport, overlap, None, budget)

    with pytest.raises(ValueError, match="gloo"):
        validate()
    comm.backend = "gloo"
    validate("host")
    for choice in ({"transport": "hccl"}, {"overlap": True}):
        with pytest.raises(NotImplementedError, match="host staging"):
            validate(**choice)
    for value in (-0.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="halo_buffer_mb"):
            validate(budget=value)
    at.rank = 1
    with pytest.raises(ValueError, match="rank"):
        validate()
    at.rank, at.device = 0, torch.device("cuda:0")
    with pytest.raises(ValueError, match="atoms"):
        validate()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(ValueError, match="current device"):
        validate()
    model.is_polar = True
    with pytest.raises(NotImplementedError, match="short-range"):
        validate()


def _worker(rank, size, port, path, native):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="1", TM_HIP_DOMAINS="1")
    import torch
    import torch.distributed as dist
    from support.helpers import sample_structures
    from support.hip_domains import HostModel, host_runtime
    from turbomace import load
    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid, init_from_slurm

    _, _, dev = init_from_slurm("gloo", device="hip" if native else "cpu")
    comm = Comm()
    try:
        with pytest.MonkeyPatch.context() as patch:
            if not native:
                host_runtime(patch)
            for precision in ("fp64", "fp32"):
                model = (load(path, device=f"hip:{rank}", precision=precision) if native
                         else HostModel(path, rank, precision))
                one = load(path, device="cpu", precision=precision)
                at = sample_structures()[0] * ((4, 2, 1) if size == 2 else (4, 4, 2))
                # Shift the whole structure so one atom will cross the periodic cut on the next update.
                frac = at.get_scaled_positions()
                frac[:, 0] += 0.9999 - frac[0, 0]
                at.set_scaled_positions(frac % 1)
                grid = Grid(at.cell.array, size, model.r_max + 0.4, dims=(2, 1, 1) if size == 2 else (2, 2, 2))
                local = DistributedAtoms.from_replicated(at, grid, rank, dev)
                if not native:
                    with pytest.raises(ValueError, match="must agree"):
                        DomainSystem(model, local, comm, halo_buffer_mb=rank)
                    different = Grid(at.cell.array, size, grid.cutoff + rank * 0.01, dims=grid.dims)
                    inconsistent = DistributedAtoms.from_replicated(at, different, rank, dev)
                    with pytest.raises(ValueError, match="grid"):
                        DomainSystem(model, inconsistent, comm)
                    patch.setenv("TM_HIP_DOMAINS", str(int(rank != 0)))
                    with pytest.raises((NotImplementedError, RuntimeError), match="TM_HIP_DOMAINS|another"):
                        DomainSystem(model, local, comm)
                    patch.setenv("TM_HIP_DOMAINS", "1")
                dom = DomainSystem(model, local, comm, skin=0.4, halo_transport="host", halo_buffer_mb=0.004)
                if not native:
                    model.reject = rank == 0
                    with pytest.raises((ValueError, RuntimeError), match="injected|another"):
                        dom.build()
                    assert dom.version is None
                    model.reject = False
                    dom.build()
                    model.engine.reject = rank == 1
                    with pytest.raises((ValueError, RuntimeError), match="injected|another"):
                        dom.compute()
                    assert not model.engine.installed
                    model.engine.reject = False
                    with pytest.raises(ValueError, match="must agree"):
                        dom.compute(stress=(rank == 0))
                    assert not model.engine.installed
                first = dom.compute()
                version = dom.version
                again = dom.compute()
                assert dom.version == version
                assert first["energy"] == again["energy"]
                assert torch.equal(first["forces"], again["forces"])
                assert torch.equal(first["stress"], again["stress"])
                assert dom.stats["halo_exchange_ms"] > 0 and dom.stats["ghosts"] > 0
                assert 0 < dom.stats["halo_buffer_bytes"] <= 2 * max(0.004 * 2**20,
                                                                   max(dom.send_off[-1], dom.recv_off[-1]) * 8)
                if not native:
                    assert {kind for kind, width in model.engine.calls} == {0, 1}
                tol = 1e-10 if precision == "fp64" else 2e-5

                def check(out):
                    forces = torch.zeros((len(at), 3), dtype=torch.float64, device=dev)
                    forces[local.ids] = out["forces"].double()
                    comm.allreduce(forces)
                    ref = one.compute(at)
                    for key, got in (("energy", out["energy"]), ("forces", forces.cpu().numpy()),
                                     ("stress", out["stress"].cpu().numpy())):
                        scale = max(np.max(np.abs(ref[key])), 1e-12)
                        np.testing.assert_allclose(got, ref[key], atol=tol * scale, rtol=0, err_msg=key)

                check(first)
                local.positions[:, 0] += 0.01
                at.positions[:, 0] += 0.01
                dom.update_ghosts()
                check(dom.compute())
                # Replacing the engine's graph on even one rank must fail collectively before peers send.
                if rank == 0:
                    model.compute(at)
                with pytest.raises((ValueError, RuntimeError), match="graph|another"):
                    dom.compute()
                assert dom.version is None
                dom.build()
                check(dom.compute())
                dom.close()
                assert dom.version is None
                if not native:
                    assert model.engine.owned == (-1, -1)
    finally:
        dist.destroy_process_group()


def _launch(tmp_path, size, native):
    import torch.multiprocessing as mp
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "sample.tmace")
    export_model(make_model()).save(path)
    port = 31000 + os.getpid() % 1000
    mp.start_processes(_worker, args=(size, port, path, native), nprocs=size, start_method="spawn")


def test_two_hip_domains_host_protocol(tmp_path):
    _launch(tmp_path, 2, False)


@pytest.mark.hip
@pytest.mark.parametrize("size", [2, 8])
def test_hip_domains_on_rocm(tmp_path, size):
    import torch

    if not torch.version.hip or torch.cuda.device_count() < size:
        pytest.skip(f"requires {size} AMD devices on one host")
    _launch(tmp_path, size, True)
