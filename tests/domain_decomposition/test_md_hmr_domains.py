"""Hydrogen mass repartitioning and rigid X-H bonds (#42) over domains: two gloo ranks (sharing the GPUs, one is
enough) against the single-GPU run with counter-based noise, on water whose molecules straddle the domain boundary.
The repartitioned masses reach the domains and the bonds hold across ranks."""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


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


def _system():
    from turbomace.md import repartition_masses

    return repartition_masses(_water())


def _kw():
    from turbomace.constraints import FixBondLengths, hydrogen_bonds
    from turbomace.md import NVT, Langevin

    return dict(ensemble=NVT(Langevin(0.02)), timestep=2.0, log_interval=10, seed=1, skin=0.4, noise="hash",
                constraints=[FixBondLengths(hydrogen_bonds(_system()))]), dict(temperature=300.0, steps=30)


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    cfg, run = _kw()
    r = MD(tm, domains="auto", **cfg).run(_system(), **run)
    assert not r.failed and r.domain.grid.dims != (1, 1, 1)
    if rank == 0:
        np.savez(os.path.join(out_dir, "hmr.npz"), x=r.atoms.positions, v=r.atoms.get_velocities(),
                 m=r.atoms.get_masses(), step=r.log["step"], temp=r.log["temperature"])
    dist.destroy_process_group()


def test_hmr_and_rigid_bonds_over_domains_match_one_gpu(tmp_path):
    import torch
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and a device")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD

    path = str(tmp_path / "model.tmace")
    export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)).save(path)
    mp.start_processes(_worker, args=(2, 29700 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "hmr.npz")
    tm = load(path, device="cuda:0", precision="fp64")
    cfg, run = _kw()
    system = _system()
    ref = MD(tm, **cfg).run(system, **run)
    assert not ref.failed and list(got["step"]) == list(ref.log["step"])
    assert np.array_equal(got["m"], system.get_masses())
    from turbomace.constraints import hydrogen_bonds
    for x, h in hydrogen_bonds(system):  # the bonds hold on every rank's atoms
        d = np.linalg.norm(got["x"][h] - got["x"][x] - system.cell.array.T @ np.round(
            np.linalg.solve(system.cell.array.T, got["x"][h] - got["x"][x])))
        assert abs(d - system.get_distance(x, h, mic=True)) < 1e-7
    np.testing.assert_allclose(got["temp"], ref.log["temperature"], rtol=1e-8)
    assert np.abs(got["x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["v"] - ref.atoms.get_velocities()).max() < 1e-8
