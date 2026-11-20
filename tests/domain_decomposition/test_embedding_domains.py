"""domains= evaluates the structure's joint-embedding charge and spin (#355).

Two ranks share one GPU through gloo, so the halo exchange runs between them; their MD trajectory and relaxation
energy must match one GPU on the same charged structure. The structure's charge and spin change the energy by far
more than the tolerances, so a run that fell back to the neutral singlet fails.
"""
import os

import numpy as np
import pytest

from support.domain_helpers import domain_structure
from turbomace import _core
from turbomace.md import NVE

pytestmark = pytest.mark.cuda

SKIN = 0.4
MD_KW = dict(timestep=2.0, skin=SKIN, log_interval=5, fix_com=False)
RELAX_KW = dict(fmax=1e6, skin=SKIN, steps=1)  # converged at the start: the energy of the input


def _charged():
    a = domain_structure()
    a.info.update(total_charge=1.0, total_spin=3.0)
    return a


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD
    from turbomace.relax import FIRE, NoCell, Relaxation

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64", radial="exact")
    r = MD(tm, ensemble=NVE(), domains="auto", **MD_KW).run(_charged(), steps=10)
    assert not r.failed
    rr = Relaxation._run_with_options(_charged(), tm, domains="auto", optimizer=FIRE(), cell=NoCell(), **RELAX_KW)
    assert not rr.failed
    if rank == 0:
        np.savez(os.path.join(out_dir, "dd.npz"), dims=np.asarray(r.domain.grid.dims), md_x=r.atoms.positions,
                 md_v=r.atoms.get_velocities(), relax_e=rr.energy)
    dist.destroy_process_group()


def test_two_ranks_on_one_gpu_use_charge_and_spin(tmp_path):
    import torch
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and device")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD

    path = str(tmp_path / "model.tmace")
    export_model(make_model(embedding=True)).save(path)
    port = 29600 + (os.getpid() % 90)
    mp.start_processes(_worker, args=(2, port, path, str(tmp_path)), nprocs=2, start_method="spawn")
    got = np.load(tmp_path / "dd.npz")
    assert int(np.prod(got["dims"])) == 2

    one = load(path, device="cuda:0", precision="fp64", radial="exact")
    at = _charged()
    e = one.compute(at)["energy"]
    neutral = _charged()
    neutral.info.update(total_charge=0.0, total_spin=1.0)
    assert abs(one.compute(neutral)["energy"] - e) > 1e-3  # the inputs matter
    assert abs(float(got["relax_e"]) - e) <= 1e-9 * abs(e)
    ref = MD(one, ensemble=NVE(), **MD_KW).run(_charged(), steps=10)
    assert np.abs(got["md_x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["md_v"] - ref.atoms.get_velocities()).max() < 1e-8
