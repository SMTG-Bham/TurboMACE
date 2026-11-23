"""A target-temperature ramp (#127) over domains, also resumed from a checkpoint in the middle of the ramp: two gloo
ranks (sharing the GPUs, one is enough) against the single-GPU run with counter-based noise. The domain driver installs
the same schedule from the step number, so the trajectories agree to rounding and the logged targets are equal. The
checkpoint stores the schedule, and resuming it with another ramp raises (#519)."""

import os

import numpy as np
import pytest

from support.devices import skip_unless_cuda
from support.molecules import water_lattice

pytestmark = pytest.mark.cuda


def _kw():
    from turbomace.md import NVT, Langevin, Ramp

    return dict(ensemble=NVT(Langevin(0.02)), timestep=0.5, log_interval=10, seed=1, skin=0.4, noise="hash"), \
        dict(temperature=Ramp(300.0, 600.0, steps=20, hold=5), steps=30)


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
    r = MD(tm, domains="auto", **cfg).run(water_lattice(), **run)
    assert not r.failed and r.domain.grid.dims != (1, 1, 1)
    # checkpointed at step 15 (in the ramp) and resumed by the same call to 30 steps: the unbroken trajectory
    ck = os.path.join(out_dir, "ck")
    MD(tm, domains="auto", **cfg).run(water_lattice(), **dict(run, steps=15), checkpoint_dir=ck, checkpoint_interval=10)
    rr = MD(tm, domains="auto", **cfg).run(water_lattice(), **run, checkpoint_dir=ck, checkpoint_interval=10)
    # the checkpoint stores the schedule (#519): resuming it with another ramp is refused on every rank
    from turbomace.md import Ramp

    other = dict(run, temperature=Ramp(300.0, 900.0, steps=20, hold=5))
    try:
        MD(tm, domains="auto", **cfg).run(water_lattice(), **other, checkpoint_dir=ck)
        refused = ""
    except ValueError as exc:
        refused = str(exc)
    if rank == 0:
        np.savez(os.path.join(out_dir, "ramp.npz"), x=r.atoms.positions, v=r.atoms.get_velocities(),
                 target=r.log["target_temperature"], step=r.log["step"], temp=r.log["temperature"],
                 rx=rr.atoms.positions, rv=rr.atoms.get_velocities(), rtarget=rr.log["target_temperature"],
                 rstep=rr.log["step"], refused=refused)
    dist.destroy_process_group()


def test_ramp_over_domains_matches_one_gpu(tmp_path):
    import torch.multiprocessing as mp

    skip_unless_cuda()
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD

    path = str(tmp_path / "model.tmace")
    export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)).save(path)
    mp.start_processes(_worker, args=(2, 29600 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "ramp.npz")
    tm = load(path, device="cuda:0", precision="fp64")
    cfg, run = _kw()
    ref = MD(tm, **cfg).run(water_lattice(), **run)
    assert list(got["step"]) == list(ref.log["step"])
    assert np.array_equal(got["target"], ref.log["target_temperature"])
    assert ref.log["target_temperature"][-1] == 600.0
    np.testing.assert_allclose(got["temp"], ref.log["temperature"], rtol=1e-8)
    assert np.abs(got["x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["v"] - ref.atoms.get_velocities()).max() < 1e-8
    # the run resumed from the step-15 checkpoint (mid-ramp) continues the schedule: logs 20, 30 and the unbroken state
    assert list(got["rstep"]) == [20, 30]
    assert np.array_equal(got["rtarget"], ref.log["target_temperature"][ref.log["step"] >= 20])
    assert np.abs(got["rx"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["rv"] - ref.atoms.get_velocities()).max() < 1e-8
    assert "written with temperature Ramp(300.0, 600.0, steps=20, hold=5)" in str(got["refused"])
