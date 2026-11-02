"""turbomace.md and turbomace.relax over many GPUs (#44, ``domains=``) against the single-GPU path.

Eight ranks (2x2x2 domains) share the available GPUs through gloo, as in tests/test_dd.py. With counter-based
noise (``noise="hash"``) MD on one GPU and over the domains follows the same trajectory to rounding for NVE,
Langevin (with fresh Maxwell-Boltzmann velocities) and Bussi; FIRE, FIRE 2.0 and L-BFGS relaxations take the same
steps to the same positions. Logs and results come back in the single-GPU form.
"""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4
MD_CASES = {
    "nve": dict(ensemble="nve"),
    "langevin": dict(ensemble="nvt_langevin", temperature=900.0, friction=0.02, momenta=False),
    "bussi": dict(ensemble="nvt_bussi", temperature=600.0, tau=40.0),
}
# steps per optimiser: L-BFGS amplifies rounding on this rough synthetic landscape (one GPU alone: a 1e-12 A
# perturbation grows to 3e-7 A in 40 steps and to 28 eV in 80), FIRE does not
RELAX_CASES = {"fire": 80, "fire2": 80, "lbfgs": 20}
MD_KW = dict(timestep=2.0, steps=30, skin=SKIN, log_interval=10, seed=3, trajectory_interval=15)
RELAX_KW = dict(fmax=0.05, relax_cell=False, skin=SKIN)  # the synthetic model's minimum is far: a fixed number
# of steps compares the paths step by step


def _md_structure(momenta=True):
    from test_dd import _structure

    at = _structure()
    if not momenta:
        at.set_momenta(None)
    return at


def _relax_structure():
    from helpers import sample_structures

    a = sample_structures()[0] * (8, 8, 4)
    a.rattle(0.12, seed=11)
    return a


def _md_args(case):
    kw = dict(MD_CASES[case])
    momenta = kw.pop("momenta", True)
    return _md_structure(momenta), kw


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain import init_from_slurm
    from turbomace.md import md
    from turbomace.relax import relax

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    save = {}
    for case in MD_CASES:
        at, kw = _md_args(case)
        r = md(at, tm, domains="auto", **kw, **MD_KW)
        assert r.domain.grid.dims == (2, 2, 2) and not r.failed
        save[f"md_{case}_x"] = r.atoms.positions
        save[f"md_{case}_v"] = r.atoms.get_velocities()
        save[f"md_{case}_log"] = np.stack([r.log[k] for k in ("step", "energy", "kinetic", "temperature", "pressure")])
        save[f"md_{case}_traj"] = r.trajectory
        save[f"md_{case}_rebuilds"] = r.domain.stats.get("edges", 0)
    for opt, n in RELAX_CASES.items():
        r = relax(_relax_structure(), tm, optimizer=opt, domains="auto", steps=n, **RELAX_KW)
        save[f"relax_{opt}_x"] = r.atoms.positions
        save[f"relax_{opt}_e"] = r.energy
        save[f"relax_{opt}_steps"] = r.steps
        save[f"relax_{opt}_conv"] = r.converged
    if rank == 0:
        np.savez(os.path.join(out_dir, "domains.npz"), **save)
    dist.destroy_process_group()


def test_md_and_relax_over_domains_match_one_gpu(tmp_path):
    import torch
    import torch.multiprocessing as mp
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import md
    from turbomace.relax import relax

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_worker, args=(8, 29500 + (os.getpid() % 90), path, str(tmp_path)), nprocs=8,
                       start_method="spawn")
    got = np.load(tmp_path / "domains.npz", allow_pickle=True)
    tm = load(path, device="cuda:0", precision="fp64")
    for case in MD_CASES:
        at, kw = _md_args(case)
        ref = md(at, tm, noise="hash", **kw, **MD_KW)
        assert not ref.failed
        log = np.stack([ref.log[k] for k in ("step", "energy", "kinetic", "temperature", "pressure")])
        assert np.array_equal(got[f"md_{case}_log"][0], log[0]), case  # same log steps
        np.testing.assert_allclose(got[f"md_{case}_log"][1:], log[1:], rtol=1e-8, atol=1e-8, err_msg=case)
        assert np.abs(got[f"md_{case}_x"] - ref.atoms.positions).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_v"] - ref.atoms.get_velocities()).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_traj"] - ref.trajectory).max() < 1e-8, case
    for opt, n in RELAX_CASES.items():
        ref = relax(_relax_structure(), tm, optimizer=opt, steps=n, **RELAX_KW)
        assert bool(got[f"relax_{opt}_conv"]) == ref.converged, opt
        assert int(got[f"relax_{opt}_steps"]) == ref.steps, (opt, int(got[f"relax_{opt}_steps"]), ref.steps)
        assert abs(float(got[f"relax_{opt}_e"]) - ref.energy) <= 1e-9 * abs(ref.energy), opt
        assert np.abs(got[f"relax_{opt}_x"] - ref.atoms.positions).max() < 1e-7, opt


def test_hash_noise_is_independent_of_batching():
    """noise="hash": a structure gets the same Langevin trajectory alone and batched with another (the default
    torch generator does not promise that)."""
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    from helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.md import md
    from turbomace.model import TurboMACE

    tm = TurboMACE(export_model(make_model()), device="cuda", precision="fp64")
    a, b = sample_structures()[0] * (2, 2, 2), sample_structures()[0] * (3, 2, 2)
    kw = dict(ensemble="nvt_langevin", temperature=500.0, steps=20, timestep=1.0, seed=5, noise="hash")
    alone = md([a], tm, **kw)[0]
    both = md([a, b], tm, **kw)[0]
    assert np.abs(alone.atoms.positions - both.atoms.positions).max() < 1e-10
    with pytest.raises(ValueError):
        md(a, tm, noise="random")


def test_domains_needs_a_distributed_job():
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    import torch.distributed as dist
    if dist.is_initialized():
        pytest.skip("a process group exists")
    from helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.md import md
    from turbomace.model import TurboMACE
    from turbomace.relax import relax

    tm = TurboMACE(export_model(make_model()), device="cuda", precision="fp64")
    at = sample_structures()[0] * (2, 2, 2)
    with pytest.raises(ValueError, match="torch.distributed"):
        md(at, tm, domains="auto", steps=1)
    with pytest.raises(ValueError, match="relax_cell=False"):
        relax(at, tm, domains="auto")
