"""Constraints with ``domains=`` (one structure over several ranks) against the same run on one GPU.

Two gloo ranks share a single GPU, or four ranks use multiple GPUs. Every constraint call gathers the field by atom id,
so the domains run must follow the single-device one to rounding: fixed atoms and rigid bonds in NVT and in NPT
(stochastic cell rescaling), and a relaxation with fixed atoms.
"""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4
MD_KW = dict(
    timestep=1.0, steps=20, skin=SKIN, log_interval=10, seed=3, temperature=600.0
)


def _structure():
    from support.domain_helpers import domain_structure

    at = domain_structure()
    # Anchoring constraints disable COM removal in both paths, including initial velocities.
    at.set_velocities(at.get_velocities() + np.array([0.01, -0.02, 0.03]))
    return at


def _constraints(at):
    from turbomace.constraints import FixAtoms, FixBondLengths

    # rigid bonds between nearest neighbours of a few atoms spread over the cell (some cross domain boundaries)
    # Only 24 centres are sampled. An all-pairs MIC matrix here exhausts host
    # memory on a workstation when all four workers build the fixture together.
    indices = np.arange(len(at))
    pairs, used = [], set()
    for i in range(0, len(at), max(1, len(at) // 24)):
        distances = at.get_distances(i, indices, mic=True)
        distances[i] = np.inf
        j = int(np.argmin(distances))
        if i in used or j in used:
            continue
        used.update((i, j))
        pairs.append((i, j))
    fixed = [k for k in range(3, len(at), max(1, len(at) // 10)) if k not in used][:8]
    return [FixAtoms(fixed), FixBondLengths(pairs)]


def _cases():
    from turbomace.md import NPT, NVT, Bussi, CRescale

    return {
        "nvt": NVT(Bussi(tau=40.0)),
        "npt": NPT(
            Bussi(tau=40.0), CRescale(pressure=1.0, compressibility=0.05, tau=100.0)
        ),
    }


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE=str(size),
        LOCAL_RANK=str(rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD
    from turbomace.relax import FIRE, NoCell, Relaxation

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    save = {}
    for case, ens in _cases().items():
        at = _structure()
        r = MD(
            tm,
            ensemble=ens,
            domains="auto",
            constraints=_constraints(at),
            log_stress=True,
            timestep=MD_KW["timestep"],
            skin=MD_KW["skin"],
            log_interval=MD_KW["log_interval"],
            seed=MD_KW["seed"],
        ).run(at, steps=MD_KW["steps"], temperature=MD_KW["temperature"])
        assert not r.failed
        save[f"{case}_x"] = r.atoms.positions
        save[f"{case}_v"] = r.atoms.get_velocities()
        save[f"{case}_cell"] = r.atoms.cell.array
        save[f"{case}_T"] = r.log["temperature"]
        save[f"{case}_stress"] = r.log["stress"]
    at = _structure()
    r = Relaxation(
        tm,
        optimizer=FIRE(),
        cell=NoCell(),
        skin=SKIN,
        domains="auto",
        constraints=_constraints(at)[:1],
    ).run(at, steps=20, fmax=0.01)
    save["relax_x"] = r.atoms.positions
    if rank == 0:
        np.savez(os.path.join(out_dir, "cons.npz"), **save)
    dist.destroy_process_group()


def test_constraints_over_domains_match_one_gpu(tmp_path):
    import torch
    import torch.multiprocessing as mp

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs a CUDA build and a GPU")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD
    from turbomace.relax import FIRE, NoCell, Relaxation

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    size = 4 if torch.cuda.device_count() > 1 else 2
    mp.start_processes(
        _worker,
        args=(size, 29600 + (os.getpid() % 90), path, str(tmp_path)),
        nprocs=size,
        start_method="spawn",
    )
    got = np.load(tmp_path / "cons.npz")
    tm = load(path, device="cuda:0", precision="fp64")
    for case, ens in _cases().items():
        at = _structure()
        cons = _constraints(at)
        ref = MD(
            tm,
            ensemble=ens,
            noise="hash",
            constraints=cons,
            log_stress=True,
            timestep=MD_KW["timestep"],
            skin=MD_KW["skin"],
            log_interval=MD_KW["log_interval"],
            seed=MD_KW["seed"],
        ).run(at, steps=MD_KW["steps"], temperature=MD_KW["temperature"])
        assert not ref.failed
        assert np.abs(got[f"{case}_x"] - ref.atoms.positions).max() < 1e-8, case
        assert np.abs(got[f"{case}_v"] - ref.atoms.get_velocities()).max() < 1e-8, case
        assert np.abs(got[f"{case}_cell"] - ref.atoms.cell.array).max() < 1e-9, case
        np.testing.assert_allclose(
            got[f"{case}_T"], ref.log["temperature"], rtol=1e-8, atol=1e-8
        )
        np.testing.assert_allclose(
            got[f"{case}_stress"], ref.log["stress"], rtol=1e-8, atol=1e-8
        )
        fixed = cons[0].indices
        assert np.abs(ref.atoms.get_velocities()[list(fixed)]).max() == 0.0
    at = _structure()
    ref = Relaxation(
        tm, optimizer=FIRE(), cell=NoCell(), skin=SKIN, constraints=_constraints(at)[:1]
    ).run(at, steps=20, fmax=0.01)
    assert np.abs(got["relax_x"] - ref.atoms.positions).max() < 1e-7
    assert (
        np.abs(
            ref.atoms.positions[list(_constraints(at)[0].indices)]
            - at.positions[list(_constraints(at)[0].indices)]
        ).max()
        < 1e-12
    )
