"""turbomace.md and turbomace.relax over many GPUs (#44, ``domains=``) against the single-GPU path.

Eight ranks (2x2x2 domains) share the available GPUs through gloo, as in
tests/domain_decomposition/test_domain_decomposition.py. With counter-based
noise (``noise="hash"``) MD on one GPU and over the domains follows the same trajectory to rounding for NVE,
Langevin (with fresh Maxwell-Boltzmann velocities), Bussi, a Nose-Hoover chain, Andersen, NpT with isotropic and
anisotropic stochastic cell rescaling, NpT with the G-JF thermostat and Langevin piston (#45; its in-step per-atom
scratch migrates with the atoms), full-cell MTK and with load balancing; FIRE, L-BFGS, BFGS, CellAwareBFGS and
L-BFGS with a line search, at fixed and variable cell, take the same steps to the same positions. A run
checkpointed and resumed through md(...) equals an unbroken one, and per-rank trajectory files hold the gathered
frames. Logs and results come back in the single-GPU form.
"""

import os

import numpy as np
import pytest

from support.devices import cuda_available

pytestmark = pytest.mark.cuda

SKIN = 0.4


def _md_cases():
    from turbomace.md import (GJF, MTK, NPT, NVE, NVT, Andersen, Bussi, CRescale, Langevin, LangevinPiston,
                              NoseHooverChain)

    return {
        "nve": dict(ensemble=NVE()),
        "langevin": dict(ensemble=NVT(Langevin(friction=0.02)), temperature=900.0, momenta=False),
        "bussi": dict(ensemble=NVT(Bussi(tau=40.0)), temperature=600.0),
        "nhc": dict(ensemble=NVT(NoseHooverChain(tau=20.0, chain_length=3, n_respa=2)), temperature=900.0),
        "npt_bussi": dict(ensemble=NPT(Bussi(tau=40.0), CRescale(pressure=2.0, compressibility=0.05, tau=50.0)),
                          temperature=600.0),
        "npt_aniso": dict(ensemble=NPT(Bussi(tau=40.0), CRescale(pressure=2.0, compressibility=0.05, tau=50.0,
                                                                  anisotropic=True)), temperature=600.0),
        "andersen": dict(ensemble=NVT(Andersen(collision_frequency=0.02)), temperature=600.0),
        # the rattled synthetic crystal never pushes back against 2 GPa (its pressure falls as it shrinks), so the
        # inertial barostats need slow periods here: a Langevin piston with tau 100 fs collapses the cell to V <= 0
        # within 30 steps. The piston at 1000 fs moves the volume by 1-4%, enough to exercise it (and its per-atom
        # scratch) on both paths
        "npt_gjf": dict(ensemble=NPT(GJF(friction=0.02), LangevinPiston(pressure=2.0, compressibility=0.05, tau=1000.0,
                                                                          friction=0.02)), temperature=600.0),
        "nve_balanced": dict(ensemble=NVE(), balance=1.0),  # domains only (rebalance at every rebuild)
        # MTK (#45): the cell moves between the half drifts (MID), sums of the kinetic tensor over the ranks
        "npt_mtk_full": dict(ensemble=NPT(Langevin(friction=0.02), MTK(pressure=-1.0, tau=100.0)),
                             temperature=600.0),
    }


MD_CASES = ("nve", "langevin", "bussi", "nhc", "npt_bussi", "npt_aniso", "andersen", "npt_gjf", "nve_balanced",
            "npt_mtk_full")
# steps per optimiser: L-BFGS amplifies rounding on this rough synthetic landscape (one GPU alone: a 1e-12 A
# perturbation grows to 3e-7 A in 40 steps and to 28 eV in 80), FIRE does not.
# #45: line searches branch on energy comparisons, so they are kept short like L-BFGS; they stop at the step
# limit, so the retreat to the best point of the line runs on both paths
RELAX_CASES = {"fire": 80, "lbfgs": 20, "lbfgs_cell": 20, "bfgs": 20, "lbfgsls_cell": 12, "cabfgs_cell": 20}
LOG_FIELDS = ("step", "energy", "kinetic", "temperature", "pressure", "volume", "conserved")
MD_KW = dict(timestep=2.0, steps=30, skin=SKIN, log_interval=10, seed=3, trajectory_interval=15)
RELAX_KW = dict(fmax=0.05, skin=SKIN)  # the synthetic model's minimum is far: a fixed number
# of steps compares the paths step by step


def _md_structure(momenta=True):
    from support.domain_helpers import domain_structure

    at = domain_structure()
    if not momenta:
        at.set_momenta(None)
    return at


def _relax_structure(small=False):
    from support.helpers import sample_structures

    a = sample_structures()[0] * ((4, 4, 2) if small else (8, 8, 4))  # small: BFGS's dense matrix (2x2x2 domains)
    a.rattle(0.12, seed=11)
    return a


def _relax_args(case, n):
    from turbomace.relax import BFGS, FIRE, LBFGS, CellAwareBFGS, ExpCell, LBFGSLineSearch, NoCell

    opt = case.split("_")[0]
    optimizer = {"fire": FIRE(), "lbfgs": LBFGS(), "bfgs": BFGS(), "cabfgs": CellAwareBFGS(),
                 "lbfgsls": LBFGSLineSearch()}[opt]
    kw = dict(RELAX_KW, steps=n, optimizer=optimizer, cell=ExpCell() if case.endswith("_cell") else NoCell())
    return _relax_structure(small=opt in ("bfgs", "cabfgs")), kw


def _md_args(case):
    kw = dict(_md_cases()[case])
    momenta = kw.pop("momenta", True)
    return _md_structure(momenta), kw


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port))
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    _, _, dev = init_from_slurm("gloo")
    tm = load(model_path, device=dev, precision="fp64")
    save = {}
    for case in MD_CASES:
        at, kw = _md_args(case)
        # 2x2x2: every axis split, so edges and corners exchange too (domains="auto" picks 1x2x4 here, #678; the
        # runs below keep "auto")
        r = MD._run_with_options(at, tm, domains=(2, 2, 2), **kw, **MD_KW)
        assert r.domain.grid.dims == (2, 2, 2) and not r.failed
        save[f"md_{case}_x"] = r.atoms.positions
        save[f"md_{case}_v"] = r.atoms.get_velocities()
        save[f"md_{case}_cell"] = r.atoms.cell.array
        save[f"md_{case}_log"] = np.stack([r.log[k] for k in LOG_FIELDS])
        save[f"md_{case}_traj"] = r.trajectory
        if case == "nve_balanced":
            save["balanced_cuts_moved"] = not r.domain.grid.uniform
    # checkpoints through md(...): 15 steps, then the same call to 30 steps resumes; per-rank trajectory files
    at, kw = _md_args("bussi")
    ck = os.path.join(out_dir, "ck")
    traj = os.path.join(out_dir, "traj")
    kw2 = dict(MD_KW, steps=15, checkpoint_dir=ck, checkpoint_interval=10, trajectory_dir=traj, gather=False)
    MD._run_with_options(at, tm, domains="auto", **kw, **kw2)
    kw2["steps"] = 30
    r = MD._run_with_options(at, tm, domains="auto", **kw, **dict(kw2, gather=True))
    from turbomace.md import checkpoint_ensemble
    save["resumed_ensemble_ok"] = checkpoint_ensemble(ck) == kw["ensemble"]
    save["resumed_x"] = r.atoms.positions
    save["resumed_v"] = r.atoms.get_velocities()
    save["resumed_first_log"] = r.log["step"][0]
    # the Nose-Hoover chain's per-system state (xi, p_xi) goes through the checkpoint
    at, kw = _md_args("nhc")
    ck = os.path.join(out_dir, "ck_nhc")
    kw3 = dict(MD_KW, steps=15, checkpoint_dir=ck, checkpoint_interval=10, trajectory_interval=0)
    MD._run_with_options(at, tm, domains="auto", **kw, **kw3)
    r = MD._run_with_options(at, tm, domains="auto", **kw, **dict(kw3, steps=30))
    save["resumed_nhc_x"] = r.atoms.positions
    save["resumed_nhc_conserved"] = r.log["conserved"]
    save["resumed_nhc_steps"] = r.log["step"]
    for case, n in RELAX_CASES.items():
        a, kw = _relax_args(case, n)
        r = Relaxation._run_with_options(a, tm, domains="auto", **kw)
        assert not r.failed, case
        save[f"relax_{case}_x"] = r.atoms.positions
        save[f"relax_{case}_cell"] = r.atoms.cell.array
        save[f"relax_{case}_e"] = r.energy
        save[f"relax_{case}_steps"] = r.steps
        save[f"relax_{case}_conv"] = r.converged
    if rank == 0:
        np.savez(os.path.join(out_dir, "domains.npz"), **save)
    dist.destroy_process_group()


def test_md_and_relax_over_domains_match_one_gpu(tmp_path):
    import torch
    import torch.multiprocessing as mp
    if not (cuda_available() and torch.cuda.device_count() >= 2):
        pytest.skip("needs a CUDA build and two devices")
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_worker, args=(8, 29500 + (os.getpid() % 90), path, str(tmp_path)), nprocs=8,
                       start_method="spawn")
    got = np.load(tmp_path / "domains.npz", allow_pickle=True)
    tm = load(path, device="cuda:0", precision="fp64")
    for case in MD_CASES:
        at, kw = _md_args(case)
        kw.pop("balance", None)
        ref = MD._run_with_options(at, tm, noise="hash", **kw, **MD_KW)
        assert not ref.failed
        log = np.stack([ref.log[k] for k in LOG_FIELDS])
        assert np.array_equal(got[f"md_{case}_log"][0], log[0]), case  # same log steps
        np.testing.assert_allclose(got[f"md_{case}_log"][1:], log[1:], rtol=1e-8, atol=1e-8, err_msg=case)
        assert np.abs(got[f"md_{case}_x"] - ref.atoms.positions).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_v"] - ref.atoms.get_velocities()).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_traj"] - ref.trajectory).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_cell"] - ref.atoms.cell.array).max() < 1e-9, case
        if case.startswith("npt"):
            assert abs(ref.log["volume"][-1] / ref.log["volume"][0] - 1) > 1e-4, case  # the cell did move
    assert bool(got["balanced_cuts_moved"])
    # resumed from the final (step 15) checkpoint of a 15-step run: the 30-step bussi trajectory
    at, kw = _md_args("bussi")
    ref = MD._run_with_options(at, tm, noise="hash", **kw, **MD_KW)
    assert int(got["resumed_first_log"]) == 20  # logs of the resumed part only
    assert bool(got["resumed_ensemble_ok"])  # the checkpoint holds ensemble.to_dict()
    assert np.abs(got["resumed_x"] - ref.atoms.positions).max() < 1e-8
    assert np.abs(got["resumed_v"] - ref.atoms.get_velocities()).max() < 1e-8
    at, kw = _md_args("nhc")
    ref_nhc = MD._run_with_options(at, tm, noise="hash", **kw, **MD_KW)
    assert np.abs(got["resumed_nhc_x"] - ref_nhc.atoms.positions).max() < 1e-8
    assert list(got["resumed_nhc_steps"]) == [20, 30]  # resumed from the step-15 checkpoint, logs every 10
    np.testing.assert_allclose(got["resumed_nhc_conserved"], ref_nhc.log["conserved"][ref_nhc.log["step"] >= 20],
                               rtol=0, atol=1e-8)
    from turbomace.domain_decomposition.traj import read_frames
    frames = list(read_frames(str(tmp_path / "traj")))  # written by the bussi run resumed above: ref
    assert [f[0] for f in frames] == [0, 15, 30]
    assert np.abs(frames[1][1] - ref.trajectory[0]).max() < 1e-4  # fp32 frames
    assert np.abs(frames[2][1] - ref.trajectory[1]).max() < 1e-4
    for case, n in RELAX_CASES.items():
        a, kw = _relax_args(case, n)
        ref = Relaxation._run_with_options(a, tm, **kw)
        assert not ref.failed
        assert bool(got[f"relax_{case}_conv"]) == ref.converged, case
        assert int(got[f"relax_{case}_steps"]) == ref.steps, (case, int(got[f"relax_{case}_steps"]), ref.steps)
        assert abs(float(got[f"relax_{case}_e"]) - ref.energy) <= 1e-9 * abs(ref.energy), case
        assert np.abs(got[f"relax_{case}_x"] - ref.atoms.positions).max() < 1e-7, case
        assert np.abs(got[f"relax_{case}_cell"] - ref.atoms.cell.array).max() < 1e-8, case
