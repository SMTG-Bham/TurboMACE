"""turbomace.md and turbomace.relax over many GPUs (#44, ``domains=``) against the single-GPU path.

Eight ranks (2x2x2 domains) share the available GPUs through gloo, as in
tests/domain_decomposition/test_domain_decomposition.py. With counter-based
noise (``noise="hash"``) MD on one GPU and over the domains follows the same trajectory to rounding for NVE,
Langevin (with fresh Maxwell-Boltzmann velocities), Bussi, NpT with either thermostat (stochastic cell rescaling),
NpT with the G-JF thermostat and Langevin piston (#45; its in-step per-atom scratch migrates with the atoms) and with
load balancing; FIRE, FIRE 2.0, L-BFGS and BFGS relaxations, at fixed and variable cell, take the same
steps to the same positions. A run checkpointed and resumed through md(...) equals an unbroken one, and per-rank
trajectory files hold the gathered frames. Logs and results come back in the single-GPU form.
"""

import os

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda

SKIN = 0.4


def _md_cases():
    from turbomace.md import (GJF, MTK, NPT, NVE, NVT, Andersen, Berendsen, BerendsenBarostat, Bussi, CRescale,
                              IsotropicMTK, Langevin, LangevinPiston, MaskedMTK, Melchionna, MelchionnaThermostat,
                              NoseHooverChain)

    return {
        "nve": dict(ensemble=NVE()),
        "langevin": dict(ensemble=NVT(Langevin(friction=0.02)), temperature=900.0, momenta=False),
        "bussi": dict(ensemble=NVT(Bussi(tau=40.0)), temperature=600.0),
        "berendsen": dict(ensemble=NVT(Berendsen(tau=40.0)), temperature=600.0),
        "nhc": dict(ensemble=NVT(NoseHooverChain(tau=20.0, chain_length=3, n_respa=2)), temperature=900.0),
        "npt_bussi": dict(ensemble=NPT(Bussi(tau=40.0), CRescale(pressure=2.0, compressibility=0.05, tau=50.0)),
                          temperature=600.0),
        "npt_langevin": dict(ensemble=NPT(Langevin(friction=0.02),
                                          CRescale(pressure=-1.0, compressibility=0.05, tau=50.0)), temperature=600.0),
        "npt_aniso": dict(ensemble=NPT(Bussi(tau=40.0), CRescale(pressure=2.0, compressibility=0.05, tau=50.0,
                                                                  anisotropic=True)), temperature=600.0),
        "andersen": dict(ensemble=NVT(Andersen(collision_frequency=0.02)), temperature=600.0),
        "npt_berendsen": dict(ensemble=NPT(Andersen(collision_frequency=0.02),
                                           BerendsenBarostat(pressure=2.0, compressibility=0.05, tau=50.0)),
                              temperature=600.0),
        "npt_berendsen_aniso": dict(ensemble=NPT(Bussi(tau=40.0), BerendsenBarostat(
            pressure=2.0, compressibility=0.05, tau=50.0, mode="anisotropic")), temperature=600.0),
        # the rattled synthetic crystal never pushes back against 2 GPa (its pressure falls as it shrinks), so the
        # inertial barostats need slow periods here: a Langevin piston with tau 100 fs collapses the cell to V <= 0
        # within 30 steps, and Melchionna with tau 50 fs shrinks it by 26%, which grows the rounding differences
        # between the paths past 1e-8. Melchionna at 200 fs and the pistons at 1000 fs move the volume by 1-4%, enough
        # to exercise them (and the piston's per-atom scratch) on both paths
        "npt_melchionna": dict(ensemble=NPT(MelchionnaThermostat(tau=40.0),
                                            Melchionna(pressure=2.0, compressibility=0.05, tau=200.0)),
                               temperature=600.0),
        "npt_gjf": dict(ensemble=NPT(GJF(friction=0.02), LangevinPiston(pressure=2.0, compressibility=0.05, tau=1000.0,
                                                                          friction=0.02)), temperature=600.0),
        "npt_gjf_aniso": dict(ensemble=NPT(GJF(friction=0.02), LangevinPiston(pressure=2.0, compressibility=0.05,
                                                                                tau=1000.0, friction=0.02,
                                                                                anisotropic=True)), temperature=600.0),
        "nve_balanced": dict(ensemble=NVE(), balance=1.0),  # domains only (rebalance at every rebuild)
        # MTK (#45): the cell moves between the half drifts (MID), sums of the kinetic tensor over the ranks
        "npt_mtk_iso": dict(ensemble=NPT(Bussi(tau=40.0), IsotropicMTK(pressure=2.0, tau=100.0)), temperature=600.0),
        "npt_mtk_full": dict(ensemble=NPT(Langevin(friction=0.02), MTK(pressure=-1.0, tau=100.0)),
                             temperature=600.0),
        "npt_mtk_masked": dict(ensemble=NPT(Bussi(tau=40.0), MaskedMTK(mask=(False, False, True), pressure=2.0,
                                                                        tau=100.0)),
                               temperature=600.0, orthogonal=True),
    }


MD_CASES = ("nve", "langevin", "bussi", "berendsen", "nhc", "npt_bussi", "npt_langevin", "npt_aniso", "andersen",
            "npt_berendsen", "npt_berendsen_aniso", "npt_melchionna", "npt_gjf", "npt_gjf_aniso", "nve_balanced",
            "npt_mtk_iso", "npt_mtk_full", "npt_mtk_masked")
DOMAINS_ONLY = ("balance",)
# steps per optimiser: L-BFGS amplifies rounding on this rough synthetic landscape (one GPU alone: a 1e-12 A
# perturbation grows to 3e-7 A in 40 steps and to 28 eV in 80), FIRE does not. MDMin too: a 1e-12 A perturbation
# is 3e-12 A at 20 steps, 2e-7 A at 40 and 2e-2 A at 60, and two one-GPU runs already differ that much at 60.
# #45: line searches branch on energy comparisons, so they are kept short like L-BFGS; they stop at the step
# limit, so the retreat to the best point of the line runs on both paths
RELAX_CASES = {"fire": 80, "fire2": 80, "lbfgs": 20, "fire_cell": 60, "lbfgs_cell": 20, "bfgs": 20,
               "bfgs_cell": 20, "mdmin": 20, "mdmin_cell": 20, "lbfgsls": 12, "lbfgsls_cell": 12, "bfgsls": 12,
               "bfgsls_cell": 12, "cabfgs_cell": 20}
LOG_FIELDS = ("step", "energy", "kinetic", "temperature", "pressure", "volume", "conserved")
MD_KW = dict(timestep=2.0, steps=30, skin=SKIN, log_interval=10, seed=3, trajectory_interval=15)
RELAX_KW = dict(fmax=0.05, skin=SKIN)  # the synthetic model's minimum is far: a fixed number
# of steps compares the paths step by step


def _md_structure(momenta=True, orthogonal=False):
    from support.domain_helpers import domain_structure

    at = domain_structure()
    if not momenta:
        at.set_momenta(None)
    if orthogonal:  # MaskedMTK: the active axis must be orthogonal to the others
        at.set_cell(np.diag(at.cell.lengths()), scale_atoms=True)
    return at


def _relax_structure(small=False):
    from support.helpers import sample_structures

    a = sample_structures()[0] * ((4, 4, 2) if small else (8, 8, 4))  # small: BFGS's dense matrix (2x2x2 domains)
    a.rattle(0.12, seed=11)
    return a


def _relax_args(case, n):
    from turbomace.relax import BFGS, FIRE, FIRE2, LBFGS, BFGSLineSearch, CellAwareBFGS, ExpCell, LBFGSLineSearch, MDMin, NoCell

    opt = case.split("_")[0]
    optimizer = {"fire": FIRE(), "fire2": FIRE2(), "lbfgs": LBFGS(), "bfgs": BFGS(), "cabfgs": CellAwareBFGS(), "mdmin": MDMin(),
                 "lbfgsls": LBFGSLineSearch(), "bfgsls": BFGSLineSearch()}[opt]
    kw = dict(RELAX_KW, steps=n, optimizer=optimizer, cell=ExpCell() if case.endswith("_cell") else NoCell())
    return _relax_structure(small=opt in ("bfgs", "bfgsls", "cabfgs")), kw


def _md_args(case):
    kw = dict(_md_cases()[case])
    momenta = kw.pop("momenta", True)
    return _md_structure(momenta, kw.pop("orthogonal", False)), kw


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
        r = MD._run_with_options(at, tm, domains="auto", **kw, **MD_KW)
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
    if not (_core.has_cuda and torch.cuda.is_available() and torch.cuda.device_count() >= 2):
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


def test_hash_noise_is_independent_of_batching():
    """noise="hash": a structure gets the same Langevin trajectory alone and batched with another (the default
    torch generator does not promise that)."""
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    from support.helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD
    from turbomace.model import TurboMACE

    tm = TurboMACE(export_model(make_model()), device="cuda", precision="fp64")
    a, b = sample_structures()[0] * (2, 2, 2), sample_structures()[0] * (3, 2, 2)
    from turbomace.md import NVT, Langevin

    kw = dict(ensemble=NVT(Langevin()), temperature=500.0, steps=20, timestep=1.0, seed=5, noise="hash")
    alone = MD._run_with_options([a], tm, **kw)[0]
    both = MD._run_with_options([a, b], tm, **kw)[0]
    assert np.abs(alone.atoms.positions - both.atoms.positions).max() < 1e-10
    with pytest.raises(ValueError):
        MD(tm, noise="random").run(a)


def test_domains_needs_a_distributed_job():
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    import torch.distributed as dist
    if dist.is_initialized():
        pytest.skip("a process group exists")
    from support.helpers import make_model, sample_structures
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD
    from turbomace.model import TurboMACE
    from turbomace.relax import Relaxation

    tm = TurboMACE(export_model(make_model()), device="cuda", precision="fp64")
    at = sample_structures()[0] * (2, 2, 2)
    with pytest.raises(ValueError, match="torch.distributed"):
        MD(tm, domains="auto").run(at, steps=1)
    with pytest.raises(ValueError, match="domains="):
        MD(tm).run(at, checkpoint_dir="ck", steps=1)
