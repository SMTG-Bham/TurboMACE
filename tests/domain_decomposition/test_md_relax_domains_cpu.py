"""turbomace.md and turbomace.relax with ``domains=`` on the CPU (#577) against one process.

Two gloo processes, one domain each (as one per socket on a node), started with
``init_from_slurm("gloo", device="cpu")``: the front ends pick the CPU and keep the CPU model. With counter-based
noise (``noise="hash"``) MD over the domains follows the single-process trajectory to rounding for NVE, Langevin
(fresh velocities), NpT with stochastic cell rescaling and NVE with load balancing; FIRE and L-BFGS at variable cell
take the same steps to the same positions. The model is given as a path, so the configuration loads it on the CPU.
The structure is small for two CPU ranks, so rank 0 warns that one process is usually faster.
"""

import os

import numpy as np

SKIN = 0.4
MD_KW = dict(timestep=2.0, steps=20, skin=SKIN, log_interval=10, seed=3)
LOG_FIELDS = ("step", "energy", "kinetic", "temperature", "pressure", "volume", "conserved")
RELAX_CASES = {"fire": 30, "lbfgs_cell": 12}


def _md_cases():
    from turbomace.md import NPT, NVE, NVT, Bussi, CRescale, Langevin

    return {
        "nve": dict(ensemble=NVE()),
        "langevin": dict(ensemble=NVT(Langevin(friction=0.02)), temperature=900.0, momenta=False),
        "npt_bussi": dict(ensemble=NPT(Bussi(tau=40.0), CRescale(pressure=2.0, compressibility=0.05, tau=50.0)),
                          temperature=600.0),
        "nve_balanced": dict(ensemble=NVE(), balance=1.0),
    }


def _md_args(case):
    from support.domain_helpers import domain_structure

    kw = dict(_md_cases()[case])
    at = domain_structure()
    if not kw.pop("momenta", True):
        at.set_momenta(None)
    return at, kw


def _relax_args(case, n):
    from support.helpers import sample_structures
    from turbomace.relax import FIRE, LBFGS, ExpCell, NoCell

    a = sample_structures()[0] * (8, 8, 4)
    a.rattle(0.12, seed=11)
    opt = FIRE() if case.startswith("fire") else LBFGS()
    return a, dict(fmax=0.05, skin=SKIN, steps=n, optimizer=opt,
                   cell=ExpCell() if case.endswith("_cell") else NoCell())


def _worker(rank, size, port, model_path, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="2")
    import torch.distributed as dist

    from turbomace.domain_decomposition import init_from_slurm
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    _, _, dev = init_from_slurm("gloo", device="cpu")
    save = {}
    import warnings

    for case in _md_cases():
        at, kw = _md_args(case)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            r = MD._run_with_options(at, model_path, domains="auto", precision="fp64", **kw, **MD_KW)
        if case == "nve":  # 4,096 atoms on two CPU ranks: the small-system warning, on rank 0 only
            save["small_warned"] = any("atoms per rank" in str(w.message) for w in seen)
        assert not r.failed and r.domain.cpu and r.domain.grid.P == size
        assert r.domain.tm.device == "cpu"
        save[f"md_{case}_x"] = r.atoms.positions
        save[f"md_{case}_v"] = r.atoms.get_velocities()
        save[f"md_{case}_cell"] = r.atoms.cell.array
        save[f"md_{case}_log"] = np.stack([r.log[k] for k in LOG_FIELDS])
    for case, n in RELAX_CASES.items():
        a, kw = _relax_args(case, n)
        r = Relaxation._run_with_options(a, model_path, domains="auto", precision="fp64", **kw)
        assert not r.failed, case
        save[f"relax_{case}_x"] = r.atoms.positions
        save[f"relax_{case}_cell"] = r.atoms.cell.array
        save[f"relax_{case}_e"] = r.energy
        save[f"relax_{case}_steps"] = r.steps
    if rank == 0:
        np.savez(os.path.join(out_dir, "domains_cpu.npz"), **save)
    dist.destroy_process_group()


def test_md_and_relax_over_cpu_domains_match_one_process(tmp_path):
    import torch.multiprocessing as mp

    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.md import MD
    from turbomace.relax import Relaxation

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    mp.start_processes(_worker, args=(2, 29700 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / "domains_cpu.npz")
    assert bool(got["small_warned"])
    tm = load(path, device="cpu", precision="fp64")
    for case in _md_cases():
        at, kw = _md_args(case)
        kw.pop("balance", None)
        ref = MD._run_with_options(at, tm, noise="hash", **kw, **MD_KW)
        log = np.stack([ref.log[k] for k in LOG_FIELDS])
        assert np.array_equal(got[f"md_{case}_log"][0], log[0]), case
        np.testing.assert_allclose(got[f"md_{case}_log"][1:], log[1:], rtol=1e-8, atol=1e-8, err_msg=case)
        assert np.abs(got[f"md_{case}_x"] - ref.atoms.positions).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_v"] - ref.atoms.get_velocities()).max() < 1e-8, case
        assert np.abs(got[f"md_{case}_cell"] - ref.atoms.cell.array).max() < 1e-9, case
    for case, n in RELAX_CASES.items():
        a, kw = _relax_args(case, n)
        ref = Relaxation._run_with_options(a, tm, **kw)
        assert int(got[f"relax_{case}_steps"]) == ref.steps, case
        assert abs(float(got[f"relax_{case}_e"]) - ref.energy) <= 1e-9 * abs(ref.energy), case
        assert np.abs(got[f"relax_{case}_x"] - ref.atoms.positions).max() < 1e-7, case
        assert np.abs(got[f"relax_{case}_cell"] - ref.atoms.cell.array).max() < 1e-8, case


def test_cpu_ranks_pick_the_cpu(monkeypatch):
    from turbomace.domain_decomposition import comm, execution

    monkeypatch.setattr(comm, "_CPU_RANKS", True)
    assert execution._device("model.tmace").type == "cpu"
