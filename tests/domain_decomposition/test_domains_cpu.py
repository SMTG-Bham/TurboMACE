"""CPU domain decomposition (#577): two gloo processes, one domain each, against one process.

The sections were separate files until #744 folded them; their tests are unchanged. Each test spawns its own two
processes on its own range of ports (29400-29579, 29600-29689 and 29700-29789).

**Halo and engine.** DomainSystem with a CPU model. Two processes split the structure into two domains (a real halo:
ghosts from the other rank, the CPU engine's per-layer exchange, through shared memory or, with ``TM_DD_SHM=0``, gloo
through host memory). Energy, forces and stress must equal one process on the whole periodic structure; so must a short
NVE run of the lower-level MD loop (atoms migrate between the domains and the lists are rebuilt). The second call reuses
the graph prepared for the first (the engine keeps it while the same halo is installed again). Then the same model
evaluates another structure: the halo is installed for each call only, so that call sees none; the domain rebuilds after
it. Runs without a GPU.

**Long-range models.** Polar and MACELES models. The CPU engine's long-range ops sum each rank's owned atoms over the
ranks through ``Engine.set_halo_allreduce`` (the callback all-reduces the host values with gloo) and count the
per-k-vector strain terms on rank 0, as the CUDA engine does and as the LAMMPS CPU pair style already did. So the
energy, forces and stress of a periodic polar structure with its own charge and spin, and of a MACELES model, rattled or
not, must match one process to rounding (single points through a variable-cell relaxation of one step, as the CUDA
tests).

**Front ends.** turbomace.md and turbomace.relax with ``domains=``. Two gloo processes, one domain each (as one per
socket on a node), started with ``init_from_slurm("gloo", device="cpu")``: the front ends pick the CPU and keep the CPU
model. With counter-based noise (``noise="hash"``) MD over the domains follows the single-process trajectory to rounding
for NVE, Langevin (fresh velocities), NpT with stochastic cell rescaling and NVE with load balancing; FIRE and L-BFGS at
variable cell take the same steps to the same positions. The model is given as a path, so the configuration loads it on
the CPU. The structure is small for two CPU ranks, so rank 0 warns that one process is usually faster.
"""

import gc
import os
import weakref

import numpy as np
import pytest
from support.domain_helpers import domain_structure

SKIN = 0.4


# ----------------------------------------------------------------------------------------------------- halo and engine

STEPS = 12


def _halo_worker(rank, size, port, model_path, precision, out_dir, transport):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="1", TM_DD_SHM="1" if transport == "shm" else "0")
    import torch
    import torch.distributed as dist
    from support.helpers import sample_structures
    from turbomace import load
    from turbomace.domain_decomposition import (
        Comm,
        DistributedAtoms,
        DomainSystem,
        Grid,
        init_from_slurm,
        run_md,
    )
    from turbomace.md import NVE

    _, _, dev = init_from_slurm("gloo", device="cpu")
    assert dev == "cpu"
    tm = load(model_path, device="cpu", precision=precision)
    at = domain_structure()
    grid = Grid(at.cell.array, size, tm.r_max + SKIN)
    da = DistributedAtoms.from_replicated(at, grid, rank, dev)
    dom = DomainSystem(tm, da, Comm(), skin=SKIN)
    first = dom.compute()
    assert dom.stats["ghosts"] > 0 and dom.cpu
    assert dom._shm.on == (transport == "shm")
    version = dom.version
    again = dom.compute()  # the graph prepared for the first call
    assert dom.version == version
    other = tm.compute(sample_structures()[0])  # the same model elsewhere: no halo installed
    dom.build()  # (that call replaced the engine's graph)
    N = len(at)

    def gather(rows):
        out = torch.zeros((N, 3), dtype=torch.float64)
        out[da.ids] = rows.to(torch.float64)
        Comm().allreduce(out)
        return out.numpy()

    F, F2 = gather(first["forces"]), gather(again["forces"])
    run_md(dom, STEPS, timestep=2.0, ensemble=NVE(), log_interval=STEPS)
    cell = torch.as_tensor(at.cell.array, dtype=torch.float64)
    X = gather(da.positions + da.image.to(torch.float64) @ cell)
    V = gather(da.velocities)
    if transport == "shm":  # every outbox was unlinked once mapped
        assert dom._shm.n > 0 and not [f for f in os.listdir("/dev/shm") if dom._shm.key in f]
    if rank == 0:
        np.savez(os.path.join(out_dir, f"cpu-{precision}-{transport}.npz"), energy=first["energy"],
                 energy2=again["energy"], forces=F, forces2=F2, stress=np.asarray(first["stress"]),
                 other=other["energy"], x=X, v=V, ghosts=dom.stats["ghosts"])
    gone = weakref.ref(dom)
    gc.disable()
    del dom
    assert gone() is None  # (a cycle of references would hold the model's memory)
    dist.destroy_process_group()


@pytest.mark.parametrize("transport", ["shm", "gloo"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_two_cpu_domains_match_one_process(tmp_path, precision, transport):
    import torch.multiprocessing as mp
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.domain_decomposition.shm import shm_wanted
    from turbomace.md import MD, NVE

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    if transport == "shm" and not shm_wanted():
        pytest.skip("no shared-memory halo here (/dev/shm or the architecture)")
    port = 29400 + (os.getpid() % 45) + (0 if precision == "fp64" else 90) + (0 if transport == "shm" else 45)
    mp.start_processes(_halo_worker, args=(2, port, path, precision, str(tmp_path), transport), nprocs=2,
                       start_method="spawn")
    got = np.load(tmp_path / f"cpu-{precision}-{transport}.npz")
    one = load(path, device="cpu", precision=precision)
    at = domain_structure()
    ref = one.compute(at)
    tol = 1e-11 if precision == "fp64" else 2e-5
    assert int(got["ghosts"]) > 0
    for e in ("energy", "energy2"):
        assert abs(float(got[e]) - float(ref["energy"])) <= tol * abs(float(ref["energy"])), e
    for k, r in (("forces", ref["forces"]), ("forces2", ref["forces"]), ("stress", ref["stress"])):
        assert np.abs(got[k] - r).max() <= tol * (np.abs(r).max() + 1e-12), k
    assert abs(float(got["other"]) - float(one.compute(sample_structures()[0])["energy"])) <= tol * max(
        1.0, abs(float(got["other"])))
    if precision == "fp64":  # the MD loop over two domains against one process
        traj = MD(one, ensemble=NVE(), timestep=2.0, fix_com=False, skin=SKIN, log_interval=STEPS).run(at, steps=STEPS)
        assert np.abs(got["x"] - traj.atoms.positions).max() < 1e-8
        assert np.abs(got["v"] - traj.atoms.get_velocities()).max() < 1e-8


def test_cpu_domains_refuse_nccl_and_metal():
    from types import SimpleNamespace

    from turbomace.domain_decomposition import DomainSystem

    model = SimpleNamespace(device="cpu", is_cuda=False, is_metal=False)
    atoms = SimpleNamespace(grid=None)
    with pytest.raises(ValueError, match="gloo"):
        DomainSystem(model, atoms, SimpleNamespace(nccl=True))
    with pytest.raises(NotImplementedError, match="Metal"):
        DomainSystem(SimpleNamespace(device="mps", is_cuda=False, is_metal=True), atoms, SimpleNamespace(nccl=False))


def _with_dispersion(tmp_path):
    from support.helpers import make_model

    import turbomace
    from turbomace.export.mace_export import export_model

    path = str(tmp_path / "model.tmace")
    export_model(make_model()).save(path)
    return turbomace.load(path, device="cpu", precision="fp64",
                          dispersion=turbomace.Dispersion(model="d3", method="pbe"))


@pytest.mark.parametrize("polar", [None, {"total_charge": 0.0, "total_spin": 1.0}])
def test_domains_refuse_dispersion_over_several_ranks(tmp_path, polar):
    """A rank holds its own atoms and the ghosts within the model's cutoff, too few for D3. Models with inputs of the
    structure (polar, MACELES, MACEField) got the energy of those atoms in the whole cell."""
    from types import SimpleNamespace

    from turbomace.domain_decomposition import DomainSystem

    with pytest.raises(NotImplementedError, match="dispersion correction over several ranks"):
        DomainSystem(_with_dispersion(tmp_path), SimpleNamespace(grid=None),
                     SimpleNamespace(nccl=False, size=2, rank=0), polar=polar)


def test_one_domain_with_dispersion_matches_compute(tmp_path):
    import torch.distributed as dist

    from turbomace.domain_decomposition import Comm, DistributedAtoms, DomainSystem, Grid

    tm = _with_dispersion(tmp_path)
    at = domain_structure()[:1000]
    at.set_cell(domain_structure().cell)
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        atoms = DistributedAtoms.from_replicated(at, Grid(at.cell.array, 1, tm.r_max + SKIN), 0, "cpu")
        got = DomainSystem(tm, atoms, Comm(), skin=SKIN).compute()
    finally:
        if created:
            dist.destroy_process_group()
    ref = tm.compute(at)
    assert abs(got["energy"] - float(ref["energy"])) <= 1e-11 * abs(float(ref["energy"]))
    assert np.abs(got["forces"].numpy() - ref["forces"][atoms.ids.numpy()]).max() <= 1e-10
    assert np.abs(np.asarray(got["stress"]) - ref["stress"]).max() <= 1e-12


# --------------------------------------------------------------------------------------------------- long-range models

def _polar_structure(rattle=0.0):
    from support.polar_cases import structures, with_inputs

    base = with_inputs(structures())[3]
    a = base * (2, 2, 2)
    a.info.update(base.info)
    a.info["external_field"] = [0.0, 0.0, 0.0]
    if rattle:
        a.rattle(rattle, seed=5)
    return a


def _les_structure(rattle=0.0):
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (4, 2, 2)
    a.set_atomic_numbers(np.random.default_rng(11).choice((1, 6, 8), size=len(a)))
    a.rattle(0.03 + rattle, seed=5)
    return a


STRUCTURES = {"polar": _polar_structure, "les": _les_structure}


def _single_point(tm, kind, rattle, domains):
    from turbomace.relax import FIRE, ExpCell, Relaxation

    kw = dict(domains="auto") if domains else {}
    return Relaxation._run_with_options(STRUCTURES[kind](rattle), tm, optimizer=FIRE(), cell=ExpCell(), fmax=1e6,
                                        skin=SKIN, steps=1, **kw)


def _long_range_worker(rank, size, port, model_path, kind, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1",
                      MASTER_PORT=str(port), OMP_NUM_THREADS="2")
    import torch.distributed as dist

    from turbomace import load
    from turbomace.domain_decomposition import init_from_slurm

    _, _, dev = init_from_slurm("gloo", device="cpu")
    tm = load(model_path, device=dev, precision="fp64", radial="exact")
    save = {}
    for k, rattle in enumerate((0.0, 0.05)):
        r = _single_point(tm, kind, rattle, True)
        assert r.domain.cpu and r.domain.polar is not None
        save.update({f"failed{k}": r.failed, f"dims{k}": np.asarray(r.domain.grid.dims), f"e{k}": r.energy,
                     f"f{k}": r.atoms.get_forces(), f"s{k}": r.atoms.get_stress(voigt=False),
                     f"ghosts{k}": r.domain.stats["ghosts"]})
    if rank == 0:
        np.savez(os.path.join(out_dir, f"dd-{kind}.npz"), **save)
    dist.destroy_process_group()


def _long_range_program(kind):
    import torch

    from turbomace.export.mace_export import export_model

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        if kind == "polar":
            from turbomace._testing import make_polar_model

            return export_model(make_polar_model(num_interactions=2, recursion_steps=2))
        import les  # noqa: F401
        from mace.modules.extensions import MACELES  # noqa: F401

        from turbomace._testing import make_les_model

        return export_model(make_les_model(seed=3))
    except ImportError as exc:  # graph_longrange / PolarMACE / les are optional
        pytest.skip(f"{kind} model unavailable ({exc})")
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize("kind", ["polar", "les"])
def test_two_cpu_domains_match_one_process_for_long_range_models(tmp_path, kind):
    import torch.multiprocessing as mp

    from turbomace import load

    path = str(tmp_path / f"{kind}.tmace")
    _long_range_program(kind).save(path)
    port = 29600 + (os.getpid() % 45) + (0 if kind == "polar" else 45)
    mp.start_processes(_long_range_worker, args=(2, port, path, kind, str(tmp_path)), nprocs=2, start_method="spawn")
    got = np.load(tmp_path / f"dd-{kind}.npz")
    one = load(path, device="cpu", precision="fp64", radial="exact")
    if kind == "les":
        assert abs(float(one.compute(_les_structure())["les_energy"])) > 1e-3, "the long-range energy must matter"
    for k, rattle in enumerate((0.0, 0.05)):
        assert int(np.prod(got[f"dims{k}"])) == 2 and not got[f"failed{k}"] and int(got[f"ghosts{k}"]) > 0, k
        ref = _single_point(one, kind, rattle, False)
        assert abs(float(got[f"e{k}"]) - ref.energy) <= 1e-10 * abs(ref.energy), k
        f_ref = ref.atoms.get_forces()
        assert np.abs(got[f"f{k}"] - f_ref).max() <= 1e-9 * max(1.0, np.abs(f_ref).max()), k
        np.testing.assert_allclose(got[f"s{k}"], ref.atoms.get_stress(voigt=False), rtol=1e-8, atol=1e-10)


# --------------------------------------------------------------------------------------------- md and relax front ends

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


def _md_relax_worker(rank, size, port, model_path, out_dir):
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
    mp.start_processes(_md_relax_worker, args=(2, 29700 + (os.getpid() % 90), path, str(tmp_path)), nprocs=2,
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
