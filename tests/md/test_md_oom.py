"""Recovery from allocation failures, using a CPU model to exercise the driver independently of GPU capacity."""

import importlib
import weakref

import numpy as np
import pytest
import torch

from support.relax_helpers import LJModel, thermal_argon
from turbomace.md import MD, Bussi, CRescale, GJF, Langevin, MonteCarloBarostat, NPT, NVE, NVT


driver = importlib.import_module("turbomace.md.driver")


@pytest.fixture
def injected_oom(monkeypatch):
    # The model remains on the CPU; only the error classification uses the CUDA recovery path.
    monkeypatch.setattr(driver, "_is_cuda_oom", lambda kind, exc: isinstance(exc, torch.cuda.OutOfMemoryError))

    def inject(model, at_call, repeat=False):
        original = model.compute_torch
        calls = 0

        def compute(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == at_call or (repeat and calls == at_call + 1):
                raise torch.cuda.OutOfMemoryError("injected")
            return original(*args, **kwargs)

        monkeypatch.setattr(model, "compute_torch", compute)

    return inject


ENSEMBLES = {"nve": NVE(), "langevin": NVT(Langevin()), "bussi": NVT(Bussi()), "gjf": NVT(GJF()),
             "npt": NPT(Langevin(), CRescale())}


@pytest.mark.parametrize("ensemble,noise,at_call,sync", [
    pytest.param(ENSEMBLES[name], noise, at_call, sync, id=f"{name}-{noise}-{at_call}-{sync}")
    for name, noise, at_call, sync in (("nve", "torch", 1, 1), ("langevin", "torch", 6, 1), ("langevin", "hash", 6, 4),
                                       ("bussi", "torch", 6, 4), ("gjf", "torch", 6, 1), ("gjf", "hash", 1, 4),
                                       ("npt", "torch", 6, 1), ("npt", "hash", 6, 4), ("npt", "torch", 1, 4))])
def test_oom_retry_preserves_the_trajectory(monkeypatch, injected_oom, ensemble, noise, at_call, sync):
    monkeypatch.setenv("TM_MD_SYNC", str(sync))
    a = thermal_argon((1, 1, 1))
    model = LJModel()
    kw = dict(ensemble=ensemble, noise=noise, steps=12, seed=2, log_interval=1, trajectory_interval=1)
    ref = MD._run_with_options([a], model, **kw)[0]
    injected_oom(model, at_call)
    got, stats = MD._run_with_options([a], model, return_stats=True, **kw)
    got = got[0]
    assert not got.failed and got.steps == ref.steps == 12
    if sync == 1 or at_call == 1:
        assert stats.oom_retries == 1
    # Rebuilding the CPU LJ graph may change the reduction order; the native CUDA test checks exact bits.
    for actual, expected in [(got.atoms.positions, ref.atoms.positions),
                             (got.atoms.get_velocities(), ref.atoms.get_velocities()),
                             (got.atoms.cell.array, ref.atoms.cell.array), (got.trajectory, ref.trajectory)]:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    for name in got.log.dtype.names:
        np.testing.assert_allclose(got.log[name], ref.log[name], rtol=1e-12, atol=1e-12)
    assert np.array_equal(got.trajectory_steps, ref.trajectory_steps)


@pytest.mark.parametrize("at_call", [1, 6])
def test_second_oom_at_the_same_step_stops(monkeypatch, injected_oom, at_call):
    monkeypatch.setenv("TM_MD_SYNC", "1")
    model = LJModel()
    injected_oom(model, at_call, repeat=True)
    got, stats = MD(model).run([thermal_argon((1, 1, 1))], steps=12, return_stats=True)
    assert got[0].failed and stats.oom_retries == 2


@pytest.mark.parametrize("at_call", [3, 4, 39, 40],
                         ids=["first-trial", "first-accepted-forces", "adapted-trial", "adapted-accepted-forces"])
def test_montecarlo_oom_retry_preserves_the_whole_step(injected_oom, at_call):
    # Tiny moves are accepted: initial forces, then forces/trial/accepted-forces per step. Calls 39/40 follow
    # the first adaptation window, so the retry must retain component state as well as the random stream.
    model = LJModel()
    ensemble = NPT(Langevin(), MonteCarloBarostat(interval=1, max_dv=1e-8))
    sim = MD(model, ensemble=ensemble, noise="torch", seed=2, log_interval=5, trajectory_interval=1)
    atoms = thermal_argon((1, 1, 1))
    ref = sim.run(atoms, steps=20)
    injected_oom(model, at_call)
    got, stats = sim.run(atoms, steps=20, return_stats=True)
    assert not got.failed and got.steps == 20 and stats.oom_retries == 1
    for actual, expected in [(got.atoms.positions, ref.atoms.positions),
                             (got.atoms.get_velocities(), ref.atoms.get_velocities()),
                             (got.atoms.cell.array, ref.atoms.cell.array), (got.trajectory, ref.trajectory)]:
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    for name in got.log.dtype.names:
        np.testing.assert_allclose(got.log[name], ref.log[name], rtol=1e-12, atol=1e-12)
    assert np.array_equal(got.trajectory_steps, ref.trajectory_steps)


@pytest.mark.parametrize("at_call", [3, 4], ids=["trial", "accepted-forces"])
def test_montecarlo_repeated_oom_stops(injected_oom, at_call):
    model = LJModel()
    injected_oom(model, at_call, repeat=True)
    sim = MD(model, ensemble=NPT(Langevin(), MonteCarloBarostat(interval=1, max_dv=1e-8)), noise="hash")
    got, stats = sim.run(thermal_argon((1, 1, 1)), steps=5, return_stats=True)
    assert got.failed and got.steps == 0 and stats.oom_retries == 2


@pytest.mark.parametrize("at_call", [None, 1, 6], ids=["next-batch-after-chunks", "initial-oom", "step-oom"])
def test_retry_releases_the_old_batch_before_allocating_the_next(monkeypatch, injected_oom, at_call):
    from turbomace import _driver_graph, model as model_module

    monkeypatch.setenv("TM_MD_SYNC", "4" if at_call is None else "1")
    # Enable the real reservation bookkeeping on the CPU stand-in, without allocating on CUDA.
    reserve_type = _driver_graph.EngineReserve
    original_init = reserve_type.__init__

    def enable_reserve(self, tm, device):
        original_init(self, tm, device)
        self.on = True

    monkeypatch.setattr(reserve_type, "__init__", enable_reserve)
    monkeypatch.setattr(model_module, "_CUDA_RELEASE_CACHE_ATOMS", 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    batches = []

    def empty_cache():
        assert all(ref() is None for ref in batches)

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    original_batch = driver._Batch

    class TrackedBatch(original_batch):
        def __init__(self, *args, **kwargs):
            # A retry must not allocate alongside the previous batch's live tensors or graph owners.
            assert all(ref() is None for ref in batches)
            super().__init__(*args, **kwargs)
            batches.append(weakref.ref(self))

    monkeypatch.setattr(driver, "_Batch", TrackedBatch)
    model = LJModel()
    model.engine.reserve_external = 0
    structures = [thermal_argon((1, 1, 1))]
    if at_call is None:
        structures.append(structures[0].copy())
    else:
        injected_oom(model, at_call)
    got, stats = MD(model, ensemble=NVE(), max_systems=1).run(structures, steps=12, return_stats=True)
    assert all(not r.failed for r in got)
    assert stats.oom_retries == (0 if at_call is None else 1) and len(batches) == 2
    assert all(ref() is None for ref in batches)


@pytest.mark.parametrize("backend", ["python", "native"])
@pytest.mark.parametrize("at_call", [1, 6])
def test_plumed_requeue_preserves_force_and_history(tmp_path, injected_oom, backend, at_call):
    from turbomace.md import PlumedBias
    from turbomace.pimd import read_colvar
    from turbomace.pimd.plumed import plumed_kernel

    if backend == "native":
        pytest.importorskip("turbomace._plumed_native")
    else:
        pytest.importorskip("plumed")
    if not plumed_kernel():
        pytest.skip("needs PLUMED_KERNEL")
    model = LJModel()
    md = MD(model, ensemble=NVE(), timestep=.2, log_interval=1)

    def run(name):
        root = tmp_path / name
        root.mkdir()
        paths = []
        for i in range(2):
            dat = root / f"{i}.dat"
            dat.write_text(f"""UNITS LENGTH=A ENERGY=eV TIME=fs
d: DISTANCE ATOMS=1,2 NOPBC
m: METAD ARG=d SIGMA=.1 HEIGHT=.005 PACE=2 BIASFACTOR=8 FILE={root}/h{i}
PRINT ARG=d,m.bias FILE={root}/c{i}
""")
            paths.append(dat)
        return md.run([thermal_argon((1, 1, 1))] * 2, steps=10, bias=PlumedBias(paths, backend=backend),
                      return_stats=True)

    ref, _ = run("ref")
    injected_oom(model, at_call)
    got, stats = run("retry")
    assert stats.oom_retries
    for i in range(2):
        assert not got[i].failed
        np.testing.assert_allclose(got[i].atoms.positions, ref[i].atoms.positions, rtol=0, atol=1e-12)
        for prefix, n in (("c", 11), ("h", 5)):
            data = read_colvar(tmp_path / "retry" / f"{prefix}{i}")
            assert len(data) == n
            np.testing.assert_array_equal(data, read_colvar(tmp_path / "ref" / f"{prefix}{i}"))
