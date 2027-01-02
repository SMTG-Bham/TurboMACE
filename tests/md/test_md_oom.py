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
    monkeypatch.setattr(driver, "_is_device_oom", lambda kind, exc: isinstance(exc, torch.cuda.OutOfMemoryError))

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
@pytest.mark.parametrize("aimed", [False, True])
def test_montecarlo_oom_retry_preserves_the_whole_step(injected_oom, at_call, aimed):
    # With guided proposals each step takes two calls. With random proposals tiny moves are accepted,
    # so the third call restores forces. Late retries must retain both adaptation and random state.
    model = LJModel()
    ensemble = NPT(Langevin(), MonteCarloBarostat(interval=1, max_dv=.005 if aimed else 1e-8, aimed=aimed))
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


@pytest.fixture(scope="module")
def zbl_model():
    from support.model_cases import variant_export
    from turbomace.model import TurboMACE

    return TurboMACE(variant_export("agnesi_zbl"), device="cpu")


def _rattled(model):
    from ase import Atoms

    rng = np.random.default_rng(0)
    x = (np.stack(np.meshgrid(*map(np.arange, (4, 3, 3)), indexing="ij"), -1).reshape(-1, 3) + 0.5) * 2.7
    return Atoms(numbers=rng.choice(model.atomic_numbers, 36), positions=x + rng.normal(size=x.shape) * 0.05,
                 cell=np.array([4, 3, 3]) * 2.7, pbc=True)


@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin()), NPT(Langevin(), CRescale()),
                                      NPT(Langevin(), MonteCarloBarostat(interval=2))],
                         ids=["nve", "langevin", "crescale", "monte-carlo"])
def test_host_tiling_keeps_the_trajectory(zbl_model, monkeypatch, ensemble):
    """A run whose structure is evaluated in host tiles, with its state on the host, is the ordinary run to rounding."""
    atoms = _rattled(zbl_model)
    kw = dict(ensemble=ensemble, steps=5, seed=2, log_interval=1, temperature=300)
    ref = MD._run_with_options(atoms, zbl_model, **kw)
    monkeypatch.setattr(zbl_model, "_host_tiling", 600)
    got, stats = MD._run_with_options(atoms, zbl_model, return_stats=True, **kw)
    assert stats.skin == 0.0 and stats.rebuilds >= 6 and got.steps == 5 and not got.failed
    for actual, expected in [(got.atoms.positions, ref.atoms.positions), (got.atoms.cell.array, ref.atoms.cell.array),
                             (got.atoms.get_velocities(), ref.atoms.get_velocities())]:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)
    for name in got.log.dtype.names:
        np.testing.assert_allclose(got.log[name], ref.log[name], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("at_call", [1, 4])
def test_a_run_that_does_not_fit_goes_on_in_host_tiles(zbl_model, monkeypatch, injected_oom, at_call):
    monkeypatch.setenv("TM_MD_SYNC", "1")
    atoms = _rattled(zbl_model)
    kw = dict(ensemble=NVT(Langevin()), noise="hash", steps=6, seed=2, log_interval=1, temperature=300)
    ref = MD._run_with_options([atoms], zbl_model, **kw)[0]
    injected_oom(zbl_model, at_call, repeat=True)
    monkeypatch.setattr(driver, "may_cut", lambda model, n: n == len(atoms))
    order, host_model = [], driver.HostModel  # the host tiles have the memory that the engine left for the first run
    monkeypatch.setattr(driver.EngineReserve, "close", lambda self: order.append("reserve"))
    monkeypatch.setattr(driver, "HostModel", lambda model: order.append("host tiles") or host_model(model))
    got, stats = MD._run_with_options([atoms], zbl_model, return_stats=True, **kw)
    assert order == ["reserve", "host tiles", "reserve"]
    assert stats.oom_retries == 2 and not got[0].failed and got[0].steps == 6
    np.testing.assert_allclose(got[0].atoms.positions, ref.atoms.positions, rtol=1e-11, atol=1e-11)
    for name in ref.log.dtype.names:
        np.testing.assert_allclose(got[0].log[name], ref.log[name], rtol=1e-10, atol=1e-10)
