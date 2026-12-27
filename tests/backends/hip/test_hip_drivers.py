"""Run the HIP driver policy on a CPU engine, and optionally on real ROCm."""
import numpy as np
import pytest
import torch
from support.hip_drivers import CHECKPOINT, NativeAllocationFailure, host_policy, structures

from turbomace import load
from turbomace.constraints import FixAtoms
from turbomace.md import MD, Bussi, CRescale, Langevin, NPT, NVE, NVT
from turbomace.relax import ExpCell, FIRE, LBFGS, NoCell, Relaxation


@pytest.fixture(params=["host-policy", pytest.param("hip", marks=pytest.mark.hip)])
def driver(request, monkeypatch):
    if request.param == "host-policy":
        return host_policy(monkeypatch)
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    monkeypatch.setenv("TM_HIP_SIMULATION", "1")
    return load(CHECKPOINT, device=f"hip:{torch.cuda.current_device()}", radial="exact"), None


def test_large_hip_rebuild_fences_before_releasing(monkeypatch):
    from turbomace._driver_graph import _release_for_rebuild
    from turbomace.model import _CUDA_RELEASE_CACHE_ATOMS

    model, observed = host_policy(monkeypatch)
    saved = object()
    model._prepared = model._hip_hx_keep = model._hx_cache = saved
    _release_for_rebuild(model, _CUDA_RELEASE_CACHE_ATOMS - 1)
    assert observed.released == []
    assert model._prepared is model._hip_hx_keep is model._hx_cache is saved
    _release_for_rebuild(model, _CUDA_RELEASE_CACHE_ATOMS)
    assert observed.released == ["wait", "release"]
    assert model._prepared is model._hip_hx_keep is model._hx_cache is None


def dynamics(model, ensemble, **options):
    return MD(model, ensemble=ensemble, timestep=.1, seed=37, skin=.5, log_interval=1,
              trajectory_interval=1, log_stress=True, noise="hash", **options)


def compare(results, expected, atol):
    assert len(results) == len(expected)
    for got, ref in zip(results, expected):
        assert not got.failed and not ref.failed and got.steps == ref.steps
        np.testing.assert_allclose(got.atoms.positions, ref.atoms.positions, atol=atol, rtol=0.)
        np.testing.assert_allclose(got.atoms.cell.array, ref.atoms.cell.array, atol=atol, rtol=0.)
        assert got.energy == pytest.approx(ref.energy, abs=atol, rel=0.)
        np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), atol=atol, rtol=0.)
        if "stress" in ref.atoms.calc.results:
            np.testing.assert_allclose(got.atoms.get_stress(), ref.atoms.get_stress(), atol=atol, rtol=0.)
        if hasattr(got, "trajectory"):
            np.testing.assert_allclose(got.trajectory, ref.trajectory, atol=atol, rtol=0.)
            np.testing.assert_allclose(got.atoms.get_velocities(), ref.atoms.get_velocities(), atol=atol, rtol=0.)
            np.testing.assert_array_equal(got.trajectory_steps, ref.trajectory_steps)
            for name in got.log.dtype.names:
                np.testing.assert_allclose(got.log[name], ref.log[name], atol=atol, rtol=1e-9)


@pytest.mark.parametrize("ensemble", [NVE(), NVT(Langevin()), NVT(Bussi()), NPT(Langevin(), CRescale())],
                         ids=["nve", "langevin", "bussi", "npt"])
def test_motion_and_batch_invariance(driver, ensemble):
    model, observed = driver
    results, stats = dynamics(model, ensemble).run(structures(), steps=6, temperature=80., return_stats=True)
    expected = dynamics(load(CHECKPOINT, radial="exact"), ensemble, max_systems=1).run(
        structures(), steps=6, temperature=80.)
    compare(results, expected, 1e-8)
    assert stats.rebuilds < stats.steps
    if observed:
        assert observed.memory and set(observed.memory) == {2}
        assert len(observed.calls) > len(observed.graphs)


def test_continuation_and_constraints(driver):
    model, _ = driver
    config = dynamics(model, NVT(Langevin()), constraints=[FixAtoms([0])], fix_com=False)
    a = structures()[0]
    whole = config.run(a, steps=6, temperature=80.)
    split = config.run(a, steps=3, temperature=80.)
    end = config.run(split.atoms, steps=3, first_step=3, temperature=80.)
    assert not whole.failed and not split.failed and not end.failed
    np.testing.assert_array_equal(whole.atoms.positions[0], a.positions[0])
    np.testing.assert_allclose(whole.atoms.positions, end.atoms.positions, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(whole.atoms.get_velocities(), end.atoms.get_velocities(), atol=1e-10, rtol=0.)


@pytest.mark.parametrize("opt,cell", [(FIRE(), NoCell()), (LBFGS(memory=3), ExpCell(pressure=.001))],
                         ids=["fire-fixed", "lbfgs-cell"])
def test_relaxation(driver, opt, cell):
    model, _ = driver
    options = dict(optimizer=opt, cell=cell, batching="batched", skin=.5)
    got = Relaxation(model, **options).run(structures(), steps=4, fmax=1e-10)
    fresh = Relaxation(load(CHECKPOINT, radial="exact"), max_systems=1, **options)
    compare(got, fresh.run(structures(), steps=4, fmax=1e-10), 1e-8)


@pytest.mark.parametrize("relax", [True, False])
def test_native_oom_retry_and_other_errors(monkeypatch, relax):
    model, observed = host_policy(monkeypatch)

    def run():
        config = (Relaxation(model, cell=NoCell(), batching="batched") if relax else dynamics(model, NVE()))
        return config.run(structures(), steps=3, return_stats=True)

    expected, _ = run()
    observed.calls.clear()
    observed.fail_at = 1
    results, stats = run()
    assert stats.oom_retries == 1
    assert observed.released == ["wait", "release"]
    assert observed.calls[0][0] == 5 and max(n for n, _ in observed.calls[1:]) == 3
    compare(results, expected, 1e-10)
    observed.calls.clear()
    observed.error = RuntimeError
    with pytest.raises(RuntimeError, match="injected"):
        run()


def test_optimizer_memory_failure_rebuilds_before_reuse(monkeypatch):
    model, observed = host_policy(monkeypatch)
    config = Relaxation(model, optimizer=LBFGS(memory=3), cell=NoCell(), batching="batched")
    expected = config.run(structures(), steps=5, fmax=1e-10)
    method, calls = LBFGS.step, []

    def fail_once(self, *args, **kwargs):
        calls.append(1)
        result = method(self, *args, **kwargs)
        if len(calls) == 2:
            raise NativeAllocationFailure("injected after writing optimizer state")
        return result

    monkeypatch.setattr(LBFGS, "step", fail_once)
    got, stats = config.run(structures(), steps=5, fmax=1e-10, return_stats=True)
    assert observed.released == ["wait", "release"] and stats.workspace_releases == 1
    assert stats.rebuilds >= 2
    compare(got, expected, 1e-9)


def test_hip_tensor_oom_is_typed_and_device_specific(monkeypatch):
    from turbomace._batching import _is_device_oom

    host_policy(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    assert _is_device_oom("hip", torch.cuda.OutOfMemoryError("injected"))
    assert not _is_device_oom("hip", RuntimeError("out of memory"))
    monkeypatch.setattr(torch.version, "hip", None)
    assert not _is_device_oom("hip", torch.cuda.OutOfMemoryError("NVIDIA"))


@pytest.mark.parametrize("ensemble,fail_at", [(NVT(Langevin()), 4), (NPT(Langevin(), CRescale()), 8)])
def test_late_oom_preserves_native_stochastic_trajectory(monkeypatch, ensemble, fail_at):
    model, observed = host_policy(monkeypatch)
    config = dynamics(model, ensemble)
    expected = config.run(structures(), temperature=80., steps=6)
    observed.calls.clear()
    observed.fail_at = fail_at
    got, stats = config.run(structures(), temperature=80., steps=6, return_stats=True)
    assert stats.oom_retries == 1 and observed.released == ["wait", "release"]
    compare(got, expected, 1e-9)
