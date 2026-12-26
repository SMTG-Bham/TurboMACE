"""Exercise the tensor step bodies, bounded snapshot ring and ROCm graph dispatch."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.hip_drivers import CHECKPOINT, host_policy, structures

from turbomace import load
from turbomace.constraints import FixAtoms
from turbomace.md import MD, NPT, NVE, NVT, Bussi, CRescale, Langevin
from turbomace.md import driver
from turbomace.md._stepgraph import StepGraph


def host_steps(monkeypatch):
    """Use synchronous torch kernels in place of replay launches on a machine without a GPU."""
    model, trace = host_policy(monkeypatch)
    monkeypatch.setenv("TM_MD_OVERLAP", "0")
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda dev: SimpleNamespace(wait_stream=lambda stream: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: torch.cuda.Stream(dev))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    trace.capacity = []

    def capture(self, fn, noise=True):
        assert not self.fused_pre and not self.fused_post
        trace.capacity.append(self.K)
        return SimpleNamespace(replay=fn)

    monkeypatch.setattr(StepGraph, "_capture", capture)
    return model, trace


@pytest.fixture(params=["host-policy", pytest.param("hip", marks=pytest.mark.hip)])
def backend(request, monkeypatch):
    monkeypatch.setenv("TM_HIP_SIMULATION", "1")
    if request.param == "host-policy":
        return host_steps(monkeypatch)
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    return load(CHECKPOINT, device=f"hip:{torch.cuda.current_device()}", radial="exact"), None


def run(model, ensemble, noise="hash", skin=.6, **options):
    return MD(model, ensemble=ensemble, timestep=.2, seed=262, noise=noise, skin=skin, log_interval=3,
              log_stress=True, **options).run(structures(), steps=24, temperature=250., return_stats=True)


def compare(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert not a.failed and a.steps == b.steps
        for name in b.log.dtype.names:
            np.testing.assert_allclose(a.log[name], b.log[name], atol=1e-9, rtol=1e-9, err_msg=name)
        np.testing.assert_allclose(a.atoms.positions, b.atoms.positions, atol=1e-10, rtol=0.)
        np.testing.assert_allclose(a.atoms.get_velocities(), b.atoms.get_velocities(), atol=1e-10, rtol=0.)
        np.testing.assert_allclose(a.atoms.get_forces(), b.atoms.get_forces(), atol=1e-9, rtol=0.)
        np.testing.assert_allclose(a.atoms.cell.array, b.atoms.cell.array, atol=1e-10, rtol=0.)


@pytest.mark.parametrize("ensemble,noise", [(NVE(), "hash"), (NVT(Bussi()), "hash"),
                                            (NVT(Langevin()), "torch"), (NPT(Langevin(), CRescale()), "hash")])
def test_chunks_replay_and_scalar_steps(backend, monkeypatch, ensemble, noise):
    model, _ = backend
    monkeypatch.setenv("TM_MD_SYNC", "1")
    scalar, base = run(model, ensemble, noise)
    monkeypatch.setenv("TM_MD_SYNC", "6")
    monkeypatch.delenv("TM_HIP_MD_GRAPH", raising=False)
    eager, chunks = run(model, ensemble, noise)
    compare(eager, scalar)
    assert not chunks.graph_steps and chunks.host_syncs < base.host_syncs
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    replayed, stats = run(model, ensemble, noise)
    compare(replayed, scalar)
    assert stats.graph_captures == 1 and stats.graph_fallbacks == 0
    assert stats.graph_setup_seconds > 0 and stats.graph_steps >= stats.steps
    assert stats.graph_chunks and stats.host_syncs < base.host_syncs


def test_rebuild_rollback_and_batch_changes(backend, monkeypatch):
    model, _ = backend
    ensemble = NVT(Langevin())
    monkeypatch.setenv("TM_MD_SYNC", "1")
    scalar, original = run(model, ensemble, skin=.04, max_systems=1)
    monkeypatch.setenv("TM_MD_SYNC", "6")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    monkeypatch.setattr(driver, "_plan_chunk", lambda last, *args: (last, 6))
    actual, stats = run(model, ensemble, skin=.04, max_systems=1)
    compare(actual, scalar)
    assert stats.graph_captures == stats.batches == 2
    assert stats.replays and stats.rebuilds == original.rebuilds > 2


def test_eager_steps_obey_hip_switches_and_constraints(backend, monkeypatch):
    model, _ = backend
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    monkeypatch.setenv("TM_MD_SYNC", "4")
    _, fixed = run(model, NVE(), constraints=[FixAtoms([0])], fix_com=False)
    assert not fixed.graph_steps
    monkeypatch.setenv("TM_MD_GRAPH", "0")
    _, eager = run(model, NVE())
    assert not eager.graph_steps and not eager.graph_fallbacks


def test_first_capture_after_scalar_step_uses_the_memory_cap(monkeypatch):
    model, trace = host_steps(monkeypatch)
    monkeypatch.setenv("TM_MD_SYNC", "16")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    monkeypatch.setenv("TM_MD_GRAPH_SINGLE", "0")
    monkeypatch.setattr(driver, "_snapshot_cap", lambda *args: 2)
    _, stats = run(model, NVE())
    assert trace.capacity == [2, 2] and stats.graph_chunks


def test_failed_warmup_restores_generator_positions_and_cell(monkeypatch):
    model, _ = host_steps(monkeypatch)
    ensemble = NPT(Langevin(), CRescale())
    monkeypatch.setenv("TM_MD_SYNC", "6")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "0")
    expected, _ = run(model, ensemble, "torch")

    def fail(self):
        self.b.cell.mul_(1.03)
        raise RuntimeError("injected warm-up failure")

    monkeypatch.setattr(StepGraph, "_post", fail)
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    with pytest.warns(UserWarning, match="injected warm-up failure"):
        actual, stats = run(model, ensemble, "torch")
    assert stats.graph_fallbacks == 1 and stats.graph_steps == 0
    compare(actual, expected)


@pytest.mark.parametrize("stateful", [False, True])
@pytest.mark.parametrize("singles", [False, True])
def test_oom_restarts_with_the_snapshotted_component_state_and_kick(monkeypatch, stateful, singles):
    from turbomace.md import NoseHooverChain

    model, trace = host_steps(monkeypatch)
    ensemble = NVT(NoseHooverChain(20.)) if stateful else NPT(Langevin(), CRescale())
    monkeypatch.setenv("TM_MD_SYNC", "4")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    monkeypatch.setenv("TM_MD_GRAPH_SINGLE", "1")
    size = 1 if singles else 4
    monkeypatch.setattr(driver, "_plan_chunk", lambda last, *args: (last, size))

    def simulate():
        return MD(model, ensemble=ensemble, timestep=.2, seed=262, noise="torch", skin=.6, log_interval=1,
                  log_stress=True).run(structures()[:1], steps=16, temperature=250., return_stats=True)

    expected, _ = simulate()
    trace.calls.clear()
    trace.fail_at = 9
    actual, stats = simulate()
    assert stats.oom_retries == 1 and stats.graph_captures == 2
    assert trace.released == ["wait", "release"]
    compare(actual, expected)


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("copies", [1, 2])
def test_split_oom_preserves_each_walkers_rescaled_kick(monkeypatch, graph, copies):
    model, trace = host_steps(monkeypatch)
    ensemble = NPT(Langevin(), CRescale())
    monkeypatch.setenv("TM_MD_SYNC", "4" if graph else "1")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", str(int(graph)))

    def simulate():
        return MD(model, ensemble=ensemble, timestep=.2, seed=262, noise="hash", skin=.6, log_interval=3,
                  log_stress=True).run(structures() * copies, steps=16, temperature=250., return_stats=True)

    expected, _ = simulate()
    trace.calls.clear()
    trace.fail_at = 9
    actual, stats = simulate()
    assert stats.oom_retries == 1 and stats.batches == 3
    compare(actual, expected)
