"""Run the constrained CUDA step bodies with CPU tensors as well as on hardware."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.devices import requires_cuda
from support.hip_drivers import CHECKPOINT, structures
from torch.utils._python_dispatch import TorchDispatchMode

from turbomace import _graphed, load
from turbomace.constraints import FixBondLengths
from turbomace.md import MD, NVE, NVT, Bussi, Langevin, driver
from turbomace.md._stepgraph import StepGraph


class DeviceOnly(TorchDispatchMode):
    """Reject synchronization through bool, float or item inside either half."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func is not torch.ops.aten._local_scalar_dense.default, "host scalar read during replay"
        return func(*args, **(kwargs or {}))


@pytest.fixture
def host(monkeypatch):
    model = load(CHECKPOINT, radial="exact")
    original = model.compute_torch

    def evaluate(*args, **kwargs):
        outputs = kwargs.pop("out", None)
        values = original(*args, **kwargs)
        if outputs is not None:
            for name, dst in zip(("energy", "forces", "dE_dstrain"), outputs, strict=True):
                if dst is not None:
                    dst.copy_(values[name])
                    values[name] = dst
        return values

    # Run the same graph bodies in order, including warmup, but no CUDA API.
    monkeypatch.setattr(model, "compute_torch", evaluate)
    select, enabled = driver._small_bond_groups, driver._step_graph_on
    monkeypatch.setattr(driver, "_small_bond_groups", lambda kind, b, cfg: select("cuda", b, cfg))
    monkeypatch.setattr(driver, "_step_graph_on", lambda kind: enabled("cuda"))
    monkeypatch.setattr(_graphed, "run_pool", lambda owner, dev: SimpleNamespace(side=torch.cuda.Stream(dev)))
    monkeypatch.setattr(torch.cuda, "Stream", lambda dev: SimpleNamespace(wait_stream=lambda other: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: torch.cuda.Stream(dev))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: None)

    def capture(graph, fn, noise=True):
        def replay():
            with DeviceOnly():
                fn()

        return SimpleNamespace(replay=replay)

    monkeypatch.setattr(StepGraph, "_capture", capture)
    return model


def run(model, monkeypatch, graph, ensemble, noise="hash", *, single=True, skin=.08):
    monkeypatch.setenv("TM_MD_GRAPH_BONDS", "1")
    monkeypatch.setenv("TM_MD_GRAPH", "1" if graph else "0")
    monkeypatch.setenv("TM_MD_GRAPH_SINGLE", "1" if single else "0")
    monkeypatch.setenv("TM_MD_SYNC", "4")
    inputs = structures()
    inputs.append(inputs[0].copy())
    constraints = [[FixBondLengths(pairs)] for pairs in
                   ([(0, 1), (1, 2), (0, 2)], [(0, 1)], [(0, 1), (1, 2)])]
    md = MD(model, ensemble=ensemble, constraints=constraints, timestep=.25, log_interval=2, log_stress=True,
            seed=1085, noise=noise, skin=skin, trajectory_interval=2)
    return md.run(inputs, steps=12, temperature=300., return_stats=True)


def compare(expected, actual):
    for a, b in zip(expected, actual, strict=True):
        assert not a.failed and not b.failed and b.steps == a.steps == 12
        np.testing.assert_array_equal(a.trajectory_steps, b.trajectory_steps)
        np.testing.assert_array_equal(a.trajectory, b.trajectory)
        np.testing.assert_array_equal(a.atoms.positions, b.atoms.positions)
        np.testing.assert_array_equal(a.atoms.get_velocities(), b.atoms.get_velocities())
        np.testing.assert_array_equal(a.atoms.get_forces(), b.atoms.get_forces())
        for key in a.log.dtype.names:
            np.testing.assert_array_equal(a.log[key], b.log[key], err_msg=key)


def verify(model, monkeypatch, ensemble, noise):
    eager, base = run(model, monkeypatch, False, ensemble, noise)
    replay, stats = run(model, monkeypatch, True, ensemble, noise)
    compare(eager, replay)
    assert base.graph_steps == stats.graph_chunks == stats.graph_fallbacks == 0
    assert stats.graph_captures == 1
    assert stats.graph_steps == stats.graph_post_steps == stats.steps == 12
    assert not stats.fused_pre_steps and not stats.fused_post_steps
    assert stats.host_syncs == base.host_syncs + stats.steps


CASES = [(NVE(), "hash"), (NVT(Langevin()), "torch"), (NVT(Langevin()), "hash"),
         (NVT(Bussi()), "torch"), (NVT(Bussi()), "hash")]


@pytest.mark.parametrize("ensemble,noise", CASES)
def test_single_step_bodies(host, monkeypatch, ensemble, noise):
    verify(host, monkeypatch, ensemble, noise)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("ensemble,noise", CASES)
def test_captured_bond_steps(monkeypatch, ensemble, noise):
    verify(load(CHECKPOINT, device="cuda", radial="exact"), monkeypatch, ensemble, noise)


@pytest.mark.parametrize("args", [{"single": False}, {"skin": 0.0}])
def test_disabled_replay_preserves_eager_steps(host, monkeypatch, args):
    expected, _ = run(host, monkeypatch, False, NVE(), **args)
    actual, stats = run(host, monkeypatch, True, NVE(), **args)
    assert stats.graph_steps == stats.graph_fallbacks == stats.graph_captures == 0
    compare(expected, actual)


@pytest.mark.parametrize("phase", ["drift", "velocity"])
def test_failed_projection_replays_one_whole_step(host, monkeypatch, phase):
    ensemble = NVT(Langevin())
    eager, _ = run(host, monkeypatch, False, ensemble, "torch")
    half = StepGraph._bond_half

    def fail(self, pre):
        half(self, pre)
        if self.b.step == 4 and pre == (phase == "drift"):
            self.bond_failure.fill_(True)
            # The speculative value must never reach the log, callback or trajectory.
            self.b.vel.add_(.001)

    monkeypatch.setattr(StepGraph, "_bond_half", fail)
    replay, stats = run(host, monkeypatch, True, ensemble, "torch")
    compare(eager, replay)
    assert stats.graph_undone_steps == stats.graph_fallbacks == 1
    assert stats.graph_steps == 5 and stats.graph_post_steps == (4 if phase == "drift" else 5)


def test_failed_warmup_restores_eager_solver(host, monkeypatch):
    from turbomace.constraints.bonds import _CoupledBonds

    ensemble = NVT(Langevin())
    eager, _ = run(host, monkeypatch, False, ensemble, "torch")
    solve = _CoupledBonds.project

    def fail(self, *args):
        if self.failure is not None:
            raise RuntimeError("injected projection error")
        solve(self, *args)

    monkeypatch.setattr(_CoupledBonds, "project", fail)
    with pytest.warns(UserWarning, match="injected projection error"):
        replay, stats = run(host, monkeypatch, True, ensemble, "torch")
    assert stats.graph_fallbacks == 1 and not stats.graph_steps
    compare(eager, replay)
