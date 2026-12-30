"""Exercise the tensor step bodies, bounded snapshot ring and ROCm graph dispatch."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.hip_drivers import CHECKPOINT, host_policy, structures

from turbomace import _graphed, load
from turbomace.constraints import FixAtoms
from turbomace.md import (GJF, GLE, MD, NPT, NVE, NVT, Andersen, Bussi, CRescale, Langevin, MelchionnaThermostat,
                          VECLangevin)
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
    monkeypatch.setattr(_graphed, "run_pool", lambda owner, dev: SimpleNamespace(side=torch.cuda.Stream(dev)))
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
                                            (NVT(Langevin()), "torch"), (NPT(Langevin(), CRescale()), "hash"),
                                            (NVT(Andersen(.05)), "torch"), (NVT(GJF(track_heat=True)), "torch"),
                                            (NVT(VECLangevin()), "hash"), (NVT(MelchionnaThermostat()), "hash"),
                                            (NVT(GLE([[.01, .02], [-.02, .01]], np.eye(2) * 250., 250.)), "torch")],
                         ids=["nve", "bussi", "langevin-torch", "npt", "andersen", "gjf", "vec", "melchionna", "gle"])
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
    monkeypatch.setenv("TM_HIP_MD_FUSED", "1")
    _, fixed = run(model, NVE(), constraints=[FixAtoms([0])], fix_com=False)
    assert not fixed.graph_steps and not fixed.fused_pre_steps and not fixed.fused_post_steps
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


def test_md_native_selection(monkeypatch):
    from turbomace import _hip_backend
    from turbomace.md._stepgraph import md_backend, split_blocks

    device = torch.device("cuda:2")
    calls = []
    core = SimpleNamespace(md_status=object(), md_com_split=object())
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: core)
    monkeypatch.setattr(_hip_backend, "check_tensor_runtime", lambda mod, _, d: calls.append((mod, d)))
    monkeypatch.delenv("TM_HIP_MD_FUSED", raising=False)
    monkeypatch.setenv("TM_MD_FUSED", "1")
    assert md_backend(device) is None
    monkeypatch.setenv("TM_HIP_MD_FUSED", "1")
    assert md_backend(device) is None  # older extension
    core.has_experimental_md = True
    assert md_backend(torch.device("cpu")) is None and not calls
    assert md_backend(device) is core and calls == [(core, 2)]
    model = load(CHECKPOINT, radial="exact")
    model.is_hip = True
    b = SimpleNamespace(S=1, n_atoms=1281, real=torch.float64, any_periodic=True,
                        constraints=None, kt_schedule=None, pos=SimpleNamespace(device=device), md_backend=core)
    cfg = {"ensemble": NVE(), "log_stress": False}
    assert driver._nve_core(b, cfg, model) is core and split_blocks(b) == 6
    assert driver._nve_core(b, {**cfg, "log_stress": True}, model) is None
    b.S = 2
    assert driver._nve_core(b, cfg, model) is None and split_blocks(b) == 1
    b.S = 1
    b.md_backend = None
    assert driver._nve_core(b, cfg, model) is None
    monkeypatch.setenv("TM_MD_FUSED", "0")
    assert md_backend(device) is None and calls == [(core, 2)]
    monkeypatch.setenv("TM_MD_FUSED", "1")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (10, 0))
    model.is_hip = False
    b.md_backend = SimpleNamespace(md_status=object())
    assert driver._nve_core(b, cfg, model) is b.md_backend


def test_hip_batch_selects_card_and_caller_stream(monkeypatch):
    from contextlib import contextmanager

    device = torch.device("cuda:2")
    events = []

    @contextmanager
    def select(d):
        events.append(d)
        yield
        events.append("restored")

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d: SimpleNamespace(cuda_stream=81))
    core = SimpleNamespace(md_com=lambda *args: events.append(args), md_com_split=lambda *args: events.append(args))
    b = SimpleNamespace(S=1, md_backend=core, com_mask=None, real=torch.float64, pos=SimpleNamespace(device=device),
                        segments=SimpleNamespace(offsets=torch.tensor([0, 3]), perm=None),
                        vel=torch.zeros(3, 3), mass=torch.ones(3), total_mass=torch.tensor([3.]), n_atoms=3, counts=[3])
    run = SimpleNamespace(kind="hip", dev=device, _run_batch=lambda state: driver._Batch.remove_com_velocity(state))
    driver._BatchedMDRun.run_batch(run, b)
    assert events == [device, (1, b.segments.offsets.data_ptr(), b.mass.data_ptr(), b.total_mass.data_ptr(),
                              b.vel.data_ptr(), 81), "restored"]
    b.n_atoms = 1281
    b.vel, b.mass = torch.zeros(b.n_atoms, 3), torch.ones(b.n_atoms)
    driver._BatchedMDRun.run_batch(run, b)
    assert events[-3] == device and events[-1] == "restored"
    assert events[-2][:4] == (b.n_atoms, b.mass.data_ptr(), b.total_mass.data_ptr(), b.vel.data_ptr())
    assert events[-2][4] and events[-2][5] == 81


def host_fused(monkeypatch):
    """Check the native call contract on CPU tensors. The generated arithmetic runs in hip_md_host.cpp."""
    core = SimpleNamespace(MdPreArgs=SimpleNamespace, md_pre=None)
    monkeypatch.setattr(driver, "md_backend", lambda device: core)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(
        wait_stream=lambda stream: None, cuda_stream=73))
    monkeypatch.setattr(StepGraph, "_capture", lambda g, fn, noise=True: SimpleNamespace(replay=fn))
    init = StepGraph._init_fused

    def bind(g, b, stepper):
        # Segments retains the sorted offsets on GPU devices only.
        b.segments.offsets = torch.as_tensor(b.offsets)
        init(g, b, stepper)

        def begin(slot, counter, step, stream):
            assert (slot, counter, stream) == (g.slot.data_ptr(), g.nstep.data_ptr(), 73)
            g.slot.zero_()
            g.nstep.fill_(step)

        def pre(a, stream):
            assert (a.n_atoms, a.n_systems, a.blob_numel, stream) == (b.n_atoms, b.S, g.blob.numel(), 73)
            for field, tensor in dict(pos=g.pos_v, vel=g.vel_v, forces=g.Fs, energy=g.Es, ring=g.ring,
                                      chk=g.chk, slot=g.slot, scratch=g.scratch, anchor=g.anchor,
                                      extra=g.extra, offsets=b.segments.offsets, ticket=g.ticket).items():
                assert getattr(a, field) == tensor.data_ptr()
            g.ring.index_copy_(0, g.slot, g.blob[None])
            driver.integ.half_kick(b.vel, g.Fs, b.inv_mass, a.half)
            if a.langevin:
                c1, sigma = g.lang.scales(b)
                assert (a.c1, a.sigma, a.noise) == (c1, sigma.data_ptr(), g.noise.data_ptr())
                b.pos.add_(b.vel * a.half)
                b.vel.mul_(c1).add_(g.noise * sigma)
                if a.fix_com:
                    b.remove_com_velocity()
                b.pos.add_(b.vel * a.half)
            else:
                b.pos.add_(b.vel * a.dt)
            bound = 2 * torch.linalg.vector_norm(b.pos - g.anchor, dim=-1).amax() + g.extra
            g.chk[g.slot, 0], g.chk[g.slot, 1] = bound, 0.
            g.slot += 1

        def post(n, half, v, f, mass, counter, stream):
            assert (n, half, v, f, mass, counter, stream) == (
                b.n_atoms, .5 * b.dt, b.vel.data_ptr(), g.Fs.data_ptr(), b.inv_mass.data_ptr(), g.nstep.data_ptr(), 73)
            driver.integ.half_kick(b.vel, g.Fs, b.inv_mass, half)
            g.nstep.add_(1)

        core.md_begin, core.md_pre, core.md_post = begin, pre, post

    monkeypatch.setattr(StepGraph, "_init_fused", bind)


@pytest.mark.parametrize("ensemble,noise,com,pre,post", [
    (NVE(), "hash", False, True, True),
    (NVT(Langevin()), "torch", True, True, True),
    (NVT(Langevin()), "torch", False, True, True),
    (NVT(Langevin()), "hash", True, False, True),
    (NVT(Bussi()), "hash", True, True, False),
], ids=["nve", "torch-com", "torch", "hash", "bussi"])
def test_native_step_dispatch(backend, monkeypatch, ensemble, noise, com, pre, post):
    model, trace = backend
    monkeypatch.setenv("TM_MD_SYNC", "6")
    monkeypatch.setenv("TM_MD_FUSED", "1")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    monkeypatch.delenv("TM_HIP_MD_FUSED", raising=False)
    expected, control = run(model, ensemble, noise, fix_com=com)
    assert not control.fused_pre_steps and not control.fused_post_steps
    monkeypatch.setenv("TM_HIP_MD_FUSED", "1")
    if trace is not None:
        host_fused(monkeypatch)
    actual, stats = run(model, ensemble, noise, fix_com=com)
    compare(actual, expected)
    assert stats.graph_steps > 0 and not stats.graph_fallbacks
    assert stats.fused_pre_steps == (stats.graph_steps if pre else 0)
    assert stats.graph_post_steps == stats.graph_steps
    assert stats.fused_post_steps == (stats.graph_post_steps if post else 0)


@pytest.mark.hip
def test_native_hip_nve_controls(monkeypatch):
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD GPU")
    monkeypatch.setenv("TM_HIP_SIMULATION", "1")
    monkeypatch.setenv("TM_MD_SYNC", "6")
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    monkeypatch.setenv("TM_MD_FUSED", "1")
    model = load(CHECKPOINT, device=f"hip:{torch.cuda.current_device()}", radial="exact")
    md = MD(model, ensemble=NVE(), timestep=.2, seed=263, fix_com=False, skin=.6, log_interval=3)
    monkeypatch.setenv("TM_HIP_MD_FUSED", "0")
    reference = md.run(structures()[:1], steps=24, temperature=250.)
    logged = []
    log = driver._nve_row

    def record(b, cfg):
        logged.append(b.md_core.has_experimental_md)
        return log(b, cfg)

    monkeypatch.setattr(driver, "_nve_row", record)
    monkeypatch.setenv("TM_HIP_MD_FUSED", "1")
    with torch.cuda.stream(torch.cuda.Stream()):
        actual, stats = md.run(structures()[:1], steps=24, temperature=250., return_stats=True)
    compare(actual, reference)
    assert logged and all(logged) and stats.fused_pre_steps == stats.fused_post_steps > 0
