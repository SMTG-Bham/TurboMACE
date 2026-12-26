"""Check the bounded rebuild experiment with real host graphs and forces."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.hip_drivers import CHECKPOINT, NativeAllocationFailure, host_policy, structures

from bench import hip_rebuild as rb
from turbomace import load
from turbomace.constraints import FixAtoms
from turbomace.md import MD, NVE
from turbomace.relax import ExpCell, FIRE, Relaxation


@pytest.fixture
def geometry():
    a = structures()[0]
    model = load(CHECKPOINT, radial="exact")
    trial = rb.RebuildTrial(model, "serial", 1)
    stats = SimpleNamespace(rebuilds=0, skin=.3)
    evaluator = trial([a], model.r_max + stats.skin, stats)
    batch = SimpleNamespace(counts=[len(a)], species=torch.tensor(model.species_of(a.numbers), dtype=torch.int32),
                            system=torch.zeros(len(a), dtype=torch.long), system32=torch.zeros(len(a), dtype=torch.int32),
                            pbc=torch.tensor([a.pbc.tolist()]), items=[SimpleNamespace(index=0)], nl=None)
    positions = torch.tensor(a.positions)
    cell = torch.tensor(a.cell.array[None])

    def compute(rebuild=False):
        return evaluator.evaluate(batch, positions, cell, rebuild=rebuild, virial=True)

    compute()
    positions[0, 0] += .1
    compute()
    assert trial.counts["built"] == 1
    return trial, batch, positions, cell, compute


@pytest.mark.parametrize("change", ["small", "strain", "jump", "species", "version", "refill"])
def test_handoff_rechecks_geometry_and_identity(geometry, change):
    trial, batch, pos, cell, compute = geometry
    version = batch.nl["_spare"].graph["version"]
    if change == "small":
        pos[0, 0] += .08  # Old bound .36 > .3, candidate bound .16 < .3
    elif change == "strain":
        cell[:, 0] *= 1.2
    elif change == "jump":
        pos[0, 1] += .8
    elif change == "species":
        batch.species = batch.species.clone()
    elif change == "version":
        batch.nl["version"] += 1
    else:
        batch.nl = None
    got = compute(True)
    assert (batch.nl["version"] == version) == (change == "small")
    assert trial.counts["adopted"] == int(change == "small")
    assert trial.counts["rejected"] == int(change not in ("small", "refill"))
    assert trial.report()["unused"] == int(change == "refill")
    assert trial.report()["peak_spare_bytes"] > 0
    batch.nl = None
    expected = compute()
    for key in ("energy", "forces", "dE_dstrain"):
        torch.testing.assert_close(got[key], expected[key], rtol=0, atol=1e-10)


def test_pending_rejects_empty_or_nonfinite_geometry(geometry):
    trial, batch, pos, cell, compute = geometry
    pending = batch.nl["_spare"]
    for positions in (pos[:0], torch.full_like(pos, torch.nan)):
        assert not pending.valid(batch, positions, cell, trial.model.r_max + .3, .3)
    assert not pending.valid(batch, pos, cell, trial.model.r_max, 0.)


def test_tensor_views_and_stream_windows(geometry):
    trial, batch, pos, cell, compute = geometry
    assert rb._retain(dict(x=pos, y=(pos[:, 0], cell, batch.system)), batch.system, None) == (
        pos.numel() + cell.numel()) * cell.element_size()

    class Event(float):
        def elapsed_time(self, other):
            return other - self

    trial.events.extend([
        ("initial", Event(1), Event(5), None),
        ("warm", Event(8), Event(12), (Event(10), Event(15))),
        ("warm", Event(20), Event(22), (Event(23), Event(27))),
    ])
    assert trial.report()["stream_ms"] == {"initial": 4., "warm": 6., "prefetch": 9., "concurrent_window": 2.}


@pytest.mark.parametrize("error", [NativeAllocationFailure, torch.cuda.OutOfMemoryError, RuntimeError])
def test_spare_failure_preserves_active_graph(monkeypatch, error):
    model, observed = host_policy(monkeypatch)
    trial = rb.RebuildTrial(model, "serial", 1)
    driver = MD(model, ensemble=NVE(), timestep=.1, skin=.5, seed=37)
    expected = driver.run(structures(), steps=4)
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise error("injected")

    monkeypatch.setattr(rb, "build_graph", fail)
    monkeypatch.setenv("TM_HIP_MD_GRAPH", "1")
    with rb.eager(), trial.installed():
        assert os.environ["TM_HIP_MD_GRAPH"] == "0"
        if error is RuntimeError:
            with pytest.raises(RuntimeError, match="injected"):
                driver.run(structures(), steps=4)
        else:
            results = driver.run(structures(), steps=4)
            assert trial.disabled and trial.counts["allocation_failures"] == 1
            assert not rb.used(trial.report())
            assert rb.state_hash(results) == rb.state_hash(expected)
    assert not hasattr(model, "_batched_evaluator")
    assert os.environ["TM_HIP_MD_GRAPH"] == "1"
    assert calls == [1] and not observed.released


def test_trial_rejects_unsafe_setup():
    model = load(CHECKPOINT)
    with pytest.raises(ValueError, match="HIP model"):
        rb.RebuildTrial(model, "overlap", 1)
    for mode, after in (("wrong", 1), ("serial", 0)):
        with pytest.raises(ValueError, match="invalid"):
            rb.RebuildTrial(model, mode, after)
    trial = rb.RebuildTrial(model, "sync", 1)
    with rb.eager(), trial.installed(), pytest.raises(ValueError, match="single-device"):
        with trial.installed():
            pass


@pytest.mark.parametrize("relax", [False, True])
def test_constrained_and_moving_cell_runs(monkeypatch, relax):
    model, observed = host_policy(monkeypatch)
    atoms = structures()
    if relax:
        driver = Relaxation(model, optimizer=FIRE(), cell=ExpCell(), batching="batched", skin=.02)
    else:
        driver = MD(model, ensemble=NVE(), timestep=.1, seed=11, skin=.01, fix_com=False,
                    constraints=[FixAtoms([0])], trajectory_interval=1)
    reference = None
    with rb.eager():
        for mode in ("sync", "serial"):
            trial = rb.RebuildTrial(model, mode, 1)
            with trial.installed():
                results, stats = driver.run(atoms, steps=8, return_stats=True)
            report = trial.report()
            assert not any(r.failed for r in results)
            assert sum(report["counts"].get(k, 0) for k in ("initial", "adopted", "rebuild")) == stats.rebuilds
            if mode == "sync":
                reference = results
            else:
                assert trial.counts["built"] > 0
                for got, ref, first in zip(results, reference, atoms, strict=True):
                    np.testing.assert_allclose(got.atoms.positions, ref.atoms.positions, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(got.atoms.cell.array, ref.atoms.cell.array, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(got.atoms.get_forces(), ref.atoms.get_forces(), rtol=0, atol=1e-9)
                    if not relax:
                        np.testing.assert_allclose(got.trajectory, ref.trajectory, rtol=0, atol=1e-9)
                        np.testing.assert_array_equal(got.atoms.positions[0], first.positions[0])


@pytest.mark.parametrize("failure", ["none", "builder", "fence"])
def test_ordering_even_when_spare_fails(monkeypatch, geometry, failure):
    from contextlib import nullcontext

    trial, batch, pos, cell, compute = geometry
    trial.mode = "overlap"
    batch.nl.pop("_spare")
    log = []

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            log.append((self.name, "wait", event))
            if self.name == "primary" and failure == "fence":
                raise RuntimeError("failed fence")

        def synchronize(self):
            log.append((self.name, "drain"))

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            log.append((stream.name, "record", self))

    def build(*args, **kwargs):
        log.append("build")
        if failure == "builder":
            raise RuntimeError("failed builder")
        return {"ref": {}, "version": 10}

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: Stream("worker"))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(rb, "build_graph", build)
    evaluator = trial(structures()[:1], 4.5, SimpleNamespace())
    primary = Stream("primary")
    check = nullcontext() if failure == "none" else pytest.raises(RuntimeError, match=f"failed {failure}")
    with check:
        evaluator._spare(batch, pos, cell, primary, "ready")
    assert log[0] == ("worker", "wait", "ready")
    assert log[1][:2] == ("worker", "record")
    assert log[2] == "build"
    assert log[3][:2] == ("worker", "record")
    assert log[4] == ("primary", "wait", log[3][2])
    assert ("_spare" in batch.nl) == (failure == "none")
    if failure == "fence":
        assert log[5] == ("worker", "drain")


@pytest.mark.hip
def test_handoff_on_real_caller_stream(monkeypatch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("needs ROCm PyTorch and an AMD card")
    monkeypatch.setenv("TM_HIP_SIMULATION", "1")
    device = torch.device("cuda", torch.cuda.current_device())
    a = structures()[0]
    reference = None
    stream = torch.cuda.Stream(device=device)
    with rb.eager(), torch.cuda.stream(stream):
        for mode in ("sync", "serial", "overlap"):
            model = load(CHECKPOINT, device=f"hip:{device.index}", radial="exact")
            trial = rb.RebuildTrial(model, mode, 1)
            stats = SimpleNamespace(rebuilds=0, skin=.3)
            evaluator = trial([a], model.r_max + stats.skin, stats)
            batch = SimpleNamespace(counts=[len(a)], items=[SimpleNamespace(index=0)], nl=None,
                                    species=torch.tensor(model.species_of(a.numbers), dtype=torch.int32, device=device),
                                    system=torch.zeros(len(a), dtype=torch.long, device=device),
                                    system32=torch.zeros(len(a), dtype=torch.int32, device=device),
                                    pbc=torch.tensor([a.pbc.tolist()], device=device))
            positions = torch.tensor(a.positions, device=device)
            cell = torch.tensor(a.cell.array[None], device=device)
            frames = []
            for delta, rebuild in ((0., True), (.1, False), (.08, True), (.01, False), (.6, True)):
                positions[0, 0] += delta
                out = evaluator.evaluate(batch, positions, cell, rebuild=rebuild, virial=True)
                frames.append({k: v.clone() for k, v in out.items()})
            stream.synchronize()
            report = trial.report()
            assert stats.rebuilds == 3
            if mode == "sync":
                reference = frames
            else:
                assert rb.used(report) and report["counts"]["rejected"] == 1
                assert report["stream_ms"]["prefetch"] > 0
                for actual, expected in zip(frames, reference, strict=True):
                    for key in ("energy", "forces", "dE_dstrain"):
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=1e-9)
