"""Exercise i-PI request batching and ASE output conventions without a running server."""

from concurrent.futures import Future
from queue import Queue
import time

from ase.build import molecule
import numpy as np
import pytest

from bench import ipi_batch as batch


class Potential:
    def compute(self, structures, *, forces, stress):
        assert forces
        out = {"energy": np.array([a.positions.sum() for a in structures]),
               "forces": np.concatenate([-a.positions for a in structures])}
        if stress:
            out["stress"] = np.array([np.arange(9).reshape(3, 3) * len(a) for a in structures])
        return out


def test_batch_preserves_force_order_and_symmetric_ase_stress():
    structures = [molecule("H2O"), molecule("H2")]
    rows = batch._compute(Potential(), structures, True)
    for row, a in zip(rows, structures, strict=True):
        assert row["energy"] == row["free_energy"] == a.positions.sum()
        np.testing.assert_array_equal(row["forces"], -a.positions)
        np.testing.assert_array_equal(row["stress"], np.array([0, 4, 8, 6, 4, 2]) * len(a))
    assert "stress" not in batch._compute(Potential(), structures, False)[0]


@pytest.mark.parametrize("key", ["energy", "forces", "stress"])
def test_invalid_output_stops_batch(key):
    class Bad(Potential):
        def compute(self, *args, **kwargs):
            result = super().compute(*args, **kwargs)
            result[key] = np.full_like(result[key], np.nan, dtype=float)
            return result

    with pytest.raises(ValueError, match=key):
        batch._compute(Bad(), [molecule("H2O")], True)


def test_full_batch_and_partial_batch_when_one_socket_closes():
    queue = Queue()
    jobs = [batch._Request(molecule(name), Future(), time.perf_counter()) for name in ("H2O", "H2", "CO")]
    for event in [jobs[0], jobs[1], jobs[2], (1, 1, .01), (0, 2, .02)]:
        queue.put(event)
    report = batch._drive(queue, Potential(), 2, .1, False)
    assert report["batch_sizes"] == {1: 1, 2: 1}
    assert report["client_requests"] == [2, 1] and report["computed_beads"] == 3
    assert report["service_s"] > 0
    for job in jobs:
        np.testing.assert_array_equal(job.reply.result(timeout=0)["forces"], -job.atoms.positions)


def test_flush_without_waiting_for_an_idle_socket(monkeypatch):
    class Client:
        def __init__(self, **kwargs):
            assert kwargs["unixsocket"] == "test"

        def irun(self, atoms, use_stress):
            assert not use_stress
            np.testing.assert_array_equal(atoms.get_forces(), -atoms.positions)
            assert atoms.get_potential_energy() == atoms.positions.sum()
            yield

        def close(self):
            pass

    monkeypatch.setattr(batch, "SocketClient", Client)
    report = batch.serve(Potential(), molecule("H2O"), 3, "test", 0.)
    assert report["client_requests"] == [1] * 3
    assert report["computed_beads"] == 3


def test_worker_error_propagates_and_empty_service_is_refused(monkeypatch):
    def broken(**kwargs):
        raise ConnectionError("lost socket")

    monkeypatch.setattr(batch, "SocketClient", broken)
    with pytest.raises(ConnectionError, match="lost socket"):
        batch.serve(Potential(), molecule("H2O"), 1, "test", 1.)
    with pytest.raises(ValueError, match="clients"):
        batch.serve(Potential(), molecule("H2O"), 0, "test", 1.)
    queue = Queue()
    queue.put((0, 0, 0.))
    with pytest.raises(RuntimeError, match="no force"):
        batch._drive(queue, Potential(), 1, 0., False)
    monkeypatch.setattr(batch, "_TIMEOUT", .01)
    with pytest.raises(TimeoutError, match="socket activity"):
        batch._drive(Queue(), Potential(), 1, 0., False)


def test_ipi_requires_finite_properties_on_its_uniform_grid(tmp_path):
    from bench.pimd_ipi import _property_samples

    path = tmp_path / "sim.out"
    rows = np.array([[0., -2., 1.], [2., -3., 2.], [4., 0., 3.]])
    np.savetxt(path, rows)
    step, kinetic = _property_samples(path, 5, 2)
    np.testing.assert_array_equal(step, [0, 2, 4])
    np.testing.assert_array_equal(kinetic, [1, 2, 3])
    for bad in (rows[1:], rows[:, :2], rows[[0, 2, 1]], np.vstack([rows, [5., -3., 2.]])):
        np.savetxt(path, bad)
        with pytest.raises(ValueError, match="grid"):
            _property_samples(path, 5, 2)
    for column in [1, 2]:
        bad = rows.copy()
        bad[0, column] = np.nan
        np.savetxt(path, bad)
        with pytest.raises(ValueError, match="non-finite"):
            _property_samples(path, 5, 2)


@pytest.mark.parametrize("mistake,call", [
    ("id", 1), ("steps", 2), ("momentum", 2), ("cadence", 3), ("off-stride", 3),
    ("potential", 2), ("kinetic", 3), ("beads", 3),
])
def test_ipi_comparison_checks_warmup_and_slower_native_repeats(monkeypatch, mistake, call):
    from types import SimpleNamespace
    from bench import pimd_ipi
    from support.pimd_helpers import HarmonicTrap
    from turbomace import pimd

    # The second measured repeat is slower and must still have a complete final state and uniform samples.
    clock = iter([0., 2., 3., 3.5, 5., 6., 6.5, 10.])
    monkeypatch.setattr(pimd_ipi, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    original = pimd.pimd
    calls = 0

    def run(*args, **kwargs):
        nonlocal calls
        result = original(*args, **kwargs)
        calls += 1
        if calls == call:
            r = result[-1]
            if mistake == "id":
                r.structure_id = 0
            elif mistake == "steps":
                r.steps -= 1
            elif mistake == "momentum":
                r.bead_momenta[0, 0, 0] = np.inf
            elif mistake == "cadence":
                r.log = r.log[1:]
            elif mistake == "off-stride":
                r.log = r.log[:-1]
            elif mistake == "potential":
                r.log["potential"][-1] = np.nan
            elif mistake == "kinetic":
                r.log["kinetic_cv"][0] = np.nan
            elif mistake == "beads":
                r.beads = r.beads[:1]
        return result

    monkeypatch.setattr(pimd, "pimd", run)
    with pytest.raises(RuntimeError, match="PIMD"):
        pimd_ipi.run_pimd(HarmonicTrap(.4), molecule("H2O"), 4, 7, 2, 2, 1, "cpu", target=1., interval=2)
    assert calls == call


@pytest.mark.parametrize("fastest", [0, 1])
def test_best_pimd_wall_and_statistics_are_from_the_same_repeat(monkeypatch, fastest):
    from types import SimpleNamespace

    import torch
    from bench import pimd_ipi as bench
    from turbomace import pimd

    devices = ["cuda:1", "cuda:0"]
    models = [SimpleNamespace(device=d, is_cuda=False) for d in devices]
    sync, calls = [], []
    lengths = [2., 4.] if fastest == 0 else [4., 2.]
    ticks = iter([0., 2., 3., 3.5, 3. + lengths[0], 8., 8.5, 8. + lengths[1]])

    def simulate(atoms, model, steps, callback=None, **kw):
        assert kw["split_beads"] and model.models == models
        if callback is not None:
            callback(SimpleNamespace(step=0))
        calls.append(steps)
        # Include the off-stride final log row of step 7.
        log = np.array([(i, i + 100 * len(calls), 1.) for i in [*range(0, steps, 2), steps]],
                       dtype=[("step", int), ("kinetic_cv", float), ("potential", float)])
        return [SimpleNamespace(steps=steps, failed=False, log=log, structure_id=0, beads=np.zeros((4, 3, 3)),
                                bead_momenta=np.zeros((4, 3, 3)))]

    def estimate(series, grid, atoms, discard, target, wall, active, steps):
        np.testing.assert_array_equal(grid, [0, 2, 4, 6])
        np.testing.assert_array_equal(series[0], grid + 100 * len(calls))
        elapsed = lengths[len(calls) - 2]
        assert (wall, active, steps) == (elapsed + 3, elapsed - .5, 7)
        return {"projected_wall_s": 450. * elapsed}

    monkeypatch.setattr(pimd, "pimd", simulate)
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    monkeypatch.setattr(bench, "precision_report", estimate)
    monkeypatch.setattr(torch.cuda, "synchronize", sync.append)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda d: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 42)
    row = bench.run_pimd(SimpleNamespace(models=models), molecule("H2O"), 4, 7, 1, 2, 1, "cuda",
                         target=1., interval=2, load_seconds=1., devices=devices)
    assert sync == devices * 5 and calls == [1, 7, 7]
    assert row["selected_repeat"] == fastest and row["precision"] == row["precision_by_repeat"][fastest]
    assert [r["projected_gpu_hours"] for r in row["precision_by_repeat"]] == [s / 4 for s in lengths]
    assert row["devices"] == devices and row["split_beads"] and row["gpu_count"] == 2
    assert row["walls_s"] == lengths and row["wall_s"] == 5.
    assert row["bead_atom_steps_per_s"] == 3 * 4 * 7 / 5
    assert row["peak_torch_bytes"] == dict.fromkeys(devices, 42)
    assert row["gpu_hours"] == 10 / 3600 and row["precision"]["projected_gpu_hours"] == .5


@pytest.mark.parametrize("options, message", [
    ("--batch-wait-ms -1", "finite and non-negative"),
    ("--batch-wait-ms nan", "finite and non-negative"),
    ("--batch-wait-ms 1 --beads 2 --clients cpu:3", "per bead"),
    ("--clients cuda:0", "positive N"),
    ("--clients cpu", "positive N"),
    ("--cuda-devices cuda:0", "batched CUDA clients"),
    ("--cuda-devices cuda:0 cuda:1 --batch-wait-ms 5 --clients cuda:1", "per requested device"),
    ("--steps 0", "positive"),
])
def test_invalid_batch_sizes_rejected_before_starting_a_server(options, message, capsys):
    from bench import pimd_ipi as bench

    with pytest.raises(SystemExit):
        bench.main(["--model", "unused.tmace", *options.split()])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("used", [1, 2])
def test_pass_the_same_ordered_cuda_pool_to_both_backends(monkeypatch, tmp_path, capsys, used):
    import json
    import sys
    from types import SimpleNamespace

    import torch
    import turbomace
    from bench import pimd_ipi as bench
    from turbomace.multi_gpu import MultiGPU

    devices = ["cuda:1", "cuda:0"]
    path = tmp_path / "model.tmace"
    path.write_bytes(b"test")
    output = tmp_path / "report.json"
    pool = object()
    seen = []

    def ipi(*args, **opts):
        assert opts["batch_wait_ms"] == 5. and args[5:8] == (4, "cuda", "fp32")
        seen.append(opts["devices"])
        return dict(device="cuda", forces="socket", clients=4, bead_evaluations_per_s=1.,
                    max_devices_per_batch=used, gpu_count=2)

    def load(model, devices, precision):
        assert model == path and precision == "fp32"
        seen.append(devices)
        return pool

    def native(model, *args, **opts):
        assert model is pool
        seen.append(opts["devices"])
        return dict(device="cuda", forces="native", walkers=1, bead_evaluations_per_s=1.)

    monkeypatch.setattr(bench, "run_ipi", ipi)
    monkeypatch.setattr(bench, "run_pimd", native)
    monkeypatch.setattr(MultiGPU, "load", load)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d: "gpu-" + d)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(uuid="uuid-" + d))
    monkeypatch.setattr(turbomace._core, "has_cuda", True)
    args = ["--model", str(path), "--precision", "fp32", "--ipi", sys.executable, "--output", str(output),
            "--system", "molecule", "--clients", "cuda:4", "--walkers", "1", "--batch-wait-ms", "5", "--cuda-devices"]
    bench.main([*args, *devices])
    assert seen == [devices] * 3
    output_text = capsys.readouterr()
    assert ("no socket batch" in output_text.err) == (used == 1)
    assert ("the best i-PI rate" in output_text.out) == (used == 2)
    report = json.loads(output.read_text())
    assert list(report["meta"]["cuda_devices"]) == devices
    assert report["meta"]["gpu"] == "gpu-cuda:1"
    with pytest.raises(SystemExit):
        bench.main([*args, "cuda:1", "cuda:1"])
    with pytest.raises(SystemExit):
        bench.main([*args, "cuda:1", "cuda:2"])


@pytest.mark.parametrize("system", ["molecule", "box"])
def test_socket_batch_matches_unbatched_ipi_energy_log(tmp_path, system):
    import os
    from pathlib import Path
    from bench import pimd_ipi as bench

    ipi, model = os.getenv("TM_IPI"), os.getenv("TM_PIMD_MODEL")
    if not ipi or not model:
        pytest.skip("set TM_IPI and TM_PIMD_MODEL for the live water comparison")
    atoms = bench.system(system, 8)
    common = dict(ipi=ipi, model_path=Path(model), atoms=atoms, beads=4, steps=8, device="cpu",
                  precision="fp64", target=1., interval=2)
    one = bench.run_ipi(**common, clients=1, workdir=tmp_path / "one")
    many = bench.run_ipi(**common, clients=4, workdir=tmp_path / "many", batch_wait_ms=5.)
    assert one["requests"] == many["requests"] == 36
    assert many["computed_beads"] + many["cached_requests"] == 36
    assert many["client_requests"] and sum(many["client_requests"]) == 36
    assert many["precision"]["samples_per_walker"] == one["precision"]["samples_per_walker"] == 4
    assert many["precision"]["projected_gpu_hours"] == 0
    assert many["process_peak_rss_bytes"] > 0
    # Identical initial structures, thermostat, seed and reported time grid.
    a, b = [np.loadtxt(tmp_path / d / "sim.out", ndmin=2) for d in ("one", "many")]
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    np.testing.assert_allclose(a[:, 1:], b[:, 1:], rtol=1e-8, atol=1e-9)
