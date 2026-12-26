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
