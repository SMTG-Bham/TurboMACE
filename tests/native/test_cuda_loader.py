"""SM100 code preloading owns no model data and never outlives a file load."""

import threading
from types import SimpleNamespace

import pytest

from turbomace import model


@pytest.fixture
def calls(monkeypatch):
    events = []
    monkeypatch.setattr(model, "_core", SimpleNamespace(
        has_cuda=True, _cuda_preload=lambda index, single: events.append((index, single))))
    monkeypatch.setattr(model, "_cuda_prefetched", set())
    monkeypatch.delenv("TM_CUDA_PRELOAD", raising=False)
    return events


def test_only_file_load_and_per_module(calls, monkeypatch):
    for path, device in (("m", "cpu"), ("m", "cuda:bad"), (object.__new__(model.Program), "cuda")):
        with model._preload_cuda(path, device, "fp64"):
            pass
    assert not calls
    for device, precision in (("cuda", "mixed"), ("cuda:0", "fp32"), ("cuda", "fp64"), ("cuda:1", "mixed")):
        with model._preload_cuda("m", device, precision):
            pass
    assert calls == [(0, True), (0, False), (1, True)]
    monkeypatch.setenv("TM_CUDA_PRELOAD", "0")
    with model._preload_cuda("m", "cuda:3", "fp64"):
        pass
    assert len(calls) == 3


def test_worker_joins_even_on_load_failure(calls, monkeypatch):
    entered, proceed = threading.Event(), threading.Event()

    def worker(*args):
        entered.set()
        proceed.wait(timeout=10)
        calls.append(args)

    monkeypatch.setattr(model._core, "_cuda_preload", worker)
    with pytest.raises(ValueError, match="broken file"):
        with model._preload_cuda("m", "cuda:1", "fp64"):
            assert entered.wait(timeout=10)
            proceed.set()
            raise ValueError("broken file")
    assert calls == [(1, False)]
    assert not model._cuda_prefetched


def test_thread_unavailable_uses_ordinary_load(calls, monkeypatch):
    def fail_start(self):
        raise RuntimeError("cannot start a thread")

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with model._preload_cuda("m", "cuda", "fp64"):
        assert not calls
    assert not model._cuda_prefetched
