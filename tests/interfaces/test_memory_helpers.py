"""Host-side memory heuristics shared by ``TurboMACE.compute`` and the drivers (``_free_bytes``, ``_regen_cells``),
checked with stand-ins so they run without a GPU."""

from types import SimpleNamespace

import pytest
import torch

from turbomace import _driver_graph, model


def test_free_bytes_adds_torch_cached_unused_blocks(monkeypatch):
    calls = []

    def rec(name, value):
        def f(device):
            calls.append((name, device))
            return value
        return f

    monkeypatch.setattr(torch.cuda, "mem_get_info", rec("info", (7 << 30, 80 << 30)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", rec("reserved", 5 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", rec("allocated", 3 << 30))
    assert model._free_bytes("dev") == (7 << 30) + ((5 << 30) - (3 << 30))
    assert calls == [("info", "dev"), ("reserved", "dev"), ("allocated", "dev")]


class _Engine:
    def __init__(self, mode):
        self.regen_edges = mode


@pytest.mark.parametrize("mode, n, expected", [
    (0, 1 << 22, False), (1, 1, True), (-1, (1 << 20) - 1, False), (-1, 1 << 20, True), (2, 1 << 22, False)])
def test_regen_cells_ungated_follows_the_plan(mode, n, expected):
    assert _driver_graph._regen_cells(SimpleNamespace(engine=_Engine(mode)), n, gate=False) is expected


def test_regen_cells_gate_rejects_before_reading_the_engine(monkeypatch):
    class Boom:
        @property
        def regen_edges(self):
            raise AssertionError("engine read behind the gate")

    stand_in = SimpleNamespace(engine=Boom(), is_cuda=True)
    assert _driver_graph._regen_cells(stand_in, 1 << 22) is False  # not a TurboMACE
    tm = model.TurboMACE.__new__(model.TurboMACE)
    tm.is_cuda, tm.engine = True, _Engine(1)
    assert _driver_graph._regen_cells(tm, 1) is True
    monkeypatch.setenv("TM_MD_REGEN", "0")
    assert _driver_graph._regen_cells(tm, 1) is False
    assert _driver_graph._regen_cells(tm, 1, gate=False) is True
