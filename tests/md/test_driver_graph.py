"""Graph ownership and shift lifetimes shared by the MD and relaxation drivers."""

from types import SimpleNamespace

import pytest
import torch

from turbomace import _driver_graph as graph


def _list(fixed_cell=False):
    return {"sender": torch.tensor([0]), "receiver": torch.tensor([1]), "esys": torch.tensor([0]),
            "shifts_idx": torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64), "version": 5,
            "fixed_cell": fixed_cell}


@pytest.mark.parametrize("fixed_cell", [False, True])
def test_vector_graph_tracks_only_moving_cells(fixed_cell):
    nl = _list(fixed_cell)
    cell = torch.eye(3, dtype=torch.float64)[None]
    first, kw = graph.graph_inputs(object(), nl, None, None, cell, 1)
    second, kw2 = graph.graph_inputs(object(), nl, None, None, cell * 2, 1)
    assert kw == kw2 == {}
    torch.testing.assert_close(first[2], torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64))
    torch.testing.assert_close(second[2], first[2] * (1 if fixed_cell else 2))
    assert (second[2] is first[2]) == fixed_cell
    assert ("shifts_idx" not in nl) == fixed_cell


def test_engine_graph_prepares_once_and_releases_python_edges(monkeypatch):
    monkeypatch.setattr(graph, "_image_shift_engine", lambda model, images: True)
    calls = []
    model = SimpleNamespace(prepare_graph=lambda *args: calls.append(args))
    nl = _list()
    cell = torch.eye(3, dtype=torch.float64)[None]
    species = torch.tensor([0, 0], dtype=torch.int32)
    system = torch.tensor([0, 0], dtype=torch.int32)
    for c in (cell, cell * 2):
        edges, kw = graph.graph_inputs(model, nl, species, system, c, 1)
        assert edges == (None, None, None)
        assert kw["cells"] is c
    assert len(calls) == 1
    assert calls[0][4].dtype == torch.int32
    assert calls[0][-2:] == (1, 5)
    assert not {"sender", "receiver", "shifts_idx", "esys"} & nl.keys()


def test_prepare_failure_keeps_edges_for_retry(monkeypatch):
    monkeypatch.setattr(graph, "_image_shift_engine", lambda model, images: True)
    calls = []

    def prepare(*args):
        calls.append(args)
        if len(calls) == 1:
            raise torch.cuda.OutOfMemoryError("allocation failed")

    model = SimpleNamespace(prepare_graph=prepare)
    nl = _list()
    original = {name: nl[name] for name in ("sender", "receiver", "shifts_idx", "esys")}
    cell = torch.eye(3, dtype=torch.float64)[None]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        graph.graph_inputs(model, nl, None, None, cell, 1)
    assert all(nl[name] is value for name, value in original.items())
    edges, kwargs = graph.graph_inputs(model, nl, None, None, cell, 1)
    assert edges == (None, None, None) and kwargs["cells"] is cell
    assert len(calls) == 2 and calls[0][-1] == calls[1][-1] == 5
    assert not original.keys() & nl.keys()
