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


def test_rebuild_releases_after_an_out_of_memory_rebuild(monkeypatch):
    """Once an engine call right after a skin rebuild ran out of memory, later rebuilds of batches that large
    release the workspace before the search instead of keeping it by the list-size rule (TM_REBUILD_LEARN=0: the
    rule alone)."""
    import turbomace._driver_graph as dg
    import turbomace.model as model
    from turbomace.model import _CUDA_RELEASE_CACHE_ATOMS, TurboMACE

    class Engine:
        released = 0

        def release_workspace(self):
            self.released += 1

    tm = object.__new__(TurboMACE)
    tm.is_cuda, tm.is_metal, tm.device, tm.engine = True, False, "cuda", Engine()
    kept = []
    monkeypatch.setattr(model, "_release_for_list", lambda engine, n, dev, per_atom=0: kept.append(n))
    n = _CUDA_RELEASE_CACHE_ATOMS * 4
    dg._release_for_rebuild(tm, n, 300)
    assert kept == [n] and tm.engine.released == 0
    dg.note_rebuild_oom(tm, n)
    dg.note_rebuild_oom(tm, _CUDA_RELEASE_CACHE_ATOMS - 1)  # small batches never learn
    assert tm._rebuild_release_atoms == n
    dg._release_for_rebuild(tm, n, 300)
    dg._release_for_rebuild(tm, n + 1, 300)
    assert tm.engine.released == 2 and kept == [n]
    dg._release_for_rebuild(tm, n - 1, 300)  # a smaller batch: the list-size rule
    assert kept == [n, n - 1]
    monkeypatch.setenv("TM_REBUILD_LEARN", "0")
    dg._release_for_rebuild(tm, n, 300)
    assert kept == [n, n - 1, n] and tm.engine.released == 2


@pytest.mark.parametrize("state", ["fixed", "moving", "ill_conditioned", "capture_error", "disabled", "partial"])
def test_md_stretch_switch_only_after_frequent_events(monkeypatch, state):
    """The selector needs host metadata only. Never execute or read a GPU graph here."""
    import numpy as np

    from turbomace import _core
    from turbomace.md._stepgraph import StepGraph

    monkeypatch.setattr(_core, "_md_stretch", object(), raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("TM_DETERMINISTIC", raising=False)
    monkeypatch.setenv("TM_MD_STRETCH", "0" if state == "disabled" else "1")
    graph = StepGraph.__new__(StepGraph)
    graph._watch, graph._pending, graph._previous_event = True, False, None
    original, alternate = object(), object()
    graph.pre_g, graph._original_pre = original, None
    graph.var_cell = state == "moving"
    item = SimpleNamespace(cell=np.diag([1., 1., 1.e-6 if state == "ill_conditioned" else 1.]),
                           pbc=np.array([True, True, state != "partial"]))
    batch = SimpleNamespace(items=[item], pos=torch.zeros((3, 3), dtype=torch.float64), cell=torch.eye(3)[None],
                            system=torch.zeros(3, dtype=torch.int64),
                            nl={"ref": {"mode": "strain" if graph.var_cell else "cell_must_match"}})
    attempts = []

    def capture(body):
        attempts.append(body)
        if state == "capture_error":
            raise RuntimeError("mock CUDA capture failure")
        return alternate

    graph._capture = capture
    graph._observe_stretch(3)
    graph._observe_stretch(20)
    assert not graph._pending
    graph._observe_stretch(36)
    assert graph._pending
    graph._try_stretch(batch)
    assert not graph._pending
    if state in ("fixed", "moving"):
        assert graph.pre_g is alternate and graph._watch
        graph._observe_stretch(58)
        assert graph.pre_g is alternate
        graph._observe_stretch(62)
    assert graph.pre_g is original and not graph._watch
    assert len(attempts) == int(state in ("fixed", "moving", "capture_error"))
