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
    (0, 1 << 22, False), (1, 1, True), (-1, (1 << 17) - 1, False), (-1, 1 << 17, True), (2, 1 << 22, False)])
def test_regen_cells_ungated_follows_the_plan(mode, n, expected):
    assert _driver_graph._regen_cells(SimpleNamespace(engine=_Engine(mode)), n, gate=False) is expected


def test_regen_cells_keeps_the_stored_list_longer_on_hip():
    tm = SimpleNamespace(engine=_Engine(-1), is_hip=True)
    assert [_driver_graph._regen_cells(tm, n, gate=False) for n in ((1 << 20) - 1, 1 << 20)] == [False, True]


@pytest.mark.parametrize("mode, n, last, expected", [
    (-1, 1 << 17, None, True), (-1, (1 << 17) - 1, None, False), (0, 1 << 20, None, False),
    (1, 4096, {"tile_rows_active": 128, "n_nodes": 5000}, True),  # fewer atoms and regen_edges = 1: after a tiled call
    (1, 4096, {"tile_rows_active": 128, "n_nodes": 9000}, None), (1, 4096, {"tile_rows_active": 0, "n_nodes": 4096}, None),
    (1, 4096, None, None)])
def test_calls_hold_no_list_from_131072_atoms(monkeypatch, mode, n, last, expected):
    """Calls and drivers take a graph without edges (True), a stored list (False), or decide by its edges (None)."""
    class Engine(_Engine):
        def memory_report(self):
            if last is None:
                raise RuntimeError("no call yet")
            return last

    for name in ("TM_COUNTS_GRAPH", "TM_COUNTS_OFFLOAD", "TM_MD_REGEN"):
        monkeypatch.delenv(name, raising=False)
    tm = model.TurboMACE.__new__(model.TurboMACE)
    tm.is_cuda, tm.device, tm.engine = True, "cuda", Engine(mode)
    regen = _driver_graph._regen_cells(tm, n, gate=False)
    assert regen is (expected is not False) is _driver_graph._regen_cells(tm, n)
    for got in (tm._counts_graph(n, regen), _driver_graph._counts_only(tm, n)):
        assert callable(got) if expected is None else got is expected
    if expected:  # after a call with the host offload, unless that is switched off
        tm.engine.host_offload_active = True
        assert tm._counts_graph(n, True) is True and tm._counts_after_offload
        monkeypatch.setenv("TM_COUNTS_OFFLOAD", "0")
        assert callable(tm._counts_graph(n, True))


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


def test_release_device_workspace_can_keep_the_engine_workspace(monkeypatch):
    from turbomace._batching import _release_device_workspace

    log = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("cache"))
    tm = SimpleNamespace(engine=SimpleNamespace(release_workspace=lambda: log.append("workspace")))
    _release_device_workspace("cuda", tm)
    assert log == ["workspace", "cache"]
    log.clear()
    _release_device_workspace("cuda", tm, workspace=False)
    assert log == ["cache"]


def _cuda_stand_in(monkeypatch, limit):
    """A stand-in CUDA model for TurboMACE._compute_cuda: chunks above ``limit`` atoms run out of memory."""
    import numpy as np
    from ase import Atoms

    calls, log = [], []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("cache"))

    def chunk(atoms_list, forces, stress, node_energy, atom_virial=False):
        calls.append([a.info["i"] for a in atoms_list])
        if sum(len(a) for a in atoms_list) > limit:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return {"energy": np.array([float(a.info["i"]) for a in atoms_list])}

    tm = SimpleNamespace(device="cuda", engine=SimpleNamespace(release_workspace=lambda: log.append("workspace")),
                         _compute_chunk_cuda=chunk, _finish=lambda res, *a: res)
    structures = []
    for i, n in enumerate((2, 3, 1, 4, 2)):
        at = Atoms("H" * n, positions=[[0, 0, k] for k in range(n)])
        at.info["i"] = i
        structures.append(at)
    return tm, structures, calls, log


def test_cuda_compute_halves_the_budget_and_keeps_the_engine_workspace(monkeypatch):
    """compute() on CUDA (``_compute_cuda``): chunks under the atom budget, on OOM the cache is returned (not the engine
    workspace), the budget halved from the failed chunk's atoms and the chunk retried; order is kept."""
    tm, structures, calls, log = _cuda_stand_in(monkeypatch, limit=4)
    res = model.TurboMACE._compute_cuda(tm, structures, True, False, False, False, 100)
    assert res["energy"].tolist() == [0, 1, 2, 3, 4]
    # 12 atoms fail: budget 6, [0, 1, 2] (6 atoms) fail: budget 3, then one structure per chunk
    assert calls == [[0, 1, 2, 3, 4], [0, 1, 2], [0], [1], [2], [3], [4]]
    assert log == ["cache", "cache"]
    tm, structures, calls, log = _cuda_stand_in(monkeypatch, limit=3)
    with pytest.raises(torch.cuda.OutOfMemoryError):  # a single structure that does not fit is not retried
        model.TurboMACE._compute_cuda(tm, structures[3:4], True, False, False, False, 1)
    assert calls == [[3]] and log == []


def test_cuda_compute_single_structure_skips_the_memory_query(monkeypatch):
    tm, structures, calls, _ = _cuda_stand_in(monkeypatch, limit=100)
    for where in ("turbomace._memory._auto_max_atoms", "turbomace._batching._auto_max_atoms"):
        monkeypatch.setattr(where, lambda *a: pytest.fail("queried device memory"))
    assert model.TurboMACE._compute_cuda(tm, structures[:1], True, False, False, False, None)["energy"].tolist() == [0]
    assert calls == [[0]]


def _chunk_stand_in(monkeypatch, error, counts_graph=True):
    """A stand-in CUDA model for TurboMACE._compute_chunk_cuda whose first call raises ``error``, having taken the
    counts-only graph after a host-offload call (``counts_graph``) or not."""
    log = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: log.append("cache"))
    tm = SimpleNamespace(engine=SimpleNamespace(release_workspace=lambda: log.append("workspace")),
                         _counts_offload_failed=False)

    def once(atoms_list, forces, stress, node_energy, atom_virial=False):
        log.append(("call", tm._counts_after_offload))
        if len(log) == 1:
            tm._counts_after_offload = counts_graph
            raise error
        return {"energy": len(atoms_list)}

    tm._compute_chunk_cuda_once = once
    return tm, log


def test_cuda_chunk_repeats_once_with_the_stored_list_after_a_counts_graph_oom(monkeypatch, capsys):
    monkeypatch.setenv("TM_DEBUG", "1")
    tm, log = _chunk_stand_in(monkeypatch, RuntimeError("CUDA error: out of memory"))
    assert model.TurboMACE._compute_chunk_cuda(tm, [1, 2], True, False, False) == {"energy": 2}
    assert log == [("call", False), "workspace", "cache", ("call", False)]
    assert tm._counts_offload_failed and not tm._counts_after_offload
    assert "repeating with the stored list" in capsys.readouterr().err


@pytest.mark.parametrize("error, counts_graph", [(RuntimeError("an engine error"), True),
                                                 (torch.cuda.OutOfMemoryError("CUDA out of memory"), False)])
def test_cuda_chunk_errors_other_than_a_counts_graph_oom_propagate(monkeypatch, error, counts_graph):
    tm, log = _chunk_stand_in(monkeypatch, error, counts_graph)
    with pytest.raises(type(error), match=str(error)):
        model.TurboMACE._compute_chunk_cuda(tm, [1], True, False, False)
    assert log == [("call", False)] and not tm._counts_offload_failed
