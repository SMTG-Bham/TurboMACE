"""Exercise the ROCm search/graph boundary on host tensors and gate numerical cases on actual AMD cards."""
import gc
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import torch

from turbomace import _driver_graph, _hip_backend, _hip_counts
from turbomace.model import TurboMACE


class _Engine:
    regen_edges = 1
    failure = ""
    calls = None

    def wait_stream(self, stream):
        assert stream == 53

    def prepare_graph(self, *args):
        self.calls = args

    def _prepare_cells(self, *args):
        if self.failure:
            raise RuntimeError(self.failure)
        self.calls = args


@pytest.fixture
def runtime(monkeypatch):
    tm = TurboMACE.__new__(TurboMACE)
    tm.is_hip, tm.is_cuda, tm.device = True, False, "hip:0"
    tm.engine, tm._prepared = _Engine(), None
    waited = []
    stream = SimpleNamespace(cuda_stream=53, wait_event=waited.append, record_event=lambda: 42)
    monkeypatch.setattr(_hip_backend, "resident_backend", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.delenv("TM_MD_REGEN", raising=False)
    monkeypatch.delenv("TM_COUNTS_GRAPH", raising=False)
    return tm, stream, waited


def _search(stream, stored=False):
    sp = torch.tensor([1, 0], dtype=torch.int32)
    sy = torch.zeros(2, dtype=torch.int32)
    data = dict(system=sy.long(), tab=torch.zeros(240, dtype=torch.uint8), bin_id=sy.long(),
                wrap=torch.zeros(2, 3, dtype=torch.int32), xw=torch.zeros(2, 3, dtype=torch.float64),
                order=torch.arange(2), bin_start=torch.tensor([0, 2]), n_systems=1, cutoff=4.5, self_interaction=False)
    pairs = None
    if stored:
        pairs = (sp.clone(), 1 - sp, data["wrap"].clone())
    else:
        data["counts"] = torch.ones(2, dtype=torch.int64)
    _hip_counts.record(data, stream, 2, 2, -1, pairs)
    return sp, sy, data, pairs


def test_address_lifetime_and_driver_retry(runtime, monkeypatch):
    model, stream, waited = runtime
    sp, sy, data, _ = _search(stream)
    assert _driver_graph._counts_only(model, 2)
    monkeypatch.setenv("TM_MD_REGEN", "0")
    assert not _driver_graph._counts_only(model, 2)
    monkeypatch.delenv("TM_MD_REGEN")
    graph = dict(version=2**40, cells=data, counts_only=True)
    cell = torch.eye(3, dtype=torch.float64)[None]

    def prepare():
        return _driver_graph.graph_inputs(model, graph, sp, sy, cell, 1)

    with pytest.raises(NotImplementedError, match="TM_MD_REGEN=0"):
        _driver_graph.graph_inputs(model, graph, sp, sy, cell, 1, own=False)
    model.engine.failure = "out of memory in graph"
    with pytest.raises(torch.cuda.OutOfMemoryError):
        prepare()
    assert "cells" in graph and model._prepared is None and not model._prepared_counts
    model.engine.failure = ""
    args, kwargs = prepare()
    assert args == (None, None, None) and kwargs["cells"].data_ptr() == cell.data_ptr()
    assert waited == [42, 42] and "cells" not in graph
    assert model._prepared == (2**40, 2, 2, 1) and model._prepared_counts
    calls = model.engine.calls
    assert calls[:6] == (2, 2, 1, sp.data_ptr(), sy.data_ptr(), data["counts"].data_ptr())
    assert calls[-6:] == (2, 4.5, False, 2, 2**40, 53)
    prepare()
    assert model.engine.calls is calls
    model.engine.failure = "other failure"
    with pytest.raises(RuntimeError, match="other failure"):
        model.prepare_graph_counts(sp, sy, data, 1, 5)
    assert model._prepared is None


def test_stored_graph_requires_its_own_search(runtime):
    model, stream, _ = runtime
    sp, sy, data, pairs = _search(stream, stored=True)
    with pytest.raises(ValueError, match="matching stored graph"):
        model.set_cell_list(data)
    model.prepare_graph(sp, sy, pairs[0], pairs[1].clone(), pairs[2], 1, 1)
    with pytest.raises(ValueError, match="matching stored graph"):
        model.set_cell_list(data)
    model.prepare_graph(sp, sy, *pairs, 1, 1)
    model.prepare_graph(sp, sy + 1, *pairs, 1, 2)
    with pytest.raises(ValueError, match="matching stored graph"):
        model.set_cell_list(data)
    model.prepare_graph(sp, sy, *pairs, 1, 3)
    held = weakref.ref(pairs[0])
    del pairs
    gc.collect()
    assert held() is None
    model.set_cell_list(data)
    assert model.engine.calls[3:6] == (0, 0, 0)
    assert not model._prepared_counts
    with pytest.raises(ValueError, match="matching stored graph"):
        model.set_cell_list(data)


def test_stored_graph_retry_keeps_edges_and_cell_list(runtime):
    model, stream, _ = runtime
    model.is_metal = False
    sp, sy, data, pairs = _search(stream, stored=True)
    graph = dict(version=4, sender=pairs[0], receiver=pairs[1], esys=None, shifts_idx=pairs[2], cells=data)
    cell = torch.eye(3, dtype=torch.float64)[None]
    model.engine.failure = "out of memory in graph"
    with pytest.raises(torch.cuda.OutOfMemoryError):
        _driver_graph.graph_inputs(model, graph, sp, sy, cell, 1)
    assert graph["cells"] is data and graph["sender"] is pairs[0]
    model.engine.failure = ""
    _driver_graph.graph_inputs(model, graph, sp, sy, cell, 1)
    assert graph == {"version": 4}
    assert model.engine.calls[3:6] == (0, 0, 0)


def test_stale_search_and_dimensions_fail_before_native_call(runtime):
    model, stream, _ = runtime
    sp, sy, data, _ = _search(stream)
    with pytest.raises(ValueError, match="original HIP"):
        model.prepare_graph_counts(sp, sy, {}, 1, 1)
    with pytest.raises(ValueError, match="original HIP"):
        model.set_cell_list(data)
    for version, systems in ((-1, 1), (1, 2)):
        with pytest.raises(ValueError, match="version"):
            model.prepare_graph_counts(sp, sy, data, systems, version)
    with pytest.raises(ValueError, match="system indices"):
        model.prepare_graph_counts(sp, sy + 1, data, 1, 1)
    model.engine.regen_edges = 0
    with pytest.raises(ValueError, match="regen_edges"):
        model.prepare_graph_counts(sp, sy, data, 1, 1)
    model.engine.regen_edges = 1
    for change in (dict(cutoff=1.0), dict(tab=data["tab"].clone()), dict(n_edges=1)):
        with pytest.raises(ValueError, match="changed"):
            model.prepare_graph_counts(sp, sy, {**data, **change}, 1, 1)
    _, _, large, _ = _search(stream)
    _hip_counts.record(large, stream, 2, 2**31 - 1, -1)
    with pytest.raises(ValueError, match="INT32_MAX"):
        model.prepare_graph_counts(sp, sy, large, 1, 1)
    data["counts"].add_(1)
    with pytest.raises(ValueError, match="counts changed"):
        model.prepare_graph_counts(sp, sy, data, 1, 1)
    assert model.engine.calls is None


@pytest.mark.parametrize("override", [None, "0", "1"])
@pytest.mark.parametrize("edges", [0, 1])
def test_domain_counts_respect_owned_receivers(runtime, monkeypatch, override, edges):
    from turbomace import neighbors
    from turbomace.domain_decomposition.driver import DomainSystem

    class Atoms:
        positions = torch.zeros((1, 3), dtype=torch.float64)
        numbers = torch.ones(1, dtype=torch.int32)
        device = positions.device

        def __len__(self):
            return 1

    model, stream, _ = runtime
    model.r_max = 2.
    model.species_of = lambda numbers: numbers.astype(np.int32) - 1
    owned = []
    model.engine.set_owned_rows = lambda *args: owned.append(args)
    if override is None:
        monkeypatch.delenv("TM_DD_COUNTS", raising=False)
    else:
        monkeypatch.setenv("TM_DD_COUNTS", override)
    grid = SimpleNamespace(cell=np.eye(3) * 5, periodic_local=np.zeros(3, dtype=bool))
    dom = SimpleNamespace(atoms=Atoms(), tm=model, _hip=True, cpu=False, comm=SimpleNamespace(size=2),
                          grid=grid, skin=0.2, polar=None)
    cpu_search = neighbors.batched_neighbor_list

    def search(*args, cells, receiver_limit, compact, counts_only):
        assert receiver_limit == 1 and compact and counts_only == (override != "0")
        i, j, _, images = cpu_search(*args, compact=True, receiver_limit=1)
        if not len(i):
            return i, j, None, images.int()
        _, _, data, _ = _search(stream)
        cells.update(**data)
        cells["counts"] = torch.bincount(j.long(), minlength=2)
        pairs = None if counts_only else (i, j, images.int())
        _hip_counts.record(cells, stream, 2, len(i), receiver_limit, pairs)
        return (None,) * 4 if counts_only else (i, j, None, pairs[2])

    monkeypatch.setattr(neighbors, "batched_neighbor_list", search)
    ghost = torch.tensor([[1. if edges else 4., 0., 0.]], dtype=torch.float64)
    assert DomainSystem._prepare_local(dom, ghost, Atoms.numbers) == edges
    assert owned == [(1, 2)] and dom.atom_edges.tolist() == [edges]
    assert dom.counts_graph == bool(edges and override != "0")
    if edges:
        assert model.engine.calls[-3] == 1


@pytest.mark.hip
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("rows", [0, 8])
def test_regeneration_on_amd(precision, rows):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires ROCm PyTorch and an AMD device")
    from support.hip_drivers import CHECKPOINT
    from turbomace import load
    from turbomace.neighbors import batched_neighbor_list

    device = torch.device("cuda", torch.cuda.current_device())
    model = load(CHECKPOINT, device=f"hip:{device.index}", precision=precision)
    model.engine.tile_rows = rows
    model.engine.tile_geometry = int(bool(rows))
    model.engine.regen_edges = 1
    n = 53
    sy = torch.arange(n, dtype=torch.int32, device=device) % 2
    sp = torch.zeros_like(sy)
    pos = torch.as_tensor(np.random.default_rng(9).uniform(-6, 6, (n, 3)), device=device)
    cell = torch.tensor([[[5., 1., 0.], [.2, 5., .1], [0., 0., 6.]], [[4., 0., 0.], [0., 5., 1.], [0., 0., 7.]]],
                        device=device, dtype=torch.float64)
    pbc = torch.tensor([[1, 1, 1], [1, 1, 0]], device=device, dtype=torch.bool)
    motion = torch.linspace(-1., 1., 3 * n, device=device, dtype=torch.float64).reshape(n, 3)
    build_stream = torch.cuda.Stream(device=device)
    build_stream.wait_stream(torch.cuda.current_stream(device))
    refs = []
    for version, mode in enumerate(("stored", "attached", "counts")):
        records = {}
        with torch.cuda.stream(build_stream), torch.inference_mode():
            sender, recv, _, shifts = batched_neighbor_list(pos, cell, pbc, 4.9, sy.long(), 2, compact=True,
                                                           cells=records, counts_only=mode == "counts")
        if mode == "counts":
            assert sender is recv is shifts is None
            model.prepare_graph_counts(sp, sy, records, 2, version)
        else:
            model.prepare_graph(sp, sy, sender, recv, shifts, 2, version)
            if mode == "attached":
                model.set_cell_list(records)
        actual = []
        for delta in (0., 0.01, 0.):
            result = model.compute_torch(pos + delta * motion, sp, sy, None, None, None, 2, version,
                                         cells=cell * (1 + delta * 0.01), forces=True, virial=True, node_energy=True)
            actual.append([result[k].cpu().numpy().copy() for k in ("energy", "node_energy", "forces", "dE_dstrain")])
        for a, b in zip(actual[0], actual[-1]):
            np.testing.assert_array_equal(a, b)
        if not refs:
            refs = actual
        else:
            for expected, got in zip(refs, actual):
                for a, b in zip(expected, got):
                    tol = 2e-5 if precision == "fp32" else 1e-10
                    np.testing.assert_allclose(a, b, rtol=tol, atol=tol)
