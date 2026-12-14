"""Repeated ``compute_graph`` calls on one topology (#761): :meth:`TurboMACE.device_graph` and the device index cache
(:class:`turbomace._cuda_io.GraphIndexCache`) give the bits of a fresh call, and the cache is keyed so that a new
version, size or a negative version never reuses another graph's arrays. The CUDA paths are in
``tests/backends/cuda/test_cuda_compute_graph_reuse.py``."""

import numpy as np
import pytest
from ase.build import bulk

from turbomace import load, next_graph_version
from turbomace._cuda_io import GraphIndexCache
from turbomace.neighbors import build_graph


@pytest.fixture(scope="module")
def model():
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(seed=3)))


def _atoms(rep=(2, 2, 2), seed=1):
    rng = np.random.default_rng(seed)
    a = bulk("C", "diamond", a=3.57, cubic=True) * rep
    a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
    a.rattle(0.1, seed=seed)
    return a


def _same(x, y):
    assert x.keys() == y.keys()
    for k in x:
        np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


def test_index_cache_keys():
    c = GraphIndexCache()
    assert c.make_key(-1, 8, 40, 1) is None
    k = c.make_key(7, 8, 40, 1)
    assert k == (7, 8, 40, 1)
    assert c.get(k) is None
    c.put(k, ["sp", "sy", "sn", "rc"])
    assert c.get(k) == ("sp", "sy", "sn", "rc")
    assert c.get(c.make_key(7, 8, 40, 1)) is not None  # the same key again
    for other in ((8, 8, 40, 1), (7, 9, 40, 1), (7, 8, 41, 1), (7, 8, 40, 2)):  # version, atoms, edges, systems
        c.put(k, [1, 2, 3, 4])
        assert c.get(c.make_key(*other)) is None
        assert c.key is None and c.arrays is None  # a miss drops the entry
    c.put(k, [1, 2, 3, 4])
    assert c.get(None) is None and c.key is None  # a negative version drops it too
    c.put(k, [1, 2, 3, 4])
    c.put(None, [1, 2, 3, 4])
    assert c.key is None
    c.put(k, [1, 2, 3, 4])
    c.clear()
    assert c.get(k) is None


def test_device_graph_copies_and_versions(model):
    g, cells, pbc = build_graph([_atoms()], model.r_max, model.species_of)
    assert g.version == -1
    dg = model.device_graph(g)
    assert dg.version >= 0 and dg.n_systems == g.n_systems
    for k in ("positions", "species", "system", "sender", "receiver", "shifts"):
        a, b = getattr(g, k), getattr(dg, k)
        np.testing.assert_array_equal(np.asarray(a).reshape(np.shape(b)), b, err_msg=k)
        assert not np.shares_memory(a, b) and b.flags.c_contiguous, k
    assert dg.positions.dtype == dg.shifts.dtype == np.float64
    assert all(getattr(dg, k).dtype == np.int32 for k in ("species", "system", "sender", "receiver"))
    assert model.device_graph(g).version != dg.version  # a fresh version for every copy of a version -1 graph
    v = next_graph_version()
    g.version = v
    assert model.device_graph(g).version == v  # a version given is kept
    gi, _, _ = build_graph([_atoms()], model.r_max, model.species_of, images=True)
    di = model.device_graph(gi)
    assert di.shifts.dtype == np.int32  # integer image indices stay integers on the CPU engine
    _same(model.compute_graph(di, cells=np.asarray(cells)), model.compute_graph(gi, cells=np.asarray(cells)))


def test_device_graph_gives_the_bits_of_fresh_calls(model):
    a = _atoms()
    g, cells, pbc = build_graph([a], model.r_max, model.species_of)
    dg = model.device_graph(g)
    rng = np.random.default_rng(3)
    base = g.positions.copy()
    for step in range(4):
        pos = base + rng.uniform(-0.01, 0.01, size=base.shape)
        g.positions = pos
        dg.positions = pos.copy()
        _same(model.compute_graph(dg), model.compute_graph(g))
    want = model.compute_graph(dg)
    g.positions[:] = 0.0  # the copy does not share the caller's arrays
    g.sender[:] = 0
    g.shifts[:] = 0.0
    _same(model.compute_graph(dg), want)


def test_cuda_dispatch(model, monkeypatch):
    """A CUDA model sends compute_graph and device_graph to their CUDA helpers (run on a GPU by the cuda tests)."""
    g, _, _ = build_graph([_atoms()], model.r_max, model.species_of)
    seen = []
    monkeypatch.setattr(model, "is_cuda", True)
    monkeypatch.setattr(model, "_compute_graph_cuda", lambda *args: seen.append(args) or {"energy": 0})
    monkeypatch.setattr(model, "_device_graph_cuda", lambda fields, dtypes: seen.append(dtypes) or list(fields))
    assert model.compute_graph(g, node_energy=True) == {"energy": 0}
    assert seen[0][0] is g and seen[0][3] is True  # (g, forces, virial, node_energy, ...)
    dg = model.device_graph(g)
    assert seen[1] == (np.float64, np.int32, np.int32, np.int32, np.int32, np.float64)
    assert dg.sender is g.sender and dg.version >= 0
