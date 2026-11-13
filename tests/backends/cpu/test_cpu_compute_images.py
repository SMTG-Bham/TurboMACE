"""CPU ``compute(atoms)``: int32 indices and integer image indices from the neighbour list to the engine (#310).

``build_graph(..., images=True)`` keeps the native list's int32 arrays and hands the engine image indices with
the cells, so the engine forms each shift as ``n0 c0 + n1 c1 + n2 c2`` (float64) instead of Python forming
``S @ cell``. ``TM_NL_IMAGES=0`` selects the previous path for A/B.
"""

import numpy as np
import pytest
from ase.build import bulk

from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import _single_nl, build_graph


def _structures():
    big = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    big.rattle(0.05, seed=3)
    return sample_structures() + [big]


def _engine_shifts(img, cell):
    """The engine's shift formula, in float64, for one system."""
    return (img[:, 0:1].astype(np.float64) * cell[0] + img[:, 1:2].astype(np.float64) * cell[1]
            + img[:, 2:3].astype(np.float64) * cell[2])


@pytest.mark.parametrize("batch", [1, 3, 4])
def test_build_graph_images_matches_cartesian_graph(batch):
    atoms = _structures()[:batch] if batch < 4 else _structures()
    sp = lambda z: np.asarray(z, dtype=np.int32)  # noqa: E731
    g0, cells0, pbcs0 = build_graph(atoms, 4.0, sp)
    g1, cells1, pbcs1 = build_graph(atoms, 4.0, sp, images=True)
    assert g1.sender.dtype == g1.receiver.dtype == np.int32
    assert g1.shifts.dtype == np.int32 and g1.shifts.shape == (len(g1.sender), 3)
    assert g1.sender.flags.c_contiguous and g1.shifts.flags.c_contiguous
    for k in ("sender", "receiver", "species", "system", "positions"):
        np.testing.assert_array_equal(getattr(g0, k), getattr(g1, k), err_msg=k)
    assert g0.n_systems == g1.n_systems and g0.version == g1.version == -1
    for c0, c1, p0, p1 in zip(cells0, cells1, pbcs0, pbcs1):
        np.testing.assert_array_equal(c0, c1)
        np.testing.assert_array_equal(p0, p1)
    # the image indices are the integers behind the Cartesian shifts
    e0 = 0
    for at, cell in zip(atoms, cells1):
        i, j, S = _single_nl(at, 4.0, "native")
        e1 = e0 + len(i)
        np.testing.assert_array_equal(g1.shifts[e0:e1], S.astype(np.int32))
        np.testing.assert_allclose(_engine_shifts(g1.shifts[e0:e1], cell), g0.shifts[e0:e1], rtol=0,
                                   atol=4e-16 * max(1.0, np.abs(cell).max()) * max(1, np.abs(S).max()))
        e0 = e1
    assert e0 == len(g1.sender)


def test_single_nl_images_dtypes():
    at = _structures()[0]
    i, j, S = _single_nl(at, 4.0, "native", images=True)
    assert i.dtype == j.dtype == S.dtype == np.int32 and S.shape == (len(i), 3)
    i64, j64, S64 = _single_nl(at, 4.0, "native")
    assert i64.dtype == j64.dtype == np.int64 and S64.dtype == np.float64
    np.testing.assert_array_equal(i, i64)
    np.testing.assert_array_equal(S, S64)


def test_single_nl_images_vesin():
    pytest.importorskip("vesin")
    at = _structures()[0]
    i, j, S = _single_nl(at, 3.0, "vesin", images=True)
    assert i.dtype == j.dtype == S.dtype == np.int32
    i64, j64, S64 = _single_nl(at, 3.0, "vesin")
    np.testing.assert_array_equal(i, i64)
    np.testing.assert_array_equal(S, S64)
    g, cells, _ = build_graph([at], 3.0, lambda z: np.asarray(z, dtype=np.int32), backend="vesin", images=True)
    assert g.sender.dtype == g.receiver.dtype == g.shifts.dtype == np.int32


def test_compute_graph_images_need_cells(variant_cases):
    (prog, _), *_ = variant_cases("residual")
    tm = load(prog)
    g, cells, _ = build_graph(sample_structures()[:1], tm.r_max, tm.species_of, images=True)
    with pytest.raises(ValueError, match="cells"):
        tm.compute_graph(g)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("batched", [False, True])
def test_compute_images_vs_cartesian(variant_cases, monkeypatch, precision, batched):
    """Default path against ``TM_NL_IMAGES=0``: bit-identical, because the engine's ``n . cell`` equals ``S @ cell``
    bit for bit for these cells (see test_compute_images_bit_identical_shifts)."""
    (prog, _), *_ = variant_cases("residual")
    tm = load(prog, precision=precision)
    atoms = _structures() if batched else _structures()[0]
    monkeypatch.setenv("TM_NL_IMAGES", "0")
    ref = tm.compute(atoms, forces=True, stress=True, node_energy=True)
    monkeypatch.delenv("TM_NL_IMAGES")
    new = tm.compute(atoms, forces=True, stress=True, node_energy=True)
    for k in ("energy", "forces", "stress", "node_energy"):
        x, y = np.asarray(ref[k]), np.asarray(new[k])
        assert x.shape == y.shape
        assert np.array_equal(x, y), (k, float(np.abs(x - y).max()))  # bit-identical


def test_compute_images_bit_identical_shifts():
    """The engine forms ``n0 c0 + n1 c1 + n2 c2``; for the structures here that is bit for bit ``S @ cell``."""
    sp = lambda z: np.asarray(z, dtype=np.int32)  # noqa: E731
    atoms = _structures()
    g0, cells, _ = build_graph(atoms, 4.0, sp)
    g1, _, _ = build_graph(atoms, 4.0, sp, images=True)
    e0 = 0
    for at, cell in zip(atoms, cells):
        e1 = e0 + len(_single_nl(at, 4.0, "native")[0])
        np.testing.assert_array_equal(_engine_shifts(g1.shifts[e0:e1], cell), g0.shifts[e0:e1])
        e0 = e1
