"""The CPU fp64 distance mask never changes interpolation of a covered segment."""

import numpy as np
import pytest
from ase import Atoms

from turbomace import Graph, load, next_graph_version
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model


@pytest.fixture(autouse=True)
def cubic_tables(monkeypatch):
    """The full grids to compare with are cubic too."""
    monkeypatch.setenv("TM_BSPLINE", "0")


@pytest.fixture(scope="module")
def program():
    # O-Zr and O-Hf have identical transforms. Si extends the set of tables.
    return export_model(make_model(seed=21, zs=(8, 14, 40, 72), distance_transform="Agnesi",
                                   r_max=6., pair_repulsion=True))


def _models(program, monkeypatch, **options):
    monkeypatch.setenv("TM_DEBUG", "1")
    monkeypatch.setenv("TM_TABLE_REACH", "0")
    full = load(program, device="cpu", **options)
    monkeypatch.setenv("TM_TABLE_REACH", "1")
    partial = load(program, device="cpu", **options)
    return full, partial


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def _dimers(model, pairs, distances):
    pos = np.zeros((2 * len(pairs), 3))
    pos[1::2, 0] = distances
    pos[:, 1] = np.repeat(10. * np.arange(len(pairs)), 2)
    sender = np.arange(len(pos), dtype=np.int32)
    return Graph(pos, model.species_of(np.ravel(pairs)), np.zeros(len(pos), dtype=np.int32),
                 sender, sender ^ 1, np.zeros_like(pos), 1, next_graph_version())


@pytest.mark.parametrize("segments", [32, 128])
def test_coverage_growth_same_version(program, monkeypatch, capfd, segments):
    monkeypatch.setenv("TM_PAIR_SEGS", str(segments))
    full, partial = _models(program, monkeypatch)
    g = _dimers(partial, [(8, 40), (8, 72)], [2.1, 4.2])
    _same(full.compute_graph(g), partial.compute_graph(g))
    assert "reachable segments" in capfd.readouterr().err
    sizes = lambda m: sum(m.engine._table_bytes())
    original = sizes(partial)
    assert 0 < original < sizes(full)
    # The lookup itself rejects an uncovered segment, even for a diagnostic
    # which does not go through the compute entry point.
    rid = partial.value_ids["R"]
    s, t = partial.species_of([8, 40]).tolist()
    with pytest.raises(RuntimeError, match="uncovered distance"):
        partial.engine.debug_radial(rid, [.45], s, t, True)
    partial.engine.debug_radial(rid, [4.2], s, t, True)  # shared with O-Hf
    g.positions[1, 0] = .45
    _same(full.compute_graph(g, forces=False, virial=False), partial.compute_graph(g, forces=False, virial=False))
    assert "uncovered distance" in capfd.readouterr().err
    assert sizes(partial) > original
    _same(full.compute_graph(g, node_energy=True), partial.compute_graph(g, node_energy=True))
    # Materialised Cartesian shifts change, but the topology version does not.
    g.shifts[:2, 0] = (2.65, -2.65)
    _same(full.compute_graph(g), partial.compute_graph(g))
    assert "uncovered distance" in capfd.readouterr().err
    g.shifts[:2] = 0
    g.positions[1, 0] = 2.1
    _same(full.compute_graph(g), partial.compute_graph(g))
    assert "uncovered distance" not in capfd.readouterr().err


def test_growth_with_new_species_cell_and_wrapping(program, monkeypatch):
    full, partial = _models(program, monkeypatch)
    a = Atoms(numbers=[8, 40, 8, 72], positions=[[0., 0., 0.], [1.8, 0., 0.], [0., 2., 0.], [0., 0., 2.2]],
              cell=[7., 7., 7.], pbc=True)

    def call(model):
        return model.compute(a, skin=.30, node_energy=True, stress=True)

    for scale in (1., .995, .90, .70):
        a.set_cell(a.cell * scale, scale_atoms=True)
        _same(call(full), call(partial))
    a.positions[0] += a.cell[0]
    _same(call(full), call(partial))
    a.numbers[1] = 14
    _same(call(full), call(partial))


def test_dense_coverage_uses_full_grid(program, monkeypatch, capfd):
    full, partial = _models(program, monkeypatch)
    pairs = [(8, 8), (8, 40), (40, 40)]
    g = _dimers(partial, pairs * 20, np.repeat(np.linspace(.45, 5.95, 20), 3))
    _same(full.compute_graph(g), partial.compute_graph(g))
    assert "reachable segments" not in capfd.readouterr().err
    assert full.engine._table_bytes() == partial.engine._table_bytes()


@pytest.mark.parametrize("precision,pack", [("fp64", "0"), ("fp32", "1")])
def test_other_storage_uses_full_grid(program, monkeypatch, capfd, precision, pack):
    monkeypatch.setenv("TM_SPLINE_PACK", pack)
    full, partial = _models(program, monkeypatch, precision=precision)
    g = _dimers(partial, [(8, 40), (8, 72)], [2.1, 4.2])
    _same(full.compute_graph(g), partial.compute_graph(g))
    assert "reachable segments" not in capfd.readouterr().err
    assert full.engine._table_bytes() == partial.engine._table_bytes()


def test_budget_miss_returns_to_exact(program, monkeypatch):
    _, partial = _models(program, monkeypatch)
    g = _dimers(partial, [(8, 40), (8, 72)], [2.1, 4.2])
    partial.compute_graph(g)
    # The budget check uses four doubles per column, even for packed tables.
    # The compact first table fits, but visits to many radii cannot all fit.
    budget = 2 * sum(partial.engine._table_bytes())
    monkeypatch.setenv("TM_XTABLE", "0")
    m = load(program, spline_mem_budget=budget)
    m.compute_graph(g)
    assert m.engine._table_bytes()
    exact = load(program, radial="exact")
    for r in (.45, .9, 1.35, 3.2, 5.5):
        g.positions[1, 0] = r
        result = m.compute_graph(g)
        if not m.engine._table_bytes():
            _same(result, exact.compute_graph(g))
            break
    else:
        pytest.fail("the expanded table did not exceed the budget")



def test_shared_rows_are_private_after_growth(program, monkeypatch):
    full, owner = _models(program, monkeypatch)
    shared = load(program)
    g = _dimers(owner, [(8, 40), (8, 72)], [2.1, 4.2])
    before = owner.compute_graph(g)
    _same(before, shared.compute_graph(g))
    sizes = owner.engine._table_bytes()
    assert sizes and shared.engine._adopt_tables_of(owner.engine) == len(sizes)
    g.positions[1, 0] = .45
    _same(shared.compute_graph(g), full.compute_graph(g))
    assert owner.engine._table_bytes() == sizes
    assert sum(shared.engine._table_bytes()) > sum(sizes)
    g.positions[1, 0] = 2.1
    _same(before, owner.compute_graph(g))


def test_partial_becomes_full_on_high_coverage(program, monkeypatch, capfd):
    full, partial = _models(program, monkeypatch)
    pairs = [(8, 8), (8, 40), (40, 40)]
    sparse = _dimers(partial, pairs, [2.1, 4.2, 3.5])
    _same(full.compute_graph(sparse), partial.compute_graph(sparse))
    assert "reachable segments" in capfd.readouterr().err
    dense = _dimers(partial, pairs * 20, np.repeat(np.linspace(.45, 5.95, 20), 3))
    _same(full.compute_graph(dense), partial.compute_graph(dense))
    err = capfd.readouterr().err
    assert "uncovered distance" in err and "reachable segments" not in err
    assert full.engine._table_bytes() == partial.engine._table_bytes()


def test_integer_images_change_at_fixed_version(program, monkeypatch, capfd):
    full, partial = _models(program, monkeypatch)
    g = _dimers(partial, [(8, 40), (8, 72)], [2.1, 4.2])
    g.shifts = np.zeros(g.shifts.shape, dtype=np.int32)
    g.shifts[:2, 0] = (-1, 1)
    for side in (7., 4., 2.55):
        cells = np.diag([side, 8., 9.])[None]
        _same(full.compute_graph(g, cells=cells), partial.compute_graph(g, cells=cells))
        text = capfd.readouterr().err
        if side != 7.:
            assert "uncovered distance" in text
