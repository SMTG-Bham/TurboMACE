"""The engine calls behind stored message sums (turbomace.md._swap_sums, #1059): node inputs read from and outputs
written to chosen rows of the caller's arrays, nodes that only send, and radial functions read from another engine."""

import numpy as np
import pytest

from support.halo_helpers import _cell, _graphs

from turbomace import _isa
from turbomace.lowering import lower
from turbomace.program import Op, Program

PRECISIONS = [("fp64", np.float64), ("fp32", np.float32)]


def engine(program, precision, **kw):
    return lower(program, engine_cls=_isa.cpu.Engine if precision == "fp64" else _isa.cpu.EngineF32, **kw)


def run(eng, g, forces=False):
    n = g["N"]
    energy, node = np.zeros(1), np.zeros(n)
    eng.compute(g["pos"], g["species"], np.zeros(n, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1, -1,
                forces, False, energy, np.zeros((n, 3)) if forces else None, None, node)
    return node


@pytest.fixture
def scale(variant_cases):
    """A program that multiplies a node input of two blocks, 2x0e + 3x1o, by one weight per block."""
    program = variant_cases("one_layer")[0][0]
    energy = next(op for op in program.ops if op.op == "energy")
    irreps = [[2, 0, 1], [3, 1, -1]]
    tensors = dict(program.tensors, a=2.0 * np.eye(2), b=-0.5 * np.eye(3))
    return Program(program.meta, [
        Op("node_input", [], "x", {"irreps_out": irreps, "slot": "x"}, {}),
        Op("linear", ["x"], "y", {"irreps_in": irreps, "irreps_out": irreps, "paths": [[0, 0], [1, 1]]},
           {"w0": "a", "w1": "b"}),
        Op("energy", [], "E", {"scale": 1.0, "shift": 0.0, "n_scaled": 0}, energy.params)], tensors)


@pytest.mark.parametrize("precision,real", PRECISIONS)
def test_chosen_rows_of_inputs_and_outputs(scale, precision, real):
    """Rows are gathered from the caller's array, zeros where the index is negative, and outputs scattered to the rows
    asked for, with the nodes in any species order and the blocks of a row side by side."""
    eng, ids = engine(scale, precision)
    eng.add_output(ids["y"])
    rng = np.random.default_rng(0)
    n = 40
    g = dict(N=n, pos=rng.normal(size=(n, 3)), species=rng.integers(0, 3, n).astype(np.int32),
             sender=np.zeros(0, np.int32), receiver=np.zeros(0, np.int32), shifts=np.zeros((0, 3)))
    x = rng.normal(size=(55, 11)).astype(real)
    factor = np.array([2.0] * 2 + [-0.5] * 9, dtype=real)
    rows = rng.integers(-1, 55, n)
    expected = np.where(rows[:, None] >= 0, x[rows], 0) * factor
    eng.set_input_rows(ids["x"], x, rows)
    run(eng, g)
    y = np.empty((n, 11))
    eng.node_output(ids["y"], y)
    np.testing.assert_array_equal(y, expected)
    # outputs to chosen rows; the others are left alone
    out = np.full((70, 11), 7, dtype=real)
    to = np.where(rng.random(n) < 0.3, -1, rng.permutation(70)[:n])
    eng.node_output_rows(ids["y"], out, to)
    reference = np.full((70, 11), 7, dtype=real)
    reference[to[to >= 0]] = expected[to >= 0]
    np.testing.assert_array_equal(out, reference)
    # without rows, the whole input again
    eng.set_input_rows(ids["x"], None, None)
    eng.set_input(ids["x"], x[:n].astype(np.float64))
    run(eng, g)
    eng.node_output(ids["y"], y)
    np.testing.assert_array_equal(y, x[:n] * factor)

    wrong = np.float32 if real is np.float64 else np.float64
    for values, index in ((x.astype(wrong), rows), (x[:, :5], rows), (np.asfortranarray(x), rows),
                          (x, rows.astype(np.int32))):
        with pytest.raises(ValueError, match="set_input_rows"):
            eng.set_input_rows(ids["x"], values, index)
    with pytest.raises(IndexError, match="no row 55"):
        eng.set_input_rows(ids["x"], x, np.where(rows == rows.max(), 55, rows))
    with pytest.raises(ValueError, match="node_output_rows"):
        eng.node_output_rows(ids["y"], out[:, :4], to)
    with pytest.raises(IndexError, match="no row"):
        eng.node_output_rows(ids["y"], out[:3].copy(), to)
    with pytest.raises(ValueError, match="not an output"):
        eng.node_output_rows(ids["x"], out, to)
    eng.set_input_rows(ids["x"], x, rows[:-1])
    with pytest.raises(RuntimeError, match="one row index per node"):
        run(eng, g)


@pytest.mark.parametrize("precision,real", PRECISIONS)
def test_nodes_that_only_send(precision, real, variant_cases):
    """With the ghosts of an explicit-ghost graph declared as senders, the owned atoms of a one-layer model keep their
    site energies and the ghosts have none."""
    from turbomace import load

    program = variant_cases("one_layer")[0][0]
    model = load(program, precision=precision)
    periodic, domain = _graphs(_cell(), model.r_max, model.species_of)
    n = periodic["N"]
    reference = run(engine(program, precision)[0], periodic)
    eng, _ = engine(program, precision)
    everything = run(eng, domain)
    eng.set_owned_rows(n)
    owned = run(eng, domain)
    assert eng.owned_rows == n
    np.testing.assert_allclose(owned[:n], reference, rtol=0, atol=1e-11 if precision == "fp64" else 2e-5)
    np.testing.assert_allclose(owned[:n], everything[:n], rtol=0, atol=1e-11 if precision == "fp64" else 2e-5)
    assert np.any(everything[n:]) and not np.any(owned[n:])
    with pytest.raises(ValueError, match="energies only"):
        run(eng, domain, forces=True)
    eng.set_owned_rows(n - 1)  # an owned atom with neighbours
    with pytest.raises(RuntimeError, match="only sends"):
        run(eng, domain)
    eng.set_owned_rows(domain["N"] + 1)
    with pytest.raises(RuntimeError, match="more receivers than nodes"):
        run(eng, domain)
    eng.set_owned_rows(-1)
    np.testing.assert_array_equal(run(eng, domain), everything)


@pytest.mark.parametrize("precision,real", PRECISIONS)
@pytest.mark.parametrize("spline", [True, False])
def test_radial_functions_of_another_engine(precision, real, spline, variant_cases):
    """An engine that reads another's radial functions gives the bits it gives with its own and holds no tables; new
    elements extend the source's tables, whichever engine meets them first."""
    from turbomace import load

    program = variant_cases("agnesi_zbl")[0][0]
    model = load(program, precision=precision)
    cells = [_cell(seed) for seed in (3, 4)]
    cells[0].numbers[cells[0].numbers == 8] = 6  # H and C only
    graphs = [_graphs(at, model.r_max, model.species_of)[0] for at in cells]
    radial = [op.output for op in program.ops if op.op == "radial"]

    def pair():
        source, ids = engine(program, precision, spline=spline)
        reader, _ = engine(program, precision, spline=spline)
        for name in radial:
            reader.share_radial(ids[name], source, ids[name])
        return source, reader, ids

    own = [run(engine(program, precision, spline=spline)[0], g) for g in graphs]
    for order in ((0, 1), (1, 0)):
        source, reader, ids = pair()
        for k in order:
            np.testing.assert_array_equal(run(reader, graphs[k]), own[k])
            np.testing.assert_array_equal(run(source, graphs[k]), own[k])
            np.testing.assert_array_equal(run(reader, graphs[k]), own[k])
        assert reader._table_bytes() == [] and bool(source._table_bytes()) == spline
    # the source first sees fewer elements, then the reader more
    source, reader, ids = pair()
    np.testing.assert_array_equal(run(source, graphs[0]), own[0])
    np.testing.assert_array_equal(run(reader, graphs[1]), own[1])
    np.testing.assert_array_equal(run(source, graphs[0]), own[0])
    np.testing.assert_array_equal(run(source, graphs[1]), own[1])  # its other ops now prepare for these elements
    del source  # kept alive by the reader
    np.testing.assert_array_equal(run(reader, graphs[1]), own[1])
    conv = next(op.output for op in program.ops if op.op == "conv")
    other, _ = engine(program, precision)
    with pytest.raises(ValueError, match="not another engine's radial"):
        reader.share_radial(ids[radial[0]], other, ids[conv])
    with pytest.raises(ValueError, match="not another engine's radial"):
        other.share_radial(ids[radial[0]], other, ids[radial[0]])
    with pytest.raises(ValueError, match="is not a radial op"):
        reader.share_radial(ids[conv], other, ids[radial[0]])
