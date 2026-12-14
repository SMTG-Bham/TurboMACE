"""Shared spline tables (Engine.adopt_tables; the LAMMPS plugin's one copy per NUMA node): an engine that reads
another engine's table rows in place of its own gives bit-identical results, refuses rows that differ from its own,
and builds privately again when a new element needs new tables.
"""
import numpy as np
import pytest
from ase import Atoms

from support.model_cases import VARIANTS
from turbomace import load
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model

POS = np.array([[0.0, 0, 0], [1.1, 0.2, 0.1], [0.3, 1.2, 0.1], [1.4, 1.5, 0.3], [2.6, 0.1, 1.0], [0.2, 2.5, 1.9]])


def atoms(zs, shift=0.0):
    return Atoms(numbers=(list(zs) * 3)[:6], positions=POS * 1.1 + shift, cell=[4.2, 4.4, 4.6], pbc=True)


def bits(tm, at):
    r = tm.compute(at, forces=True, stress=True)
    return [np.asarray(r[k], dtype=np.float64).tobytes() for k in ("energy", "forces", "stress")]


@pytest.fixture(scope="module")
def prog():
    kw = dict(VARIANTS["agnesi_zbl"])
    kw["zs"] = (1, 6, 7, 8)
    return export_model(make_model(**kw))


@pytest.mark.parametrize("precision,ilv", [("fp64", "1"), ("fp32", "1"), ("fp32", "0")])
def test_adopted_tables_bit_identical(prog, precision, ilv, monkeypatch):
    monkeypatch.setenv("TM_SPLINE_ILV", ilv)
    a = load(prog, radial="spline", precision=precision)
    b = load(prog, radial="spline", precision=precision)
    at = atoms((1, 6, 8))
    ref = bits(b, at)
    bits(a, at)  # builds a's tables
    sizes = b.engine._table_bytes()
    assert sizes and sizes == a.engine._table_bytes()
    assert b.engine._adopt_tables_of(a.engine) == len(sizes)
    assert bits(b, at) == ref
    moved = atoms((1, 6, 8), shift=0.07)
    assert bits(b, moved) == bits(load(prog, radial="spline", precision=precision), moved)
    # a new element: b copies the rows back and builds privately, as a fresh engine does
    at2 = atoms((1, 6, 7, 8))
    assert bits(b, at2) == bits(load(prog, radial="spline", precision=precision), at2)
    assert a.engine._table_bytes() == sizes  # a's own rows are untouched


def test_different_rows_refused(prog):
    a = load(prog, radial="spline", precision="fp64")
    b = load(prog, radial="spline", precision="fp64")
    bits(a, atoms((1, 6)))
    ref = bits(b, atoms((1, 6, 8)))  # another element set: other tables
    assert b.engine._adopt_tables_of(a.engine) == 0
    assert bits(b, atoms((1, 6, 8))) == ref
