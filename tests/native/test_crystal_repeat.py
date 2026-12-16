"""Recognition is independent of CUDA. Verify exact rejection on the host."""

import numpy as np
import pytest
from ase.build import bulk

from turbomace._crystal import _motif


@pytest.mark.parametrize("kind", ["repeat", "scale", "matrix"])
def test_exact_crystal_recognition(kind):
    original = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    r, b, reference = _motif(original, None)
    assert (r, b) == (8, 8)
    a = original.copy()
    matrix = np.eye(3) + np.random.default_rng(42).uniform(-.006, .006, (3, 3))
    if kind == "scale":
        a.set_cell(original.cell.array @ matrix, scale_atoms=True)
    elif kind == "matrix":
        a.positions[:] = original.positions @ matrix
        a.set_cell(original.cell.array @ matrix)
    assert _motif(a, reference)[:2] == (8, 8)
    for i in [0, 100, len(a) - 1]:
        changed = a.copy()
        changed.positions[i, 0] = np.nextafter(changed.positions[i, 0], np.inf)
        assert _motif(changed, reference) is None
    changed = a.copy()
    changed.numbers[-1] = 6
    assert _motif(changed, reference) is None
    a.pbc[0] = False
    assert _motif(a, reference) is None


def test_defect_and_internal_basis_motion():
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    unit.rattle(.02, seed=0)
    ref = unit * 8
    assert _motif(ref, None)[:2] == (8, 8)
    del ref[-1]
    assert _motif(ref, None) is None


@pytest.mark.parametrize("kind", ["slab", "vacancy", "partial"])
def test_complete_ase_subperiods(kind):
    unit = bulk("Si", "diamond", a=5.43, cubic=True)
    if kind == "slab":
        unit *= (1, 1, 3)
        unit.center(vacuum=4.5, axis=2)
        unit.pbc[2] = False
        repeats = (16, 16, 1)
    elif kind == "vacancy":
        unit *= (2, 2, 2)
        del unit[15]
        repeats = (5, 6, 7)
    else:
        unit *= (2, 2, 1)
        unit.numbers[[1, 4, 13, 21]] = 6
        unit.rattle(.01, seed=3)
        repeats = (8, 6, 6)
    a = unit * repeats
    r, b, reference = _motif(a, None)
    assert (r, b) == (repeats, len(unit))
    changed = a.copy()
    changed.set_cell(a.cell.array @ np.array([[.999, .005, 0.], [0., 1., 0.], [0., .002, 1.]]),
                     scale_atoms=True)
    assert _motif(changed, reference)[:2] == (r, b)
    for index in [0, len(a) // 2, len(a) - 1]:
        changed = a.copy()
        changed.positions[index, 0] = np.nextafter(changed.positions[index, 0], np.inf)
        assert _motif(changed, reference) is None
    a.numbers[-1] = 6
    assert _motif(a, reference) is None
