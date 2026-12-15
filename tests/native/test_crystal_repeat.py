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
