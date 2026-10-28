"""Item 5: invalid inputs raise, and a valid call afterwards gives exactly the previous result."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import turbomace._core as core
from turbomace.neighbors import _single_nl


def _good():
    a = bulk("C", "diamond", a=3.57, cubic=True)
    a.set_atomic_numbers([6, 8, 6, 8, 6, 8, 6, 8])
    a.rattle(0.05, seed=1)
    return a


def _coincident():
    a = _good()
    a.positions[1] = a.positions[0]
    return a


def _coincident_image():
    a = _good()
    a.positions[1] = a.positions[0] + a.cell[0]
    return a


def _nan_pos():
    a = _good()
    a.positions[2, 1] = np.nan
    return a


def _inf_pos():
    a = _good()
    a.positions[0, 0] = np.inf
    return a


def _nan_cell():
    a = _good()
    c = a.cell.array.copy()
    c[1, 1] = np.nan
    a.set_cell(c, scale_atoms=False)
    return a


def _singular_cell():
    a = _good()
    c = a.cell.array.copy()
    c[2] = c[0]
    a.set_cell(c, scale_atoms=False)
    return a


def _unknown_element():
    a = _good()
    a.set_atomic_numbers([6, 8, 6, 8, 6, 8, 6, 92])
    return a


BAD = {"coincident atoms": _coincident, "coincident image": _coincident_image,
       "nan position": _nan_pos, "inf position": _inf_pos, "nan cell": _nan_cell,
       "singular periodic cell": _singular_cell, "element not in model": _unknown_element}


@pytest.mark.parametrize("name", BAD)
@pytest.mark.parametrize("mode", ["exact", "spline"])
def test_bad_structure_raises_and_state_survives(name, mode, exact, spline, qual):
    tm = exact if mode == "exact" else spline
    before = tm.compute(_good())
    with pytest.raises((RuntimeError, ValueError)):
        tm.compute(BAD[name]())
    after = tm.compute(_good())
    for k in ("energy", "forces", "stress"):
        assert np.array_equal(before[k], after[k]), (name, mode, k)
    qual.note("5 rejection", f"{name} {mode}: raised, next call identical", 0.0)


@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_cutoff_raises(cutoff, qual):
    with pytest.raises((RuntimeError, ValueError)):
        _single_nl(_good(), cutoff, "native")
    qual.note("5 rejection", f"cutoff {cutoff}: raised", 0.0)


def test_batch_with_one_bad_member_raises_without_partial_results(exact, qual):
    before = exact.compute([_good(), _good()])
    with pytest.raises((RuntimeError, ValueError)):
        exact.compute([_good(), _coincident()])
    after = exact.compute([_good(), _good()])
    assert np.array_equal(before["energy"], after["energy"])
    assert np.array_equal(before["forces"], after["forces"])
    qual.note("5 rejection", "batch with a bad member: raised, next call identical", 0.0)
