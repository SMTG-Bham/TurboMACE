import numpy as np
import pytest
from ase.build import bulk

from helpers import sample_structures
from turbomace.neighbors import _single_nl


def _pairs(at, backend, rc):
    i, j, S = _single_nl(at, rc, backend)
    vec = at.positions[j] - at.positions[i] + S @ at.cell.array
    return sorted(zip(i.tolist(), j.tolist(), np.round(vec, 8).tolist()))


@pytest.mark.parametrize("k", range(3))
def test_native_matches_vesin(k):
    at = sample_structures()[k]
    at.positions += 3.1  # unwrapped positions
    assert _pairs(at, "native", 3.0) == _pairs(at, "vesin", 3.0)


def test_native_large_cell():
    at = bulk("Cu", "fcc", a=3.6) * (6, 6, 6)
    at.rattle(0.05, seed=0)
    assert _pairs(at, "native", 5.0) == _pairs(at, "vesin", 5.0)
