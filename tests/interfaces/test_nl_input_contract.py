"""Input contract of the Metal neighbour search (``metal_neighbor_list``, ``_metal_table``): shapes, cells, cutoff
and their error messages (the same as the CUDA search's)."""

import numpy as np
import pytest
import torch

from turbomace import _core
from turbomace import neighbors as nb

needs_metal = pytest.mark.skipif(not getattr(_core, "has_metal", False), reason="Metal backend required")


def _call(cell, pbc, cutoff=3.0, n=2, system=None):
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=torch.float64)[:n]
    system = torch.zeros(n, dtype=torch.int64) if system is None else system
    return nb.metal_neighbor_list(pos, cell, pbc, cutoff, system)


@needs_metal
@pytest.mark.parametrize("cell, pbc, exc, msg", [
    (np.eye(2), [True] * 3, ValueError, r"cell must have shape \(3, 3\) or \(n_systems, 3, 3\)"),
    (np.eye(3) * 6, [True, True], ValueError, r"pbc must have shape \(3,\) or \(n_systems, 3\)"),
    (np.zeros((0, 3, 3)), np.zeros((0, 3), dtype=bool), ValueError, r"system_idx must be in \[0, number of cells\)"),
    (np.full((3, 3), np.nan), [True] * 3, RuntimeError, "cell must contain only finite values"),
    (np.diag([6.0, 6.0, 0.0]), [True] * 3, RuntimeError, "singular cell"),
    (np.diag([1e300, 1e300, 1e300]), [True] * 3, RuntimeError, "nonfinite cell determinant"),
    (np.diag([1e-200, 1e-200, 1e-200]), [True] * 3, RuntimeError, "singular cell"),
])
def test_bad_cells_are_rejected_with_the_same_messages(cell, pbc, exc, msg):
    with pytest.raises(exc, match=msg):
        _call(cell, pbc)


@needs_metal
@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("nan"), float("inf"), 1e200, 1e-200])
def test_bad_cutoff_is_rejected(cutoff):
    with pytest.raises(RuntimeError, match="cutoff and its square must be finite and positive"):
        _call(np.eye(3) * 6, [True] * 3, cutoff=cutoff)


@needs_metal
def test_singular_cell_without_periodic_axes_takes_the_identity_frame():
    m, s, sh = _call(torch.zeros(3, 3, dtype=torch.float32), torch.tensor([False] * 3))
    assert m.shape == (2, 2) and not sh.any() and not s.any()

