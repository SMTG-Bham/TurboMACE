"""Geometry of domain bounds, shared by live grids and checkpoint redistribution."""

import itertools

import numpy as np
import pytest

from turbomace.domain_decomposition.grid import Grid
from turbomace.domain_decomposition.system import _bounds


@pytest.mark.parametrize("cuts", [None, [[0, 0.3, 1], [0, 1], [0, 0.2, 0.6, 1]]])
def test_grid_and_checkpoint_bounds(cuts):
    dims = (2, 1, 3)
    grid = Grid(np.eye(3) * 100, 6, 1.0, dims=dims, cuts=cuts)
    planes = cuts if cuts is not None else [np.linspace(0, 1, n + 1) for n in dims]
    volume = 0.0
    for rank, coords in enumerate(itertools.product(*(range(n) for n in dims))):
        expected_lo = [planes[a][i] for a, i in enumerate(coords)]
        expected_hi = [planes[a][i + 1] for a, i in enumerate(coords)]
        for lo, hi in (grid.bounds(rank), _bounds(dims, rank, cuts)):
            assert lo.dtype == hi.dtype == np.float64
            np.testing.assert_array_equal(lo, expected_lo)
            np.testing.assert_array_equal(hi, expected_hi)
        volume += np.prod(hi - lo)
    assert volume == pytest.approx(1.0)


@pytest.mark.parametrize("dims", [(1, 1, 1), (1, 1, 2)])
def test_neighbour_images_are_rows_of_three(dims):
    """One domain has no directions; its image array must still be (0, 3) so ``image @ cell`` works (#120)."""
    cell = np.eye(3) * 70.0
    grid = Grid(cell, int(np.prod(dims)), 6.5, dims=dims)
    for rank in range(grid.P):
        send, recv, image = grid.neighbours(rank)
        assert image.shape == (len(grid.directions), 3) == (len(send), 3)
        assert len(recv) == len(send)
        assert (image.astype(np.float64) @ cell).shape == (len(send), 3)
    if grid.P == 1:
        assert image.shape == (0, 3)
