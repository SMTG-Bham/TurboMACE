"""Geometry of domain bounds, shared by live grids and checkpoint redistribution."""

import itertools

import numpy as np
import pytest

from turbomace.domain_decomposition.grid import Grid, balanced_cuts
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


def test_balance_when_halos_fill_the_cell():
    import torch

    grid = Grid(np.eye(3) * 10, 2, 5., dims=(2, 1, 1))
    frac = torch.tensor([[0.1, 0.2, 0.3], [0.8, 0.2, 0.3]], dtype=torch.float64)
    # The unequal workloads would normally move the cut. Here only the middle cut fits the two halos.
    cuts = grid.balance(frac, torch.tensor([10., 1.]), bins=8)
    grid.set_cuts(cuts)
    np.testing.assert_array_equal(cuts[0], [0., 0.5, 1.])
    np.testing.assert_array_equal(grid.owner(frac), [0, 1])
    with pytest.raises(ValueError, match="do not fit"):
        balanced_cuts([10., 1.], 2, np.nextafter(0.5, 1.0))


def test_invalid_cut_updates_preserve_previous_partition():
    valid = [[0., 0.4, 1.], [0., 1.], [0., 1.]]
    grid = Grid(np.eye(3) * 10, 2, 1., dims=(2, 1, 1), cuts=valid)
    for invalid in (valid[:-1], valid + [[0., 1.]], [[0., np.nan, 1.], *valid[1:]]):
        with pytest.raises(ValueError, match="cuts"):
            grid.set_cuts(invalid)
        assert not grid.uniform
        for axis in range(3):
            np.testing.assert_array_equal(grid.cuts[axis], valid[axis])
        np.testing.assert_array_equal(grid.owner(np.array([[0.45, 0., 0.]])), [1])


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


@pytest.mark.parametrize("dims", [(1, 1, 1), (2, 1, 1)])
def test_collapsed_cell_is_rejected(dims):
    """``set_cell`` refuses a cell the neighbour search would reject (#493), also along an axis with one domain,
    where the halo test does not apply: ``MD(..., domains=)`` then ends as failed (``CellRejected``) instead of
    raising in the search. The grid keeps its last cell."""
    cell = np.eye(3) * 70.0
    grid = Grid(cell, int(np.prod(dims)), 6.5, dims=dims)
    grid.set_cell(cell * 0.9)  # a healthy NpT step
    for c, what in ((np.diag([70.0, 70.0, 1e-17]), "singular"), (np.diag([70.0, 70.0, 1e-6]), "collapsed"),
                    (np.full((3, 3), np.nan), "not finite"), (np.diag([70.0, 70.0, 0.0]), "singular")):
        with pytest.raises(ValueError, match=what):
            grid.set_cell(c)
        np.testing.assert_array_equal(grid.cell, cell * 0.9)
