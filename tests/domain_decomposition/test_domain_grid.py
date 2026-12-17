"""Geometry of domain bounds, shared by live grids and checkpoint redistribution."""

import itertools

import numpy as np
import pytest

from turbomace.domain_decomposition.grid import Grid, balanced_cuts, choose_grid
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
    """One domain has no directions; its image array must still be (0, 3) so ``image @ cell`` works."""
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
    """``set_cell`` refuses a cell the neighbour search would reject, also along an axis with one domain,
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


def _ghosts_per_atom(lengths, dims, halo):
    """Ghost volume over owned volume of one domain, from the shell on the split axes only."""
    d = np.asarray(lengths, dtype=np.float64) / np.array(dims)
    split = np.array(dims) > 1
    return float(np.prod(np.where(split, d + 2 * halo, d)) / np.prod(d)) - 1.0


def _factorisations(P):
    return [(a, b, P // (a * b)) for a in range(1, P + 1) if P % a == 0
            for b in range(1, P // a + 1) if (P // a) % b == 0]


@pytest.mark.parametrize("P, length", [(12, 41 * 3.905), (18, 41 * 3.905), (12, 134 * 3.905), (18, 153 * 3.905),
                                       (24, 41 * 3.905), (30, 41 * 3.905), (8, 60.0), (6, 30.0)])
def test_choose_grid_takes_the_fewest_ghosts(P, length):
    # an axis with one domain has no ghosts, so 1x3x4 (64.7% ghosts at 160 A, 6.5 A halo) beats 2x2x3 (68.0%),
    # which the old surface-of-one-domain cost preferred
    lengths, halo = [length] * 3, 6.5
    dims = choose_grid(P, lengths, halo)
    assert int(np.prod(dims)) == P
    best = min(_ghosts_per_atom(lengths, g, halo) for g in _factorisations(P)
               if all(n == 1 or length / n >= halo for n in g))
    assert _ghosts_per_atom(lengths, dims, halo) == pytest.approx(best, rel=1e-12)


def test_choose_grid_on_sulis_cubes():
    # the grids that are fastest at 12 GPUs on cubic systems, and choose_grid's 18-GPU choice
    assert choose_grid(12, [41 * 3.905] * 3, 6.5) == (1, 3, 4)
    assert choose_grid(12, [134 * 3.905] * 3, 6.5) == (1, 3, 4)
    assert choose_grid(18, [153 * 3.905] * 3, 6.5) == (2, 3, 3)
    assert Grid(np.eye(3) * 41 * 3.905, 12, 6.5).dims == (1, 3, 4)


def test_choose_grid_skips_grids_thinner_than_the_halo():
    # 8 ranks in a 10 x 10 x 100 A cell: only the long axis can be split into domains 6.5 A thick
    assert choose_grid(8, [10.0, 10.0, 100.0], 6.5) == (1, 1, 8)
    Grid(np.diag([10.0, 10.0, 100.0]), 8, 6.5)  # and the grid builds


def test_choose_grid_without_halo_counts_only_split_faces():
    # first order in the halo: exchanged face area over volume; the long axis is split, the short ones are not
    assert choose_grid(4, [10.0, 10.0, 100.0]) == (1, 1, 4)
    assert choose_grid(1, [10.0, 10.0, 10.0]) == (1, 1, 1)


_SHEARED = np.array([[30.0, 0.0, 0.0], [8.0, 28.0, 0.0], [-5.0, 6.0, 26.0]])


def _distance_to_box(r, cell, lo, hi):
    """Exact distance from Cartesian points ``r`` (N, 3) to the parallelepiped ``{g @ cell : lo <= g <= hi}``: the
    nearest point has each fractional coordinate at a bound or free (least squares over the free ones); every
    candidate that stays inside the box is a point of it, and the minimiser is one of them."""
    best = np.full(len(r), np.inf)
    for fix in itertools.product((None, 0, 1), repeat=3):
        free = [a for a in range(3) if fix[a] is None]
        g_fix = np.array([0.0 if fix[a] is None else (lo[a], hi[a])[fix[a]] for a in range(3)])
        rhs = r - g_fix @ cell
        g = np.tile(g_fix, (len(r), 1))
        if free:
            sol = np.linalg.lstsq(cell[free].T, rhs.T, rcond=None)[0].T  # (N, len(free))
            g[:, free] = sol
        ok = np.all((g >= lo - 1e-12) & (g <= hi + 1e-12), axis=1)
        d = np.linalg.norm(g @ cell - r, axis=1)
        best = np.where(ok, np.minimum(best, d), best)
    return best


@pytest.mark.parametrize("dims,cuts", [((2, 3, 2), [[0, 0.45, 1], [0, 0.3, 0.62, 1], [0, 0.55, 1]]),
                                       ((3, 1, 2), None)])
def test_send_mask_covers_every_atom_within_the_cutoff_of_a_neighbour(dims, cuts):
    """For a sheared cell, uneven cuts and the edge and corner directions: an owned atom within one cutoff of the
    neighbouring domain (exact distance to that parallelepiped, its periodic image included) is sent there, and the
    mask is exactly the atoms within one cutoff of the faces shared with that neighbour (Cartesian plane
    distances)."""
    import torch

    cutoff = 3.0
    grid = Grid(_SHEARED, int(np.prod(dims)), cutoff, dims=dims, cuts=cuts)
    assert len(grid.directions) == (26 if min(dims) > 1 else 8)
    rng = np.random.default_rng(5)
    normals = np.array([np.cross(_SHEARED[(a + 1) % 3], _SHEARED[(a + 2) % 3]) for a in range(3)])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    sent_corner = 0
    for rank in range(grid.P):
        lo, hi = grid.bounds(rank)
        frac = lo + rng.uniform(size=(600, 3)) * (hi - lo)
        r = frac @ _SHEARED
        masks = grid.send_mask(rank, torch.as_tensor(frac))
        assert len(masks) == len(grid.directions)
        c = grid.coords(rank)
        # distances to the planes of the domain's lower and upper faces (face a passes through lo[a] * cell[a])
        height = np.einsum("ak,ak->a", _SHEARED, normals)
        to_lo = np.abs(r @ normals.T - lo * height)
        to_hi = np.abs(r @ normals.T - hi * height)
        for d, m in zip(grid.directions, masks):
            m = m.numpy()
            to = c + d
            nlo, nhi = grid.bounds(grid.rank_of(to))
            shift = np.floor_divide(to, grid.dims)
            near = _distance_to_box(r, _SHEARED, nlo + shift, nhi + shift) < cutoff
            assert not np.any(near & ~m), (rank, d)
            planes = np.ones(len(r), dtype=bool)
            for a in range(3):
                if d[a] < 0:
                    planes &= to_lo[:, a] < cutoff
                elif d[a] > 0:
                    planes &= to_hi[:, a] < cutoff
            assert np.array_equal(m, planes), (rank, d)
            if np.count_nonzero(d) == 3:
                sent_corner += int(near.sum())
    assert sent_corner > 0 or min(dims) == 1


def test_owner_agrees_with_bounds_for_numpy_and_torch():
    import torch

    rng = np.random.default_rng(2)
    frac = rng.uniform(size=(500, 3))
    for cuts in (None, [[0, 0.3, 1], [0, 1], [0, 0.2, 0.6, 1]]):
        grid = Grid(np.eye(3) * 100, 6, 1.0, dims=(2, 1, 3), cuts=cuts)
        want = np.full(len(frac), -1)
        for rank in range(grid.P):
            lo, hi = grid.bounds(rank)
            want[np.all((frac >= lo) & (frac < hi), axis=1)] = rank
        assert (want >= 0).all()
        assert np.array_equal(grid.owner(frac), want)
        assert np.array_equal(grid.owner(torch.as_tensor(frac)).numpy(), want)


def test_balanced_cuts_split_the_work_evenly():
    rng = np.random.default_rng(0)
    hist = rng.uniform(size=64) * np.linspace(0.1, 3.0, 64)  # more work towards the top of the axis
    cuts = balanced_cuts(hist, 4, 0.05)
    assert cuts[0] == 0.0 and cuts[-1] == 1.0 and np.all(np.diff(cuts) >= 0.05)
    cdf = np.concatenate([[0.0], np.cumsum(hist)])
    work = np.diff(np.interp(cuts, np.linspace(0, 1, 65), cdf))  # work spread evenly inside a bin
    np.testing.assert_allclose(work, hist.sum() / 4, rtol=1e-12)
    assert np.diff(cuts)[-1] < np.diff(cuts)[0]  # the heavy end gets the thin slab

    # all the work in one bin: the cuts would collapse there; each slab keeps one halo
    hist = np.zeros(32)
    hist[10] = 1.0
    cuts = balanced_cuts(hist, 4, 0.1)
    assert cuts[0] == 0.0 and cuts[-1] == 1.0
    assert np.all(np.diff(cuts) >= 0.1)
    np.testing.assert_allclose(np.diff(cuts)[1:3], 0.1 + 1e-9, rtol=0, atol=1e-15)
    # no work: even planes
    np.testing.assert_array_equal(balanced_cuts(np.zeros(16), 4, 0.1), [0, 0.25, 0.5, 0.75, 1])


def test_balance_moves_cuts_towards_the_work():
    import torch

    grid = Grid(np.eye(3) * 40, 4, 3.0, dims=(4, 1, 1))
    rng = np.random.default_rng(1)
    frac = torch.as_tensor(np.column_stack([rng.uniform(size=4000) ** 1.5, rng.uniform(size=(4000, 2))]))
    weights = torch.ones(4000)
    cuts = grid.balance(frac, weights, bins=512)
    np.testing.assert_array_equal(cuts[1], [0.0, 1.0])
    np.testing.assert_array_equal(cuts[2], [0.0, 1.0])
    grid.set_cuts(cuts)
    assert not grid.uniform
    counts = np.bincount(grid.owner(frac).numpy(), minlength=4)
    assert counts.min() > 960 and counts.max() < 1040  # 1000 each, to the histogram resolution
    assert np.diff(cuts[0])[0] < 0.25 - 0.05


def test_grid_rejects_bad_shapes_and_thin_domains():
    with pytest.raises(ValueError, match="does not have 6 ranks"):
        Grid(np.eye(3) * 50, 6, 2.0, dims=(2, 2, 2))
    with pytest.raises(ValueError, match="thinner than"):
        Grid(np.eye(3) * 20, 4, 6.0, dims=(4, 1, 1))  # 5 A domains, 6 A halo
    grid = Grid(np.eye(3) * 20, 2, 6.0, dims=(2, 1, 1))
    with pytest.raises(ValueError, match="thinner than the halo"):
        grid.set_cuts([[0.0, 0.2, 1.0], [0.0, 1.0], [0.0, 1.0]])  # a 4 A slab
    assert grid.uniform
    grid.set_cell(np.diag([13.0, 20.0, 20.0]))  # 6.5 A domains still fit
    with pytest.raises(ValueError, match="shrank"):
        grid.set_cell(np.diag([11.0, 20.0, 20.0]))
    np.testing.assert_array_equal(grid.cell, np.diag([13.0, 20.0, 20.0]))
    grid.set_cell(np.diag([13.0, 2.0, 20.0]))  # an axis with one domain has no halo test


@pytest.mark.parametrize("dims", [(3, 4, 1), (1, 2, 3), (2, 1, 2), (2, 2, 2)])
@pytest.mark.parametrize("reverse", [False, True])
def test_staggered_halo_and_checkpoint(dims, reverse):
    import torch

    cell = np.array([[80., 2., 0.], [1., 74., 0.], [2., 6., 70.]])
    grid = Grid(cell, int(np.prod(dims)), 6., dims=dims)
    first, second = np.flatnonzero(np.array(dims) > 1)[:2]
    x = np.random.default_rng(123).random((1100, 3))
    w = 1. + 9. * ((x[:, first] > .5) == (x[:, second] > .5))
    cuts = grid.balance(torch.from_numpy(x), torch.from_numpy(w), staggered=True)
    if reverse:
        if len(grid._split) != 2:
            return  # three-way grids have one supported orientation
        cuts = grid._conditional(grid.balance(torch.from_numpy(x), torch.from_numpy(w)),
                                 torch.from_numpy(x), torch.from_numpy(w), None, 4096, second, first)
    grid.set_cuts(cuts)
    assert grid.staggered
    boundaries = np.tile([.2, .2, .2], (grid.P, 1))
    for rank in range(grid.P):
        boundaries[rank] = grid.bounds(rank)[0]
    x = np.vstack([x, boundaries])
    owner = grid.owner(x)
    np.testing.assert_array_equal(owner[-grid.P:], np.arange(grid.P))
    np.testing.assert_array_equal(owner, grid.owner(torch.from_numpy(x)))
    saved = [c.tolist() for c in grid.cuts]
    for rank in range(grid.P):
        lo, hi = _bounds(dims, rank, saved)
        np.testing.assert_array_equal(owner == rank, np.all((x >= lo) & (x < hi), axis=1))
        here = x[owner == rank]
        peers, _, images = grid.neighbours(rank)
        masks = grid.send_mask(rank, torch.from_numpy(here))
        # Check every possible peer, even ones outside the stencil, against
        # a brute force minimum-image distance in fractional plane spacings.
        for peer in range(grid.P):
            lower, upper = grid.bounds(peer)
            centre = (lower + upper) / 2
            shift = np.rint(here - centre).astype(int)
            shift[:, grid.periodic_local] = 0
            dist = abs(here - centre - shift) - (upper - lower) / 2
            needed = np.all(dist < grid.halo, axis=1)
            sent = np.zeros(len(here), dtype=bool)
            for dst, image, mask in zip(peers, images, masks):
                if dst == peer:
                    sent |= mask.numpy() & np.all(image == shift, axis=1)
            if peer != rank:
                assert not np.any(needed & ~sent)
    assert grid.owner(torch.empty((0, 3))).shape == (0,)


def test_staggered_load_and_invalid_changes():
    import torch

    grid = Grid(np.eye(3) * 100, 4, 5., dims=(2, 2, 1))
    x = torch.rand((20000, 3), generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    w = 1. + 9. * ((x[:, 0] > .5) == (x[:, 1] > .5)).double()
    peak = []
    for staggered in (False, True):
        grid.set_cuts(grid.balance(x, w, staggered=staggered))
        peak.append(torch.bincount(grid.owner(x), weights=w).max())
    assert peak[1] < .75 * peak[0]
    before = grid.owner(x)
    with pytest.raises(ValueError, match="thinner"):
        grid.set_cell(np.eye(3) * 12)
    np.testing.assert_array_equal(before, grid.owner(x))
    grid = Grid(np.eye(3) * 100, 6, 5., dims=(2, 3, 1))
    with pytest.raises(ValueError, match="thinner"):
        grid.set_cuts([[0, .5, 1], [[0, .1, .4, 1], [0, .39, .8, 1]], [0, 1]])
    assert grid.uniform


@pytest.mark.parametrize("dims", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_choose_staggered_when_it_pays(dims):
    import torch

    grid = Grid(np.eye(3) * 100, 4, 5., dims=dims)
    a, b = grid._split
    x = torch.rand((20000, 3), generator=torch.Generator().manual_seed(8), dtype=torch.float64)
    w = 1. + 9. * ((x[:, a] > .5) == (x[:, b] > .5)).double()
    for weights in (torch.ones_like(w), torch.zeros_like(w)):
        grid.set_cuts(grid.balance(x, weights, staggered="auto"))
        assert not grid.staggered
    grid.set_cuts(grid.balance(x, w, staggered="auto"))
    assert grid.staggered
    assert torch.bincount(grid.owner(x), weights=w).max() < w.sum() * .27
    with pytest.raises(ValueError, match="staggered"):
        grid.balance(x, w, staggered="yes")
    with pytest.raises(ValueError, match="only one"):
        grid.set_cuts([[[0., .5, 1.]] * 2 if n == 2 else [0., 1.] for n in dims])
