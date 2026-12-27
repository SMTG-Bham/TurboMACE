"""Input contract of the Metal neighbour search (``metal_neighbor_list``, ``_metal_table``): shapes, cells, cutoff
and their error messages, which the CUDA search shares (``_nl_cell_pbc``, ``_check_cutoff``, ``_check_cells``,
``_search_frames``)."""

import numpy as np
import pytest
import torch

from support.devices import requires_metal
from turbomace import neighbors as nb

def _call(cell, pbc, cutoff=3.0, n=2, system=None):
    pos = torch.tensor([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=torch.float64)[:n]
    system = torch.zeros(n, dtype=torch.int64) if system is None else system
    return nb.metal_neighbor_list(pos, cell, pbc, cutoff, system)


@pytest.mark.metal
@requires_metal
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


@pytest.mark.metal
@requires_metal
@pytest.mark.parametrize("cutoff", [0.0, -1.0, float("nan"), float("inf"), 1e200, 1e-200])
def test_bad_cutoff_is_rejected(cutoff):
    with pytest.raises(RuntimeError, match="cutoff and its square must be finite and positive"):
        _call(np.eye(3) * 6, [True] * 3, cutoff=cutoff)


@pytest.mark.metal
@requires_metal
def test_singular_cell_without_periodic_axes_takes_the_identity_frame():
    m, s, sh = _call(torch.zeros(3, 3, dtype=torch.float32), torch.tensor([False] * 3))
    assert m.shape == (2, 2) and not sh.any() and not s.any()


def test_search_frames_matches_per_system_and_caller_inverses():
    rng = np.random.default_rng(1)
    cells = rng.normal(size=(5, 3, 3)) + 4 * np.eye(3)
    pbc = np.array([[1, 1, 1], [0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 1]], dtype=bool)
    frame, cinv = nb._search_frames(cells, pbc)
    f2, c2 = nb._search_frames(cells, pbc, per_system=True)
    f3, c3 = nb._search_frames(cells, pbc, lin=(np.linalg.det(cells), np.linalg.inv(cells)))
    for f, c in ((f2, c2), (f3, c3)):
        assert np.array_equal(f, frame) and np.array_equal(c, cinv)
    assert np.array_equal(frame[1], np.eye(3)) and np.array_equal(cinv[3], np.eye(3))
    assert np.array_equal(frame[0], cells[0]) and np.array_equal(cinv[0], np.linalg.inv(cells[0]))


def _open_batch(c_slab):
    """A crystal, a slab with c vector ``c_slab``, a molecule with a zero cell, a wire along x with zero b and c, and a
    slab whose c lies in its plane."""
    rng = np.random.default_rng(2)
    cells = np.stack([rng.normal(size=(3, 3)) + 4 * np.eye(3),
                      np.array([[7.0, 0, 0], [0.5, 6.5, 0], c_slab]),
                      np.zeros((3, 3)),
                      np.diag([8.4, 0.0, 0.0]),
                      np.array([[6.0, 0, 0], [0, 6.0, 0], [3.0, 0, 0]])])
    pbc = np.array([[1, 1, 1], [1, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=bool)
    return cells, pbc


# the open frames of _open_batch's singular systems, written out (axis-aligned periodic rows: exact)
OPEN_ROWS = {1: {2: [0, 0, 1.0]}, 3: {1: [0, 0, 1.0], 2: [0, -1.0, 0]}, 4: {2: [0, 0, 1.0]}}


@pytest.mark.parametrize("c_slab", [[0.0, 0.0, 0.0], [0.0, 0.0, 1e-14]])
def test_search_frames_open_singular_cells(c_slab):
    """GPU searches' host preparation (CUDA and Metal): a partially periodic singular cell takes its open frame,
    in every mode (stacked, per system, the caller's ``lin``: here with garbage inverses for the near-singular slab);
    the other systems keep exactly their frames and inverses."""
    cells, pbc = _open_batch(c_slab)
    frame, cinv = nb._search_frames(cells, pbc)
    want = cells.copy()
    want[2] = np.eye(3)
    for s, rows in OPEN_ROWS.items():
        for k, r in rows.items():
            want[s, k] = r
    assert np.array_equal(frame, want)
    assert np.array_equal(cinv[0], np.linalg.inv(cells[0])) and np.array_equal(cinv[2], np.eye(3))
    for s in OPEN_ROWS:
        assert np.array_equal(cinv[s], np.linalg.inv(want[s]))
    with np.errstate(all="ignore"):
        lin = (np.linalg.det(cells), np.linalg.inv(cells + 1e-300 * np.eye(3)))
    for f, c in (nb._search_frames(cells, pbc, per_system=True), nb._search_frames(cells, pbc, lin=lin)):
        assert np.array_equal(f, frame) and np.array_equal(c, cinv)
    # the Metal host table of the open slab is that of the slab with its frame written out
    pos = np.random.default_rng(3).uniform(-2, 9, size=(6, 3))
    sys_h = np.zeros(6, dtype=np.int64)
    a = nb._metal_table(pos, cells[1:2], pbc[1:2], 4.0, sys_h)
    b = nb._metal_table(pos, want[1:2], pbc[1:2], 4.0, sys_h)
    assert a[1] == b[1] and np.array_equal(a[0].view(np.uint8), b[0].view(np.uint8))


@pytest.mark.parametrize("per_system", [False, True])
def test_search_frames_still_reject_singular_cells(per_system):
    """A singular cell periodic in all three directions, or with dependent periodic rows, still raises; in system
    order, after an open singular cell earlier in the batch."""
    cells, pbc = _open_batch([0.0, 0.0, 0.0])
    full = cells.copy()
    full[0] = np.diag([6.0, 6.0, 0.0])
    with pytest.raises(RuntimeError, match=r"singular cell$"):
        nb._search_frames(full, pbc, per_system=per_system)
    dep = cells.copy()
    dep[4, 1] = [12.0, 0, 0]  # b parallel to a
    with pytest.raises(RuntimeError, match=r"singular cell \(the periodic cell vectors are linearly dependent\)"):
        nb._search_frames(dep, pbc, per_system=per_system)
    dep[1, 0] = np.nan  # a nonfinite cell earlier in the batch is named first
    with pytest.raises(RuntimeError, match="nonfinite cell determinant"):
        nb._search_frames(dep, pbc, per_system=per_system)


def test_open_frames_of_the_md_failure_paths():
    """``_open_frames`` (MD driver failure paths) replaces exactly the open singular cells, leaves others alone (also
    a fully periodic singular one and one with dependent periodic rows), and returns its input when nothing changes."""
    cells, pbc = _open_batch([0.0, 0.0, 0.0])
    cells[0] = np.diag([6.0, 6.0, 0.0])
    out = nb._open_frames(cells, pbc)
    assert out is not cells and np.array_equal(out[[0, 2]], cells[[0, 2]])
    frame, _ = nb._search_frames(cells[1:], pbc[1:])
    assert np.array_equal(out[[1, 3, 4]], frame[[0, 2, 3]])
    ok = cells[[2]]
    assert nb._open_frames(ok, pbc[[2]]) is ok
