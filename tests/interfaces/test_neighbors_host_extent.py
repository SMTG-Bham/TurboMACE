"""The host-side extent of the GPU search's non-periodic branch (``_host_extent``, ``_extent_exact``) and the input
checks of the CUDA neighbour list, on the CPU."""

import numpy as np
import pytest
import torch

from turbomace import neighbors as nb


def _frames(cells):
    return np.linalg.inv(np.asarray(cells, dtype=np.float64))


def _reference(pos, cinv, counts):
    """Per-system min / max of the fractional coordinates ``pos @ cinv[s]`` (inf / -inf for an empty system)."""
    fmin, fmax = np.full((len(counts), 3), np.inf), np.full((len(counts), 3), -np.inf)
    start = 0
    for s, c in enumerate(counts):
        if c:
            f = pos[start:start + c] @ cinv[s]
            fmin[s], fmax[s] = f.min(0), f.max(0)
        start += c
    return fmin, fmax


def test_single_open_system_reads_the_positions():
    pos = np.random.default_rng(0).normal(size=(7, 3)) * 4.0
    cinv, pbc = np.eye(3)[None], np.zeros((1, 3), dtype=bool)
    fmin, fmax, used = nb._host_extent((pos, [7]), cinv, pbc, 7, 1)
    np.testing.assert_array_equal(fmin, pos.min(0)[None])
    np.testing.assert_array_equal(fmax, pos.max(0)[None])
    assert used.tolist() == [True]


def test_single_slab_uses_its_frame():
    pos = np.random.default_rng(1).uniform(0, 5, size=(9, 3))
    cinv, pbc = _frames([np.diag([5.0, 6.0, 30.0])]), np.array([[True, True, False]])
    assert nb._extent_exact(cinv, pbc)
    fmin, fmax, used = nb._host_extent((pos, np.array([9])), cinv, pbc, 9, 1)
    ref = _reference(pos, cinv, [9])
    np.testing.assert_array_equal(fmin, ref[0])
    np.testing.assert_array_equal(fmax, ref[1])


def test_batch_with_an_empty_system_matches_each_systems_extent():
    counts = [3, 0, 4]
    pos = np.random.default_rng(2).uniform(-2, 8, size=(7, 3))
    cells = [np.diag([5.0, 6.0, 30.0]), np.eye(3) * 10.0, np.diag([7.0, 8.0, 9.0])]
    cinv = _frames(cells)
    pbc = np.array([[True, True, False], [False, False, False], [False, False, False]])
    fmin, fmax, used = nb._host_extent((pos, counts), cinv, pbc, 7, 3)
    ref = _reference(pos, cinv, counts)
    np.testing.assert_array_equal(fmin, ref[0])
    np.testing.assert_array_equal(fmax, ref[1])
    assert used.tolist() == [True, False, True]
    assert np.isinf(fmin[1]).all() and np.isinf(fmax[1]).all()


def test_host_extent_declines_what_the_device_must_compute(monkeypatch):
    pos = np.zeros((4, 3))
    pbc = np.array([[True, True, False]])
    # in-plane vectors that tilt out of the plane: the open axis' coordinate mixes x, y and z
    skewed = _frames([[[5.0, 0.0, 1.0], [0.0, 5.0, 0.5], [0.0, 0.0, 20.0]]])
    assert not nb._extent_exact(skewed, pbc)
    assert nb._host_extent((pos, [4]), skewed, pbc, 4, 1) is None
    eye = np.eye(3)[None]
    assert nb._extent_exact(skewed, np.ones((1, 3), dtype=bool))  # periodic axes are not read
    big = nb._HOST_EXTENT_MAX_ATOMS + 1
    assert nb._host_extent((np.zeros((big, 3)), [big]), eye, ~pbc, big, 1) is None
    assert nb._host_extent((pos.astype(np.float32), [4]), eye, ~pbc, 4, 1) is None
    assert nb._host_extent((pos, [3]), eye, ~pbc, 4, 1) is None  # counts do not add up to the atoms
    assert nb._host_extent((pos, [4]), eye, ~pbc, 4, 1) is not None
    monkeypatch.setenv("TM_NL_HOST_EXTENT", "0")
    assert nb._host_extent((pos, [4]), eye, ~pbc, 4, 1) is None


def test_host_search_table_is_the_table_of_the_extent():
    """The engine's own search starts from this table (``engine.prepare_graph_search``)."""
    cells = np.array([np.diag([5.0, 6.0, 30.0]), np.diag([7.0, 8.0, 9.0])])
    counts, zero, used = np.array([5, 4]), np.zeros((2, 3)), np.ones(2, dtype=bool)
    pos = np.random.default_rng(3).uniform(0, 5, size=(9, 3))
    for pbc in (np.ones((2, 3), dtype=bool), np.array([[True, True, False], [False, False, False]])):
        frame, cinv = nb._search_frames(cells, pbc)
        lo, hi = (zero, zero) if pbc.all() else _reference(pos, cinv, counts)
        ref, bins = nb._nl_table(frame, cinv, pbc, lo, hi, used, 3.0, 9)
        table, total = nb._host_search_table(cells, pbc, 3.0, 9, (pos, counts))
        np.testing.assert_array_equal(table, ref.view(np.uint8))
        assert total == bins
    assert nb._host_search_table(cells, pbc, 3.0, 9, (pos.astype(np.float32), counts)) is None  # the device's to do
    pos[2, 2] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite position"):
        nb._host_search_table(cells, pbc, 3.0, 9, (pos, counts))


def test_cuda_neighbor_list_refuses_host_tensors():
    pos = torch.zeros((2, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="positions must be a CUDA tensor"):
        nb.cuda_neighbor_list(pos, torch.eye(3)[None], torch.zeros((1, 3), dtype=torch.bool), 3.0,
                              torch.zeros(2, dtype=torch.int64))
    with pytest.raises(ValueError, match="positions must be a CUDA tensor"):
        nb.cuda_neighbor_list(np.zeros((2, 3)), np.eye(3)[None], np.zeros((1, 3), dtype=bool), 3.0, np.zeros(2))
