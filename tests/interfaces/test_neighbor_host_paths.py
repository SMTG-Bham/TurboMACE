"""Host-side parts of the device neighbour lists: error flags, and the skin list's reference from host cells."""

import numpy as np
import pytest
import torch

from turbomace import neighbors as nl

CELLS = np.array([[[4.0, 0, 0], [0.5, 5.0, 0], [0, 0.2, 6.0]], [[7.0, 0, 0], [0, 7.0, 1.0], [0, 0, 3.0]]])


@pytest.mark.parametrize("flag,message", [(1, "nonfinite position"), (2, "wrap count"), (4, "coincident atoms 2 and 3"),
                                          (8, "image shift"), (16, "image position")])
def test_search_flags_name_their_error(flag, message):
    with pytest.raises(RuntimeError, match=message):
        nl._nl_raise(flag, 2 * 10 + 3, 10)
    nl._nl_raise(0, 0, 10)


def reference(cells, pbc, n=5, **host):
    pos = torch.tensor(np.random.default_rng(0).normal(size=(n, 3)))
    system = torch.arange(n) % max(len(cells), 1)
    cell, pbc = torch.tensor(cells), np.asarray(pbc, dtype=bool)
    device = nl._skin_reference(pos, cell, torch.tensor(pbc), system)
    return device, nl._skin_reference_host(pos, cell, system, cells, pbc, **host)


@pytest.mark.parametrize("prep", [None, "0"])
@pytest.mark.parametrize("cells,pbc,n,mode", [
    (CELLS, np.ones((2, 3)), 5, "strain"), (CELLS, np.zeros((2, 3)), 5, "free"),
    (CELLS * [[[1.0], [1.0], [0.0]]], np.ones((2, 3)), 5, "cell_must_match"),
    (np.zeros((0, 3, 3)), np.zeros((0, 3)), 0, "free")])
def test_host_reference_takes_the_device_decisions(monkeypatch, prep, cells, pbc, n, mode):
    if prep is not None:
        monkeypatch.setenv("TM_NL_PREP", prep)
    device, host = reference(cells, pbc, n)
    assert device["mode"] == host["mode"] == mode
    if mode == "strain":
        for key in ("cinv", "frac"):
            np.testing.assert_allclose(host[key], device[key], atol=1e-14)


def test_reference_from_the_search_table_is_the_host_reference():
    """The table's rows hold the cells and their inverses: the same bits, with no copy of the positions."""
    lin = nl._host_cell_lin(CELLS)
    table = np.zeros(2, nl._NLSYS)
    table["cell"], table["cinv"] = CELLS.reshape(2, 9), lin[1].reshape(2, 9)
    tab = torch.from_numpy(table.view(np.uint8).copy())
    pbc = np.ones((2, 3))
    _, plain = reference(CELLS, pbc, lin=lin)
    _, shared = reference(CELLS, pbc, lin=lin, tab=tab)
    assert shared["pos"] is None and plain["pos"] is not None and shared["mode"] == plain["mode"] == "strain"
    for key in ("cell", "cinv", "frac"):
        assert torch.equal(shared[key], plain[key])
    assert nl._host_cell_lin(np.zeros((1, 3, 3)))[1] is None


def test_bin_table_covers_the_cutoff(monkeypatch):
    """The bins scanned around an atom reach the cutoff on periodic axes, also when their number is scaled down.
    A CUDA build's compiled table must equal the numpy one (other builds have only the latter)."""
    cinv = np.linalg.inv(CELLS)
    pbc, used = np.array([[1, 1, 1], [1, 0, 1]], dtype=bool), np.ones(2, dtype=bool)
    lo, hi = np.zeros((2, 3)), np.full((2, 3), 0.8)
    for cutoff, atoms in ((3.0, 50), (0.2, 4)):
        args = (CELLS, cinv, pbc, lo, hi, used, cutoff, atoms)
        monkeypatch.delenv("TM_NL_TABLE", raising=False)
        got, bins = nl._nl_table(*args)
        monkeypatch.setenv("TM_NL_TABLE", "0")
        want, want_bins = nl._nl_table(*args)
        assert bins == want_bins == want["n"].astype(int).prod(1).sum() <= 8 * atoms + 64 * 2
        width = 1 / np.linalg.norm(cinv, axis=1) / want["n"]  # periodic axes: lattice plane distance per bin
        assert (want["reach"] * width >= cutoff * (1 - 1e-12))[pbc].all()
        np.testing.assert_array_equal(want["periodic"], pbc)
        for name in nl._NLSYS.names[:-1]:
            np.testing.assert_allclose(got[name], want[name], rtol=1e-14, atol=1e-14)
    monkeypatch.delenv("TM_NL_TABLE")
    with pytest.raises(RuntimeError, match="finite search box"):
        nl._nl_table(CELLS, cinv, np.zeros((2, 3), bool), lo, np.full((2, 3), 1e308) * 10, used, 3.0, 5)
