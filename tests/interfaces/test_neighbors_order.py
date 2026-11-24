"""Edge order of the native neighbour list (#311).

The engine sums edge contributions in edge order, so the native list must return the same edges in the same
order at every thread count, the earlier path (``TM_NL_PAR=0``) the same edges as the default one, and batches
the same as one system at a time. ``GOLDEN`` holds the SHA-256 of the edge arrays (sender, receiver and shifts as
little-endian int32) recorded with the list as it was before #311 (origin/main 43d2fdf); the inputs are in
``support/nl_order_cases.py``. Errors (coincident atoms, also through a periodic image; non-finite positions;
wrap overflow) must name the same atoms as the earlier path, whatever the thread count.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from support import nl_order_cases as nlc
from turbomace import _core

# recorded at 43d2fdf (before #311) with OMP_NUM_THREADS=1, 4 and 16 (identical at each count)
GOLDEN = {
    "batch_66": "8ef5e250b3833803f4de93399c5243ef13ee37dfcc963e41e00ddbe8867e052a",
    "cubic_1024": "fa7726e7a2ffc4e219f2cd2b35a191461cedbade677d26ab688c94ec73ed3695",
    "cubic_12": "e5ecc0b31c256f6e2bf253f1ee74337e7be48c200df6097a1ec749172d7040f6",
    "cubic_4096": "05342a5a15dd622b9b0f4a6e080c36297f62c041e17f27f84980eb4febd65b97",
    "molecule_300": "37204e449acec76a5926f7b21dcf34aa00a2265456790d6ecc75f2320c79d97c",
    "molecule_cell_64": "588e1b88b2d61d9464651d60e5b3238bc44be8cd7f02d76d0fd1db88d6b49a9c",
    "partial_tri_300": "197a71879207bec2d8b6fe0e50192a7c97001eec40caa2b62687c8bc850569b6",
    "partial_xz_400": "c4e27d89313c40d9c345911a229f673c44a9fc27cfa5900d2e21882a8bde3f74",
    "small_cell_1": "e519efe4cc57eb393328a81c88ae545f17c7443a286d51adc8db9548e39a98e9",
    "small_cell_3": "045c503b7571294d185e0d8fa8a3a0ac6aa75fbfa72d6e3ba172580f377c078e",
    "thin_cell_260": "887ee6cdd5bb377ec6d29185ca743bbcc97b6304ced6c580666bb08fc4689fd7",
    "triclinic_600": "671c71205ec677a45ee5049d5e1c52a17f19704de35789cd48d4875ae26775a3",
}


@pytest.mark.parametrize("name", sorted(nlc.cases()))
def test_edges_match_recorded_order_and_previous_path(name, monkeypatch):
    pos, cell, pbc, cutoff = nlc.cases()[name]
    new = _core.neighbor_list(pos, cell, pbc, cutoff)
    assert nlc.digest(new) == GOLDEN[name]
    monkeypatch.setenv("TM_NL_PAR", "0")
    old = _core.neighbor_list(pos, cell, pbc, cutoff)
    assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(new, old))


def test_batch_matches_recorded_order_and_previous_loop(monkeypatch):
    args = nlc.batch()
    new = nlc.batched(*args)
    monkeypatch.setenv("TM_NL_PAR", "0")
    old = nlc.batched(*args)
    assert [a.dtype for a in new] == [b.dtype for b in old]
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(new, old))
    assert nlc.digest([a.numpy() for a in new]) == GOLDEN["batch_66"]


def _random_small(rng, kind):
    """A small cell (1-40 atoms, many images): ``cubic``, ``skewed`` (triclinic), ``thin`` (one short axis) or
    ``partial`` (a random subset of periodic axes); some atoms lie outside the cell."""
    n = int(rng.integers(1, 41))
    cell = np.diag(rng.uniform(2.5, 6.0, 3))
    if kind in ("skewed", "partial"):
        cell[1, 0], cell[2, 0], cell[2, 1] = rng.uniform(-2.0, 2.0, 3)
    if kind == "thin":
        cell = np.diag([rng.uniform(7.0, 11.0), rng.uniform(7.0, 11.0), rng.uniform(1.2, 2.5)])
        cell[2, :2] = rng.uniform(-1.0, 1.0, 2)
    pbc = [True] * 3
    if kind == "partial":
        pbc = [bool(b) for b in rng.integers(0, 2, 3)]
        pbc[int(rng.integers(0, 3))] = True
    pos = rng.random((n, 3)) @ cell + rng.normal(0.0, 0.5, (n, 3))
    return pos, cell, pbc, float(rng.uniform(3.0, 7.0))


@pytest.mark.parametrize("kind", ["cubic", "skewed", "thin", "partial"])
def test_small_cells_match_previous_path(kind, monkeypatch):
    """The serial setup of small systems (one candidate vector and one search buffer, #507) returns the earlier
    path's edges in its order, alone and in a batch."""
    rng = np.random.default_rng(["cubic", "skewed", "thin", "partial"].index(kind) + 507)
    cases = [_random_small(rng, kind) for _ in range(30)]
    for pos, cell, pbc, cutoff in cases:
        monkeypatch.delenv("TM_NL_PAR", raising=False)
        new = _core.neighbor_list(pos, cell, pbc, cutoff)
        monkeypatch.setenv("TM_NL_PAR", "0")
        old = _core.neighbor_list(pos, cell, pbc, cutoff)
        assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(new, old))
    cutoff = 5.0
    pos = np.concatenate([c[0] for c in cases])
    sysidx = np.repeat(np.arange(len(cases)), [len(c[0]) for c in cases])
    cells, pbcs = np.stack([c[1] for c in cases]), np.array([c[2] for c in cases])
    monkeypatch.delenv("TM_NL_PAR", raising=False)
    new = nlc.batched(pos, cells, pbcs, sysidx, len(cases), cutoff)
    monkeypatch.setenv("TM_NL_PAR", "0")
    old = nlc.batched(pos, cells, pbcs, sysidx, len(cases), cutoff)
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(new, old))


def test_mixed_serial_and_threaded_setups_match_previous_path(monkeypatch):
    """The other combinations of the default path (#507): a 40-atom cell with over 16384 image points (threaded
    points, one search chunk) and a 150-atom slab (serial points, threaded search), alone and in a batch (where both
    are searched serially, one system per thread)."""
    rng = np.random.default_rng(5070)
    tiny = np.diag([2.2, 2.4, 2.0])
    tiny[2, 0] = 0.4
    slab = np.diag([9.0, 8.0, 10.0])
    slab[1, 0] = 1.5
    cases = [(rng.random((40, 3)) @ tiny, tiny, [True] * 3), (rng.random((150, 3)) @ slab, slab, [True, True, False])]
    for (pos, cell, pbc), cutoff in zip(cases, (7.0, 5.0)):
        monkeypatch.delenv("TM_NL_PAR", raising=False)
        new = _core.neighbor_list(pos, cell, pbc, cutoff)
        monkeypatch.setenv("TM_NL_PAR", "0")
        old = _core.neighbor_list(pos, cell, pbc, cutoff)
        assert all(np.array_equal(a, b) for a, b in zip(new, old))
    pos = np.concatenate([c[0] for c in cases])
    sysidx = np.repeat([0, 1], [40, 150])
    cells, pbcs = np.stack([c[1] for c in cases]), np.array([c[2] for c in cases])
    monkeypatch.delenv("TM_NL_PAR", raising=False)
    new = nlc.batched(pos, cells, pbcs, sysidx, 2, 5.0)
    monkeypatch.setenv("TM_NL_PAR", "0")
    old = nlc.batched(pos, cells, pbcs, sysidx, 2, 5.0)
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(new, old))


def test_order_independent_of_thread_count():
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "support", "nl_order_cases.py")
    for threads in ("1", "16"):
        env = dict(os.environ, OMP_NUM_THREADS=threads, TM_NL_PAR="1")
        res = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True, check=True)
        assert json.loads(res.stdout.strip().splitlines()[-1]) == GOLDEN, threads


def _both(fn, monkeypatch):
    """The error message of ``fn`` on the default path, checked equal to the earlier path's."""
    msgs = []
    for flag in ("1", "0"):
        monkeypatch.setenv("TM_NL_PAR", flag)
        with pytest.raises(RuntimeError) as info:
            fn()
        msgs.append(str(info.value))
    assert msgs[0] == msgs[1]
    return msgs[0]


def _random_box(n, seed, side=20.0):
    return nlc.uniform(3 * n, seed).reshape(-1, 3) * side


@pytest.mark.parametrize("image", [False, True])
def test_coincident_atoms_reported_from_lowest_atom(image, monkeypatch):
    cell = np.eye(3) * 20.0
    pos = _random_box(400, 11)
    pos[350] = pos[120] + (cell[0] if image else 0.0)
    pos[390] = pos[300] - (cell[2] if image else 0.0)
    msg = _both(lambda: _core.neighbor_list(pos, cell, [image] * 3, 4.0), monkeypatch)
    assert msg.startswith("neighbour list: coincident atoms 120 and 350 with image shift [")
    assert msg.endswith("[-1, 0, 0]" if image else "[0, 0, 0]")


def test_nonfinite_and_wrap_errors_name_lowest_atom(monkeypatch):
    cell = np.eye(3) * 20.0
    pos = _random_box(6000, 12)
    pos[5900, 1] = np.nan
    pos[5950, 0] = np.inf
    msg = _both(lambda: _core.neighbor_list(pos, cell, [True] * 3, 4.0), monkeypatch)
    assert msg == "neighbour list: nonfinite position for atom 5900"
    pos = _random_box(6000, 12)
    pos[5800, 0] = 3.0 * 2**40
    pos[5900, 1] = np.nan
    msg = _both(lambda: _core.neighbor_list(pos, cell, [True] * 3, 4.0), monkeypatch)
    assert msg == "neighbour list: periodic wrap count exceeds int32 range for atom 5800"


def test_batch_reports_lowest_failing_system(monkeypatch):
    pos, cells, pbc, sysidx, n, cutoff = nlc.batch()
    for s in (9, 3, 40, 64):
        a, b = np.flatnonzero(sysidx == s)[[1, 5]]
        pos[b] = pos[a] + cells[s][0]
    msg = _both(lambda: nlc.batched(pos, cells, pbc, sysidx, n, cutoff), monkeypatch)
    assert msg == "neighbour list: coincident atoms 1 and 5 with image shift [-1, 0, 0]"


def test_batch_skips_empty_systems_and_broadcasts_pbc(monkeypatch):
    import torch

    from turbomace.neighbors import batched_neighbor_list

    pos = _random_box(40, 13, side=6.0)
    sysidx = np.repeat([0, 2, 3], [10, 25, 5])
    cells = np.stack([np.eye(3) * 6.0, np.full((3, 3), np.nan), np.eye(3) * 6.0, np.eye(3) * 7.0])

    def run():
        return batched_neighbor_list(torch.from_numpy(pos), torch.from_numpy(cells), torch.tensor([True, False, True]),
                                     4.5, torch.from_numpy(sysidx), 4)

    new = run()
    monkeypatch.setenv("TM_NL_PAR", "0")
    old = run()
    assert [a.dtype for a in new] == [b.dtype for b in old]
    assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(new, old))
    assert set(new[2].tolist()) == {0, 2, 3}


def test_batch_binding_rejects_bad_offsets():
    pos, cells, pbc = np.zeros((4, 3)), np.stack([np.eye(3) * 5.0] * 2), np.ones((2, 3), dtype=np.uint8)
    for off in ([0, 3], [0, 3, 2], [0, 2, 5], [-1, 2, 4]):
        with pytest.raises(ValueError, match="offsets"):
            _core.neighbor_list_batch(pos, cells, pbc, 2.0, np.array(off, dtype=np.int64))
