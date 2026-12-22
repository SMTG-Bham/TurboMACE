"""Stable CUDA bin order, warp prefix tails and overflowing fill lanes."""

import numpy as np
import pytest
import torch
from ase.build import bulk

from support.devices import requires_cuda
from turbomace import _core
from turbomace.neighbors import _cuda_nl_search, _nl_table

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.mark.parametrize("n", [1535, 1536, 4095, 4096, 4097, 5000, 8192, 8193])
def test_rebuild_order_and_device(monkeypatch, n):
    original = torch.cuda.current_device()
    device = torch.device("cuda", (original + 1) % torch.cuda.device_count())
    capability = torch.cuda.get_device_capability(device)
    atoms = (bulk("Si", "diamond", a=5.43, cubic=True) * 11)[:n]
    atoms.rattle(.03, seed=7)
    atoms.cell[1, 0] += .29
    atoms.positions[3] += atoms.cell[0]
    atoms.positions[7] -= 2 * atoms.cell[1]
    x = torch.as_tensor(atoms.positions, device=device)
    system = torch.zeros(n, dtype=torch.int64, device=device)
    radix = _core._nl_radix
    calls = []

    def traced(*args):
        assert torch.cuda.current_device() == device.index
        calls.append(args[0])
        return radix(*args)

    monkeypatch.setattr(_core, "_nl_radix", traced)

    def search(on):
        monkeypatch.setenv("TM_NL_FUSE_SMALL", str(int(on)))
        return _cuda_nl_search(x, atoms.cell.array[None], atoms.pbc[None], 6.32, system, trusted_system=True)

    ref = search(False)
    assert not calls
    for _ in range(2):
        got = search(True)
        assert all(torch.equal(a, b) for a, b in zip(got, ref))
    assert torch.cuda.current_device() == original
    expected = n > 4096 and (capability == (10, 0) or (capability == (8, 0) and n <= 8192))
    assert bool(calls) == expected
    x[-1] = x[-2]
    with pytest.raises(RuntimeError, match="coincident"):
        search(True)
    x[-1, 0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite"):
        search(True)
    assert torch.cuda.current_device() == original


def test_bin_tickets_and_offsets():
    n = 4096
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(device).cuda_stream
    pos = torch.as_tensor(np.random.default_rng(42).random((n, 3)), device=device)
    system = torch.zeros(n, device=device, dtype=torch.int64)
    axes = np.ones((1, 3), dtype=bool)
    z = np.zeros((1, 3))
    for length in (2.5, 42., 2000.):
        cell = np.eye(3)[None] * length
        tab, bins = _nl_table(cell, np.linalg.inv(cell), axes, z, z, np.ones(1, dtype=bool), 6.32, n)
        table = torch.as_tensor(tab.view(np.uint8), device=device)
        xyz = pos * length
        key = torch.empty_like(system)
        order = torch.empty_like(key)
        wrap = torch.empty_like(xyz, dtype=torch.int32)
        wrapped = torch.empty_like(xyz)
        starts = key.new_empty(bins + 1)
        status = key.new_empty(4)
        for _ in range(3):
            _core.nl_prep_small(n, xyz.data_ptr(), system.data_ptr(), table.data_ptr(), bins, key.data_ptr(),
                                wrap.data_ptr(), wrapped.data_ptr(), order.data_ptr(), starts.data_ptr(),
                                status.data_ptr(), stream)
            assert status.tolist() == [0, 0, 1 << 62, 0]
            ref = torch.argsort(key, stable=True)
            assert torch.equal(order, ref)
            assert torch.equal(starts, torch.searchsorted(key[ref], torch.arange(bins + 1, device=device)))


@pytest.mark.parametrize("limit", [10, 11, 37])
def test_fill_overflow_and_ghost_limit(monkeypatch, limit):
    n = 1537
    # The 37 close atoms occupy one bin. Including the zero-image self term
    # gives one lane exactly limit accepted pairs. The last block has one active warp.
    x = np.random.default_rng(6).uniform(15., 39., size=(n, 3))
    x[:37] = 1. + np.arange(37)[:, None] * .01
    pos = torch.as_tensor(x, device="cuda")
    system = torch.zeros(n, dtype=torch.int64, device="cuda")
    cell, axes = 48. * np.eye(3)[None], np.ones((1, 3), dtype=bool)
    answers = []
    for state in ("0", "1"):
        monkeypatch.setenv("TM_NL_FUSE_SMALL", state)
        answers.append(_cuda_nl_search(pos, cell, axes, 6., system, self_interaction=True,
                                       receiver_limit=limit, trusted_system=True))
    assert len(answers[0][0]) == 37 * limit
    assert all(torch.equal(a, b) for a, b in zip(*answers))


def test_count_scan_64bit():
    stream = torch.cuda.current_stream().cuda_stream
    for n in (1, 31, 32, 33, 1023, 1024, 1025, 4095, 4096, 5000, 8192, 8193, 131071, 131072):
        counts = torch.arange(n, dtype=torch.int64, device="cuda") + (1 << 32)
        starts = torch.empty_like(counts)
        status = counts.new_full((4,), -1)
        _core.nl_scan(n, counts.data_ptr(), starts.data_ptr(), status.data_ptr(), stream)
        ref = torch.cumsum(counts, dim=0)
        assert torch.equal(starts, ref - counts)
        assert status.tolist() == [-1, ref[-1].item(), -1, -1]


@pytest.mark.parametrize("n", [64, 4097])
def test_count_request_without_cells(monkeypatch, n):
    monkeypatch.setenv("TM_NL_FUSE_SMALL", "1")
    a = (bulk("Si", "diamond", a=5.43, cubic=True) * 9)[:n]
    pos = torch.as_tensor(a.positions, device="cuda")
    system = torch.zeros(n, dtype=torch.int64, device="cuda")
    args = pos, a.cell.array[None], a.pbc[None], 6., system
    with pytest.raises(ValueError, match="counts_only needs a cells dict"):
        _cuda_nl_search(*args, trusted_system=True, counts_only=True)
    counts = []
    got = _cuda_nl_search(*args, trusted_system=True, counts_only=counts.append)
    assert counts == [len(got[0])]
    ref = _cuda_nl_search(*args, trusted_system=True)
    assert all(torch.equal(p, q) for p, q in zip(got, ref))


def _case(n):
    # 11 neighbours overflow their lane while the other 5 fit in the buffer.
    # The rest have no allowed receivers and include an active partial block.
    cell = np.diag([64., 16., 16.])[None]
    axes = np.ones((1, 3), dtype=bool)
    x = np.random.default_rng(1729).uniform([28., 4., 4.], [44., 12., 12.], (n, 3))
    x[:16] = 1.
    x[:11, 0] += np.arange(11) / 16.
    x[11:16, 0] = 3.25 + np.arange(5) / 16.
    x[0, 0] += 64. * ((1 << 31) - 1)
    # Relative x-bin offsets -1, 0, +1 visit ordinal 37, 62 and 87
    # (lanes 5, 30 and 23). Neighbours are emitted lane first.
    snd = np.repeat(np.arange(16), 16)
    rcv = np.r_[np.tile(np.r_[11:16, :11], 11), np.tile(np.arange(16), 5)]
    shift = np.zeros((256, 3), dtype=np.int64)
    shift[:, 0] = ((snd == 0).astype(np.int64) - (rcv == 0)) * ((1 << 31) - 1)
    return x, cell, axes, (snd, rcv, shift)


@pytest.mark.parametrize("n", [1537, 4097])
def test_mixed_lane_reference(n):
    x, c, axes, (snd, rcv, shift) = _case(n)
    z = np.zeros((1, 3))
    tab, _ = _nl_table(c, np.linalg.inv(c), axes, z, z, np.ones(1, bool), 6., n)
    np.testing.assert_array_equal(tab["n"], [[21, 5, 5]])
    np.testing.assert_array_equal(tab["reach"], [[2, 2, 2]])
    box = c[0].diagonal()
    d = x[:16][None, :, :] - x[:, None, :]
    q = -np.rint(d / box)
    hit = np.linalg.norm(d + box * q, axis=2) < 6.
    assert np.unique(16 * snd + rcv).size == hit.sum() == 256
    assert hit[snd, rcv].all()
    np.testing.assert_array_equal(q[snd, rcv], shift)


@pytest.mark.parametrize("n", [1537, 4097])
def test_mixed_lanes_and_wrap(monkeypatch, n):
    x, c, axes, expected = _case(n)
    with torch.cuda.stream(torch.cuda.Stream()):
        pos = torch.as_tensor(x, device="cuda")
        sys = torch.zeros(n, dtype=torch.int64, device="cuda")

        def run(**kwargs):
            return _cuda_nl_search(pos, c, axes, 6., sys, receiver_limit=16,
                                   self_interaction=True, trusted_system=True, **kwargs)

        for enabled in ("1", "0"):
            monkeypatch.setenv("TM_NL_FUSE_SMALL", enabled)
            for tensor, ref in zip(run(), expected):
                assert tensor.dtype == torch.int32
                np.testing.assert_array_equal(tensor.cpu().numpy(), ref)
            cells = {}
            assert run(cells=cells, counts_only=True) == (None, None, None)
            assert cells["n_edges"] == 256
            np.testing.assert_array_equal(cells["counts"].cpu().numpy(), np.r_[np.full(16, 16), np.zeros(n - 16)])
            assert not cells["ghost_counts"].any().item()
            pos[1, 0] -= 64.
            with pytest.raises(RuntimeError, match="image shift exceeds int32"):
                run()
            pos[1, 0] += 64.
            pos[0, 0] += 64.
            with pytest.raises(RuntimeError, match="periodic wrap count exceeds int32"):
                run()
            pos[0, 0] -= 64.


@pytest.mark.parametrize("n", [8193, 131071, 1024**2 - 1023, 1024**2, 1024**2 + 1])
def test_tile_totals_and_canaries(n):
    # Every tile starts with a nonzero count. Stress the carry and a short
    # final tile without overflowing any signed 64-bit intermediate sum.
    counts = np.zeros(n, dtype=np.int64)
    counts[::1024] = (1 << 33) + 1
    counts[1023::1024] += 7
    counts[-1] += 19
    counts[n // 2] += np.iinfo(np.int64).max - counts.sum()
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        src = torch.as_tensor(counts, device="cuda")
        starts = src.new_full((n + 2,), -7)
        status = src.new_full((6,), -1)
        _core.nl_scan(n, src.data_ptr(), starts.data_ptr() + 8, status.data_ptr() + 8, st.cuda_stream)
        out = starts.cpu().numpy()
        assert out[0] == out[-1] == -7
        assert status.tolist() == [-1, -1, np.iinfo(np.int64).max, -1, -1, -1]
        np.testing.assert_array_equal(out[1:-1], np.cumsum(counts) - counts)
        np.testing.assert_array_equal(src.cpu().numpy(), counts)


@pytest.mark.parametrize("n", [1537, 4097, 8192, 15402, 15403, 131071, 131072, 131073])
def test_workspace_recycle(monkeypatch, n):
    # Sparse, partially filled lattice. All unique nearest neighbours are 5 Å
    # away, the next shell is farther than 7 Å, and there are no boundary images.
    side = int(np.ceil(n ** (1 / 3)))
    cell = np.eye(3)[None] * ((side + 2) * 5.)
    x = (np.indices((side,) * 3).reshape(3, -1).T[:n] * 5. + 1.).copy()
    axes = np.ones((1, 3), dtype=bool)
    original = torch.cuda.current_device()
    dev = torch.device("cuda", (original + 1) % torch.cuda.device_count())
    with torch.cuda.stream(torch.cuda.Stream(device=dev)):
        pos = torch.as_tensor(x, device=dev)
        system = torch.zeros(n, dtype=torch.int64, device=dev)
        prep = {}

        def run():
            return _cuda_nl_search(pos, cell, axes, 6., system, trusted_system=True, prep=prep)

        monkeypatch.setenv("TM_NL_FUSE_SMALL", "0")
        ref = [t.cpu().numpy() for t in run()]
        monkeypatch.setenv("TM_NL_FUSE_SMALL", "1")
        # Release temporary tensors and ask for same-sized allocations on the
        # same stream before reading the fill. A foreign-stream fill can race.
        bytes_ = 7 * ((8 * n + 255) & ~255) + 12 * n
        for _ in range(3):
            got = run()
            trash = torch.empty(bytes_, dtype=torch.uint8, device=dev)
            trash.fill_(0xa5)
            for tensor, expected in zip(got, ref):
                np.testing.assert_array_equal(tensor.cpu().numpy(), expected)
            del trash, got
    assert torch.cuda.current_device() == original
