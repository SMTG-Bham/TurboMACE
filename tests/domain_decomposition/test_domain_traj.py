"""Per-rank trajectory files (turbomace.domain_decomposition.traj): every rank appends its own atoms, read_frames
gathers the ranks' records of each step back into id order, and a restart cuts the frames written after the
checkpoint (and a torn last record) before it appends."""

import os

import numpy as np
import pytest


def _structure():
    """A rattled copper box with velocities and some atoms outside the cell, so the image counters are not zero."""
    from ase.build import bulk

    a = bulk("Cu", "fcc", a=3.6, cubic=True) * (4, 2, 2)
    a.rattle(0.05, seed=1)
    rng = np.random.default_rng(4)
    shift = rng.integers(-1, 2, size=(len(a), 3)) * np.diag(a.cell.array)
    a.positions = a.positions + shift  # unwrapped: some atoms one period out on any axis
    a.set_velocities(rng.normal(size=(len(a), 3)) * 0.01)
    return a


def _ranks(a, with_velocities=True):
    """The structure on a 2x1x1 grid: one DistributedAtoms per rank (CPU)."""
    from turbomace.domain_decomposition import DistributedAtoms, Grid

    if not with_velocities:
        a = a.copy()
        del a.arrays["momenta"]
    grid = Grid(a.cell.array, 2, 2.0, dims=(2, 1, 1))
    return [DistributedAtoms.from_replicated(a, grid, r, "cpu") for r in range(2)]


def _move(parts, dx, dv):
    """Advance every rank's atoms (positions re-wrapped, so atoms may cross the cell and change image)."""
    for p in parts:
        p.positions = p.positions + dx
        p.wrap()
        if p.velocities is not None:
            p.velocities = p.velocities + dv


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("velocities", [False, True])
def test_two_ranks_round_trip_in_id_order(tmp_path, precision, velocities):
    import torch

    from turbomace.domain_decomposition.traj import TrajectoryWriter, iter_rank_frames, read_frames

    a = _structure()
    parts = _ranks(a, with_velocities=velocities)
    assert all(0 < len(p) < len(a) for p in parts)
    writers = [TrajectoryWriter(str(tmp_path / "traj"), p.rank, precision=precision, velocities=velocities)
               for p in parts]
    dt = np.float64 if precision == "fp64" else np.float32
    steps, want_pos, want_vel = [0, 5, 10], [], []
    pos, vel = a.positions.copy(), a.get_velocities()
    for k, step in enumerate(steps):
        if k:
            dx, dv = 7.3 * k, 0.002 * k  # 7.3 A moves atoms across the 14.4 A cell
            _move(parts, dx, dv)
            pos, vel = pos + dx, vel + dv
        want_pos.append(pos.copy())
        want_vel.append(vel.copy())
        for w, p in zip(writers, parts):
            w.write(step, p)
    for w in writers:
        w.close()
        w.close()  # closing twice is harmless
    assert sorted(os.listdir(tmp_path / "traj")) == ["rank000000.tmtraj", "rank000001.tmtraj"]

    frames = list(read_frames(str(tmp_path / "traj")))
    assert [f[0] for f in frames] == steps
    atol = 1e-12 if precision == "fp64" else 1e-5 * np.abs(pos).max()
    for (step, p, v), wp, wv in zip(frames, want_pos, want_vel):
        assert p.dtype == dt and p.shape == (len(a), 3)
        np.testing.assert_allclose(p, wp, rtol=0, atol=atol)
        if velocities:
            assert v.dtype == dt
            np.testing.assert_allclose(v, wv, rtol=0, atol=1e-12 if precision == "fp64" else 1e-7)
        else:
            assert v is None
    assert np.any(np.abs(frames[-1][1] - frames[0][1]) > 14.0)  # unwrapped: no jump back into the cell

    # one rank's file holds exactly that rank's atoms, in its own order
    for w, p in zip(writers, parts):
        recs = list(iter_rank_frames(w.path))
        assert [r[0] for r in recs] == steps
        for step, ids, rp, rv in recs:
            assert np.array_equal(ids, p.ids.numpy())
            assert (rv is None) == (not velocities)
        unwrapped = (p.positions + p.image.double() @ torch.as_tensor(p.grid.cell)).numpy()
        assert np.array_equal(recs[-1][2], unwrapped.astype(dt))


def _write_steps(directory, rank, parts, steps, **kw):
    from turbomace.domain_decomposition.traj import TrajectoryWriter

    w = TrajectoryWriter(str(directory), rank, **kw)
    for s in steps:
        w.write(s, parts[rank])
    w.close()
    return w.path


def _record_size(n, item, velocities):
    return 32 + 8 * n + 3 * item * n * (2 if velocities else 1)


def test_reopen_cuts_frames_after_first_step_and_a_torn_record(tmp_path):
    from turbomace.domain_decomposition.traj import TrajectoryWriter, _scan, iter_rank_frames

    parts = _ranks(_structure())
    n = len(parts[0])
    rec = _record_size(n, 8, True)
    path = _write_steps(tmp_path, 0, parts, [0, 10, 20, 30], precision="fp64", velocities=True)
    assert os.path.getsize(path) == 4 * rec
    complete = os.path.getsize(path)

    # a killed job left half a record: a valid header whose data runs past the end of the file
    header = np.array([0x4A5254544D, 40, n, 3], dtype=np.int64).tobytes()
    with open(path, "ab") as f:
        f.write(header + b"\x01" * (rec // 2))
    frames, end = _scan(path)
    assert [s for _, s in frames] == [0, 10, 20, 30] and end == complete
    assert [f[0] for f in iter_rank_frames(path)] == [0, 10, 20, 30]

    # restart from the step-20 checkpoint: step 30 (and the torn record) are cut, then step 30 is written again
    w = TrajectoryWriter(str(tmp_path), 0, precision="fp64", velocities=True, first_step=20)
    assert os.path.getsize(path) == 3 * rec
    w.write(30, parts[0])
    w.close()
    assert [f[0] for f in iter_rank_frames(path)] == [0, 10, 20, 30]
    assert os.path.getsize(path) == complete

    # a restart past every frame only drops the torn tail; bytes that are not a record header end the scan too
    with open(path, "ab") as f:
        f.write(b"\x00" * 40)
    assert [s for s, *_ in iter_rank_frames(path)] == [0, 10, 20, 30]
    TrajectoryWriter(str(tmp_path), 0, precision="fp64", velocities=True, first_step=1000).close()
    assert os.path.getsize(path) == complete

    # a restart from step 0 keeps only the first frame
    TrajectoryWriter(str(tmp_path), 0, precision="fp64", velocities=True, first_step=0).close()
    assert [f[0] for f in iter_rank_frames(path)] == [0] and os.path.getsize(path) == rec


def test_fp32_record_layout(tmp_path):
    """The documented layout: a 32-byte int64 header (magic, step, atom count, flags) then ids and positions."""
    parts = _ranks(_structure(), with_velocities=False)
    path = _write_steps(tmp_path, 1, parts, [7], precision="fp32")
    n = len(parts[1])
    raw = open(path, "rb").read()
    assert len(raw) == _record_size(n, 4, False)
    magic, step, count, flags = np.frombuffer(raw[:32], dtype=np.int64)
    assert (magic, step, count, flags) == (0x4A5254544D, 7, n, 0)
    assert np.array_equal(np.frombuffer(raw[32:32 + 8 * n], dtype=np.int64), parts[1].ids.numpy())


def test_errors(tmp_path):
    from turbomace.domain_decomposition.traj import TrajectoryWriter, read_frames

    with pytest.raises(ValueError, match="precision"):
        TrajectoryWriter(str(tmp_path / "x"), 0, precision="fp16")
    assert not (tmp_path / "x").exists()
    with pytest.raises(FileNotFoundError, match="no rank"):
        next(read_frames(str(tmp_path)))

    parts = _ranks(_structure())
    _write_steps(tmp_path / "short", 0, parts, [0, 10])  # rank 1 stopped a frame early
    _write_steps(tmp_path / "short", 1, parts, [0])
    it = read_frames(str(tmp_path / "short"))
    assert next(it)[0] == 0
    with pytest.raises(ValueError, match="same steps"):
        next(it)

    _write_steps(tmp_path / "skew", 0, parts, [0, 10])  # the ranks disagree on the second step
    _write_steps(tmp_path / "skew", 1, parts, [0, 20])
    it = read_frames(str(tmp_path / "skew"))
    next(it)
    with pytest.raises(ValueError, match="same steps"):
        next(it)
