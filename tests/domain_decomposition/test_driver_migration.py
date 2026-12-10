"""Atom migration, redistribution, the id check and per-rank checkpoints of the domain driver, on the CPU.

The ranks are threads of one process (``support.thread_comm``) and each rank's domain is a stand-in holding only
what ``_migrate``, ``_redistribute`` and ``checkpoint`` read (atoms, grid, comm and the neighbour ranks).
"""

import copy
import json
import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from support.thread_comm import run_ok, run_ranks
from turbomace.domain_decomposition.driver import _migrate, _redistribute, check_ids, checkpoint, restart
from turbomace.domain_decomposition.grid import Grid
from turbomace.domain_decomposition.system import DistributedAtoms

f64 = torch.float64


def _atoms(grid, rank, ids, x):
    """Atoms ``ids`` at ``(x, 5, 5)`` with per-id velocities, numbers, masses and an extra array, all derived from
    the id so they can be checked wherever the atom ends up."""
    ids = torch.tensor(ids, dtype=torch.int64)
    n = len(ids)
    pos = torch.tensor([[xi, 5.0, 5.0] for xi in x], dtype=f64).reshape(n, 3)
    at = DistributedAtoms(grid, rank, ids, pos, 1 + ids, 1.0 + ids.to(f64),
                          velocities=torch.stack([ids.to(f64), -ids.to(f64), 0.5 * ids.to(f64)], 1))
    at.extra = {"xi": 10.0 * ids.to(f64)[:, None].repeat(1, 2)}
    return at


def _domain(grid, comm, atoms):
    send, recv, _ = grid.neighbours(comm.rank)
    return SimpleNamespace(atoms=atoms, comm=comm, grid=grid, send_rank=send, recv_rank=recv)


def _check_arrays_follow_ids(at, moved=None):
    ids = at.ids.to(f64)
    assert torch.equal(at.numbers, 1 + at.ids)
    assert torch.equal(at.masses, 1.0 + ids)
    assert torch.equal(at.velocities, torch.stack([ids, -ids, 0.5 * ids], 1))
    assert torch.equal(at.extra["xi"], 10.0 * ids[:, None].repeat(1, 2))
    if moved is not None:
        assert torch.equal(moved["state"], 3.0 * ids)


def test_migrate_sends_atoms_across_both_faces_to_the_same_peer():
    """Two slabs along x: both directions of each rank lead to the other rank. Atoms that crossed the inner face
    and the periodic face arrive with their velocities, numbers, masses, extra arrays (the atoms' own and the
    caller's) and image counters, after the atoms that stayed, in direction order."""
    grid = Grid(np.eye(3) * 20.0, 2, 4.0, dims=(2, 1, 1))
    # rank 0 owns x in [0, 10): id 1 crossed into rank 1's slab, id 2 across the periodic face (x = -0.2 wraps to
    # 19.8, one period down); rank 1 owns [10, 20): id 4 crossed down, id 5 across the periodic face (20.1 -> 0.1)
    start = {0: ([0, 1, 2], [2.0, 9.0, 0.3]), 1: ([3, 4, 5], [12.0, 11.0, 19.5])}
    moved_to = {0: [2.0, 10.3, -0.2], 1: [12.0, 9.8, 20.1]}

    def rank_main(rank, comm):
        at = _atoms(grid, rank, *start[rank])
        at.positions = torch.tensor([[x, 5.0, 5.0] for x in moved_to[rank]], dtype=f64)  # moved since the build
        dom = _domain(grid, comm, at)
        moved = _migrate(dom, {"state": 3.0 * at.ids.to(f64)})
        return at, moved

    (a0, m0), (a1, m1) = run_ok(2, rank_main)
    assert a0.ids.tolist() == [0, 4, 5] and a1.ids.tolist() == [3, 1, 2]
    for at, moved, rank in ((a0, m0, 0), (a1, m1, 1)):
        _check_arrays_follow_ids(at, moved)
        assert bool((grid.owner(at.frac()) == rank).all())
    pos = {i: p[0] for at in (a0, a1) for i, p in zip(at.ids.tolist(), at.positions.tolist())}
    image = {i: m for at in (a0, a1) for i, m in zip(at.ids.tolist(), at.image[:, 0].tolist())}
    assert pos == pytest.approx({0: 2.0, 1: 10.3, 2: 19.8, 3: 12.0, 4: 9.8, 5: 0.1})
    assert image == {0: 0, 1: 0, 2: -1, 3: 0, 4: 0, 5: 1}


def test_migrate_with_nothing_to_move_keeps_the_atoms():
    grid = Grid(np.eye(3) * 20.0, 2, 4.0, dims=(2, 1, 1))

    def rank_main(rank, comm):
        at = _atoms(grid, rank, [2 * rank, 2 * rank + 1], [10.0 * rank + 1.0, 10.0 * rank + 9.0])
        assert _migrate(_domain(grid, comm, at)) == {}
        return at.ids.tolist()

    assert run_ok(2, rank_main) == [[0, 1], [2, 3]]


def test_migrate_raises_for_an_atom_beyond_the_neighbouring_domains():
    """Four slabs along x: an atom of rank 0 that jumped into rank 2's slab cannot be sent to a neighbour."""
    grid = Grid(np.eye(3) * 40.0, 4, 4.0, dims=(4, 1, 1))

    def rank_main(rank, comm):
        x = [10.0 * rank + 5.0] if rank else [25.0]
        _migrate(_domain(grid, comm, _atoms(grid, rank, [rank], x)))

    _, errors = run_ranks(4, rank_main)
    assert isinstance(errors[0], RuntimeError) and "further than a neighbouring domain" in str(errors[0])
    assert all(isinstance(errors[r], threading.BrokenBarrierError) for r in (1, 2, 3))


@pytest.mark.parametrize("parts, ok", [
    ({0: [0, 1, 2], 1: [3, 4]}, True),
    ({0: [4, 2, 0], 1: [3, 1]}, True),
    ({0: [0, 1], 1: [3, 4]}, False),       # id 2 lost
    ({0: [0, 1, 2], 1: [2, 3, 4]}, False),  # id 2 on both ranks
    ({0: [0, 0], 1: [3, 3]}, False),       # same count and id sum as 0..3: only the sum of squares differs
])
def test_check_ids_over_ranks(parts, ok):
    def rank_main(rank, comm):
        check_ids(SimpleNamespace(ids=torch.tensor(parts[rank], dtype=torch.int32)), comm)

    _, errors = run_ranks(2, rank_main)
    if ok:
        assert not errors
    else:
        assert set(errors) == {0, 1}  # every rank sees the same sums and raises
        assert all(isinstance(e, RuntimeError) and "exactly once" in str(e) for e in errors.values())


def test_redistribute_after_the_cuts_move():
    """Three slabs along x with uneven cuts: every atom goes to its owner under the new cuts (also two slabs away),
    grouped by the rank it came from, with all its arrays."""
    grid0 = Grid(np.eye(3) * 30.0, 3, 4.0, dims=(3, 1, 1))
    x = {0: [1.0, 5.0, 9.0], 1: [11.0, 15.0, 19.0], 2: [21.0, 25.0, 29.0, 31.0]}  # 31 wraps to 1
    new_cuts = [np.array([0.0, 0.2, 0.55, 1.0]), np.array([0.0, 1.0]), np.array([0.0, 1.0])]  # x: 6, 16.5

    def rank_main(rank, comm):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run
        ids = list(range(3 * rank, 3 * rank + len(x[rank])))
        at = _atoms(grid, rank, ids, x[rank])
        dom = _domain(grid, comm, at)
        grid.set_cuts(new_cuts)
        moved = _redistribute(dom, {"state": 3.0 * at.ids.to(f64)})
        return at, moved

    out = run_ok(3, rank_main)
    got = [at.ids.tolist() for at, _ in out]
    # x of ids 0..9: 1 5 9 11 15 19 21 25 29 1(wrapped, image 1)
    assert got == [[0, 1, 9], [2, 3, 4], [5, 6, 7, 8]]
    for rank, (at, moved) in enumerate(out):
        _check_arrays_follow_ids(at, moved)
        assert bool((at.grid.owner(at.frac()) == rank).all()) and not at.grid.uniform
    a0 = out[0][0]
    assert a0.image[:, 0].tolist() == [0, 0, 1] and a0.positions[2, 0].item() == pytest.approx(1.0)


def test_checkpoint_keeps_the_newest_steps_and_restarts_from_latest(tmp_path):
    """``checkpoint`` writes each rank's part and rank 0's extra files into ``step<step>``, points ``latest`` at
    it and keeps ``keep`` step directories; ``restart`` reads the latest one back, atom for atom."""
    grid = Grid(np.eye(3) * 20.0, 2, 4.0, dims=(2, 1, 1))
    d = str(tmp_path / "ck")
    os.makedirs(d)
    with open(os.path.join(d, "notes.txt"), "w") as f:  # not a step directory: left alone
        f.write("x")

    def rank_main(rank, comm):
        at = _atoms(grid, rank, [2 * rank, 2 * rank + 1], [10.0 * rank + 1.0, 10.0 * rank + 9.0])
        dom = SimpleNamespace(atoms=at, comm=comm)
        listing = []
        for step, keep in ((5, 2), (10, 2), (15, 2), (20, 2)):
            at.positions = at.positions + 0.01 * step
            checkpoint(dom, d, step, keep=keep, files={"ensemble": {"step": step, "rank": rank}})
            comm.allreduce(torch.zeros(1))
            listing.append(sorted(os.listdir(d)))
            comm.allreduce(torch.zeros(1))
        back, step = restart(d, grid, rank, "cpu")
        return at, back, step, listing

    out = run_ok(2, rank_main)
    listing = out[0][3]
    assert listing[0] == ["latest", "notes.txt", "step0000000005"]
    assert listing[1] == ["latest", "notes.txt", "step0000000005", "step0000000010"]
    assert listing[3] == ["latest", "notes.txt", "step0000000015", "step0000000020"]
    with open(os.path.join(d, "latest")) as f:
        assert f.read() == "step0000000020\n"
    with open(os.path.join(d, "step0000000020", "ensemble")) as f:
        assert json.load(f) == {"step": 20, "rank": 0}  # rank 0 writes the files
    assert not [n for n in os.listdir(os.path.join(d, "step0000000020")) if n.endswith(".tmp")]
    for at, back, step, _ in out:
        assert step == 20 and back.restored
        for k in ("ids", "positions", "image", "velocities", "numbers", "masses"):
            assert torch.equal(getattr(back, k), getattr(at, k)), k
        assert torch.equal(back.extra["xi"], at.extra["xi"])

    # keep=1 (the default): only the newest step directory stays
    def again(rank, comm):
        at = _atoms(grid, rank, [2 * rank, 2 * rank + 1], [10.0 * rank + 1.0, 10.0 * rank + 9.0])
        checkpoint(SimpleNamespace(atoms=at, comm=comm), d, 25)

    run_ok(2, again)
    assert sorted(os.listdir(d)) == ["latest", "notes.txt", "step0000000025"]


def test_restart_from_a_plain_save_directory(tmp_path):
    """Without ``latest`` the directory itself is a :meth:`DistributedAtoms.save` directory."""
    grid = Grid(np.eye(3) * 20.0, 2, 4.0, dims=(2, 1, 1))
    d = str(tmp_path / "saved")
    for rank in (0, 1):
        _atoms(grid, rank, [2 * rank, 2 * rank + 1], [10.0 * rank + 1.0, 10.0 * rank + 9.0]).save(d, step=3)
    for rank in (0, 1):
        back, step = restart(d, grid, rank, "cpu")
        assert step == 3 and back.ids.tolist() == [2 * rank, 2 * rank + 1]
        _check_arrays_follow_ids(back)
