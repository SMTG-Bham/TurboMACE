"""One workspace for CUDA engines that compute one after the other (share_workspace: Committee and SumModel): the bits of
separate workspaces, replayed graphs, and the memory of one model."""

import gc

import numpy as np
import pytest

from support.devices import requires_cuda
from support.helpers import make_model, sample_structures
from turbomace import Committee, SumModel, load
from turbomace.export.mace_export import export_model

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module")
def programs():
    """Two seeds of one model, a shorter cutoff, and another model size: blocks of equal and of different sizes."""
    return [export_model(make_model(seed=0)), export_model(make_model(seed=1)),
            export_model(make_model(seed=2, r_max=3.7)), export_model(make_model(seed=3, hidden="16x0e"))]


def _load(programs, precision, rows=0):
    models = [load(p, device="cuda", precision=precision) for p in programs]
    for m in models:
        m.engine.auto_tile, m.engine.tile_rows = False, rows
    return models


def _held(model):
    rep = model.engine.memory_report()
    return sum(rep[k] for k in ("node_values", "edge_values", "edge_geometry", "tile_arena", "tile_edges"))


def _same(a, b):
    assert set(a) == set(b)
    for k in a:
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


@pytest.mark.parametrize("rows", [0, 64])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_committee_keeps_one_workspace_and_its_bits(programs, precision, rows, monkeypatch):
    structures = [a * (2, 2, 2) for a in sample_structures()[:2]]
    monkeypatch.setenv("TM_SHARE_WORKSPACE", "0")
    apart = Committee(_load(programs, precision, rows))
    monkeypatch.delenv("TM_SHARE_WORKSPACE")
    shared = Committee(_load(programs, precision, rows))
    for step in range(4):
        for i, a in enumerate(structures):
            a.rattle(0.01, seed=10 * step + i)
        batch = structures if step % 2 else structures[:1]  # (the graph, and the size of every block, changes)
        _same(shared.compute(batch), apart.compute(batch))
    assert all(_held(m) > 0 for m in apart.models)
    assert [_held(m) > 0 for m in shared.models] == [False] * 3 + [True]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_members_replay_their_graphs_in_one_workspace(programs, precision):
    """Steps on one list: the blocks go round without a new plan, so each member launches its captured graph."""
    a = sample_structures()[0] * (2, 2, 2)
    alone, members = _load(programs[:2], precision), _load(programs[:2], precision)
    SumModel(*members)
    for step in range(12):
        a.rattle(0.002, seed=step)
        for m, ref in zip(members, alone):
            _same(m.compute(a, skin=0.5), ref.compute(a, skin=0.5))
    for m, ref in zip(members, alone):
        now, want = m.engine.memory_report(), ref.engine.memory_report()
        # (the second round finds blocks of another size once)
        assert now["cuda_graph_captures"] <= want["cuda_graph_captures"] + 1
        assert now["cuda_graph_replays"] >= want["cuda_graph_replays"] - 2
        assert now["cuda_graph_replays"] > 0 or want["cuda_graph_replays"] == 0


def test_md_of_a_committee(programs, monkeypatch):
    from turbomace.md import MD, NVE

    runs = []
    for share in ("0", "1"):
        monkeypatch.setenv("TM_SHARE_WORKSPACE", share)
        md = MD(Committee(_load(programs, "fp64")), ensemble=NVE(), log_interval=5)
        runs.append(md.run([a * (2, 1, 1) for a in sample_structures()[:2]], temperature=600, steps=25))
    for a, b in zip(*runs):
        assert not a.failed and np.array_equal(a.atoms.positions, b.atoms.positions)
        assert np.array_equal(a.log["force_dev"], b.log["force_dev"])


def test_members_alone_released_and_deleted(programs):
    """A member may also be called by itself, free the workspace or go away at any time."""
    a = sample_structures()[0] * (2, 2, 2)
    want = [m.compute(a) for m in _load(programs, "fp64")]
    members = _load(programs, "fp64")
    committee = Committee(members)
    committee.compute(a)
    _same(members[1].compute(a), want[1])
    _same(members[1].compute(a), want[1])
    members[0].engine.release_workspace()  # (another member holds it)
    assert not any(m.engine.memory_report()["node_values"] for m in members)
    _same(members[2].compute(a), want[2])
    other = SumModel(members[2], load(programs[0], device="cuda", precision="fp32"))  # (no fp32 partner)
    del committee, members[2], other
    gc.collect()
    for m, w in zip(members, (want[0], want[1], want[3])):
        _same(m.compute(a), w)


def test_blocks_come_back_smaller_or_not_at_all(programs):
    """A member plans anew when the blocks of its last call were freed since, even if smaller ones have their addresses."""
    small = sample_structures()[0]
    a = small * (3, 3, 3)
    ref = _load(programs[:1], "fp64")[0]
    first, second = members = _load([programs[0]] * 2, "fp64")
    SumModel(*members)
    for step in range(3):
        for _ in range(3):  # (on one list, so that the plan and a captured graph are kept)
            a.rattle(0.002, seed=step)
            _same(first.compute(a, skin=0.5), ref.compute(a, skin=0.5))
        second.compute(a)
        second.engine.release_workspace()
        if step:
            second.compute(small)
        assert _held(first) == 0
        _same(first.compute(a, skin=0.5), ref.compute(a, skin=0.5))
    second.compute(a)
    members.clear()
    del second
    gc.collect()
    _same(first.compute(a, skin=0.5), ref.compute(a, skin=0.5))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_calls_are_those_of_the_members(programs, precision, monkeypatch):
    """Each member finds its neighbours as its own compute() does: on the GPU from 128 atoms, with no list from the host.
    Where a small call does take one from the host, it is the same for all members."""
    from turbomace import neighbors

    large = [a * n for a, n in zip(sample_structures(), ((3, 3, 2), (4, 4, 4)))]  # 288 and 128 atoms
    small, hosts = sample_structures()[:2], []
    alone = _load(programs[:2], precision)
    committee = Committee(_load(programs[:2], precision))

    def host_list(*args, **kwargs):
        hosts.append(args)
        return build_graph(*args, **kwargs)

    build_graph = neighbors.build_graph
    for arg, most in ((large[0], 0), (large[:1], 0), (large, 0), (small[0], 1), (small[:1], 1), (small, 1)):
        want = [m.compute(arg, node_energy=True) for m in alone]
        hosts.clear()
        with monkeypatch.context() as mp:
            mp.setattr(neighbors, "build_graph", host_list)
            got = committee.compute(arg, node_energy=True)
        assert len(hosts) <= most
        for k in ("energy", "forces", "stress", "node_energy"):
            comm = np.stack([np.asarray(r[k], dtype=np.float64) for r in want])
            assert np.array_equal(got[k + "_comm"], comm) and np.array_equal(got[k], comm.mean(0))
