"""MultiHPU without a card: CPU shares (#157), the core held back for the caller (#407), shares sent as arrays (#406)."""
import os

import pytest
from turbomace.gaudi.multi import caller_reserve, cpu_shares


def _topology(tmp_path, siblings):
    """A fake /sys/devices/system/cpu: ``siblings`` maps each CPU to its core's thread_siblings_list text."""
    for c, text in siblings.items():
        d = tmp_path / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(text + "\n")
    return str(tmp_path)


def _sol(tmp_path, n_cores=8):
    """Sol Gaudi numbering scaled down: CPU i and i + n_cores are the two threads of core i."""
    sib = {}
    for i in range(n_cores):
        sib[i] = sib[i + n_cores] = f"{i},{i + n_cores}"
    return _topology(tmp_path, sib)


def _flat(shares):
    return sorted(c for s in shares for c in s)


def test_whole_node_keeps_siblings_together(tmp_path):
    root = _sol(tmp_path)
    # one thread per core by default; the plain cut of the numbers would give worker 1 the siblings of worker 0's
    assert cpu_shares(range(16), 2, root) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    shares = cpu_shares(range(16), 2, root, siblings=True)
    assert shares == [[0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7, 12, 13, 14, 15]]
    assert _flat(shares) == list(range(16))


def test_partial_booking_of_whole_cores(tmp_path):
    root = _sol(tmp_path)
    cpus = [0, 1, 2, 3, 8, 9, 10, 11]  # Slurm CR_CORE: 4 cores with both threads
    assert cpu_shares(cpus, 2, root) == [[0, 1], [2, 3]]
    assert cpu_shares(cpus, 2, root, siblings=True) == [[0, 1, 8, 9], [2, 3, 10, 11]]
    assert cpu_shares(cpus, 4, root, siblings=True) == [[0, 8], [1, 9], [2, 10], [3, 11]]


def test_uneven_cores_and_one_thread_per_core(tmp_path):
    root = _sol(tmp_path)
    assert cpu_shares(range(8), 3, root) == [[0, 1], [2, 3, 4], [5, 6, 7]]  # siblings not allowed: cores alone
    shares = cpu_shares([0, 1, 2, 8, 9, 10], 2, root, siblings=True)
    assert shares == [[0, 8], [1, 2, 9, 10]]
    assert cpu_shares([0, 1, 2, 8, 9, 10], 2, root) == [[0], [1, 2]]
    assert all(set(a).isdisjoint(b) for i, a in enumerate(shares) for b in shares[i + 1:])


def test_fallbacks(tmp_path):
    root = _sol(tmp_path)
    # fewer cores than shares: the earlier contiguous cut of the CPU numbers
    assert cpu_shares([0, 8, 1, 9], 4, root) == [[0], [1], [8], [9]]
    # fewer CPUs than shares: every worker gets them all
    assert cpu_shares([0, 1], 3, root) == [[0, 1]] * 3
    # unreadable topology: contiguous cut
    assert cpu_shares(range(6), 2, str(tmp_path / "missing")) == [[0, 1, 2], [3, 4, 5]]


@pytest.mark.skipif(not os.path.exists("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list"),
                    reason="no sysfs CPU topology")
def test_real_topology_partitions_the_affinity():
    cpus = sorted(os.sched_getaffinity(0))
    for k in (1, 2, 3):
        shares = cpu_shares(cpus, k, siblings=True)
        assert len(shares) == k
        if len(cpus) >= k:
            assert _flat(shares) == cpus
            one = cpu_shares(cpus, k)
            assert all(one) and all(set(a).isdisjoint(b) for i, a in enumerate(one) for b in one[i + 1:])


def _no_smt(tmp_path, n_cores=8):
    """One thread per core (no hyperthreading, or a booking of one thread per core): every CPU its own core."""
    return _topology(tmp_path, {i: str(i) for i in range(n_cores)})


def test_caller_reserve_holds_back_a_core_when_shares_cover_every_cpu(tmp_path):
    root = _no_smt(tmp_path)
    assert caller_reserve(range(8), 2, root) == [7]
    assert cpu_shares([c for c in range(8) if c != 7], 2, root) == [[0, 1, 2], [3, 4, 5, 6]]
    assert caller_reserve(range(8), 7, root) == [7]  # 7 workers on 7 cores, the caller on the 8th
    assert caller_reserve(range(8), 8, root) == []  # holding one back would leave a worker without a core
    assert caller_reserve(range(4), 1, root) == [3]


def test_caller_reserve_keeps_whole_cores(tmp_path):
    root = _sol(tmp_path)
    # siblings free (Sol's default split, one CPU per core): nothing held back, the caller runs on them
    assert caller_reserve(range(16), 2, root) == []
    assert caller_reserve([0, 1, 2, 3, 8, 9, 10, 11], 2, root) == []
    # only one thread of each core allowed: the shares cover every CPU, so the last core is held back
    assert caller_reserve([0, 1, 2, 3], 2, root) == [3]
    # fewer CPUs than shares, or unreadable topology with too few CPUs: nothing to hold back
    assert caller_reserve([0, 1], 3, root) == []
    assert caller_reserve(range(3), 2, str(tmp_path / "missing")) == [2]
    assert caller_reserve(range(2), 2, str(tmp_path / "missing")) == []


def test_pack_structures_round_trip():
    """MultiHPU sends a share as arrays (#406); the worker's structures must be the caller's."""
    import numpy as np
    from ase.build import bulk, molecule
    from turbomace.gaudi.multi import pack_structures, unpack_structures

    a = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    a.rattle(0.05, seed=1)
    b = molecule("H2O")
    b.info.update(charge=-1, spin=2)
    c = bulk("Si", "diamond", a=5.43)
    c.pbc = (True, True, False)
    items = [a, b, c]
    back = unpack_structures(pack_structures(items))
    assert len(back) == 3
    for x, y in zip(items, back):
        assert np.array_equal(x.positions, y.positions) and np.array_equal(x.numbers, y.numbers)
        assert np.array_equal(x.cell.array, y.cell.array) and np.array_equal(x.pbc, y.pbc)
        assert x.info == y.info


def test_work_estimate_tells_dense_from_sparse():
    """MultiHPU splits batches by estimated edges as well as atoms (#408)."""
    import numpy as np
    from ase import Atoms
    from ase.build import bulk, molecule
    from turbomace.gaudi.multi import EDGE_COST, work_estimate
    from turbomace.multi_gpu import split_by_work

    dense = bulk("Cu", "fcc", a=3.61, cubic=True) * (6, 6, 6)  # 864 atoms, 78 edges per atom within 6 A
    rng = np.random.default_rng(0)
    gas = Atoms("Cu864", positions=rng.uniform(0, 40, (864, 3)), cell=[40] * 3, pbc=True)  # 12 per atom
    w = work_estimate([dense, gas], 6.0)
    assert abs((w[0] - 864) / EDGE_COST / 864 - 78) < 2 and abs((w[1] - 864) / EDGE_COST / 864 - 12.1) < 0.5
    h2o = molecule("H2O")  # no periodicity: at most n (n - 1) edges
    assert work_estimate([h2o], 6.0)[0] <= 3 + EDGE_COST * 6 + 1e-12
    slab = dense.copy()
    slab.pbc = (True, True, False)
    assert 864 < work_estimate([slab], 6.0)[0] < w[0] * 1.5
    # dense and sparse interleaved: atom counts give one card every dense cell, the estimate does not
    batch = [dense, gas] * 4
    by_atoms = split_by_work([len(a) for a in batch], 2)
    assert {0, 2, 4, 6} in [set(g) for g in by_atoms]
    by_work = split_by_work(work_estimate(batch, 6.0), 2)
    assert all(sum(1 for i in g if i % 2 == 0) == 2 for g in by_work)


def test_work_estimate_degenerate_cell():
    from ase import Atoms
    from turbomace.gaudi.multi import work_estimate

    a = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[0, 0, 0], pbc=True)
    assert work_estimate([a], 6.0)[0] == 2


def test_merge_relax_stats():
    """A card's RelaxStats over several chunks (#408): counters add, lists join, the limit is the larger."""
    from turbomace.gaudi.multi import _merge_stats
    from turbomace.relax import RelaxStats

    a = RelaxStats(steps=10, rebuilds=1, skin=0.5, wall=1.0, max_atoms=100, batch_atoms=[50], step_overhead=0.1)
    b = RelaxStats(steps=5, rebuilds=2, skin=0.4, wall=0.5, max_atoms=200, batch_atoms=[60], step_overhead=0.2)
    m = _merge_stats(a, b)
    assert (m.steps, m.rebuilds, m.wall, m.max_atoms, m.batch_atoms) == (15, 3, 1.5, 200, [50, 60])
    assert (m.skin, m.step_overhead) == (0.4, 0.2) and a.steps == 10 and a.batch_atoms == [50]


def test_chunk_by_atoms():
    """#405: a worker's share in chunks of about a target atom count, structures whole, in order."""
    from turbomace.gaudi.multi import chunk_by_atoms

    assert chunk_by_atoms([864] * 8, 3456) == [(0, 4), (4, 8)]
    assert chunk_by_atoms([100, 5000, 100, 100], 1000) == [(0, 1), (1, 2), (2, 4)]
    assert chunk_by_atoms([10], 1) == [(0, 1)] and chunk_by_atoms([], 100) == []
