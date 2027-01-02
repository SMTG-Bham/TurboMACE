"""``DomainSystem`` on the CPU: ghosts, local neighbour lists, the halo callback and the force return, with ranks as
threads (``support.thread_comm``) and a pair potential standing in for the model.

The stand-in evaluates the graph that ``DomainSystem.build`` prepares (edges into owned atoms only, ghosts after the
owned rows), so a missing or duplicated ghost, a wrong image shift or a lost force on a ghost changes the energy,
forces or stress against the same potential on the whole periodic structure. The CUDA-only parts (the engine's own
halo kernels, device synchronisation, the counts-only graph, workspace release for millions of atoms) are not
reached: ``torch.cuda`` calls on the exchange path are replaced by no-ops.
"""

import contextlib
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from support.thread_comm import run_ok, run_ranks
from turbomace.domain_decomposition import driver
from turbomace.domain_decomposition.driver import DomainSystem, checkpoint, restart
from turbomace.domain_decomposition.grid import Grid
from turbomace.domain_decomposition.system import DistributedAtoms
from turbomace.neighbors import batched_neighbor_list

f64 = torch.float64
R_MAX, SKIN = 3.0, 0.6
WEIGHT = {1: 0.7, 6: 1.3, 8: 1.1}


def _pair(pos, numbers, cell, snd, rcv, sh, n_recv, forces=True):
    """Node energies, forces and dE/dstrain of a smooth pair potential within ``R_MAX`` on the edges into the
    first ``n_recv`` rows; each edge gives half its pair energy to its receiver."""
    keep = rcv.to(torch.int64) < n_recv
    s, r, shift = snd.to(torch.int64)[keep], rcv.to(torch.int64)[keep], sh.to(f64)[keep]
    x = pos.detach().clone().requires_grad_(True)
    eps = torch.zeros((3, 3), dtype=f64, requires_grad=True)
    strain = torch.eye(3, dtype=f64) + eps
    vec = (x @ strain)[r] - (x @ strain)[s] + shift @ (cell @ strain)
    d = vec.norm(dim=1)
    w = torch.tensor([WEIGHT[int(z)] for z in numbers.tolist()], dtype=f64)
    e = torch.where(d < R_MAX, w[s] * w[r] * (1 - d / R_MAX) ** 2, torch.zeros_like(d))
    node = torch.zeros(pos.shape[0], dtype=f64).index_add(0, r, 0.5 * e)
    g_x, g_eps = torch.autograd.grad(node.sum(), [x, eps])
    return node.detach(), -g_x, g_eps


def _reference(atoms):
    """Energy, forces and stress of the pair potential on the whole periodic structure (one process)."""
    pos = torch.as_tensor(atoms.positions, dtype=f64)
    cell = torch.as_tensor(atoms.cell.array, dtype=f64)
    snd, rcv, _, sh = batched_neighbor_list(pos, cell[None], torch.ones((1, 3), dtype=torch.bool), R_MAX,
                                            torch.zeros(len(atoms), dtype=torch.int64), 1)
    node, f, vir = _pair(pos, torch.as_tensor(atoms.numbers), cell, snd, rcv, sh, len(atoms))
    return float(node.sum()), f, vir / abs(np.linalg.det(atoms.cell.array))


def _neighbours(pos, ids, cell, snd, rcv, sh, n_recv, cutoff):
    """Per receiver id (the first ``n_recv`` rows), the sorted ``(sender id, distance)`` of its edges within
    ``cutoff``: an atom listed twice, or missing, changes the list."""
    vec = pos[rcv.long()] - pos[snd.long()] + sh.to(f64) @ cell
    d = vec.norm(dim=1)
    out = {}
    for s, r, dist in zip(snd.tolist(), rcv.tolist(), d.tolist()):
        if r < n_recv and dist < cutoff:
            out.setdefault(int(ids[r]), []).append((int(ids[s]), round(dist, 9)))
    return {k: sorted(v) for k, v in out.items()}


class _Engine:
    halo_overlap = -1  # (DomainSystem sets it)
    halo_width = 8
    regen_edges = 0
    domain_tiled = 0

    def memory_report(self):
        return {"domain_tiled": self.domain_tiled}

    def set_owned_rows(self, n_own, n):
        self.n_own, self.n = n_own, n

    def set_halo(self, *args):
        self.halo = args

    def clear_halo(self):
        self.halo = None

    def set_halo_allreduce(self, fn, root):
        self.allreduce_root = root


class _EngineF32(_Engine):
    """An fp32 engine: DomainSystem sizes its halo buffers in float32."""


class _PairModel:
    """The parts of a TurboMACE model that ``DomainSystem`` drives, around :func:`_pair`. ``compute_torch`` also
    runs the halo callback both ways with the owned atoms' ids as the exchanged feature."""

    r_max = R_MAX

    def __init__(self, engine=_Engine):
        self.engine = engine()
        self.dom = None
        self.seen = {}

    def species_of(self, numbers):
        return np.asarray(numbers, dtype=np.int64)

    def prepare_graph(self, species, system, snd, rcv, sh, n_sys, version):
        assert n_sys == 1 and len(system) == len(species) == self.engine.n
        self.graph, self.version = (snd, rcv, sh), version

    def compute_torch(self, pos, species, system, a, b, c, n_sys, version, forces, virial, features, node_energy,
                      cells, **polar):
        assert version == self.version and node_energy and self.engine.halo is not None
        self.seen.update(polar=polar, features=features)
        self._halo_round_trip()
        node, f, vir = _pair(pos, species, cells[0], *self.graph, self.engine.n_own)
        return {"node_energy": node, "forces": f, "dE_dstrain": vir[None]}

    def _halo_round_trip(self):
        send_off, send_ptr, recv_off, recv_ptr, sbuf_ptr, rbuf_ptr, cap, exchange = self.engine.halo
        dom = self.dom
        sendbuf, recvbuf = dom._bufs
        assert (sbuf_ptr, rbuf_ptr) == (sendbuf.data_ptr(), recvbuf.data_ptr())
        assert (send_ptr, recv_ptr) == (dom._send_idx.data_ptr(), dom._recv_idx.data_ptr())
        self.seen["cols"] = cap // max(send_off[-1], recv_off[-1], 1)
        ns, nr = send_off[-1], recv_off[-1]
        sendbuf[:ns] = dom.atoms.ids.to(sendbuf.dtype)[dom._send_idx.long()]
        exchange(0, 1)  # owned rows to the ranks that hold them as ghosts
        self.seen["ghost_rows"] = recvbuf[:nr].clone()
        sendbuf[:nr] = 2 * recvbuf[:nr]
        exchange(1, 1)  # ghost rows back to their owners
        self.seen["returned"] = recvbuf[:ns].clone()


@pytest.fixture
def no_cuda(monkeypatch):
    """The exchange callback and ``compute`` synchronise the device; on the CPU there is none."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(synchronize=lambda: None))
    monkeypatch.setenv("TM_HALO_OVERLAP", "0")


def _structure(cell, n, seed, dense=None):
    rng = np.random.default_rng(seed)
    frac = rng.random((n, 3))
    if dense:  # three quarters of the atoms in x < dense (fractional): uneven work
        frac[: 3 * n // 4, 0] *= dense
    return Atoms(numbers=rng.choice([1, 6, 8], n), scaled_positions=frac, cell=cell, pbc=True)


CASES = {
    # two slabs: both directions lead to the same peer, and atoms within a halo of both faces go both ways
    "slabs": (np.diag([11.0, 9.0, 9.5]), (2, 1, 1)),
    "triclinic_2x2": (np.array([[15.0, 0.0, 0.0], [3.0, 14.0, 0.0], [-2.0, 2.5, 9.0]]), (2, 2, 1)),
    "cube_2x2x2": (np.eye(3) * 15.0, (2, 2, 2)),
}


def _gather(outs, n):
    f = torch.zeros((n, 3), dtype=f64)
    seen = torch.zeros(n, dtype=torch.int64)
    for o, ids in outs:
        f[ids] += o["forces"]
        seen[ids] += 1
    assert torch.equal(seen, torch.ones(n, dtype=torch.int64))  # every atom on exactly one rank
    return f


def _check(outs, atoms, tol=1e-10):
    e, f, s = _reference(atoms)
    for o, _ in outs:
        assert o["energy"] == pytest.approx(e, rel=tol, abs=tol)
        assert torch.allclose(o["stress"], s, rtol=0, atol=tol)
    assert torch.allclose(_gather(outs, len(atoms)), f, rtol=0, atol=tol)


@pytest.mark.parametrize("case", list(CASES))
def test_ghosts_complete_and_energy_forces_stress_match_one_process(case, no_cuda):
    """Each owned atom's local edges (owned atoms and ghosts) are exactly its periodic neighbours within the
    cutoff plus skin, each image once; the halo callback delivers each ghost its owner's row and returns it; and
    energy, forces (ghost forces returned to their owners) and stress match the whole structure's."""
    cell, dims = CASES[case]
    atoms = _structure(cell, 250 if case == "triclinic_2x2" else 120, seed=1)
    P = int(np.prod(dims))
    grid0 = Grid(cell, P, R_MAX + SKIN, dims=dims)
    pos_all = torch.as_tensor(atoms.positions, dtype=f64)
    cell_t = torch.as_tensor(cell, dtype=f64)
    snd, rcv, _, sh = batched_neighbor_list(pos_all, cell_t[None], torch.ones((1, 3), dtype=torch.bool),
                                            R_MAX + SKIN, torch.zeros(len(atoms), dtype=torch.int64), 1)
    want = _neighbours(pos_all, torch.arange(len(atoms)), cell_t, snd, rcv, sh, len(atoms), R_MAX + SKIN)

    def rank_main(rank, comm):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run (set_cell and set_cuts change it)
        tm = _PairModel()
        at = DistributedAtoms.from_replicated(atoms, grid, rank, "cpu")
        dom = DomainSystem(tm, at, comm, skin=SKIN)
        tm.dom = dom
        out = dom.compute()
        ids = torch.cat([at.ids, dom.ghost_ids])
        got = _neighbours(dom.pos, ids, dom.cell_t[0], *tm.graph, dom.n_own, R_MAX + SKIN)
        return dict(out=out, ids=at.ids.clone(), got=got, seen=tm.seen, dom=dom, at=at, engine=tm.engine)

    res = run_ok(P, rank_main)
    got = {}
    for r in res:
        assert not set(got) & set(r["got"])
        got.update(r["got"])
    assert got == want
    for rank, r in enumerate(res):
        dom, at = r["dom"], r["at"]
        assert r["engine"].halo_overlap == 0 and r["engine"].halo is None  # set by the constructor; cleared
        assert bool((at.grid.owner(at.frac()) == rank).all())
        assert dom.n_gh == len(dom.ghost_ids) > 0 and dom.stats["ghosts"] == dom.n_gh
        assert torch.equal(dom._recv_idx, torch.arange(dom.n_own, dom.n_own + dom.n_gh, dtype=torch.int32))
        assert torch.equal(r["seen"]["ghost_rows"], dom.ghost_ids.to(f64))
        assert torch.equal(r["seen"]["returned"], 2 * at.ids.to(f64)[dom._send_idx.long()])
        assert r["seen"]["cols"] == _Engine.halo_width and dom._bufs[0].dtype == f64
        # (edges into owned atoms; the CPU search also returns edges into ghosts, which the stand-in drops)
        assert int(dom.atom_edges.sum()) == sum(len(v) for v in r["got"].values())
    owned = [r["dom"].n_own for r in res]
    assert res[0]["dom"].stats["owned_imbalance"] == pytest.approx(max(owned) * P / sum(owned))
    _check([(r["out"], r["ids"]) for r in res], atoms)


def test_moves_cell_changes_and_rebalance_keep_matching_one_process(no_cuda, monkeypatch):
    """After a build: atoms moved by less than half the skin (``update_ghosts``), a strained cell (``set_cell``),
    then ``rebalance`` on a structure with most atoms in one slab, which moves the cut plane, sends atoms to their
    new owners with a per-atom array and rebuilds. Every step matches the whole structure; the overlap path of the
    exchange callback (``TM_HALO_OVERLAP=1``) gives the same results."""
    monkeypatch.setenv("TM_HALO_OVERLAP", "1")
    cell, dims = np.diag([20.0, 9.0, 9.5]), (2, 1, 1)
    atoms = _structure(cell, 120, seed=2, dense=0.5)
    grid0 = Grid(cell, 2, R_MAX + SKIN, dims=dims)
    rng = np.random.default_rng(5)
    kick = rng.normal(size=(len(atoms), 3))
    kick *= 0.24 * SKIN / np.linalg.norm(kick, axis=1, keepdims=True)  # under half the skin
    strain = np.array([[1.02, 0.01, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 1.01]])
    moved = atoms.copy()
    moved.positions += kick
    strained = moved.copy()
    strained.set_cell(cell @ strain, scale_atoms=True)

    def rank_main(rank, comm):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run (set_cell and set_cuts change it)
        tm = _PairModel()
        at = DistributedAtoms.from_replicated(atoms, grid, rank, "cpu")
        dom = DomainSystem(tm, at, comm, skin=SKIN)
        tm.dom = dom
        assert dom.imbalance() == {"time": 1.0, "edges": 1.0}  # nothing timed or built yet
        dom.build()
        version = dom.version
        at.positions = at.positions + torch.as_tensor(kick, dtype=f64)[at.ids]
        dom.update_ghosts()
        first = (dom.compute(), at.ids.clone())
        new_cell = cell @ strain
        at.positions = at.positions @ torch.as_tensor(np.linalg.inv(cell) @ new_cell, dtype=f64)
        dom.set_cell(new_cell)
        dom.update_ghosts()
        second = (dom.compute(), at.ids.clone())
        assert dom.version == version  # the same lists throughout
        imb = dom.imbalance()
        assert imb["edges"] == dom.stats["edges_imbalance"] and imb["time"] >= 1.0 and dom.stats["busy_ms"] >= 0
        edges_before = int(dom.atom_edges.sum())  # work of the owned atoms
        cuts, extra = dom.rebalance(by="edges", extra={"tag": 3.0 * at.ids.to(f64)})
        assert torch.equal(extra["tag"], 3.0 * at.ids.to(f64))
        assert bool((grid.owner(torch.remainder(at.frac(), 1.0)) == rank).all())
        third = (dom.compute(), at.ids.clone())
        return first, second, third, cuts, edges_before, int(dom.atom_edges.sum())

    res = run_ok(2, rank_main)
    _check([r[0] for r in res], moved)
    _check([r[1] for r in res], strained)
    _check([r[2] for r in res], strained)
    cuts = res[0][3]
    assert 0.0 < cuts[0][1] < 0.5 and np.array_equal(cuts[1], [0.0, 1.0])  # the dense slab got thinner
    assert all(np.array_equal(c, d) for c, d in zip(cuts, res[1][3]))
    before, after = [r[4] for r in res], [r[5] for r in res]
    assert max(before) / min(before) > 2 and max(after) / min(after) < 1.1  # the work is spread evenly


def test_rebalance_by_time_and_its_validation(no_cuda):
    grid0 = Grid(np.diag([16.0, 9.0, 9.5]), 2, R_MAX + SKIN, dims=(2, 1, 1))
    atoms = _structure(grid0.cell, 80, seed=3, dense=0.3)

    def rank_main(rank, comm):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run (set_cell and set_cuts change it)
        tm = _PairModel()
        dom = DomainSystem(tm, DistributedAtoms.from_replicated(atoms, grid, rank, "cpu"), comm, skin=SKIN)
        tm.dom = dom
        with pytest.raises(ValueError, match="timed compute calls"):
            dom.rebalance(by="time")  # (builds first: nothing timed yet)
        with pytest.raises(ValueError, match="by must be"):
            dom.rebalance(by="atoms")
        dom.compute()
        dom._busy = 1.0 + rank  # rank 1 measured twice as slow per call: by="auto" weighs by time
        cuts = dom.rebalance()
        assert dom._calls == 0 and dom._busy == 0.0  # timing restarts after a rebalance
        return cuts, dom.compute(), dom.atoms.ids.clone()

    res = run_ok(2, rank_main)
    assert np.array_equal(res[0][0][0], res[1][0][0])
    _check([r[1:] for r in res], atoms)


def test_restart_build_migrates_restored_atoms_and_checks_ids(no_cuda, tmp_path):
    """Atoms restored from a checkpoint on the rank that saved them, one across the periodic face from that rank's
    domain: the first build sends it to its owner and the results match the whole structure. A checkpoint that
    lost an atom raises on every rank at the first build."""
    cell = np.diag([11.0, 9.0, 9.5])
    atoms = _structure(cell, 60, seed=4)
    atoms.positions[0, 0] = -0.1  # rank 1's once wrapped (x = 10.9); saved below by rank 0
    grid0 = Grid(cell, 2, R_MAX + SKIN, dims=(2, 1, 1))
    wrapped = atoms.copy()
    wrapped.wrap()

    def save(rank, comm, name, drop):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run (set_cell and set_cuts change it)
        pos = torch.as_tensor(atoms.positions, dtype=f64)
        owner = grid.owner(torch.remainder(pos @ torch.as_tensor(grid.cinv), 1.0))
        assert int(owner[0]) == 1
        owner[0] = 0  # still held by rank 0 (wrapped to x = 10.9 with image -1 when the atoms are made)
        ids = torch.nonzero(owner == rank).flatten()
        if rank == drop:
            ids = ids[1:]
        at = DistributedAtoms(grid, rank, ids, pos[ids], torch.as_tensor(atoms.numbers)[ids],
                              torch.as_tensor(atoms.get_masses(), dtype=f64)[ids])
        checkpoint(SimpleNamespace(atoms=at, comm=comm), str(tmp_path / name), 9)
        return 0 in at.ids.tolist()

    assert run_ok(2, save, "ck", None) == [True, False]

    def resume(rank, comm, name):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run (set_cell and set_cuts change it)
        at, step = restart(str(tmp_path / name), grid, rank, "cpu")
        assert step == 9 and at.restored
        tm = _PairModel()
        dom = DomainSystem(tm, at, comm, skin=SKIN)
        tm.dom = dom
        out = dom.compute()
        assert not at.restored
        return out, at.ids.clone()

    res = run_ok(2, resume, "ck")
    assert (0 in res[0][1].tolist(), 0 in res[1][1].tolist()) == (False, True)
    _check(res, wrapped)

    run_ok(2, save, "lost", 1)
    _, errors = run_ranks(2, resume, "lost")
    assert set(errors) == {0, 1} and all("exactly once" in str(e) for e in errors.values())


def test_halo_buffers_take_the_same_column_chunks_on_every_rank(no_cuda):
    """A small ``halo_buffer_mb``: the columns per round come from the largest halo over the ranks, so ranks with
    fewer halo rows take as many rounds as the others; an fp32 engine gets float32 buffers. Also the structure's
    features and a polar model's charge and spin reach the model unchanged (energy only: no forces returned)."""
    cell = np.diag([24.0, 9.0, 9.5])
    atoms = _structure(cell, 150, seed=6, dense=0.2)  # the halos of ranks 0 and 2 (around x = 0) are the larger
    grid0 = Grid(cell, 3, R_MAX + SKIN, dims=(3, 1, 1))
    features = {"total_charge": np.array([1.0])}

    def rank_main(rank, comm):
        grid = copy.deepcopy(grid0)  # a grid per rank, as in a real run (set_cell and set_cuts change it)
        tm = _PairModel(_EngineF32)
        dom = DomainSystem(tm, DistributedAtoms.from_replicated(atoms, grid, rank, "cpu"), comm, skin=SKIN,
                           halo_buffer_mb=3 * 70 * 4 / 2**20, halo_overlap=False, features=features,
                           polar={"total_charge": 1.0, "total_spin": 2.0})
        tm.dom = dom
        out = dom.compute(forces=False, stress=False)
        assert set(out) == {"energy"} and tm.engine.allreduce_root == (rank == 0)
        assert tm.seen["features"] is features
        assert tm.seen["polar"] == dict(pbc=[True, True, True], total_charges=[1.0], total_spins=[2.0],
                                        external_fields=[[0.0, 0.0, 0.0]])
        rows = max(dom.send_off[-1], dom.recv_off[-1])
        return rows, tm.seen["cols"], dom._halo_cap, dom._bufs[0].dtype, tm.engine.halo_overlap

    res = run_ok(3, rank_main)
    rows_max = max(r[0] for r in res)
    assert min(r[0] for r in res) < rows_max <= 210  # uneven halos; the budget fits at least one column
    for rows, cols, cap, dtype, overlap in res:
        assert cols == min(_Engine.halo_width, (3 * 70 * 4) // (rows_max * 4)) and cap == rows * cols
        assert dtype == torch.float32 and overlap == 0
    rows_1, cols_1 = res[1][:2]
    assert cols_1 < min(_Engine.halo_width, (3 * 70 * 4) // (rows_1 * 4))  # not sized from rank 1's own rows


@pytest.mark.parametrize("device,stage", [
    ("cpu", "graph"), ("cpu", "install"), ("cuda", "install"), ("cpu", "reduction"), ("cuda", "reduction"),
])
def test_failed_setup_clears_the_halo(no_cuda, monkeypatch, device, stage):
    """Both ranks fail at the same stage. The driver must release each installed exchange."""
    # ThreadComm has no torch process group for shared-memory discovery.
    monkeypatch.setattr("turbomace.domain_decomposition.shm.ShmHalo", lambda comm: None)
    cell, dims = CASES["slabs"]
    atoms = _structure(cell, 48, seed=7)

    class Engine(_Engine):
        def set_halo(self, *args):
            super().set_halo(*args)
            if stage == "install":
                raise RuntimeError("failed install")

        def set_halo_allreduce(self, fn, root):
            assert self.halo is not None
            raise RuntimeError("failed reduction")

    class Model(_PairModel):
        def prepare_graph(self, *args):
            if stage == "graph":
                assert self.engine.halo is not None
                raise RuntimeError("failed graph")

    def rank_main(rank, comm):
        grid = Grid(cell, 2, R_MAX + SKIN, dims=dims)
        tm = Model(Engine)
        tm.device = device
        at = DistributedAtoms.from_replicated(atoms, grid, rank, "cpu")
        dom = DomainSystem(tm, at, comm, skin=SKIN, polar={"total_charge": 0., "total_spin": 1.})
        with pytest.raises(RuntimeError, match="failed " + stage):
            dom.compute()
        assert tm.engine.halo is None
        if stage == "graph":
            assert dom.version is None

    run_ok(2, rank_main)


def test_halo_overlap_setting(monkeypatch):
    monkeypatch.delenv("TM_HALO_OVERLAP", raising=False)
    tm = SimpleNamespace(engine=SimpleNamespace(halo_overlap=1))
    assert driver._halo_overlap(tm) and not driver._halo_overlap(None)
    tm.engine.halo_overlap = 0
    assert not driver._halo_overlap(tm)
    assert not driver._halo_overlap(SimpleNamespace(engine=SimpleNamespace()))
    for value, on in (("1", True), ("0", False), ("2", False)):
        monkeypatch.setenv("TM_HALO_OVERLAP", value)
        tm.engine.halo_overlap = 1 - int(on)
        assert driver._halo_overlap(tm) is on


@pytest.mark.parametrize("setting", [None, True, False])
def test_halo_overlap_follows_the_tiles(no_cuda, monkeypatch, setting):
    """Automatic: exchange first until a call ran in tiles, from the next build on (the node order is the graph's).
    An explicit setting stays."""
    monkeypatch.delenv("TM_HALO_OVERLAP", raising=False)
    cell = np.diag([20.0, 9.0, 9.5])
    atoms = _structure(cell, 120, seed=2)
    grid0 = Grid(cell, 2, R_MAX + SKIN, dims=(2, 1, 1))

    def rank_main(rank, comm):
        tm = _PairModel()
        dom = DomainSystem(tm, DistributedAtoms.from_replicated(atoms, copy.deepcopy(grid0), rank, "cpu"), comm,
                           skin=SKIN, halo_overlap=setting)
        tm.dom = dom
        modes = []
        for tiled in (0, 1, 1, 0):
            dom.compute()
            modes.append(tm.engine.halo_overlap)
            tm.engine.domain_tiled = tiled
            assert tm.engine.halo_overlap == modes[-1]
            dom.build()
        return modes + [tm.engine.halo_overlap]

    want = [0, 0, 1, 1, 0] if setting is None else [int(setting)] * 5
    assert run_ok(2, rank_main) == [want, want]


def test_models_without_domain_support_are_refused():
    grid = Grid(np.eye(3) * 10.0, 1, 4.0)
    at = DistributedAtoms(grid, 0, torch.arange(1), torch.zeros((1, 3), dtype=f64), torch.ones(1, dtype=torch.int64),
                          torch.ones(1, dtype=f64))
    comm = SimpleNamespace(rank=0, size=1)
    with pytest.raises(NotImplementedError, match="does not support domain decomposition"):
        DomainSystem(SimpleNamespace(supports_domains=False), at, comm)
    with pytest.raises(NotImplementedError, match="HIP"):
        DomainSystem(SimpleNamespace(is_hip=True), at, comm)


def test_automatic_counts_only_choice_stores_edges_where_every_rank_has_room(monkeypatch):
    """TM_DD_COUNTS unset: a rank that would regenerate its edges stores them instead when the stored list and graph
    build fit (36 bytes per edge plus 2 GiB), from the last build's edges or a density estimate on the first; from
    2^21 rows, or when any rank lacks room (the all-reduced flag), the counts-only graph stays."""
    from turbomace import model as model_mod

    GiB = 1 << 30
    reduced = []

    def allreduce(t, op="sum"):
        reduced.append(op)
        t.fill_(float(peer_no_room))
        return t

    def system(size=1, stats=None):
        grid = SimpleNamespace(cell=np.eye(3) * 230.0)  # 1.2167e7 A^3
        return SimpleNamespace(stats=stats or {}, grid=grid, comm=SimpleNamespace(size=size, allreduce=allreduce),
                               tm=SimpleNamespace(r_max=5.5), skin=0.5)

    def choose(sys_, wanted, rows, free, n_own=1_000_000):
        monkeypatch.setattr(model_mod, "_free_bytes", lambda dev: free)
        return DomainSystem._counts_only(sys_, wanted, rows, n_own, "cpu")

    peer_no_room = 0
    rows = 1_200_000  # first build: 1e6 owned in 230^3 A^3, 1.2e6 rows within 6 A: 1.34e8 edges (1.5 margin), 6.5 GiB
    assert not choose(system(), False, rows, 0)  # a rank that would not regenerate stays stored
    assert choose(system(), True, 1 << 21, 1 << 50)  # always counts-only from 2^21 rows
    assert not choose(system(), True, rows, 7 * GiB)  # room for the estimate: stored edges
    assert choose(system(), True, rows, 6 * GiB)  # no room: counts-only, as before
    last = dict(edges=100_000_000, owned=1_000_000, ghosts=200_000)  # 1.1e8 edges at the same rows: 5.7 GiB
    assert not choose(system(stats=last), True, rows, 6 * GiB)
    assert choose(system(stats=last), True, rows, 5 * GiB)
    assert reduced == []  # one rank: no collective
    peer_no_room = 1  # another rank lacks room: every wanting rank keeps the counts-only graph
    assert choose(system(size=8, stats=last), True, rows, 6 * GiB)
    assert not choose(system(size=8, stats=last), False, rows, 6 * GiB)
    peer_no_room = 0
    assert not choose(system(size=8, stats=last), True, rows, 6 * GiB)
    assert reduced == ["max"] * 3


def test_auto_staggered_feedback(no_cuda):
    cell = np.diag([40., 40., 10.])
    atoms = _structure(cell, 512, seed=33)
    x, y, _ = atoms.get_scaled_positions().T
    atoms = atoms[((x < .5) == (y < .5)) | (np.arange(len(x)) % 5 == 0)]

    def rank_main(rank, comm):
        grid = Grid(cell, 4, R_MAX + SKIN, dims=(2, 2, 1))
        tm = _PairModel()
        at = DistributedAtoms.from_replicated(atoms, grid, rank, "cpu")
        dom = DomainSystem(tm, at, comm, skin=SKIN)
        tm.dom = dom
        dom.build()
        dom.rebalance("edges")
        assert not grid.staggered  # small batch
        dom._global_owned = 20000  # exercise the large-job decision with a small test
        dom._elapsed, dom._calls = 8., 8
        _, moved = dom.rebalance("edges", extra={"ids_copy": at.ids.clone()})
        assert torch.equal(moved["ids_copy"], at.ids)
        assert grid.staggered
        out = dom.compute(), at.ids.clone()
        dom._elapsed, dom._calls = 8. * (1.1 if rank == 1 else .9), 8
        dom.imbalance()
        assert dom._reject_staggered  # slowest rank determines the fallback on all ranks
        dom._global_owned = 20000
        dom.rebalance("edges")
        assert not grid.staggered
        return out, (dom.compute(), at.ids.clone())

    results = run_ok(4, rank_main)
    for outputs in zip(*results):
        _check(outputs, atoms)
