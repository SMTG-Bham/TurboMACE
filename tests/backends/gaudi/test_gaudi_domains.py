"""Domain decomposition on Gaudi2 (#178): one structure over several cards through DomainSystem, one process per card.

The ranks talk through gloo (host memory); each loads the model on its own card and exchanges the ghost rows of
every conv input with its neighbours (``GaudiModel.set_halo``). Compared with the fp64 CPU engine. Needs two free
cards (this test process holds none: the CPU engine is the reference).
"""
import os
import socket

import numpy as np
import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
FIX = os.environ.get("TM_GAUDI_FIXTURES", os.path.join(ROOT, "build", "gaudi", "fixtures"))
TOL_E, TOL_F = 2e-5, 2e-4  # fp32 on the card against the fp64 CPU engine (test_gaudi.py)


def _structure(kind="mp0"):
    from ase.build import bulk

    if kind == "mp0":
        a = bulk("Cu", "fcc", a=3.61, cubic=True) * (7, 7, 7)  # 24.6 A: two domains of 12.3 A, each wider than r_max
        a.rattle(0.05, seed=1)
        return a
    # the synthetic variants (H, C, O; r_max 4.5): diamond 4x4x4 (14.3 A, domains of 7.1 A), species at random
    a = bulk("C", "diamond", a=3.57, cubic=True) * (4, 4, 4)
    a.set_atomic_numbers(np.random.default_rng(3).choice([1, 6, 8], size=len(a)))
    a.rattle(0.05, seed=2)
    return a


def _variant_file(name, tmp_path):
    """A synthetic variant of tests/support/model_cases.py at 64 channels, saved as a .tmace file for the ranks."""
    import re

    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    kw = dict(VARIANTS[name])
    kw["hidden"] = re.sub(r"\d+x", "64x", kw.get("hidden", "16x0e+16x1o"))
    path = str(tmp_path / f"{name}.tmace")
    export_model(make_model(**kw), head=(kw.get("heads") or [None])[0]).save(path)
    return path


def test_cpu_neighbour_list_receiver_limit():
    """The CPU list keeps only edges into atoms below receiver_limit (the owned atoms of a domain)."""
    from ase.build import bulk
    from turbomace.neighbors import batched_neighbor_list

    a = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    args = (torch.tensor(a.positions), torch.tensor(a.cell.array)[None], torch.tensor([[True] * 3]), 5.0,
            torch.zeros(len(a), dtype=torch.int64), 1)
    s0, r0, e0, sh0 = batched_neighbor_list(*args)
    s1, r1, e1, sh1 = batched_neighbor_list(*args, receiver_limit=40)
    keep = r0 < 40
    assert int(keep.sum()) == len(r1) < len(r0)
    for x, y in ((s0, s1), (r0, r1), (e0, e1), (sh0, sh1)):
        assert torch.equal(x[keep], y)


def _rank(rank, size, port, cards, model, out, kind="mp0", hccl=False):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    import torch.distributed as dist
    from turbomace.gaudi.multi import pin_rank

    pin_rank(rank, size)  # each rank on its own cores (oversubscribed host copies otherwise)
    from turbomace.domain_decomposition import (
        Comm,
        DistributedAtoms,
        DomainSystem,
        Grid,
    )
    from turbomace.gaudi import GaudiModel

    dist.init_process_group("gloo", rank=rank, world_size=size)
    tm = GaudiModel(model, card=cards[rank])
    at = _structure(kind)
    grid = Grid(at.cell.array, size, tm.r_max)
    da = DistributedAtoms.from_replicated(at, grid, rank, "cpu")
    comm = Comm()
    dom = DomainSystem(tm, da, comm)
    res = dom.compute()
    if hccl:
        direct = DomainSystem(tm, da, comm, halo_transport="hccl")
        try:
            for _ in range(2):  # reuse the communicator and the graph
                before = direct._hccl.calls
                trial = direct.compute()
                assert direct._hccl.calls > before
                assert abs(trial["energy"] - res["energy"]) < len(at) * 1.e-6
                torch.testing.assert_close(trial["forces"], res["forces"], atol=2.e-5, rtol=0)
                torch.testing.assert_close(trial["stress"], res["stress"], atol=2.e-6, rtol=0)
            res = trial
        finally:
            direct.close()
    F = torch.zeros((len(at), 3), dtype=torch.float64)
    F[da.ids] = res["forces"].to(torch.float64)
    comm.allreduce(F)
    if rank == 0:
        np.savez(out, energy=res["energy"], forces=F.numpy(), stress=res["stress"].numpy(),
                 ghosts=dom.stats["ghosts"], dims=np.array(grid.dims))
    # the model is usable without a halo afterwards (set only for the call): a plain compute, and compute_graph on
    # the full structure (every atom seeded again, not just the domain's owned ones)
    if rank == 0:
        from turbomace.neighbors import build_graph

        r = tm.compute(at)
        g, _, _ = build_graph([at], tm.r_max, tm.species_of)
        rg = tm.compute_graph(g, forces=True, virial=False)
        np.savez(out.replace(".npz", "_plain.npz"), energy=r["energy"], forces=r["forces"], stress=r["stress"],
                 g_energy=float(rg["energy"][0]), g_forces=rg["forces"])
    dist.destroy_process_group()


@pytest.mark.gaudi
@pytest.mark.skipif(not os.path.exists(os.path.join(FIX, "mp0_medium.tmace")), reason="fixtures missing")
@pytest.mark.parametrize("hccl", [False, True], ids=["host", "hccl"])
def test_two_domains_match_cpu(tmp_path, hccl):
    import ctypes
    import multiprocessing as mp

    from turbomace.gaudi import runtime as grt
    from turbomace.gaudi.multi import assigned_cards

    held = grt._RT.card if grt._RT is not None and not grt._RT._closed else None
    cards = [c for c in range(assigned_cards()) if c != held][:2]
    if len(cards) < 2:
        pytest.skip("needs two free Gaudi cards")
    if hccl and not hasattr(ctypes.CDLL(os.path.join(grt.lib_dir(), "libtm_gaudi_rt.so")), "tmg_hccl_exchange"):
        pytest.skip("needs the Gaudi runtime built with TURBOMACE_GAUDI_HCCL=ON")
    model = os.path.join(FIX, "mp0_medium.tmace")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "dd.npz")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, 2, port, cards, model, out, "mp0", hccl)) for r in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(600)
    assert [p.exitcode for p in ps] == [0, 0]

    import turbomace as tm

    at = _structure()
    c = tm.load(model, device="cpu").compute(at)
    d = np.load(out)
    n = len(at)
    assert int(np.prod(d["dims"])) == 2 and int(d["ghosts"]) > 0
    assert abs(float(d["energy"]) - c["energy"]) / n < TOL_E
    assert np.abs(d["forces"] - c["forces"]).max() < TOL_F
    assert np.abs(d["stress"] - c["stress"]).max() < TOL_E
    p = np.load(out.replace(".npz", "_plain.npz"))
    assert abs(float(p["energy"]) - c["energy"]) / n < TOL_E
    assert np.abs(p["forces"] - c["forces"]).max() < TOL_F
    assert abs(float(p["g_energy"]) - c["energy"]) / n < TOL_E
    assert np.abs(p["g_forces"] - c["forces"]).max() < TOL_F


@pytest.mark.gaudi
@pytest.mark.parametrize("name", ["density", "agnesi_zbl"])
def test_two_domains_host_terms(name, tmp_path):
    """Models with host terms over the call's edges: density normalisation (per-receiver edge sums) and Agnesi radials
    with ZBL pair repulsion (per-edge host energies and forces). Two domains against the same model on one card (the
    rank-0 card's full-structure call after the domain call): the domain split must not change the result beyond
    float32 summation order. Random-weight models are too sensitive to float32 for the fp64 CPU gates used above."""
    import multiprocessing as mp

    from turbomace.gaudi import runtime as grt
    from turbomace.gaudi.multi import assigned_cards

    held = grt._RT.card if grt._RT is not None and not grt._RT._closed else None
    cards = [c for c in range(assigned_cards()) if c != held][:2]
    if len(cards) < 2:
        pytest.skip("needs two free Gaudi cards")
    model = _variant_file(name, tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out = str(tmp_path / "dd.npz")
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_rank, args=(r, 2, port, cards, model, out, "variant")) for r in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(600)
    assert [p.exitcode for p in ps] == [0, 0]
    d, p = np.load(out), np.load(out.replace(".npz", "_plain.npz"))
    n, fmax = len(d["forces"]), float(np.abs(p["forces"]).max())
    assert int(np.prod(d["dims"])) == 2 and int(d["ghosts"]) > 0
    assert abs(float(d["energy"]) - float(p["energy"])) / n < 1e-6 * max(1.0, abs(float(p["energy"])) / n)
    assert np.abs(d["forces"] - p["forces"]).max() < 1e-5 * max(1.0, fmax)
    assert np.abs(d["stress"] - p["stress"]).max() < 1e-5 * max(1.0, float(np.abs(p["stress"]).max()))
    assert abs(float(p["g_energy"]) - float(p["energy"])) / n < 1e-6 * max(1.0, abs(float(p["energy"])) / n)


def _entry_rank(rank, size, port, cards, model, out):
    """MD(domains=) and a relaxation through the public entry points on this rank's card."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    from turbomace.gaudi.multi import pin_rank

    pin_rank(rank, size)
    import torch.distributed as dist
    from turbomace.gaudi import GaudiModel
    from turbomace.md import MD, NVE
    from turbomace.relax import FIRE, ExpCell, NoCell, Relaxation

    dist.init_process_group("gloo", rank=rank, world_size=size)
    tm = GaudiModel(model, card=cards[rank])
    at = _structure()
    r = MD(tm, ensemble=NVE(), domains="auto", timestep=2.0, skin=0.5, log_interval=5, seed=3).run(
        at.copy(), temperature=300.0, steps=10)
    rr = Relaxation._run_with_options(at.copy(), tm, domains="auto", optimizer=FIRE(), cell=NoCell(), fmax=0.05,
                                      skin=0.5, steps=5)
    strained = at.copy()  # variable cell: the domain virial drives the cell (ExpCell), from a 2% compression
    strained.set_cell(strained.cell * 0.98, scale_atoms=True)
    rc = Relaxation._run_with_options(strained, tm, domains="auto", optimizer=FIRE(), cell=ExpCell(), fmax=0.05,
                                      skin=0.5, steps=5)
    if rank == 0:
        np.savez(out, md_x=r.atoms.positions, md_v=r.atoms.get_velocities(), relax_x=rr.atoms.positions,
                 cell_x=rc.atoms.positions, cell=rc.atoms.cell.array, failed=bool(r.failed or rr.failed or rc.failed),
                 P=int(np.prod(r.domain.grid.dims)))
    dist.destroy_process_group()


@pytest.mark.gaudi
@pytest.mark.skipif(not os.path.exists(os.path.join(FIX, "mp0_medium.tmace")), reason="fixtures missing")
def test_md_and_relax_entry_points_on_two_cards(tmp_path):
    """MD(..., domains="auto") and Relaxation(domains="auto"), with a fixed and a variable cell (ExpCell), on two cards
    follow the one-card run."""
    import multiprocessing as mp

    from turbomace.gaudi import runtime as grt
    from turbomace.gaudi.multi import assigned_cards

    held = grt._RT.card if grt._RT is not None and not grt._RT._closed else None
    cards = [c for c in range(assigned_cards()) if c != held][:2]
    if len(cards) < 2:
        pytest.skip("needs two free Gaudi cards")
    model = os.path.join(FIX, "mp0_medium.tmace")
    ctx = mp.get_context("spawn")
    res = {}
    for P in (1, 2):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        out = str(tmp_path / f"entry{P}.npz")
        ps = [ctx.Process(target=_entry_rank, args=(r, P, port, cards, model, out)) for r in range(P)]
        for p in ps:
            p.start()
        for p in ps:
            p.join(600)
        assert [p.exitcode for p in ps] == [0] * P
        res[P] = np.load(out)
    assert int(res[2]["P"]) == 2 and not bool(res[1]["failed"]) and not bool(res[2]["failed"])
    for k in ("md_x", "md_v", "relax_x", "cell_x", "cell"):
        assert np.abs(res[2][k] - res[1][k]).max() < 1e-5, k
    assert np.abs(res[1]["cell"] - _structure().cell.array * 0.98).max() > 1e-4  # the cell moved (6.6e-4 A in 5 steps)
