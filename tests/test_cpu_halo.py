"""The CPU engine's domain-decomposition halo (#40, Engine.set_halo; used by the LAMMPS pair style on the CPU), with
the ghost rows sorted last and skipped by the row-local ops after the first layer.

One domain holding a whole periodic cell: the periodic images within the cutoff become explicit ghost atoms (no
shifts), only owned atoms receive edges, and before every interaction layer after the first the ghosts' layer
inputs come from their owners through the halo (here a copy, as the LAMMPS library does for images of a rank's
own atoms); their gradients go back after the layer's backward. Energy, forces (ghost forces added to their
owners) and virial must equal the same engine on the periodic graph. Runs without a GPU or LAMMPS."""

import os

import numpy as np
import pytest

from turbomace import _isa
from turbomace.model import lower

pytestmark = []


def _cell(seed=3):
    from ase.build import bulk

    a = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    rng = np.random.default_rng(seed)
    a.set_atomic_numbers(rng.choice((1, 6, 8), size=len(a)))
    a.rattle(0.08, seed=seed)
    return a


def _engine(program, precision):
    cls = _isa.cpu.Engine if precision == "fp64" else _isa.cpu.EngineF32
    eng, _ = lower(program, engine_cls=cls)
    return eng


def _graphs(atoms, r_max, species_of):
    """(periodic graph, domain with explicit ghosts and its halo)."""
    from ase.neighborlist import neighbor_list

    i, j, S = neighbor_list("ijS", atoms, r_max)
    cell = atoms.cell.array
    n = len(atoms)
    pos = atoms.positions.astype(np.float64)
    species = species_of(atoms.numbers).astype(np.int32)
    periodic = dict(pos=pos, species=species, sender=j.astype(np.int32), receiver=i.astype(np.int32),
                    shifts=-(S @ cell).astype(np.float64), N=n)
    # ghosts: one per (atom, image) used as a sender; peers group them so an owned row appears once per peer
    ghost_of, gpos, gsp, owner, count = {}, [], [], [], {}
    sender = np.empty(len(i), dtype=np.int32)
    for e, (jj, s) in enumerate(zip(j, map(tuple, S))):
        if s == (0, 0, 0):
            sender[e] = jj
            continue
        key = (int(jj), s)
        if key not in ghost_of:
            ghost_of[key] = n + len(gpos)
            gpos.append(pos[jj] + np.asarray(s) @ cell)
            gsp.append(species[jj])
            owner.append(int(jj))
        sender[e] = ghost_of[key]
    n_gh = len(gpos)
    dpos = np.concatenate([pos, np.asarray(gpos).reshape(-1, 3)])
    dsp = np.concatenate([species, np.asarray(gsp, dtype=np.int32)])
    peers = {}  # c-th image of an owned row -> peer c
    for g, o in enumerate(owner):
        c = count.get(o, 0)
        count[o] = c + 1
        peers.setdefault(c, []).append((o, n + g))
    send_rows, recv_rows, off = [], [], [0]
    for c in sorted(peers):
        send_rows += [o for o, _ in peers[c]]
        recv_rows += [g for _, g in peers[c]]
        off.append(len(send_rows))
    domain = dict(pos=dpos, species=dsp, sender=sender, receiver=i.astype(np.int32),
                  shifts=np.zeros((len(i), 3)), N=n + n_gh, n_own=n, owner=np.asarray(owner, dtype=np.int64),
                  send_rows=np.asarray(send_rows, dtype=np.int32), recv_rows=np.asarray(recv_rows, dtype=np.int32),
                  off=off)
    return periodic, domain


def _run(eng, g, version):
    N = g["N"]
    energy = np.zeros(1)
    forces = np.zeros((N, 3))
    virial = np.zeros((1, 3, 3))
    node_e = np.zeros(N)
    eng.compute(g["pos"], g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                version, True, True, energy, forces, virial, node_e)
    return energy, forces, virial, node_e


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "density", "agnesi_zbl", "three_layers", "one_layer", "nonlinear",
                                  "att", "corr4", "per_layer_corr", "bias_readout_multihead", "hidden_l2"])
def test_cpu_halo_matches_periodic(name, precision):
    from helpers import make_model
    from model_cases import VARIANTS
    from turbomace.export.mace_export import export_model
    from turbomace.model import TurboMACE

    kw = VARIANTS[name]
    prog = export_model(make_model(**kw), head=(kw.get("heads") or [None])[0])
    tm = TurboMACE(prog, device="cpu", precision=precision)
    atoms = _cell()
    periodic, dom = _graphs(atoms, tm.r_max, tm.species_of)
    ref_e, ref_f, ref_v, ref_ne = _run(_engine(prog, precision), periodic, 1)

    eng = _engine(prog, precision)
    calls = []

    def exchange(reverse, cols, send, recv):  # every peer's rows are images of own rows: send layout = recv layout
        calls.append((reverse, cols))
        recv[:] = send

    max_cols = 7  # small chunks: exercises the column chunking
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], max_cols, exchange)
    _, f, v, ne = _run(eng, dom, 1)
    skip = os.environ.get("TM_SKIP_GHOSTS", "1") != "0"
    assert eng.owned_rows == (dom["n_own"] if skip else -1)  # ghosts sorted last and skipped after the first layer
    eng.clear_halo()
    n = dom["n_own"]
    e_own = ne[:n].sum()
    f_own = f[:n].copy()
    np.add.at(f_own, dom["owner"], f[n:])
    tol = 1e-10 if precision == "fp64" else 2e-5
    scale_e = max(1.0, abs(float(ref_e[0])))
    assert abs(e_own - float(ref_e[0])) <= tol * scale_e, (e_own, ref_e)
    np.testing.assert_allclose(ne[:n], ref_ne, atol=tol * max(1.0, np.abs(ref_ne).max()))
    np.testing.assert_allclose(f_own, ref_f, atol=tol * max(1.0, np.abs(ref_f).max()))
    np.testing.assert_allclose(v, ref_v, atol=tol * max(1.0, np.abs(ref_v).max()))
    n_layers = sum(1 for o in prog.ops if o.op == "conv")
    if n_layers > 1:  # forward and reverse, in column chunks of at most max_cols
        assert {r for r, _ in calls} == {0, 1} and max(c for _, c in calls) <= max_cols
    else:
        assert not calls


def test_cpu_halo_rejects_bad_rows():
    from helpers import make_model
    from turbomace.export.mace_export import export_model
    from turbomace.model import TurboMACE

    prog = export_model(make_model())
    tm = TurboMACE(prog, device="cpu")
    atoms = _cell()
    _, dom = _graphs(atoms, tm.r_max, tm.species_of)
    eng = _engine(prog, "fp64")
    bad = dom["recv_rows"].copy()
    bad[0] = dom["N"] + 5
    eng.set_halo(dom["off"], dom["send_rows"], dom["off"], bad, 0, lambda *a: None)
    with pytest.raises((IndexError, RuntimeError, ValueError)):
        _run(eng, dom, 1)
    with pytest.raises(ValueError):
        eng.set_halo([0, 2], dom["send_rows"], [0], dom["recv_rows"], 0, lambda *a: None)
