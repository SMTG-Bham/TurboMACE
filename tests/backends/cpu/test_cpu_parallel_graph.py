"""Parallel host graph build (#299): engine results bit-identical to the serial build (TM_PARALLEL_GRAPH=0)
with every pass forced parallel (TM_PARALLEL_GRAPH=1), on a periodic graph, a domain with
explicit ghost atoms (halo: ghosts sorted last by a (ghost, species) key) and an engine-owned graph
(prepare_graph with integer image shifts). The graph arrays themselves are compared in
tests/native/graph_build_test.cpp. Run under several OMP_NUM_THREADS (one thread takes the serial passes)."""

import numpy as np
import pytest
import torch

from support.halo_helpers import _cell, _graphs
from support.helpers import sample_structures
from turbomace import _isa, load
from turbomace._graph_version import next_graph_version
from turbomace.lowering import lower
from turbomace.neighbors import batched_neighbor_list


def _engine(program, precision):
    cls = _isa.cpu.Engine if precision == "fp64" else _isa.cpu.EngineF32
    eng, _ = lower(program, engine_cls=cls)
    return eng


def _run(eng, g):
    N = g["N"]
    energy = np.zeros(1)
    forces = np.zeros((N, 3))
    virial = np.zeros((1, 3, 3))
    node_e = np.zeros(N)
    eng.compute(g["pos"], g["species"], np.zeros(N, dtype=np.int32), g["sender"], g["receiver"], g["shifts"], 1,
                -1, True, True, energy, forces, virial, node_e)
    return [energy, forces, virial, node_e]


def _copy(reverse, cols, send, recv):  # every peer's rows are images of own rows: send layout = recv layout
    recv[:] = send


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_parallel_passes_bit_identical(variant_cases, precision, monkeypatch):
    from turbomace.model import TurboMACE

    prog, _ = variant_cases("residual")[0]
    tm = TurboMACE(prog, device="cpu", precision=precision)
    periodic, dom = _graphs(_cell(), tm.r_max, tm.species_of)
    res = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_PARALLEL_GRAPH", mode)
        out = _run(_engine(prog, precision), periodic)
        eng = _engine(prog, precision)
        eng.set_halo(dom["off"], dom["send_rows"], dom["off"], dom["recv_rows"], 7, _copy)
        out += _run(eng, dom)
        res[mode] = out
    for k, (a, b) in enumerate(zip(res["0"], res["1"])):
        assert np.array_equal(a, b), k
    # the same error for the same bad input: the first nonfinite atom
    bad = dict(periodic)
    bad["pos"] = periodic["pos"].copy()
    bad["pos"][[5, 9], 1] = np.nan
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_PARALLEL_GRAPH", mode)
        with pytest.raises(RuntimeError, match="^geometry: nonfinite position for atom 5$"):
            _run(_engine(prog, precision), bad)
    bad = dict(periodic)
    bad["sender"] = periodic["sender"].copy()
    bad["sender"][[7, 11]] = periodic["N"] + 3
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_PARALLEL_GRAPH", mode)
        with pytest.raises(RuntimeError, match="^sender index out of range for edge 7$"):
            _run(_engine(prog, precision), bad)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_parallel_passes_owned_graph(variant_cases, precision, monkeypatch):
    (prog, _), *_ = variant_cases("residual")
    atoms = sample_structures()
    res = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("TM_PARALLEL_GRAPH", mode)
        tm = load(prog, precision=precision)
        pos = torch.as_tensor(np.concatenate([a.positions for a in atoms]))
        cell = torch.as_tensor(np.stack([np.asarray(a.cell) for a in atoms])).contiguous()
        pbc = torch.as_tensor(np.stack([a.pbc for a in atoms]))
        counts = [len(a) for a in atoms]
        system = torch.repeat_interleave(torch.arange(len(atoms)), torch.as_tensor(counts))
        species = torch.as_tensor(tm.species_of(np.concatenate([a.numbers for a in atoms])))
        snd, rcv, _, sh = batched_neighbor_list(pos, cell, pbc, tm.r_max + 0.5, system, len(atoms), compact=True)
        sys32 = system.to(torch.int32)
        v = next_graph_version()
        tm.prepare_graph(species, sys32, snd, rcv, sh.to(torch.int32).contiguous(), len(atoms), v)
        out = tm.compute_torch(pos, species, sys32, None, None, None, len(atoms), v, cells=cell)
        res[mode] = [out[k].clone() for k in ("energy", "forces", "dE_dstrain")]
    for k, (a, b) in enumerate(zip(res["0"], res["1"])):
        assert torch.equal(a, b), k
