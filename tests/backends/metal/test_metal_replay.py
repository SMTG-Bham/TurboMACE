"""Replay of the small-call fixed cost on Metal (#391): the MPS GEMM objects kept per graph epoch and the chunked
command-buffer commits (``TM_METAL_REPLAY``), and the GEMM routing of small shapes and pre-transposed backward weights
(``TM_METAL_FAST_GEMM``). Both switches are read at every call, so one engine can run with and without them.

Replay changes neither the kernels nor their order: bitwise equal to ``TM_METAL_REPLAY=0``. The GEMM routing may
reassociate sums: float32 tolerance against ``TM_METAL_FAST_GEMM=0``."""

import dataclasses

import numpy as np
import pytest
from ase.build import bulk

from turbomace import _core, load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device")]

OFF = {"TM_METAL_REPLAY": "0", "TM_METAL_FAST_GEMM": "0"}
MODES = {"off": OFF, "no-replay": {"TM_METAL_REPLAY": "0"}, "no-fast-gemm": {"TM_METAL_FAST_GEMM": "0"}, "on": {}}


@pytest.fixture(scope="module")
def program():
    from support.helpers import make_model

    return export_model(make_model(r_max=4.5))


def _atoms(rep, seed):
    rng = np.random.default_rng(seed)
    at = bulk("C", "diamond", a=3.57, cubic=True).repeat((rep, rep, rep))
    at.positions += rng.normal(scale=0.05, size=at.positions.shape)
    z = at.numbers.copy()
    z[::3] = 8
    z[1::4] = 1
    at.numbers = z
    return at


def _sequence(tm):
    """Calls on one cached graph with moving positions, a rebuild to another size, and back to a new graph of the
    first size; forces and virial on and off. Yields (graph, forces, virial) per call."""
    out = []
    for rep, seed in ((2, 0), (3, 1), (2, 2)):
        graph, _, _ = build_graph([_atoms(rep, seed)], tm.r_max, tm.species_of)
        graph.version = next_graph_version()
        rng = np.random.default_rng(seed + 10)
        for step in range(5):
            pos = graph.positions + rng.normal(scale=0.01, size=graph.positions.shape)
            g = dataclasses.replace(graph, positions=pos)
            out.append((g, step != 3, step % 2 == 0))
    return out


def _run(tm, monkeypatch, env, g, forces, virial):
    for k in OFF:
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    r = tm.compute_graph(g, forces=forces, virial=virial)
    return {k: np.array(v, copy=True) for k, v in r.items()}


def _compare(a, b, exact):
    assert a.keys() == b.keys()
    for k in a:
        if exact:
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        else:
            np.testing.assert_allclose(a[k], b[k], rtol=1e-5, atol=1e-5, err_msg=k)


def test_replay_matches_no_replay_one_engine(program, monkeypatch):
    """One engine, the modes alternating call by call (the caches persist across the switches)."""
    tm = load(program, device="metal", precision="fp32")
    for g, f, v in _sequence(tm):
        res = {name: _run(tm, monkeypatch, env, g, f, v) for name, env in MODES.items()}
        _compare(res["on"], res["no-replay"], exact=False)
        _compare(res["no-fast-gemm"], res["off"], exact=True)  # replay alone: bitwise
        _compare(res["on"], res["off"], exact=False)


def test_replay_matches_no_replay_separate_engines(program, monkeypatch):
    """An engine that always replays against one that never does, over the same sequence of calls."""
    on = load(program, device="metal", precision="fp32")
    replay_only = load(program, device="metal", precision="fp32")
    off = load(program, device="metal", precision="fp32")
    for g, f, v in _sequence(on):
        a = _run(on, monkeypatch, MODES["on"], g, f, v)
        b = _run(replay_only, monkeypatch, MODES["no-fast-gemm"], g, f, v)
        c = _run(off, monkeypatch, OFF, g, f, v)
        _compare(b, c, exact=True)
        _compare(a, c, exact=False)
        # a repeat on the replaying engine is bitwise identical
        _compare(_run(on, monkeypatch, MODES["on"], g, f, v), a, exact=True)


def test_replay_resident_mps_path(program, monkeypatch):
    """compute_torch on resident MPS tensors (the zero-copy path) with and without replay."""
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("needs torch MPS")
    tm = load(program, device="metal", precision="fp32")
    for g, f, v in _sequence(tm)[::2]:
        tensors = [torch.as_tensor(np.ascontiguousarray(x)).to(device="mps", dtype=dt)
                   for x, dt in ((g.positions, torch.float32), (g.species, torch.int32), (g.system, torch.int32),
                                 (g.sender, torch.int32), (g.receiver, torch.int32), (g.shifts, torch.float32))]
        res = {}
        for name in ("off", "no-fast-gemm", "on"):
            for k in OFF:
                monkeypatch.delenv(k, raising=False)
            for k, val in MODES[name].items():
                monkeypatch.setenv(k, val)
            r = tm.compute_torch(*tensors, g.n_systems, version=g.version, forces=f, virial=v)
            torch.mps.synchronize()
            res[name] = {k: x.detach().cpu().numpy().copy() for k, x in r.items() if x is not None}
        _compare(res["no-fast-gemm"], res["off"], exact=True)
        _compare(res["on"], res["off"], exact=False)
