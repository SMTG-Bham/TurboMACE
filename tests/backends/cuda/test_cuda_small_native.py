"""The small-graph host path on CUDA (#765): ``compute_graph`` on a :meth:`TurboMACE.device_graph` and the ASE calculator
copy in, run and copy back in one engine call (``compute_io``), a replayed graph reads and writes the caller's buffers
in place once their addresses repeat (static IO of edge-array graphs) and is launched on the caller's stream, and the
geometry flag is read from a pinned copy that every evaluation writes. Each of these gives the bits of the per-step
paths it replaces (``TM_CG_LEAN=0``, ``TM_SIO_EDGES=0``, ``TM_GRAPH_USER_STREAM=0``), rejects invalid geometry on a
replay and recovers on the next valid call. Environment switches are read once per process, so the A/B runs are fresh
subprocesses."""

import dataclasses
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.build import bulk

from support.devices import requires_cuda
from support.process_helpers import python_env, run_python
from turbomace.neighbors import build_graph

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.fixture(scope="module", params=["fp32", "fp64"])
def model(request):
    from support.helpers import make_model
    from turbomace import load
    from turbomace.export.mace_export import export_model

    return load(export_model(make_model(seed=3)), device="cuda", precision=request.param)


def _atoms(rep=(2, 2, 2), seed=1):
    rng = np.random.default_rng(seed)
    a = bulk("C", "diamond", a=3.57, cubic=True) * rep
    a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
    a.rattle(0.1, seed=seed)
    return a


def _same(x, y):
    assert x.keys() == y.keys()
    for k in x:
        np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


def _fresh(model, g, **kw):
    return model.compute_graph(dataclasses.replace(g, version=-1), **kw)


@pytest.mark.parametrize("rep", [(2, 2, 2), (6, 6, 5)])  # 64 atoms (graph replay) and 1440 (direct pipeline)
def test_device_graph_one_call_matches_fresh_calls(model, rep):
    """Host positions every step, a device tensor overwritten in place, a new device tensor every step and two device
    tensors in turn (static IO never engages: their addresses do not repeat), outputs not asked for: the bits of a
    fresh call each, through replays."""
    g, _, _ = build_graph([_atoms(rep)], model.r_max, model.species_of)
    dg, dt, dn, da = (model.device_graph(g) for _ in range(4))
    two = [torch.empty_like(da.positions) for _ in range(2)]
    rng = np.random.default_rng(5)
    base = g.positions.copy()
    for step in range(6):
        pos = base + rng.uniform(-0.02, 0.02, size=base.shape)
        g.positions = dg.positions = pos
        dt.positions.copy_(torch.from_numpy(pos))
        dn.positions = torch.as_tensor(pos, device=dn.sender.device).clone()
        two[step % 2].copy_(torch.from_numpy(pos))
        da.positions = two[step % 2]
        want = _fresh(model, g)
        for d in (dg, dt, dn, da):
            _same(model.compute_graph(d), want)
        for kw in ({"forces": False}, {"virial": False}, {"forces": False, "virial": False}):
            _same(model.compute_graph(dg, **kw), _fresh(model, g, **kw))


def test_device_graph_record_follows_the_graph(model):
    """New arrays assigned to a device graph (shifts after a cell change), another graph in between, a dropped graph:
    every call its fresh bits; the record holds no reference that keeps a dropped graph's memory alive."""
    import weakref

    a = _atoms()
    g, _, _ = build_graph([a], model.r_max, model.species_of)
    other, _, _ = build_graph([_atoms((3, 2, 2), 2)], model.r_max, model.species_of)
    dg, do = model.device_graph(g), model.device_graph(other)
    _same(model.compute_graph(dg), _fresh(model, g))
    for s in (1.001, 0.998):
        g.positions = dg.positions = g.positions * s
        g.shifts = g.shifts * s
        dg.shifts = torch.as_tensor(g.shifts, device=dg.shifts.device)
        _same(model.compute_graph(dg), _fresh(model, g))
        _same(model.compute_graph(do), _fresh(model, other))
        _same(model.compute_graph(dg), _fresh(model, g))
    ref = weakref.ref(do.sender)
    del do
    assert ref() is None


def test_geometry_errors_on_replay(model):
    """A NaN position after the graph is captured is rejected by the device-graph call (compute_io) and the ASE
    calculator (finish_io), and the next valid call returns its fresh bits."""
    from turbomace.ase import TurboMACECalculator

    a = _atoms()
    g, _, _ = build_graph([a], model.r_max, model.species_of)
    dg = model.device_graph(g)
    for _ in range(3):  # direct, capture, replay
        _same(model.compute_graph(dg), _fresh(model, g))
    bad = g.positions.copy()
    bad[3, 1] = np.nan
    dg.positions = bad
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.compute_graph(dg)
    dg.positions = g.positions
    _same(model.compute_graph(dg), _fresh(model, g))
    for _ in range(3):  # energy only: the evaluation's early exit writes the flag's copy too
        _same(model.compute_graph(dg, forces=False, virial=False), _fresh(model, g, forces=False, virial=False))
    dg.positions = bad
    with pytest.raises(RuntimeError, match="nonfinite"):
        model.compute_graph(dg, forces=False, virial=False)
    dg.positions = g.positions
    _same(model.compute_graph(dg, forces=False, virial=False), _fresh(model, g, forces=False, virial=False))
    b = a.copy()
    calc = b.calc = TurboMACECalculator(model)
    for _ in range(4):  # the skin list's direct call, capture and replays
        b.positions = b.positions + 1e-4
        b.get_forces()
    want = dict(calc.results)
    ref, cell, pbc, pos = calc.neighbors.topology(b)
    nan_pos = pos.copy()
    nan_pos[5, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):  # (the calculator's own call, at the list's version)
        calc.model._compute_skin_cuda(b, ref, cell, pbc, nan_pos, True, False)
    res = calc.model._compute_skin_cuda(b, ref, cell, pbc, pos, True, False)
    np.testing.assert_array_equal(res["forces"], want["forces"])
    assert float(res["energy"]) == want["energy"]


_CHILD = """
import sys, dataclasses, numpy as np, torch
sys.path.insert(0, {tests!r})
from ase.build import bulk
from support.helpers import make_model
from turbomace import load, next_graph_version
from turbomace.ase import TurboMACECalculator
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
tm = load(export_model(make_model(seed=3)), device="cuda", precision={precision!r})
rng = np.random.default_rng(0)
a = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
a.set_atomic_numbers(rng.choice([1, 6, 8], size=len(a)))
a.rattle(0.1, seed=1)
g, _, _ = build_graph([a], tm.r_max, tm.species_of)
out = []
base = g.positions.copy()
def step(k):
    return base + 0.01 * np.sin(np.arange(base.size) + k).reshape(base.shape)
dg = tm.device_graph(g)
for k in range(5):  # host positions: direct, capture, replays
    dg.positions = step(k)
    out.append(tm.compute_graph(dg))
sys.stderr.write("MARK host\\n")
two = [torch.empty((len(base), 3), dtype=torch.float64, device=dg.sender.device) for _ in range(2)]
for k in range(5):  # two device tensors in turn: their addresses never repeat, the staged graph replays
    two[k % 2].copy_(torch.from_numpy(step(10 + k)))
    dg.positions = two[k % 2]
    out.append(tm.compute_graph(dg))
sys.stderr.write("MARK alternate\\n")
gv = dataclasses.replace(g, version=next_graph_version())
for k in range(4):  # a versioned host graph (the packed path)
    gv.positions = step(20 + k)
    out.append(tm.compute_graph(gv))
b = a.copy()
b.calc = TurboMACECalculator(tm)
for k in range(5):
    b.positions = step(30 + k)
    out.append({{"energy": np.array([b.get_potential_energy()]), "forces": b.get_forces(), "stress": b.get_stress()}})
np.save({out!r}, np.concatenate([np.ravel(r[k]) for r in out for k in sorted(r)]))
"""


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env({"TM_DEBUG": "1", **env_overrides}, remove=("TM_PROFILE", "TM_GRAPH"))
        res = run_python(_CHILD.format(tests=tests, precision=precision, out=out), env=env, options=("-W", "ignore"))
        return np.load(out), res.stderr


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_switches_give_the_same_bits_and_one_capture(precision):
    """TM_CG_LEAN=0 (compute_torch's checks and the staged copies), TM_SIO_EDGES=0 (staged edge-array graphs) and
    TM_GRAPH_USER_STREAM=0 (replays on the engine's stream): the same bits. Host positions capture once (static IO
    after the second call); device positions in two alternating buffers capture once too (never static IO), never once
    per call."""
    new, log = _run(precision, {})
    for switch in ("TM_CG_LEAN", "TM_SIO_EDGES", "TM_GRAPH_USER_STREAM"):
        old, _ = _run(precision, {switch: "0"})
        np.testing.assert_array_equal(new, old, err_msg=switch)
    host, rest = log.split("MARK host")
    alternate = rest.split("MARK alternate")[0]
    assert host.count("cuda graph:") == 1 and "static io 1" in host, host[-2000:]
    assert alternate.count("cuda graph:") == 1 and "static io 0" in alternate, alternate[-2000:]
