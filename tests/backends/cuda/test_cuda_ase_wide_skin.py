"""A Verlet pair can enter the cutoff after both sites move inwards."""

import os

import numpy as np
import pytest
from ase.build import bulk

from support.devices import requires_cuda
from turbomace.neighbors import SkinGraphBuilder

pytestmark = [pytest.mark.cuda, requires_cuda]


def _crossing():
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 6
    a.rattle(.01, seed=105)
    i = len(a) - 1
    distance = np.linalg.norm(a.positions - a.positions[i], axis=1)
    j = np.argmin(abs(distance - 6.52))
    direction = (a.positions[j] - a.positions[i]) / distance[j]
    a.positions[j] = a.positions[i] + 6.52 * direction
    delta = np.zeros_like(a.positions)
    delta[i] = direction
    delta[j] = -direction
    return a, delta, i, j


def _pair(ref, i, j):
    send, receive, _ = ref["dev"]
    return ((send == int(i)) & (receive == int(j))).any().item()


def test_wide_list_contains_incoming_pair(monkeypatch):
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    a, delta, i, j = _crossing()
    nl = SkinGraphBuilder(6., lambda z: z, skin="auto", backend="cuda", cuda=True)
    nl.device_lists = len(a)
    anchor = a.positions.copy()
    initial = nl._ase_topology(a)[0]
    assert not _pair(initial, i, j)
    a.positions[:] = anchor - .3 * delta
    wide = nl._ase_topology(a)[0]
    assert _pair(wide, i, j) and _pair(wide, j, i)
    assert wide["version"] != initial["version"]
    a.positions[:] = anchor + .3 * delta
    assert np.linalg.norm(a.positions[i] - a.positions[j]) < nl.cutoff
    assert nl._ase_topology(a)[0] is wide and nl.n_builds == 2
    a.positions[:] = anchor + .32 * delta
    fresh = nl._ase_topology(a)[0]
    assert fresh is not wide and _pair(fresh, i, j)
    assert nl.n_builds == 3


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_wide_results_across_streams(precision):
    from support.process_helpers import ROOT, python_env, run_python

    if not os.environ.get("TM_REPEATED_MPA0"):
        pytest.skip("set TM_REPEATED_MPA0 to an MPA-0 export")
    env = python_env({"TM_DETERMINISTIC": "0", "TM_ASE_DEVICE_LIST": "1"})
    run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_check'](sys.argv[2])",
               __file__, precision, cwd=ROOT, env=env)


def _check(precision):
    import torch
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    path = os.environ["TM_REPEATED_MPA0"]
    model = load(path, device="cuda", precision=precision)
    calc = TurboMACECalculator(model)
    tight = TurboMACECalculator(load(path, device="cuda", precision=precision), skin=0.)
    a, delta, _, _ = _crossing()
    anchor = a.positions.copy()
    streams = torch.cuda.current_stream(), torch.cuda.Stream()
    tol = 1.e-10 if precision == "fp64" else 2.e-5
    for step, offset in enumerate((0., -.3, .3, -.3, .31, .32, .30, .29)):
        a.positions[:] = anchor + offset * delta
        if step == 6:
            a.cell[1, 0] += .001
        if step == 7:
            a.numbers[-1] = 6
        with torch.cuda.stream(streams[step % 2]):
            calc.calculate(a)
        tight.calculate(a)
        for name in ("energy", "forces", "stress"):
            scale = len(a) if name == "energy" else 1
            np.testing.assert_allclose(calc.results[name], tight.results[name], rtol=0., atol=tol * scale)
        if step in (1, 2, 3, 4):
            assert calc.neighbors.n_builds == 2 and calc.neighbors._ref["contained"] > .62
        if step == 5:
            assert calc.neighbors.n_builds == 3


def test_delayed_list_checks_fixed_cell_motion(monkeypatch):
    """The short list encloses both opposite excursions from the initial positions."""
    import torch

    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    a.rattle(.01, seed=103)
    nl = SkinGraphBuilder(6., lambda z: z, skin="auto", backend="cuda", cuda=True)
    nl.device_lists = len(a)
    anchor = a.positions.copy()
    outer = nl._ase_topology(a)[0]
    cap = torch.cuda.get_device_capability()
    delay = 255 if cap == (10, 0) else 15 if cap == (8, 0) else 127
    offsets = np.random.default_rng(18).uniform(-.17, .17, anchor.shape)
    a.positions[:] = anchor + offsets
    for _ in range(delay - 1):
        assert nl._ase_topology(a)[0] is outer
    inner = nl._ase_topology(a)[0]
    assert inner is not outer and inner["version"] != outer["version"]
    assert inner["contained"] == pytest.approx(.625)
    np.testing.assert_array_equal(inner["pos"], anchor)
    a.positions[:] = anchor - offsets
    assert nl._ase_topology(a)[0] is inner
    a.positions[0] = anchor[0] + .19
    assert nl._ase_topology(a)[0] is outer and outer["inner"] is None


def test_sm80_mixed_image_replay(tmp_path):
    import torch
    from support.process_helpers import ROOT, python_env, run_python

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and the MPA-0 export")
    program = """
import os, sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.ase import TurboMACECalculator

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed", radial="spline")
calc = TurboMACECalculator(model, skin=.5)
out = {}
for side in [6, 8, 6]:
    a = bulk('Si', 'diamond', a=5.43, cubic=True) * side
    a.rattle(.02, seed=48)
    for step in range(12):
        a.positions[-1, 1] += .002
        if step == 7:
            a.set_cell(a.cell.array * 1.0002)
        if step == 9:
            a.positions[0, 0] += .6
        calc.calculate(a)
        for key in ('energy', 'forces', 'stress'):
            out[str(len(out))] = np.array(calc.results[key])
np.savez(sys.argv[1], **out)
"""
    for tag, extra in (("auto", {}), ("direct", {"TM_GRAPH": "0"})):
        env = python_env({"TM_DEBUG": "1", "TM_STATIC_IO": "1", **extra}, remove=("TM_GRAPH", "TM_GRAPH_MAX"))
        log = run_python(program, tmp_path / f"{tag}.npz", cwd=ROOT, env=env).stderr
        assert ("cuda graph: instantiated" in log) == (tag == "auto"), log[-1200:]
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "direct.npz") as direct:
        assert len(auto.files) == 108 and auto.files == direct.files
        for key in auto.files:
            assert np.isfinite(auto[key]).all()
            np.testing.assert_allclose(auto[key], direct[key], rtol=2e-6, atol=2e-5)
