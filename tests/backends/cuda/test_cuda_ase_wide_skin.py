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


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_sm80_checked_shell_across_replays(precision):
    """One pair moves apart, then crosses the cutoff inside the wider bound."""
    import torch
    from support.process_helpers import ROOT, python_env, run_python

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and the MPA-0 export")
    env = python_env({"TM_DETERMINISTIC": "0", "TM_ASE_DEVICE_LIST": "1", "TM_SM80_ASE_SHELL": "1"})
    run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_check_shell'](sys.argv[2])",
               __file__, precision, cwd=ROOT, env=env)


def _check_shell(precision):
    import torch
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    path = os.environ["TM_REPEATED_MPA0"]
    calc = TurboMACECalculator(load(path, device="cuda", precision=precision))
    calc.neighbors.wider = None  # the usual width: a 2 A list would outlast these moves
    tight = TurboMACECalculator(load(path, device="cuda", precision=precision), skin=0.)
    a, delta, i, j = _crossing()
    anchor = a.positions.copy()
    streams = torch.cuda.current_stream(), torch.cuda.Stream()
    for step, offset in enumerate([0., -.35, -.34, -.33, -.32, -.31, -.3, .35, .34, -.35, .34, .33, .32]):
        a.positions[:] = anchor + offset * delta
        with torch.cuda.stream(streams[step % 2]):
            calc.calculate(a)
        tight.calculate(a)
        ref = calc.neighbors._ref
        if step == 0:
            first = ref["version"]
            assert not _pair(ref, i, j)
        else:
            assert calc.neighbors.n_builds == 2 and _pair(ref, i, j)
            assert ("shell" in ref) == (step < 7)
            assert calc.model._prepared[0] == (first if step < 7 else ref["version"])
        for name in ("energy", "forces", "stress"):
            scale = len(a) if name == "energy" else 1
            np.testing.assert_allclose(calc.results[name], tight.results[name], rtol=0., atol=2e-5 * scale)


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
    calc.neighbors.wider = None  # the usual width: a 2 A list would outlast these moves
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


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_midpoint_replays_incoming_periodic_image(precision):
    """A periodic image enters the cutoff after the first list expires."""
    import torch
    from support.process_helpers import ROOT, python_env, run_python

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 or SM100 and the MPA-0 export")
    env = python_env({"TM_DETERMINISTIC": "0", "TM_ASE_DEVICE_LIST": "1", "TM_ASE_MIDPOINT": "1"})
    run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_check_midpoint'](sys.argv[2])",
               __file__, precision, cwd=ROOT, env=env)


def _check_midpoint(precision):
    import torch
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    path = os.environ["TM_REPEATED_MPA0"]
    calc = TurboMACECalculator(load(path, device="cuda", precision=precision))
    calc.neighbors.wider = None  # the usual width: a 2 A list would outlast these moves
    tight = TurboMACECalculator(load(path, device="cuda", precision=precision), skin=0.)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    a.rattle(.01, seed=12)
    origin = a.positions.copy()
    i = int(np.argmax(origin[:, 0]))
    vectors = origin - origin[i] + a.cell[0]
    distances = np.linalg.norm(vectors, axis=1)
    j = int(np.argmin(abs(distances - 7.05)))
    direction = vectors[j] / distances[j]
    origin[j] += (7.05 - distances[j]) * direction
    delta = np.zeros_like(origin)
    delta[i], delta[j] = direction, -direction
    streams = torch.cuda.current_stream(), torch.cuda.Stream()
    # At .56 the pair is 5.93 Å apart. The later opposite excursion
    # would require another search if we had built at that frame.
    for step, offset in enumerate((0., .56, -.18, .71, .54, -.18)):
        a.positions[:] = origin + offset * delta
        with torch.cuda.stream(streams[step % 2]):
            calc.calculate(a)
        tight.calculate(a)
        ref = calc.neighbors._ref
        if step == 0:
            first = ref
            assert not _pair(first, i, j)
        elif step == 1:
            mid = ref
            assert mid["version"] != first["version"]
            np.testing.assert_allclose(mid["pos"], origin + .28 * delta, rtol=0., atol=1.e-13)
            sender, receiver, images = mid["dev"]
            image = images[(sender == i) & (receiver == j)]
            np.testing.assert_array_equal(image.cpu().numpy(), [[1, 0, 0]])
        else:
            assert ref is mid and calc.neighbors.n_builds == 2
        for name in ("energy", "forces", "stress"):
            scale = len(a) if name == "energy" else 1
            np.testing.assert_allclose(calc.results[name], tight.results[name], rtol=0., atol=2.e-5 * scale)


def test_midpoint_swapped_sites(monkeypatch):
    import torch

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100")
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    monkeypatch.setenv("TM_ASE_MIDPOINT", "1")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    atoms.positions[1] = [.5625, 0., 0.]
    builder = SkinGraphBuilder(6., lambda z: z, skin="auto", cuda=True, backend="cuda")
    builder.device_lists = len(atoms)
    builder._ase_topology(atoms)
    atoms.positions[[0, 1]] = atoms.positions[[1, 0]]
    ref = builder._ase_topology(atoms)[0]
    assert builder._ase_midpoint_used and builder.n_builds == 2
    np.testing.assert_array_equal(ref["pos"], atoms.positions)
