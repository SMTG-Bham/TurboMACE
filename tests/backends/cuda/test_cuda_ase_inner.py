"""Automatic shorter ASE list and its fallback to the original outer list."""

import os

import numpy as np
import pytest
from ase import Atoms

from support.devices import requires_cuda
from turbomace.neighbors import SkinGraphBuilder

pytestmark = [pytest.mark.cuda, requires_cuda]


def _cell(size=10):
    unit = Atoms("BaTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * 3.905, pbc=True)
    return unit * size


@pytest.mark.parametrize("rep", [5, 6])
def test_inner_list_waits_for_reuse(monkeypatch, rep):
    """Exercise both outer skins, even when no checkpoint is available."""
    import torch

    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    a = _cell(rep)
    nl = SkinGraphBuilder(6., lambda z: z, skin="auto", backend="cuda", cuda=True)
    nl.device_lists = len(a)
    cap = torch.cuda.get_device_capability()
    calls = 16 if cap == (8, 0) else 128
    if cap == (10, 0) and rep == 5:
        calls = 256
    outer = nl._ase_topology(a)[0]
    for _ in range(calls - 2):
        assert nl._ase_topology(a)[0] is outer
    inner = nl._ase_topology(a)[0]
    assert 0 < inner.n_edges() <= .85 * outer.n_edges()
    a.positions[0, 0] += .1
    assert nl._ase_topology(a)[0] is outer
    assert outer["inner"] is None


@pytest.mark.parametrize("change", ["motion", "strain", "determinism", "species", "pbc"])
def test_inner_list_falls_back(monkeypatch, change):
    monkeypatch.setenv("TM_DETERMINISTIC", "0")
    monkeypatch.setenv("TM_ASE_DEVICE_LIST", "1")
    a = _cell()
    nl = SkinGraphBuilder(6., lambda z: z, skin="auto", backend="cuda", cuda=True)
    nl.device_lists = len(a)

    def current():
        return nl._ase_topology(a)[0]

    outer = current()
    for _ in range(14):
        assert current() is outer
    inner = current()
    assert 0 < inner.n_edges() < outer.n_edges()
    assert inner["version"] != outer["version"]
    a.positions[0, 0] += .01
    assert current() is inner
    if change == "motion":
        # A single 0.03 Å excursion fits the guarded 0.1 Å list.
        a.positions[0, 0] += .02
        assert current() is inner
        # The half-skin boundary itself must retire it.
        a.positions[0, 0] = inner["pos"][0, 0] + .05
    elif change == "strain":
        a.cell[1, 0] += .001
    elif change == "pbc":
        a.pbc[2] = False
        assert current() is not outer and nl.n_builds == 2
        return
    elif change == "species":
        a.numbers[0] = 38
        assert current() is not outer and nl.n_builds == 2
        return
    else:
        monkeypatch.setenv("TM_DETERMINISTIC", "1")
    assert current() is outer
    assert current() is outer and nl.n_builds == 1


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
def test_inner_list_matches_explicit_skin(precision):
    from support.process_helpers import ROOT, python_env, run_python

    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("set TM_REPEATED_MPA0 to the MPA-0 export")
    # The native engine caches its reduction mode at first use. Keep the
    # default atomic launch out of the deterministic pytest process.
    env = python_env({"TM_DETERMINISTIC": "0", "TM_ASE_DEVICE_LIST": "1"})
    run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_compare'](sys.argv[2])",
               __file__, precision, cwd=ROOT, env=env)


def _compare(precision):
    import torch
    from ase.build import bulk

    _compare_cell(precision, _cell(), .5, 16)
    _compare_cell(precision, _cell(8), .5, 16)
    cap = torch.cuda.get_device_capability()
    calls = 16 if cap == (8, 0) else 128
    _compare_cell(precision, _cell(6), .5, calls)
    _compare_cell(precision, bulk("Si", "diamond", a=5.43, cubic=True) * 4, 1., 256 if cap == (10, 0) else calls)
    if cap == (10, 0):
        _compare_cell(precision, bulk("Si", "diamond", a=5.43, cubic=True) * 2, 1., 256)


def _compare_cell(precision, a, skin, calls):
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    path = os.environ["TM_REPEATED_MPA0"]
    m = load(path, device="cuda", precision=precision)
    a.rattle(.02, seed=0)
    calc = TurboMACECalculator(m)
    full = TurboMACECalculator(m, skin=skin)
    import torch
    from unittest.mock import patch

    for step in range(calls - 1):
        if (step == 3 and len(a) < 1024 and torch.cuda.get_device_capability() in ((8, 0), (10, 0))
                and "ase_fixed" in (getattr(m, "_skin_rec", None) or ())
                and os.environ.get("TM_ASE_LAUNCH_FIRST") != "0"):
            # Before the shorter-list trial a prepared outer hit must
            # preserve the graph version, trial clock and previous output.
            ref = calc.neighbors._ref
            prior = calc.results["forces"]
            saved = prior.copy()
            original = a.positions[-1, 0]
            a.positions[-1, 0] += .002
            with patch.dict(os.environ, TM_ASE_SHORT_IO="1"), torch.cuda.stream(torch.cuda.Stream()), \
                    patch.object(calc.neighbors, "_ase_topology", side_effect=AssertionError("nominal list missed")):
                calc.calculate(a)
            assert calc.neighbors._ref is ref and ref["inner"] == step + 1
            np.testing.assert_array_equal(prior, saved)
            assert not np.array_equal(prior, calc.results["forces"])
            a.positions[-1, 0] = original
        else:
            calc.calculate(a)
    assert calc.neighbors._ref["inner"] == calls - 1
    calc.calculate(a)
    assert isinstance(calc.neighbors._ref["inner"], dict)

    # The fixed launch can only reuse pointers for the currently owned graph.
    # Replacing either pinned allocation must send the next call through staging.
    if (getattr(m, "_skin_rec", None) is not None and "ase_fixed" in m._skin_rec
            and os.environ.get("TM_PACKED_IO") != "0"):
        io = m._cuda_io
        initial = calc.results["forces"].copy()
        tol = 1e-10 if precision == "fp64" else 2e-5
        if (len(a) < 1024 and torch.cuda.get_device_capability() in ((8, 0), (10, 0))
                and os.environ.get("TM_ASE_LAUNCH_FIRST") != "0"):
            # Change geometry and stream on every hit. Exercise static IO,
            # staged IO and a return to static IO on the same cached list.
            anchor = a.positions[-1].copy()
            stream = torch.cuda.Stream()
            for delta, static in ((.002, "1"), (-.003, "0"), (0., "1")):
                a.positions[-1, 0] = anchor[0] + delta
                with patch.dict(os.environ, TM_ASE_SHORT_IO="1", TM_STATIC_IO=static), torch.cuda.stream(stream), \
                        patch.object(calc.neighbors, "_ase_topology", side_effect=AssertionError("short list missed")):
                    calc.calculate(a)
                short = dict(calc.results)
                with patch.dict(os.environ, TM_ASE_SHORT_IO="0"):
                    calc.calculate(a)
                for name in ("energy", "forces", "stress"):
                    scale = len(a) if name == "energy" else 1
                    np.testing.assert_allclose(short[name], calc.results[name], atol=tol * scale, rtol=0)
                if delta:
                    assert not np.array_equal(short["forces"], initial)
        with patch.dict(os.environ, TM_ASE_SHORT_IO="1"), \
                patch.object(m, "_launch_skin_cuda", wraps=m._launch_skin_cuda) as stage:
            def check(calls):
                calc.calculate(a)
                np.testing.assert_allclose(calc.results["forces"], initial, atol=tol, rtol=0)
                assert stage.call_count == calls

            check(0)
            io._grow_in(io._in_host.numel() + 1)
            check(1)
            check(1)
            io.outputs(io._out_host.numel() + 1, 1, True, True)
            check(2)
            check(2)
            with patch.dict(os.environ, TM_CG_LEAN="0"):
                check(3)
            check(4)
            check(4)
            full.calculate(a)
            check(6)
            check(6)
    saved = calc.results["forces"]
    expected = saved.copy()
    stream = torch.cuda.Stream()
    for step in (.01, -.02, .15):
        a.positions[0] += step
        with torch.cuda.stream(stream):
            calc.calculate(a)
        np.testing.assert_array_equal(saved, expected)
        full.calculate(a)
        for key in ("energy", "forces", "stress"):
            scale = len(a) if key == "energy" else 1
            tol = 1e-10 if precision == "fp64" else 2e-5
            np.testing.assert_allclose(calc.results[key], full.results[key], rtol=0, atol=scale * tol)
    assert calc.neighbors._ref["inner"] is None
    assert "inner" not in full.neighbors._ref


@pytest.mark.parametrize("short", ["0", "1"])
def test_failed_ase_geometry_retries_on_getter(short):
    """A failed submission must never associate the new geometry with old forces."""
    import torch
    from support.process_helpers import ROOT, python_env, run_python

    if not os.getenv("TM_REPEATED_MPA0") or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100 with the MPA-0 export")
    env = python_env({"TM_DETERMINISTIC": "0", "TM_ASE_DEVICE_LIST": "1", "TM_ASE_SHORT_IO": short})
    run_python("import runpy, sys; runpy.run_path(sys.argv[1])['_check_failed_geometry']()",
               __file__, cwd=ROOT, env=env)


def _check_failed_geometry():
    from ase.build import bulk
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    path = os.environ["TM_REPEATED_MPA0"]
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    a.rattle(.02, seed=36)
    a.positions[1] = a.positions[0] + [.75, 0., 0.]
    calc = TurboMACECalculator(load(path, device="cuda", precision="mixed"))
    a.calc = calc
    for _ in range(3):
        calc.calculate(a)
    ref = calc.neighbors._ref
    assert ref["inner"] == 3
    initial = a.positions.copy()
    prior = calc.results["forces"].copy()
    a.positions[:2] = .5 * (a.positions[0] + a.positions[1])
    with pytest.raises(RuntimeError, match="coincident atoms"):
        calc.calculate(a)
    assert calc.atoms is None and not calc.results and calc.neighbors._ref is ref
    with pytest.raises(RuntimeError, match="coincident atoms"):
        a.get_forces()
    a.positions[:] = initial
    np.testing.assert_allclose(a.get_forces(), prior, rtol=2.e-5, atol=2.e-5)


@pytest.mark.parametrize("short", ["0", "1"])
def test_ase_rebuilds_after_native_rollback(monkeypatch, short):
    """Make the engine reject one stale graph, then retry the identical frame."""
    import torch
    from ase.build import bulk
    from turbomace import load
    from turbomace.ase import TurboMACECalculator

    if not os.getenv("TM_REPEATED_MPA0") or torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100 with the MPA-0 export")
    for key in ("TM_CG_LEAN", "TM_PACKED_IO", "TM_ASE_LAUNCH_FIRST", "TM_ASE_DEVICE_LIST"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("TM_ASE_SHORT_IO", short)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * 4
    a.rattle(.02, seed=19)
    model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed")
    calc = TurboMACECalculator(model)
    for _ in range(3):
        calc.calculate(a)
    expected = calc.results.copy()
    original = model.engine

    class StaleVersion:
        def __getattr__(self, key):
            return getattr(original, key)

        def compute_io(self, *args):
            assert args[6:9] == (0, 0, 0) and args[9] == model._prepared[0]
            return original.compute_io(*args[:9], args[9] + 1, *args[10:])

    with monkeypatch.context() as patch:
        patch.setattr(model, "engine", StaleVersion())
        with pytest.raises(ValueError, match="no matching graph"):
            calc.calculate(a)
    assert model._prepared is None and model._skin_rec is None and not calc.results
    calc.calculate(a)
    for key in ("forces", "stress", "energy"):
        np.testing.assert_allclose(calc.results[key], expected[key], rtol=0., atol=1.e-5)
