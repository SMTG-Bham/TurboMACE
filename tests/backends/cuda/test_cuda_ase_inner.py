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
        a.positions[0, 0] += .02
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
    for _ in range(calls - 1):
        calc.calculate(a)
    assert calc.neighbors._ref["inner"] == calls - 1
    calc.calculate(a)
    assert isinstance(calc.neighbors._ref["inner"], dict)
    import torch

    # The fixed launch can only reuse pointers for the currently owned graph.
    # Replacing either pinned allocation must send the next call through staging.
    if (getattr(m, "_skin_rec", None) is not None and "ase_fixed" in m._skin_rec
            and os.environ.get("TM_PACKED_IO") != "0"):
        from unittest.mock import patch

        io = m._cuda_io
        initial = calc.results["forces"].copy()
        tol = 1e-10 if precision == "fp64" else 2e-5
        with patch.object(m, "_launch_skin_cuda", wraps=m._launch_skin_cuda) as stage:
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
