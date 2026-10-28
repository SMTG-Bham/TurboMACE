"""Fallbacks are reported as TurboMACEWarning (once per model) and through TurboMACE.notices."""

import warnings

import numpy as np
import pytest

from helpers import make_model, mace_oracle, sample_structures
from test_engine_cpu import engine_on_oracle_graph
from turbomace import TurboMACEWarning, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def case():
    model = make_model()
    return export_model(model), mace_oracle(model, sample_structures())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_spline_budget_fallback_warns_once_and_stays_correct(case, precision):
    prog, o = case
    tm = load(prog, precision=precision)
    tm.engine.set_options(True, 1e-7, 1)  # a one-byte spline budget: the tables cannot fit
    assert tm.notices == []  # nothing is prepared before the first call
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    assert tm.notices and "set_options" in tm.notices[0]
    with warnings.catch_warnings():  # the same notice is not repeated
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(load(prog, radial="exact", precision=precision), o)
    tol = 1e-9 if precision == "fp64" else 2e-4
    assert np.abs(res["forces"] - exact["forces"]).max() < tol * max(1.0, np.abs(exact["forces"]).max())


def test_normal_run_is_silent(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog)
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


def test_exact_radial_is_a_choice_not_a_fallback(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, radial="exact")
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


@pytest.mark.cuda
def test_cuda_normal_run_is_silent(case):
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    prog, o = case
    for precision in ("fp64", "fp32"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)
            tm = load(prog, device="cuda", precision=precision)
            engine_on_oracle_graph(tm, o)
            assert tm.notices == []
