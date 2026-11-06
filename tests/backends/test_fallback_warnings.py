"""Fallbacks and missed accuracy targets produce notices once per distinct message."""

import warnings

import numpy as np
import pytest

from support.helpers import make_model, mace_oracle, sample_structures
from support.model_cases import engine_on_oracle_graph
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
    assert "on the CPU" in tm.notices[0] and "KB per edge" in tm.notices[0]  # cost and memory of the fallback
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
    """An achievable accuracy target and specialised kernels need no notice."""
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    prog, o = case
    for precision in ("fp64", "fp32"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", TurboMACEWarning)
            # Float coefficient rounding can exceed the default 1e-7 target;
            # that accuracy notice is independent of kernel fallback behaviour.
            tm = load(prog, device="cuda", precision=precision,
                      spline_tol=1e-6 if precision == "fp32" else 1e-7)
            engine_on_oracle_graph(tm, o)
            assert tm.spline_error <= tm.spline_tol
            assert tm.notices == []


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_spline_budget_fallback_warns_once_and_stays_correct(case, precision):
    """Over the budget CUDA falls back to the exact radial MLP on the GPU (#23) with the CPU's notice."""
    import torch
    import turbomace._core as core

    if not (core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    prog, o = case
    tm = load(prog, device="cuda", precision=precision, spline_mem_budget=1)
    with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1 and "set_options" in tm.notices[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    exact = engine_on_oracle_graph(load(prog, radial="exact", precision=precision), o)
    tol = 1e-9 if precision == "fp64" else 2e-4
    assert np.abs(res["forces"] - exact["forces"]).max() < tol * max(1.0, np.abs(exact["forces"]).max())


# ---------------------------------------------------------------- Metal
def _metal_available():
    import turbomace._core as core

    return core.has_metal and bool(core.metal_devices())


metal_only = pytest.mark.skipif(not _metal_available(), reason="needs a Metal device")


@pytest.mark.metal
@metal_only
def test_metal_normal_run_is_silent(case):
    prog, o = case
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
        engine_on_oracle_graph(tm, o)
        assert tm.spline_error <= tm.spline_tol
        assert tm.notices == []


@pytest.mark.metal
@metal_only
def test_metal_symcon_fallback_warns_once_and_stays_correct():
    """A symmetric contraction beyond the specialised-kernel limits (16 components, correlation 4: 968
    stored monomials > 160) runs on the generic Metal kernels, says so once, and agrees with the CPU engine."""
    model = make_model(hidden="8x0e+8x1o", max_ell=3, correlation=4)
    prog = export_model(model)
    o = mace_oracle(model, sample_structures())
    tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
    assert tm.notices == []  # nothing is prepared before the first call
    with pytest.warns(TurboMACEWarning, match="too large for the model-specialised Metal kernels") as rec:
        res = engine_on_oracle_graph(tm, o, version=1)
    assert len(rec) == 1
    assert tm.notices and "generic Metal kernels" in tm.notices[0]
    with warnings.catch_warnings():  # not repeated
        warnings.simplefilter("error", TurboMACEWarning)
        engine_on_oracle_graph(tm, o, version=2)
    ref = engine_on_oracle_graph(load(prog, precision="fp32"), o)
    for key, tol in (("energy", 2e-5), ("forces", 2e-4), ("stress", 2e-5)):
        scale = max(1.0, np.abs(ref[key]).max())
        assert np.abs(res[key] - ref[key]).max() < tol * scale, key


@pytest.mark.metal
@metal_only
def test_metal_tm_jit_off_is_a_choice_not_a_fallback(case, monkeypatch):
    prog, o = case
    monkeypatch.setenv("TM_JIT", "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        tm = load(prog, device="metal", precision="fp32", spline_tol=1e-6)
        engine_on_oracle_graph(tm, o)
        assert tm.notices == []


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_polar_phase_tables_over_budget_warn_and_match(monkeypatch, precision):
    """Polar models on the CPU: k-space phase tables over TM_LR_MB are recomputed in every pass, with a notice."""
    from support.polar_cases import oracle_skip, structures, with_inputs

    reason = oracle_skip()
    if reason:
        pytest.skip(reason)
    from turbomace._testing import make_polar_model

    prog = export_model(make_polar_model())
    ats = with_inputs(structures())
    with warnings.catch_warnings():
        warnings.simplefilter("error", TurboMACEWarning)
        ref = load(prog, radial="exact", precision=precision).compute(ats)
    monkeypatch.setenv("TM_LR_MB", "0")
    tm = load(prog, radial="exact", precision=precision)
    with pytest.warns(TurboMACEWarning, match="phase tables exceed TM_LR_MB") as rec:
        res = tm.compute(ats)
    assert len(rec) == 1
    for k in ("energy", "forces", "stress"):
        assert np.allclose(res[k], ref[k], rtol=1e-12 if precision == "fp64" else 1e-6, atol=1e-12), k
