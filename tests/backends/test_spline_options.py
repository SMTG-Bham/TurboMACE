"""Spline options are validated and apply to the next prepared tables."""

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from support.devices import skip_unless_cuda
from turbomace import _core, load
from turbomace.export.mace_export import export_model


BUDGET = 512 << 20


@pytest.fixture(scope="module")
def program():
    return export_model(make_model())


@pytest.fixture(params=["Engine", pytest.param("CudaEngine", marks=pytest.mark.cuda)])
def native_engine(request):
    if request.param.startswith("Cuda"):
        skip_unless_cuda()
    return getattr(_core, request.param)(3, 1, 0, 4.5)


@pytest.mark.parametrize("tol", [0.0, float("nan")])
def test_rejects_invalid_spline_tolerance(native_engine, tol):
    with pytest.raises(ValueError, match="spline_tol must be finite and positive"):
        native_engine.set_options(True, tol, BUDGET)


@pytest.mark.parametrize("rmin", [float("nan"), -0.4])
def test_rejects_invalid_spline_rmin(native_engine, rmin):
    with pytest.raises(ValueError, match="spline_rmin must be finite and positive"):
        native_engine.set_options(True, 1e-7, BUDGET, rmin)


def test_rejects_spline_rmin_not_below_the_cutoff(native_engine):
    # the engine fixture has r_max = 4.5: the accuracy range [rmin, r_max) would be empty
    with pytest.raises(ValueError, match="spline_rmin must be below the model cutoff"):
        native_engine.set_options(True, 1e-7, BUDGET, 4.5)
    native_engine.set_options(True, 1e-7, BUDGET, 0.5)  # a valid value is accepted


def test_rejects_negative_spline_budget(native_engine):
    with pytest.raises(ValueError, match="spline_mem_budget must be nonnegative"):
        native_engine.set_options(True, 1e-7, -1)


def test_accepts_valid_spline_options(native_engine):
    native_engine.set_options(True, 1e-7, BUDGET)
    native_engine.set_options(False, 1e-10, 0)


def test_load_rejects_invalid_spline_tolerance(program):
    with pytest.raises(ValueError, match="spline_tol must be finite and positive"):
        load(program, spline_tol=float("nan"))


def assert_same_result(actual, expected):
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(actual[key], expected[key])


def test_cpu_option_changes_reprepare_and_reset_error(program):
    structures = sample_structures()
    tm = load(program, spline_tol=1e-4)
    tm.compute(structures)
    loose_error = tm.spline_error
    fresh_spline = load(program, spline_tol=1e-7)
    expected_spline = fresh_spline.compute(structures)
    assert loose_error > fresh_spline.spline_error > 0

    tm.engine.set_options(True, 1e-7, BUDGET)
    assert_same_result(tm.compute(structures), expected_spline)
    assert tm.spline_error == fresh_spline.spline_error

    tm.engine.set_options(False, 1e-7, BUDGET)
    expected_exact = load(program, radial="exact").compute(structures)
    assert_same_result(tm.compute(structures), expected_exact)
    assert tm.spline_error == 0

    tm.engine.set_options(True, 1e-7, BUDGET)
    assert_same_result(tm.compute(structures), expected_spline)
    assert tm.spline_error == fresh_spline.spline_error


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_reprepare_resets_error(program, precision):
    skip_unless_cuda()
    structures = sample_structures()
    tm = load(program, device="cuda", precision=precision, spline_tol=1e-4)
    tm.compute(structures)
    loose_error = tm.spline_error
    fresh = load(program, device="cuda", precision=precision, spline_tol=1e-7)
    expected = fresh.compute(structures)
    assert loose_error > fresh.spline_error > 0

    tm.engine.set_options(True, 1e-7, BUDGET)
    assert_same_result(tm.compute(structures), expected)
    assert tm.spline_error == fresh.spline_error


def test_spline_budget_defaults_per_device():
    """The helper gives the upper limit. Metal's automatic cubic limit stays at 512 MiB."""
    from turbomace.model import default_spline_budget

    assert default_spline_budget("cpu") == 4 << 30
    limit = default_spline_budget("metal")
    assert 512 << 20 <= limit <= 4 << 30
    if not _core.has_metal:
        assert limit == BUDGET
    b = default_spline_budget("cuda:0")
    assert 512 << 20 <= b <= 4 << 30


def test_load_passes_spline_budget(program):
    """The fallback over the budget is tests/backends/test_fallback_warnings.py."""
    assert load(program).spline_mem_budget == 4 << 30
    assert load(program, spline_mem_budget=1).spline_mem_budget == 1
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="spline_mem_budget"):
            load(program, spline_mem_budget=bad)


def test_metal_auto_budget_survives_lowering_and_adapters(program, monkeypatch):
    from turbomace import model

    # Observe the third argument to the real lowering without requiring a Metal device.
    class Recorder:
        def __init__(self, *args):
            pass

        def set_options(self, spline, tol, budget):
            self.budget = budget

        def add_op(self, *args):
            pass

        def set_sh_frame(self, *args):
            pass

    monkeypatch.setattr(_core, "has_metal", True)
    monkeypatch.setattr(_core, "MetalEngine", Recorder, raising=False)
    monkeypatch.setattr(_core, "metal_quintic_budget", lambda: 2 << 30, raising=False)
    assert model.default_spline_budget("metal") == 2 << 30
    for limit in (None, 0, BUDGET, 2 << 30, 6 << 30):
        tm = load(program, device="metal", precision="fp32", spline_mem_budget=limit)
        assert tm.engine.budget == limit
        assert tm.spline_mem_budget == (2 << 30 if limit is None else limit)
        assert model.as_model(tm, spline_mem_budget=limit) is tm
        if limit is None:
            with pytest.raises(ValueError, match="spline_mem_budget"):
                model.as_model(tm, spline_mem_budget=tm.spline_mem_budget)
