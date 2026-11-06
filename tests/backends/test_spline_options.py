"""Spline options are validated and apply to the next prepared tables."""

import numpy as np
import pytest

from support.helpers import make_model, sample_structures
from turbomace import _core, load
from turbomace.export.mace_export import export_model


BUDGET = 512 << 20


@pytest.fixture(scope="module")
def program():
    return export_model(make_model())


@pytest.fixture(params=[
    "Engine",
    "EngineF32",
    pytest.param("CudaEngine", marks=pytest.mark.cuda),
    pytest.param("CudaEngineF32", marks=pytest.mark.cuda),
])
def native_engine(request):
    if request.param.startswith("Cuda"):
        import torch

        if not (_core.has_cuda and torch.cuda.is_available()):
            pytest.skip("needs CUDA build and device")
    return getattr(_core, request.param)(3, 1, 0, 4.5)


@pytest.mark.parametrize("tol", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_rejects_invalid_spline_tolerance(native_engine, tol):
    with pytest.raises(ValueError, match="spline_tol must be finite and positive"):
        native_engine.set_options(True, tol, BUDGET)


@pytest.mark.parametrize("rmin", [float("nan"), float("inf"), -float("inf"), 0.0, -0.4])
def test_rejects_invalid_spline_rmin(native_engine, rmin):
    with pytest.raises(ValueError, match="spline_rmin must be finite and positive"):
        native_engine.set_options(True, 1e-7, BUDGET, rmin)


@pytest.mark.parametrize("rmin", [4.5, 10.0])
def test_rejects_spline_rmin_not_below_the_cutoff(native_engine, rmin):
    # the engine fixture has r_max = 4.5: the accuracy range [rmin, r_max) would be empty
    with pytest.raises(ValueError, match="spline_rmin must be below the model cutoff"):
        native_engine.set_options(True, 1e-7, BUDGET, rmin)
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


def test_cpu_zero_budget_falls_back_to_exact_and_resets_error(program):
    structures = sample_structures()
    tm = load(program)
    tm.compute(structures)
    assert tm.spline_error > 0

    tm.engine.set_options(True, 1e-7, 0)
    expected = load(program, radial="exact").compute(structures)
    assert_same_result(tm.compute(structures), expected)
    assert tm.spline_error == 0


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_reprepare_resets_error(program, precision):
    import torch

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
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
    """The default spline budget follows the device (#21): 2 GiB on CPU, 512 MiB on Metal, and on CUDA 1/16
    of GPU memory between 512 MiB and 4 GiB (MACE-OMAT-0 medium needs 871 MB in fp32, 1742 MB in fp64)."""
    from turbomace.model import default_spline_budget

    assert default_spline_budget("cpu") == 2 << 30
    assert default_spline_budget("metal") == 512 << 20
    b = default_spline_budget("cuda:0")
    assert 512 << 20 <= b <= 4 << 30


def test_load_passes_spline_budget():
    import pytest
    from support.helpers import make_model
    from turbomace import TurboMACEWarning, load
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model())
    assert load(prog).spline_mem_budget == 2 << 30
    tm = load(prog, spline_mem_budget=1)  # tables cannot fit: the CPU falls back to the exact MLP, with a warning
    assert tm.spline_mem_budget == 1
    from support.helpers import sample_structures
    with pytest.warns(TurboMACEWarning, match="spline memory budget"):
        tm.compute(sample_structures()[0])
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="spline_mem_budget"):
            load(prog, spline_mem_budget=bad)
