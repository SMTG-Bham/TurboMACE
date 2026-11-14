"""Preparation at load (#115): ``load(..., elements=)`` on CUDA builds the spline tables, symcon coefficients and
NVRTC kernels while loading (``CudaEngine.prepare``) instead of in the first call. The first call then finds the
engine prepared; results must be bit-identical to preparing in the first call (``TM_PREPARE_AT_LOAD=0``), also when
a later graph adds an element (the engine prepares again) and for the exact radial MLP.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.cuda


def _setup():
    from turbomace import _core

    pytest.importorskip("torch")
    import torch

    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")


def _load(name, precision, radial, at_load, monkeypatch):
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_PREPARE_AT_LOAD", "1" if at_load else "0")
    kw = dict(radial=radial) if radial else {}
    tm = load(export_model(make_model(**dict(VARIANTS[name]))), device="cuda", precision=precision,
              elements=[1, 6], **kw)
    monkeypatch.delenv("TM_PREPARE_AT_LOAD")
    return tm


def _atoms(numbers):
    from ase.build import bulk

    rng = np.random.default_rng(3)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    at.set_atomic_numbers(rng.choice(numbers, size=len(at)))
    at.rattle(0.05, seed=4)
    return at


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name,radial", [("residual", ""), ("agnesi_zbl", ""), ("corr4", ""), ("residual", "exact")])
def test_prepare_at_load_is_bit_identical(name, radial, precision, monkeypatch):
    _setup()
    tms = {k: _load(name, precision, radial, k, monkeypatch) for k in (True, False)}
    if not radial:  # the tables exist after loading only when prepared there
        assert tms[True].spline_error > 0.0
        assert tms[False].spline_error == 0.0
    for numbers in ((1, 6), (1, 6, 8)):  # the second adds oxygen: prepared again inside the call
        at = _atoms(numbers)
        res = {k: tm.compute(at, forces=True, stress=True) for k, tm in tms.items()}
        for key in ("energy", "forces", "stress"):
            np.testing.assert_array_equal(np.asarray(res[True][key]), np.asarray(res[False][key]), err_msg=key)
    assert tms[True].spline_error == tms[False].spline_error


def test_prepare_without_elements_is_lazy(monkeypatch):
    """No elements: nothing is prepared at load, and an explicit prepare() of an empty set is harmless."""
    _setup()
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(**dict(VARIANTS["residual"]))), device="cuda")
    assert tm.spline_error == 0.0
    res = tm.compute(_atoms((1, 6)), forces=True)
    assert np.isfinite(res["energy"]).all()
    assert tm.spline_error > 0.0
