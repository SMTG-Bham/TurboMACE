"""Spline tables built on the GPU (#507, the default; ``TM_TABLE_DEVICE=0`` for the host build,``cuda_table_device.cuh``).

The device build runs the host build's algorithm (column scale, level-synchronous interval search, 5/8-3/4-7/8 steps,
fill, stored-table error, budget and notices) with the radial MLP on cuBLAS and device kernels. Its values differ from
the host build at rounding level (another summation order, device exp/sin/tanh), so the two are compared within the
spline tolerance, not bit for bit; the device build is the default and ``TM_TABLE_DEVICE=0`` the host build. Over the memory budget both fall back to the
exact MLP, which is the same code: there the results are bit-identical.
"""

import numpy as np
import pytest

from support.model_cases import engine_on_oracle_graph
from turbomace import TurboMACEWarning, load

pytestmark = [pytest.mark.cuda, pytest.mark.usefixtures("cuda_device")]


def rel(a, b):
    return np.abs(a - b).max() / max(1.0, np.abs(a).max())


def _run(prog, o, precision, device_tables, monkeypatch, **kw):
    if device_tables:  # the default: unset
        monkeypatch.delenv("TM_TABLE_DEVICE", raising=False)
    else:
        monkeypatch.setenv("TM_TABLE_DEVICE", "0")
    tm = load(prog, device="cuda", precision=precision, **kw)
    r = engine_on_oracle_graph(tm, o)  # the tables are built in this first call
    monkeypatch.delenv("TM_TABLE_DEVICE", raising=False)
    return tm, r


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed", "gaussian_basis",
                                  "chebyshev_basis", "soft_transform", "density", "hidden_l2"])
def test_device_tables_agree_with_host_tables(name, precision, variant_cases, monkeypatch, capfd):
    tol = {"fp64": 1e-6, "fp32": 1e-5}[precision]
    for prog, o in variant_cases(name):
        monkeypatch.setenv("TM_DEBUG", "1")
        capfd.readouterr()
        host, a = _run(prog, o, precision, False, monkeypatch)
        assert "radial (device build)" not in capfd.readouterr().err  # TM_TABLE_DEVICE=0: the host build
        dev, b = _run(prog, o, precision, True, monkeypatch)  # TM_TABLE_DEVICE unset: the default
        monkeypatch.delenv("TM_DEBUG")
        assert "radial (device build)" in capfd.readouterr().err  # the device build ran
        print(f"table-device {name} {precision}: " +
              " ".join(f"{k} {rel(a[k], b[k]):.2e}" for k in ("energy", "forces", "stress") if k in a) +
              f" spline_error host {host.spline_error:.3e} device {dev.spline_error:.3e}")
        for k in ("energy", "forces", "stress"):
            if k in a:
                assert rel(a[k], b[k]) < tol, (k, rel(a[k], b[k]))
        # the stored-table sampled error of both builds: the same measure of tables that differ at rounding level
        assert dev.spline_error > 0.0
        assert dev.spline_error <= max(1.5 * host.spline_error, 1.5e-7), (dev.spline_error, host.spline_error)
        assert host.spline_error <= max(1.5 * dev.spline_error, 1.5e-7), (dev.spline_error, host.spline_error)


def _atoms(numbers):
    from ase.build import bulk

    rng = np.random.default_rng(3)
    at = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
    at.set_atomic_numbers(rng.choice(numbers, size=len(at)))
    at.rattle(0.05, seed=4)
    return at


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["residual", "nonlinear"])
def test_device_tables_at_load_and_when_an_element_is_added(name, precision, monkeypatch):
    """Prepared in load(..., elements=) (CudaEngine.prepare), then again inside a call whose structure adds an
    element (the device build replaces its own table)."""
    pytest.importorskip("torch")
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    prog = export_model(make_model(**dict(VARIANTS[name])))
    tol = {"fp64": 1e-6, "fp32": 1e-5}[precision]
    def env(device_tables):  # read at every preparation: set for the device engine's calls only
        if device_tables:  # the default: unset
            monkeypatch.delenv("TM_TABLE_DEVICE", raising=False)
        else:
            monkeypatch.setenv("TM_TABLE_DEVICE", "0")

    tms = {}
    for device_tables in (False, True):
        env(device_tables)
        tms[device_tables] = load(prog, device="cuda", precision=precision, elements=[1, 6])
        assert tms[device_tables].spline_error > 0.0  # prepared at load
    for numbers in ((1, 6), (1, 6, 8)):  # the second adds oxygen: prepared again inside the call
        at = _atoms(numbers)
        res = {}
        for k, tm in tms.items():
            env(k)
            res[k] = tm.compute(at, forces=True, stress=True)
        for key in ("energy", "forces", "stress"):
            assert rel(np.asarray(res[False][key]), np.asarray(res[True][key])) < tol, (numbers, key)
    env(False)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_tables_over_budget_fall_back_like_the_host(precision, variant_cases, monkeypatch):
    prog, o = variant_cases("density")[0]
    res = {}
    for device_tables in (False, True):
        with pytest.warns(TurboMACEWarning, match="spline memory budget.*exact radial MLP"):
            res[device_tables] = _run(prog, o, precision, device_tables, monkeypatch, spline_mem_budget=1)
    (h, a), (d, b) = res[False], res[True]
    assert h.notices == d.notices
    for k in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)  # the same exact MLP
