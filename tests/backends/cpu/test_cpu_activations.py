"""Vectorised activations of the CPU ops (#304).

simd.hpp's exp / sigmoid / SiLU / tanh with their derivatives (``Engine.debug_act``, the code the act, gate,
nl_gate and edge_mlp ops run) against long-double references over dense ranges in both precisions, against the
C library's ``act_f`` / ``act_df`` (rounding level), at non-finite and extreme inputs, and the engine with
``TM_ACT_SIMD=0`` (the previous scalar path) against the default. Run under ``TM_ISA=base`` and ``v3`` as well:
each ISA module has its own copy.
"""

from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from turbomace import _isa

SILU, TANH, ABS, SIGMOID = 1, 2, 3, 4
NAMES = {SILU: "silu", TANH: "tanh", SIGMOID: "sigmoid"}
PRECISIONS = {"fp64": ("Engine", np.float64), "fp32": ("EngineF32", np.float32)}
# Largest error in ulp of the result (derivative of SiLU: in ulp of the sum of the magnitudes of its terms),
# against long-double references, wherever the result and exp(-|x|) (tanh: exp(-2|x|)) are normal numbers.
# Measured maxima (job 61593014, every ISA module, fp64 / fp32): exp 1.0 / 1.0, sigmoid 2.4 / 2.5, tanh 3.0 / 3.0,
# derivatives of sigmoid 4.5 / 4.3 and tanh 5.2 / 5.1. Where that exponential would be subnormal (argument below
# LO) it is flushed to 0, so the results there are within (1 + |x|) times the smallest normal number.
ULP_VALUE, ULP_DERIV = 4.0, 6.0
LO = {np.float64: -708.39, np.float32: -87.33}  # simd.hpp VMath<T>::lo


def _act(precision, fn, x, vector=True):
    cls = getattr(_isa.cpu, PRECISIONS[precision][0])
    f, d = cls.debug_act(fn, np.ascontiguousarray(x, dtype=np.float64), vector)
    return np.asarray(f), np.asarray(d)


def _inputs(dtype):
    big, mid = (800.0, 40.0) if dtype == np.float64 else (120.0, 20.0)
    info = np.finfo(dtype)
    pos = np.concatenate([np.linspace(0.0, mid, 400_001), np.linspace(mid, big, 20_001),
                          np.geomspace(float(info.smallest_subnormal), 1.0, 20_001)])
    x = np.unique(np.concatenate([pos, -pos]).astype(dtype))
    return x[:-1] if x.size % 2 == 0 else x  # an odd count: the padded tail runs too


def _reference(fn, x):
    """value, derivative and the scale the error is measured against, in long double"""
    X = x.astype(np.longdouble)
    with np.errstate(over="ignore"):
        if fn == TANH:
            f = np.tanh(X)
            d = 1 / np.cosh(X) ** 2
            return f, d, np.abs(f), np.abs(d)
        sp = 1 / (1 + np.exp(-X))
        sn = 1 / (1 + np.exp(X))
    if fn == SIGMOID:
        return sp, sp * sn, sp, sp * sn
    return X * sp, sp * (1 + X * sn), np.abs(X * sp), sp * (1 + np.abs(X) * sn)


def _ulp_err(a, ref, scale, dtype):
    ulp = np.spacing(scale.astype(dtype)).astype(np.longdouble)
    return np.abs(a.astype(np.longdouble) - ref) / ulp


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_vector_exp(precision):
    """simd::vexp over its whole range: a few ulp, flushed to 0 where the result would be subnormal, +inf past
    the overflow threshold, NaN."""
    dtype = PRECISIONS[precision][1]
    lo, hi = (-746.0, 710.0) if dtype == np.float64 else (-104.0, 89.0)
    x = np.unique(np.linspace(lo, hi, 2_000_001).astype(dtype))
    y, _ = _act(precision, -1, x)
    ref = np.exp(x.astype(np.longdouble))
    under = x < dtype(LO[dtype])
    # LO sits just above log(smallest normal), so the flushed values are below 1.01 times the smallest normal
    assert np.all(y[under] == 0) and np.all(ref[under] < 1.01 * np.longdouble(np.finfo(dtype).tiny))
    finite = (ref < np.longdouble(np.finfo(dtype).max)) & ~under
    err = _ulp_err(y[finite], ref[finite], ref[finite], dtype)
    i = int(np.argmax(err))
    assert err[i] <= ULP_VALUE, (precision, float(err[i]), x[finite][i])
    assert np.all(np.isinf(y[~finite & ~under]))
    sp = np.array([np.nan, np.inf, -np.inf, 1e30, -1e30, 2 * lo, 2 * hi, 0.0, -0.0], dtype=dtype)
    y, _ = _act(precision, -1, sp)
    ys, _ = _act(precision, -1, sp, vector=False)
    np.testing.assert_array_equal(y, ys)


@pytest.mark.parametrize("fn", [SILU, TANH, SIGMOID])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_vector_activations_within_a_few_ulp(precision, fn):
    dtype = PRECISIONS[precision][1]
    x = _inputs(dtype)
    f, d = _act(precision, fn, x)
    rf, rd, sf, sd = _reference(fn, x)
    tiny = np.longdouble(np.finfo(dtype).tiny)
    # normal results computed from a normal exponential (exp(-|x|), tanh: exp(-2|x|))
    arg = np.abs(x.astype(np.float64)) * (2 if fn == TANH else 1)
    inside = -arg >= LO[dtype]
    nf, nd = (sf >= tiny) & inside, (sd >= tiny) & inside
    ef = _ulp_err(f[nf], rf[nf], sf[nf], dtype)
    ed = _ulp_err(d[nd], rd[nd], sd[nd], dtype)
    i, j = int(np.argmax(ef)), int(np.argmax(ed))
    assert ef[i] <= ULP_VALUE and ed[j] <= ULP_DERIV, (
        f"{_isa.name} {precision} {NAMES[fn]}: value {float(ef[i]):.2f} ulp at x={x[nf][i]!r}, "
        f"derivative {float(ed[j]):.2f} ulp at x={x[nd][j]!r}")
    sub = (1 + np.abs(x.astype(np.longdouble))) * tiny
    assert np.all(np.abs(f[~nf] - rf[~nf]) <= sub[~nf])
    assert np.all(np.abs(d[~nd] - rd[~nd]) <= sub[~nd])


@pytest.mark.parametrize("fn", [SILU, TANH, SIGMOID, ABS, 0])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_vector_activations_match_the_c_library_to_rounding(precision, fn):
    """Rounding level against act_f / act_df. The scalar derivatives lose up to |x| eps (SiLU: 1 - s) or eps
    (sigmoid, tanh: 1 - s, 1 - t^2) where s or t round to 1; the vector ones do not. Compared where the scalar
    path is itself accurate: exp(-x) finite and normal results (below, 1 / (1 + exp(-x)) is 0 or subnormal while
    the vector sigmoid keeps e / (1 + e))."""
    dtype = PRECISIONS[precision][1]
    eps = float(np.finfo(dtype).eps)
    x = _inputs(dtype)
    f, d = _act(precision, fn, x)
    fs, ds = _act(precision, fn, x, vector=False)
    if fn in (ABS, 0):  # no rounding at all
        assert np.array_equal(f, fs) and np.array_equal(d, ds)
        return
    _, _, sf, sd = _reference(fn, x)
    tiny = np.longdouble(np.finfo(dtype).tiny)
    lim = 700.0 if dtype == np.float64 else 85.0
    ax = np.abs(x.astype(np.float64))
    mf, md = (ax <= lim) & (sf >= tiny), (ax <= lim) & (sd >= tiny)
    tol_f = (ULP_VALUE + 2) * np.spacing(sf.astype(dtype)).astype(np.float64)
    tol_d = (ULP_DERIV + 2) * np.spacing(sd.astype(dtype)).astype(np.float64) + 2 * eps * (1 + ax)
    df_, dd_ = np.abs(f - fs), np.abs(d - ds)
    assert np.all(df_[mf] <= tol_f[mf]), (df_ - tol_f)[mf].max()
    assert np.all(dd_[md] <= tol_d[md]), (dd_ - tol_d)[md].max()


@pytest.mark.parametrize("fn", [SILU, TANH, SIGMOID, ABS, 0])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_vector_activations_non_finite_and_extreme_inputs(precision, fn):
    """NaN propagates and +-inf, huge and tiny inputs give what act_f / act_df give (the engine's non-finite
    checks rely on NaN reaching the outputs)."""
    dtype = PRECISIONS[precision][1]
    info = np.finfo(dtype)
    sp = [np.nan, np.inf, -np.inf, float(info.max), -float(info.max), 1e4, -1e4, 0.0, -0.0,
          float(info.smallest_subnormal), -float(info.smallest_subnormal), float(info.tiny), -float(info.tiny)]
    x = np.array(sp * 3, dtype=dtype)  # several vectors, every lane position
    f, d = _act(precision, fn, x)
    fs, ds = _act(precision, fn, x, vector=False)
    assert np.array_equal(np.isnan(f), np.isnan(fs)) and np.array_equal(np.isnan(d), np.isnan(ds))
    big = np.abs(x.astype(np.float64)) >= 1e4  # only limits there; tiny inputs: a few ulp
    np.testing.assert_array_equal(f[big], fs[big])
    np.testing.assert_array_equal(d[big], ds[big])
    ok = np.isfinite(x)
    np.testing.assert_allclose(f[ok], fs[ok], rtol=8 * float(info.eps), atol=0)
    np.testing.assert_allclose(d[ok], ds[ok], rtol=8 * float(info.eps), atol=0)
    zero = x == 0  # odd functions keep the sign of zero
    if fn in (SILU, TANH, 0):
        assert np.array_equal(np.signbit(f[zero]), np.signbit(x[zero]))


_SCRIPT = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
tm = load(export_model(make_model(**VARIANTS[{name!r}])), precision={precision!r}, radial="exact")
g, _, _ = build_graph(sample_structures() * 2, tm.r_max, tm.species_of)
r = tm.compute_graph(g)
np.savez({out!r}, energy=r["energy"], forces=r["forces"], virial=r["dE_dstrain"])
"""

ENGINE_CASES = ["residual", "nonlinear", "nonlinear_mixed", "att", "att_mixed"]


def _engine_run(tmp_path, name, precision, simd):
    out = tmp_path / f"{name}_{precision}_{simd}.npz"
    env = python_env({"TM_ACT_SIMD": simd})
    env.pop("TM_PROFILE", None)
    tests = str(Path(__file__).resolve().parents[2])
    run_python(_SCRIPT.format(tests=tests, name=name, precision=precision, out=str(out)), env=env)
    return dict(np.load(out))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ENGINE_CASES)
def test_engine_vector_activations_match_scalar_path(tmp_path, name, precision):
    """The act, gate, nl_gate and edge_mlp ops with the vector activations against TM_ACT_SIMD=0 (the previous
    scalar code): the same results to rounding."""
    a = _engine_run(tmp_path, name, precision, "1")
    b = _engine_run(tmp_path, name, precision, "0")
    rel = 1e-11 if precision == "fp64" else 2e-5
    for k in ("energy", "forces", "virial"):
        assert np.abs(a[k] - b[k]).max() <= rel * max(1.0, np.abs(b[k]).max()), (k, np.abs(a[k] - b[k]).max())


@pytest.mark.parametrize("name", ["nonlinear_mixed", "att", "att_mixed"])
def test_engine_vector_activations_finite_differences(name):
    """Forces and stress of the exact-mode fp64 engine (vector activations) against central differences (relative
    to the largest component: the randomised synthetic models give forces up to 5e5 eV/A)."""
    from ase.build import bulk

    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    tm = load(export_model(make_model(**VARIANTS[name])), radial="exact")
    at = sample_structures()[0]
    ref = tm.compute(at)["forces"]
    h = 1e-4
    for i in (0, len(at) - 1):
        for k in range(3):
            e = []
            for sgn in (1, -1):
                s = at.copy()
                s.positions[i, k] += sgn * h
                e.append(tm.compute(s, forces=False, stress=False)["energy"])
            fd = -(e[0] - e[1]) / (2 * h)
            assert abs(fd - ref[i, k]) < 1e-7 * max(1.0, np.abs(ref).max()), (i, k, fd, ref[i, k])
    at = bulk("C", "diamond", a=3.57, cubic=True) * (1, 1, 2)
    at.set_atomic_numbers(np.random.default_rng(1).choice([1, 6, 8], size=len(at)))
    at.rattle(0.08, seed=2)
    stress = np.asarray(tm.compute(at)["stress"]).reshape(3, 3)
    eps = 1e-4
    for a in range(3):
        for b in range(a, 3):
            e = []
            for sgn in (1, -1):
                strain = np.eye(3)
                strain[a, b] += sgn * eps / (1 if a == b else 2)
                strain[b, a] = strain[a, b]
                s = at.copy()
                s.set_cell(at.cell.array @ strain, scale_atoms=True)
                e.append(tm.compute(s, forces=False, stress=False)["energy"])
            fd = (e[0] - e[1]) / (2 * eps) / at.get_volume()
            assert abs(fd - stress[a, b]) < 1e-5 * max(1.0, np.abs(stress).max()), (a, b, fd, stress[a, b])
