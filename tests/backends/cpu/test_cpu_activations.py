"""Vectorised activations of the CPU ops (#304).

simd.hpp's exp / sigmoid / SiLU / tanh with their derivatives (``Engine.debug_act``, the code the act, gate,
nl_gate and edge_mlp ops run) against long-double references over dense ranges in both precisions, against the
C library's ``act_f`` / ``act_df`` at non-finite and extreme inputs, and the engine with ``TM_ACT_SIMD=0`` (the
previous scalar path) against the default. Run under ``TM_ISA=base`` and ``v3`` as well:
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


# Where long double is no wider than double (arm64: Apple, Windows), the reference above has only the precision of
# the kernel's own result type, and its error (up to 2.7 ulp for the derivative of tanh, which 1 / cosh^2 squares)
# adds to the kernel's: the fp64 tanh derivative reads 7.0 ulp at x = -7.6288 where it is 4.3 ulp from the exact
# value (5.2 at worst over the range, as on x86). The limits are not loosened for that: the fp64 errors there are
# measured against mpmath values carried as a double-double (hi, lo) pair.
# (arm64 base ISA against those: fp64 tanh derivative 5.17 ulp at x = -7.6308, within the limit of 6.)
EXTENDED = np.finfo(np.longdouble).eps < np.finfo(np.float64).eps


def _mp_reference(fn, x):
    """value and derivative at every x, each as (hi, lo) float64 pairs, from 128-bit mpmath: shape (2, 2, n)"""
    import mpmath

    out = np.empty((2, 2, x.size))
    with mpmath.workprec(128):
        for k, v in enumerate(x.tolist()):
            X = mpmath.mpf(v)
            e = mpmath.exp(-2 * abs(X) if fn == TANH else -abs(X))
            if fn == TANH:
                f, d = mpmath.tanh(X), 4 * e / (1 + e) ** 2  # tanh itself: 1 - e cancels for tiny x
            else:
                sp, sn = (1 if v >= 0 else e) / (1 + e), (e if v >= 0 else 1) / (1 + e)
                f, d = (sp, sp * sn) if fn == SIGMOID else (X * sp, sp * (1 + X * sn))
            for i, m in enumerate((f, d)):
                hi = float(m)
                out[i, :, k] = hi, float(m - hi)
    return out


def _ulp_err(a, ref, scale, dtype, lo=0):
    """|a - (ref + lo)| in ulp of scale; lo: the low part of a double-double reference"""
    ulp = np.spacing(scale.astype(dtype)).astype(np.longdouble)
    return np.abs(a.astype(np.longdouble) - ref - lo) / ulp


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
    lof = lod = 0
    if dtype == np.float64 and not EXTENDED:
        pytest.importorskip("mpmath", reason="the fp64 reference needs more than this platform's long double")
        ((rf, lof), (rd, lod)) = _mp_reference(fn, x)
    tiny = np.longdouble(np.finfo(dtype).tiny)
    # normal results computed from a normal exponential (exp(-|x|), tanh: exp(-2|x|))
    arg = np.abs(x.astype(np.float64)) * (2 if fn == TANH else 1)
    inside = -arg >= LO[dtype]
    nf, nd = (sf >= tiny) & inside, (sd >= tiny) & inside
    ef = _ulp_err(f[nf], rf[nf], sf[nf], dtype, lof if np.isscalar(lof) else lof[nf])
    ed = _ulp_err(d[nd], rd[nd], sd[nd], dtype, lod if np.isscalar(lod) else lod[nd])
    i, j = int(np.argmax(ef)), int(np.argmax(ed))
    assert ef[i] <= ULP_VALUE and ed[j] <= ULP_DERIV, (
        f"{_isa.name} {precision} {NAMES[fn]}: value {float(ef[i]):.2f} ulp at x={x[nf][i]!r}, "
        f"derivative {float(ed[j]):.2f} ulp at x={x[nd][j]!r}")
    sub = (1 + np.abs(x.astype(np.longdouble))) * tiny
    assert np.all(np.abs(f[~nf] - rf[~nf]) <= sub[~nf])
    assert np.all(np.abs(d[~nd] - rd[~nd]) <= sub[~nd])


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
out = {{}}
for name in {names!r}:
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, precision=precision, radial="exact")
        g, _, _ = build_graph(sample_structures() * 2, tm.r_max, tm.species_of)
        r = tm.compute_graph(g)
        out[f"{{name}}/{{precision}}/energy"] = r["energy"]
        out[f"{{name}}/{{precision}}/forces"] = r["forces"]
        out[f"{{name}}/{{precision}}/virial"] = r["dE_dstrain"]
np.savez({out!r}, **out)
"""

# nonlinear_mixed: act and nl_gate (NonLinear blocks and readout); att: edge_mlp
ENGINE_CASES = ["nonlinear_mixed", "att"]


@pytest.fixture(scope="module")
def engine_runs(tmp_path_factory):
    """Every case and precision with the vector activations and with TM_ACT_SIMD=0 (one fresh process each)."""
    tests = str(Path(__file__).resolve().parents[2])
    out = {}
    for simd in ("1", "0"):
        path = tmp_path_factory.mktemp("act-simd") / f"simd{simd}.npz"
        env = python_env({"TM_ACT_SIMD": simd}, remove=("TM_PROFILE",))
        run_python(_SCRIPT.format(tests=tests, names=ENGINE_CASES, out=str(path)), env=env)
        out[simd] = dict(np.load(path))
    return out


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ENGINE_CASES)
def test_engine_vector_activations_match_scalar_path(engine_runs, name, precision):
    """The act, nl_gate and edge_mlp ops with the vector activations against TM_ACT_SIMD=0 (the previous scalar
    code): the same results to rounding."""
    a, b = engine_runs["1"], engine_runs["0"]
    rel = 1e-11 if precision == "fp64" else 2e-5
    for k in ("energy", "forces", "virial"):
        key = f"{name}/{precision}/{k}"
        assert np.abs(a[key] - b[key]).max() <= rel * max(1.0, np.abs(b[key]).max()), (k, np.abs(a[key] - b[key]).max())
