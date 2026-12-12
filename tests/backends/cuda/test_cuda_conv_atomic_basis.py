"""Conv paths: atomic dE/dH (TM_CONV_ATOMIC, #748; the fp32 default since #757) and TM_CONV_BASIS (#747).

TM_CONV_ATOMIC=1: the receiver pass adds each edge's dE/dH to its sender with atomics, so there is no per-edge gH
buffer and no sender pass. The order of those additions varies from run to run, so results agree with the
deterministic path to rounding but are not bit-identical. It is the fp32 default unless TM_DETERMINISTIC=1 (which
tests/conftest.py sets for the suite; the reference runs here set it explicitly).

TM_CONV_BASIS (on by default in fp64, off in fp32; 0 off, 1 on): a first conv on species-only input reads K spline
columns that span all its weight columns, sums col_k(r) Y(r) over each receiver's edges by sender species, and
finishes with dense products. It is exact up to the basis fit (checked per column at load) and rounding, and
deterministic. In fp32 its dense products and edge sums (fp32 sums over the basis terms) round more than the
default path, which is why it is off there unless asked for. The linear that alone reads the conv's output is
folded into the path's products (fp64; TM_CONV_BASIS_FOLD=0 keeps it apart, 1 folds in fp32 too). Models where it does not apply (attention block: materialised weights; the exact radial MLP) keep
the default path, as do calls outside its limits (TM_CONV_BASIS_MIN nodes, TM_CONV_BASIS_ZMAX elements). The runs
here set TM_CONV_BASIS_MIN=0: the sample structures are smaller than the default minimum.

Each run is a fresh process (the switches are read once).
"""

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

precision = sys.argv[2]
out = {}
EXTRA = {"lmax4": dict(max_ell=4, correlation=2), "wide": dict(hidden="64x0e+64x1o", radial_MLP=(64, 64, 64))}
for name, radial in NAMES:  # (replaced by the list a test runs)
    model = make_model(**dict(VARIANTS[name] if name in VARIANTS else EXTRA[name]))
    kw = dict(radial="exact") if radial else {}
    tm = load(export_model(model), device="cuda", precision=precision, **kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    runs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]  # direct, captured, replayed
    for k, v in runs[0].items():
        out[f"{name}{radial}/{k}"] = v
        for i in (1, 2):
            out[f"{name}{radial}/{k}/run{i}"] = runs[i][k]
np.savez(sys.argv[1], **out)
'''

# spline weights at lmax 3 (the default), 2 and 4 (correlation 2: mace-torch has no higher CG), three layers, a
# radial transform, a plain first block, and a 64-wide radial MLP (64 basis columns, two per lane): seven the basis
# path takes; then three it must refuse (hidden_l2: 24 weight columns of rank above half of them, not worth a basis;
# attention; the exact radial MLP: no spline tables)
NAMES = [("residual", ""), ("corr2_lmax2", ""), ("lmax4", ""), ("three_layers", ""), ("agnesi_zbl", ""),
         ("plain_first", ""), ("wide", ""), ("hidden_l2", ""), ("att", ""), ("residual", "exact")]

SPAN = "columns span the first layer's weights"
USED = "conv basis: in use"
FOLDED = "conv basis: linear folded"
ATOMIC = "adds dE/dH to the senders atomically"


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


def _run(tmp_path, precision, env_extra, names=NAMES):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{precision}_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env["TM_CONV_BASIS_MIN"] = "0"  # (the sample structures are far below the default minimum)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    result = run_python(SCRIPT.replace("NAMES", repr(names)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def _close(a, b, rtol, err=""):
    assert a.keys() == b.keys()
    note = [line for line in err.splitlines() if "conv basis" in line]
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()), note)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_atomic_matches_default(tmp_path, precision):
    _cuda()
    ref, err0 = _run(tmp_path, precision, {"TM_DETERMINISTIC": "1"})
    assert ATOMIC not in err0
    got, err = _run(tmp_path, precision, {"TM_CONV_ATOMIC": "1", "TM_DETERMINISTIC": "1"})  # (overrides it)
    assert ATOMIC in err
    _close(got, ref, 1e-11 if precision == "fp64" else 2e-5)


OFF = {"TM_CONV_BASIS": "0"}
ON = {"TM_CONV_BASIS": "1"}


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_matches_default(tmp_path, precision):
    _cuda()
    ref, err0 = _run(tmp_path, precision, OFF)
    assert "conv basis" not in err0, err0
    got, err = _run(tmp_path, precision, {} if precision == "fp64" else ON)  # (on by default in fp64)
    # one basis per model it applies to (seven), and the others refused for their reasons
    assert err.count(SPAN) == 7, err
    assert "conv basis: not used (weight columns do not have a low-rank basis" in err, err
    assert "conv basis: not used (weights are not spline tables)" in err, err
    assert err.count(USED) == 7, err
    assert err.count(FOLDED) == (7 if precision == "fp64" else 0), err
    _close(got, ref, 1e-11 if precision == "fp64" else 2e-5, err)
    # (and the path ran: its sums are in another order)
    assert any(not np.array_equal(got[k], ref[k]) for k in ref if k.startswith("residual/"))
    # deterministic: a second process gives the same bits, and replay the same as the direct call
    (tmp_path / "again").mkdir()
    again, _ = _run(tmp_path / "again", precision, {"TM_CONV_BASIS": "1"})
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


@pytest.mark.parametrize("env", [{"TM_CONV_BASIS_ZMAX": "2"}, {"TM_CONV_BASIS_MIN": "100000"}])
def test_conv_basis_limits_keep_default(tmp_path, env):
    """Calls outside the path's limits (the sample structures have three elements; far fewer nodes than the
    minimum) take the default path: the same bits as with the path off, though the basis was prepared."""
    _cuda()
    ref, _ = _run(tmp_path, "fp64", OFF)
    got, err = _run(tmp_path, "fp64", env)
    assert SPAN in err and USED not in err
    for k in ref:
        assert np.array_equal(got[k], ref[k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_fold_matches_unfolded(tmp_path, precision):
    """The linear after the conv inside the basis products (default) against the conv output and the linear apart:
    the same sums in another order."""
    _cuda()
    on = {} if precision == "fp64" else {**ON, "TM_CONV_BASIS_FOLD": "1"}
    ref, err0 = _run(tmp_path, precision, {**on, "TM_CONV_BASIS_FOLD": "0"})
    assert err0.count(USED) == 7 and FOLDED not in err0, err0
    got, err = _run(tmp_path, precision, on)
    assert err.count(FOLDED) == 7, err
    _close(got, ref, 1e-12 if precision == "fp64" else 2e-5, err)


# MACE-MPA-0-like blocks (density normalisation; Agnesi transform and ZBL) and a plain residual model
ACC_NAMES = [("density", ""), ("agnesi_zbl", ""), ("residual", "")]


def _errors(got, ref):
    """Per output, the largest fp32 deviation from the fp64 result relative to the output's largest entry."""
    return {k: float(np.abs(got[k] - ref[k]).max() / max(np.abs(ref[k]).max(), 1e-30))
            for k in ref if "/run" not in k and np.abs(ref[k]).max() > 0}


def test_conv_basis_fp32_accuracy(tmp_path):
    """fp32 against fp64, the default against TM_CONV_BASIS=0: no worse than 1.5x. With the path on in fp32
    (TM_CONV_BASIS=1) the error was several times the default's (MACE-MPA-0: forces 6x, energy 8x), the reason it
    is off there by default; that run is checked to still take the path, and its ratio is in the failure note."""
    _cuda()
    ref, _ = _run(tmp_path, "fp64", OFF, ACC_NAMES)
    off, _ = _run(tmp_path, "fp32", OFF, ACC_NAMES)
    dflt, err = _run(tmp_path, "fp32", {}, ACC_NAMES)
    on, err_on = _run(tmp_path, "fp32", ON, ACC_NAMES)
    assert err_on.count(USED) == len(ACC_NAMES), err_on
    fold, _ = _run(tmp_path, "fp32", {**ON, "TM_CONV_BASIS_FOLD": "1"}, ACC_NAMES)
    e_off, e_dflt, e_on, e_fold = _errors(off, ref), _errors(dflt, ref), _errors(on, ref), _errors(fold, ref)
    worst_on = max(e_on[k] / max(e_off[k], 1e-9) for k in e_off)
    for k in e_off:
        assert e_dflt[k] <= 1.5 * e_off[k] + 1e-9, (k, e_dflt[k], e_off[k], f"forced on: {worst_on:.1f}x")
    assert USED not in err and "fp32: off unless TM_CONV_BASIS=1" in err, err
    print("fp32 error, path forced on / off, worst output:", f"{worst_on:.2f}",
          {k: round(e_on[k] / max(e_off[k], 1e-9), 2) for k in e_off})
    print("fp32 error, path forced on, folded / unfolded:",
          {k: round(e_fold[k] / max(e_on[k], 1e-9), 2) for k in e_off})


def test_conv_atomic_and_basis_together(tmp_path):
    _cuda()
    ref, _ = _run(tmp_path, "fp64", OFF)
    got, err = _run(tmp_path, "fp64", {"TM_CONV_ATOMIC": "1"})
    assert ATOMIC in err and USED in err
    _close(got, ref, 1e-11)
