"""Conv paths: atomic dE/dH (TM_CONV_ATOMIC, #748; the default since #757, fp64 #746) and TM_CONV_BASIS (#747).

TM_CONV_ATOMIC=1: the receiver pass adds each edge's dE/dH to its sender with atomics, so there is no per-edge gH
buffer and no sender pass. The order of those additions varies from run to run, so results agree with the
deterministic path to rounding but are not bit-identical. It is the default unless TM_DETERMINISTIC=1 (which
tests/conftest.py sets for the suite; the reference runs here set it explicitly).

TM_CONV_BASIS (on by default, in fp32 too since #747; 0 off, 1 on): a first conv on species-only input writes its
weight columns as w_j(r) = sum_k X[k][j] b_k(r), sums b_k(r) Y(r) over each receiver's edges by sender species, and
finishes with dense products. The basis b_k is the radial MLP's last hidden layer (X its last weights), or where
that does not apply (or TM_CONV_BASIS_KIND=gs) a Gram-Schmidt fit to the columns. It is exact up to the basis
(checked per column at load) and rounding, and deterministic. The linear that alone reads the conv's output is
folded into the path's products (TM_CONV_BASIS_FOLD=0 keeps it apart; with the Gram-Schmidt basis in fp32 it is
apart unless FOLD=1). Its fp32 error against fp64 is checked against the path off's
(test_conv_basis_fp32_accuracy). Models where it does not apply (attention block: materialised
weights; the exact radial MLP) keep the default path, as do calls outside its limits (TM_CONV_BASIS_MIN nodes,
TM_CONV_BASIS_ZMAX elements). The runs here set TM_CONV_BASIS_MIN=0: the sample structures are smaller than the
fp32 default minimum (200 nodes; fp64 has none).

Each run is a fresh process (the switches are read once), cached for the module: tests that ask for the same
precision, switches, models and structures share it, and the models are exported once here (#745).
"""

import functools
import os

import numpy as np
import pytest

from support.ab_runner import _digest, _workdir, model_file
from support.process_helpers import ROOT, python_env, run_python
from support.devices import skip_unless_cuda

pytestmark = pytest.mark.cuda

SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import build_graph

precision = sys.argv[2]
out = {}
for name, radial, path in NAMES:  # (replaced by the list a test runs, with each model's saved program)
    kw = dict(radial="exact") if radial else {}
    tm = load(path, device="cuda", precision=precision, **kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max + SKIN, tm.species_of)  # (SKIN: edges past the cutoff)
    runs = [tm.compute_graph(g, node_energy=True) for _ in range(3)]  # direct, captured, replayed
    for k, v in runs[0].items():
        out[f"{name}{radial}/{k}"] = v
        for i in (1, 2):
            out[f"{name}{radial}/{k}/run{i}"] = runs[i][k]
    for seed in range(1, SEEDS):  # (replaced: more structures, the direct call only)
        g, _, _ = build_graph(sample_structures(seed=seed), tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out[f"{name}{radial}/s{seed}/{k}"] = v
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
HIDDEN = "(hidden layer)"
ATOMIC = "adds dE/dH to the senders atomically"


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


EXTRA = {"lmax4": dict(max_ell=4, correlation=2), "wide": dict(hidden="64x0e+64x1o", radial_MLP=(64, 64, 64))}


def _model(name):
    return model_file((name, EXTRA[name]) if name in EXTRA else name)


def _run(precision, env_extra, names=NAMES, seeds=1, skin=0.0, again=False):
    """``names`` under ``env_extra`` at ``precision``: (arrays, the engine's stderr), from one child cached for the
    module. ``again``: a second fresh process."""
    return _child(precision, tuple(sorted(env_extra.items())), tuple(names), seeds, float(skin), again)


@functools.cache
def _child(precision, env_items, names, seeds, skin, again):
    path = os.path.join(_workdir(), f"atomic_basis_{_digest([precision, env_items, names, seeds, skin, again])}.npz")
    env_extra = dict(env_items)
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env["TM_CONV_BASIS_MIN"] = "0"  # (the sample structures are far below fp32's default minimum)
    env.update(env_extra)
    for k in [k for k, v in env.items() if v is None]:  # (None: unset, the default)
        env.pop(k)
    env["TM_DEBUG"] = "1"
    names = [(name, radial, _model(name)) for name, radial in names]
    source = SCRIPT.replace("NAMES", repr(names)).replace("SEEDS", str(seeds)).replace("SKIN", repr(float(skin)))
    result = run_python(source, path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def _close(a, b, rtol, err=""):
    assert a.keys() == b.keys()
    note = [line for line in err.splitlines() if "conv basis" in line]
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()), note)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_atomic_matches_default(precision):
    _cuda()
    ref, err0 = _run(precision, {"TM_DETERMINISTIC": "1"})
    assert ATOMIC not in err0
    got, err = _run(precision, {"TM_CONV_ATOMIC": "1", "TM_DETERMINISTIC": "1"})  # (overrides it)
    assert ATOMIC in err
    _close(got, ref, 1e-11 if precision == "fp64" else 2e-5)


OFF = {"TM_CONV_BASIS": "0"}
ON = {"TM_CONV_BASIS": "1"}


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_matches_default(precision):
    _cuda()
    ref, err0 = _run(precision, OFF)
    assert "conv basis" not in err0, err0
    got, err = _run(precision, {})  # (on by default)
    # one basis per model it applies to (seven: the hidden layer, the linear folded in), and the others refused for
    # their reasons (hidden_l2: no hidden layer narrower than half its 24 columns, nor a Gram-Schmidt fit)
    assert err.count(SPAN) == 7 and err.count(HIDDEN) == 7, err
    assert "conv basis: not used (weight columns do not have a low-rank basis" in err, err
    assert "conv basis: not used (weights are not spline tables)" in err, err
    assert err.count(USED) == 7, err
    assert err.count(FOLDED) == 7, err
    _close(got, ref, 1e-11 if precision == "fp64" else 2e-5, err)
    # (and the path ran: its sums are in another order)
    assert any(not np.array_equal(got[k], ref[k]) for k in ref if k.startswith("residual/"))
    # deterministic: a second process gives the same bits, and replay the same as the direct call
    again, _ = _run(precision, {"TM_CONV_BASIS": "1"}, again=True)
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_gs_matches_default(precision):
    """The Gram-Schmidt basis (TM_CONV_BASIS_KIND=gs)."""
    _cuda()
    ref, _ = _run(precision, OFF)
    got, err = _run(precision, {"TM_CONV_BASIS_KIND": "gs"})
    assert err.count(SPAN) == 7 and HIDDEN not in err and err.count(USED) == 7, err
    assert err.count(FOLDED) == (7 if precision == "fp64" else 0), err
    _close(got, ref, 1e-11 if precision == "fp64" else 2e-5, err)


@pytest.mark.parametrize("env", [{"TM_CONV_BASIS_ZMAX": "2"}, {"TM_CONV_BASIS_MIN": "100000"}])
def test_conv_basis_limits_keep_default(env):
    """Calls outside the path's limits (the sample structures have three elements; far fewer nodes than the
    minimum) take the default path: the same bits as with the path off, though the basis was prepared."""
    _cuda()
    ref, _ = _run("fp64", OFF)
    got, err = _run("fp64", env)
    assert SPAN in err and USED not in err
    for k in ref:
        assert np.array_equal(got[k], ref[k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_default_minimum(precision):
    """TM_CONV_BASIS_MIN unset: no minimum in fp64 (the path is never slower there, and a batch and its systems
    computed one per call take the same path), 200 nodes in fp32, so the sample structures take it in fp64 only."""
    _cuda()
    _, err = _run(precision, {"TM_CONV_BASIS_MIN": None})
    assert SPAN in err
    assert (err.count(USED) == 7) if precision == "fp64" else (USED not in err), err


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_backward_split_same_bits(precision):
    """The backward's warps per (receiver, species) (TM_CONV_BASIS_J; on these small graphs 4 by default): one warp
    still writes each edge, in the same order, so every J gives the same bits (#767)."""
    _cuda()
    names = [("residual", ""), ("three_layers", "")]
    ref, _ = _run(precision, {**ON, "TM_CONV_BASIS_J": "1"}, names)
    for j in ("", "2", "8"):
        got, err = _run(precision, {**ON, **({"TM_CONV_BASIS_J": j} if j else {})}, names)
        assert USED in err, err
        for k in ref:
            assert np.array_equal(got[k], ref[k]), (j, k)


SEG = "conv basis: edges grouped by sender element"


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_seg_same_bits(precision):
    """TM_CONV_BASIS_SEG (#746; unset: on with more than one element from 2000 atoms, so off on these samples): the
    edge kernels read each receiver's edges grouped by sender element (k_basis_seg) instead of every warp scanning
    them for its own (in fp32 the forward only). Each warp stages the same edges in the same order, so the bits are
    the scan's (TM_CONV_BASIS_SEG=0), direct, captured and replayed, with the backward over 1 or 8 warps per
    (receiver, element), and with edges past the cutoff in the graph (a Verlet skin: the grouping drops them)."""
    _cuda()
    names = [("residual", ""), ("three_layers", ""), ("lmax4", ""), ("wide", "")]
    for skin in (0.0, 0.7):
        ref, err0 = _run(precision, {**ON, "TM_CONV_BASIS_SEG": "0"}, names, skin=skin)
        assert err0.count(USED) == len(names) and SEG not in err0, err0
        if skin == 0.0:
            _, err = _run(precision, ON, names, skin=skin)
            assert err.count(USED) == len(names) and SEG not in err, err  # (default: under the 2000-atom floor)
        for extra in ({}, {"TM_CONV_BASIS_J": "1"}, {"TM_CONV_BASIS_J": "8"}):
            got, err = _run(precision, {**ON, "TM_CONV_BASIS_SEG": "1", **extra}, names, skin=skin)
            assert err.count(SEG) == len(names), err
            for k in ref:
                assert np.array_equal(got[k], ref[k]), (skin, extra, k)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_fold_matches_unfolded(precision):
    """The linear after the conv inside the basis products (default) against the conv output and the linear apart:
    the same sums in another order. With density normalisation (MACE-MPA-0) the linear has taken the node_div's
    scale (#751), which the folded products apply after them."""
    _cuda()
    on = {}  # (on by default)
    names = NAMES + [("density", "")]
    ref, err0 = _run(precision, {**on, "TM_CONV_BASIS_FOLD": "0"}, names)
    assert err0.count(USED) == 8 and FOLDED not in err0, err0
    got, err = _run(precision, on, names)
    assert err.count(FOLDED) == 8, err
    _close(got, ref, 1e-12 if precision == "fp64" else 2e-5, err)


@pytest.mark.parametrize("env", [{"TM_LIN_BIG": "0"}, {"TM_REX_TC": "1"}])
def test_conv_basis_fp32_products(env):
    """fp32: the basis products in one launch each way on the plain-FMA large-tile kernel (k_lin_simt, the default
    since #747) against one cuBLAS GEMM per path (TM_LIN_BIG=0) and the backward on 3xTF32 (TM_REX_TC=1): the same
    sums in another order."""
    _cuda()
    ref, err0 = _run("fp32", env)
    assert err0.count(USED) == 7, err0
    got, err = _run("fp32", {})
    assert err.count(USED) == 7 and err.count(FOLDED) == 7, err
    _close(got, ref, 2e-5, err)
    assert any(not np.array_equal(got[k], ref[k]) for k in ref if k.startswith("residual/"))


# MACE-MPA-0-like blocks (density normalisation; Agnesi transform and ZBL), then the other models the path takes
ACC_NAMES = [("density", ""), ("agnesi_zbl", ""), ("residual", ""), ("corr2_lmax2", ""), ("lmax4", ""),
             ("three_layers", ""), ("plain_first", ""), ("wide", "")]
ACC_SEEDS = 30  # structure sets (sample_structures' seeds) the pooled statistic runs over


def _pooled(got, ref):
    """Per model and quantity, the RMS of the fp32 deviations from the fp64 results over every structure set, each set
    scaled by its largest entry: errors the path adds in the same direction everywhere grow in it, and rounding
    noise averages out, which on three small structures it does not (run to run, with the same path, up
    to ~1.3x there)."""
    dev = {}
    for k in ref:
        if "/run" not in k and np.abs(ref[k]).max() > 0:
            key = (k.split("/")[0], k.rsplit("/", 1)[-1])
            dev.setdefault(key, []).append(((got[k] - ref[k]) / np.abs(ref[k]).max()).ravel())
    return {key: float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for key, v in dev.items()}


def test_conv_basis_fp32_accuracy():
    """fp32 against fp64, over ACC_SEEDS structure sets: the path on (the fp32 default since #747: the hidden-layer
    basis, the linear folded in) no worse than 2x the path off (TM_CONV_BASIS=0; _pooled; up to ~1.7x on an A100: the
    fused readout tail, #760, and the composed linears, #763/#764, take up to 40% off the path off's error, little
    off the path on's; up to ~1.3x before them), and TM_CONV_BASIS=1 the same bits as the default. The ratios of the
    linear kept apart and of the Gram-Schmidt basis (forces and stress up to ~3.3x) are printed."""
    _cuda()
    acc = dict(names=ACC_NAMES, seeds=ACC_SEEDS)
    ref, _ = _run("fp64", OFF, **acc)
    off, err_off = _run("fp32", OFF, **acc)
    assert USED not in err_off, err_off
    on, err_on = _run("fp32", {}, **acc)
    assert err_on.count(USED) == len(ACC_NAMES) and err_on.count(FOLDED) == len(ACC_NAMES), err_on
    assert err_on.count(HIDDEN) == len(ACC_NAMES), err_on
    forced, _ = _run("fp32", ON, **acc)
    for k in on:
        assert np.array_equal(on[k], forced[k]), k
    unf, _ = _run("fp32", {"TM_CONV_BASIS_FOLD": "0"}, **acc)
    gs, err_gs = _run("fp32", {"TM_CONV_BASIS_KIND": "gs"}, **acc)
    assert err_gs.count(USED) == len(ACC_NAMES) and HIDDEN not in err_gs, err_gs
    p_off = _pooled(off, ref)
    ratio = {}
    for name, got in (("on", on), ("hidden, linear apart", unf), ("Gram-Schmidt", gs)):
        p = _pooled(got, ref)
        ratio[name] = {"/".join(k): round(p[k] / max(p_off[k], 1e-12), 2) for k in p_off}
        print(f"fp32 error / the path off's (RMS), {name}: worst {max(ratio[name].values()):.2f}", ratio[name])
    p_on = _pooled(on, ref)
    for k in p_off:
        assert p_on[k] <= 2.0 * p_off[k] + 1e-12, (k, p_on[k], p_off[k], ratio["on"])


def test_conv_atomic_and_basis_together():
    _cuda()
    ref, _ = _run("fp64", OFF)
    got, err = _run("fp64", {"TM_CONV_ATOMIC": "1"})
    assert ATOMIC in err and USED in err
    _close(got, ref, 1e-11)


@pytest.mark.parametrize("precision", ["fp32", "fp64", "mixed"])
def test_conv_basis_current_species(precision):
    """Only active species count against ZMAX. Rebuild, replay, alternate and evict at the same graph size."""
    _cuda()
    env = python_env({"TM_GRAPH": "1", "TM_DETERMINISTIC": "1", "TM_DEBUG": "1",
                      "TM_CONV_BASIS": "1", "TM_CONV_BASIS_ZMAX": "2", "TM_CONV_BASIS_MIN": "0",
                      "TM_MX_BASIS_MIN": "0"})
    result = run_python(r"""
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

program = export_model(make_model())
tm = load(program, device="cuda", precision=sys.argv[1], elements=[1, 6, 8])
a = bulk("C", "diamond", a=4.8, cubic=True) * 2
a.rattle(.015, seed=1)
ref = {}
def check(tm, elements):
    a.numbers[:] = np.resize(elements, len(a))
    g, *_ = build_graph([a], tm.r_max + .2, tm.species_of)
    dg = tm.device_graph(g, repeated=False)
    for shift in (0., 0., .001, 0.):
        p = a.positions.copy()
        p[0, 0] += shift
        dg.positions = p
        out = tm.compute_graph(dg, node_energy=True, virial=True, forces=True)
        for k, v in out.items():
            assert np.isfinite(v).all()
            key = (elements, shift, k)
            bits = v.tobytes()
            assert ref.setdefault(key, bits) == bits, key

for elements in [(6,), (8,), (6,), (8,), (6, 8), (1, 6, 8), (1,), (6, 8), (1, 8), (1, 6), (6,)]:
    check(tm, elements)
# The same single-grid model after actually growing the prepared union.
print("growing union", file=sys.stderr, flush=True)
tm = load(program, device="cuda", precision=sys.argv[1])
for elements in [(6,), (8,), (6,), (1, 6, 8), (6,), (6, 8), (8,)]:
    check(tm, elements)
""", precision, cwd=ROOT, env=env)
    log, growing = result.stderr.split("growing union")
    assert "1 active of 3 prepared elements" in growing, growing
    assert log.count(SPAN) == 1, log
    assert "1 active of 3 prepared elements (cached)" in log, log
    assert "2 active of 3 prepared elements" in log, log
    assert "3 active of" not in log
