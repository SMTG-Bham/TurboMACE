"""Conv paths: atomic dE/dH (TM_CONV_ATOMIC, #748; the fp32 default since #757) and TM_CONV_BASIS (#747).

TM_CONV_ATOMIC=1: the receiver pass adds each edge's dE/dH to its sender with atomics, so there is no per-edge gH
buffer and no sender pass. The order of those additions varies from run to run, so results agree with the
deterministic path to rounding but are not bit-identical. It is the fp32 default unless TM_DETERMINISTIC=1 (which
tests/conftest.py sets for the suite; the reference runs here set it explicitly).

TM_CONV_BASIS: a first conv on species-only input reads K spline columns that span its weight columns, sums
col_k(r) Y(r) over each receiver's edges by sender species, and finishes with dense products. It is exact up to
the basis fit (checked per column at load) and deterministic. Models where it does not apply (attention block:
materialised weights; the exact radial MLP) keep the default path.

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
for name, radial in NAMES:
    model = make_model(**dict(VARIANTS[name]))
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

# spline weights at lmax 1 and 2, three layers, a radial transform, a plain first block: five the basis path takes;
# then three it must refuse (hidden_l2: 24 weight columns of rank above half of them, not worth a basis; attention;
# the exact radial MLP: no spline tables)
NAMES = [("residual", ""), ("corr2_lmax2", ""), ("three_layers", ""), ("agnesi_zbl", ""), ("plain_first", ""),
         ("hidden_l2", ""), ("att", ""), ("residual", "exact")]

SPAN = "columns span the first layer's weights"
ATOMIC = "adds dE/dH to the senders atomically"


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


def _run(tmp_path, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{precision}_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_", "TM_DEBUG", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    env["TM_DEBUG"] = "1"
    result = run_python(SCRIPT.replace("NAMES", repr(NAMES)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def _close(a, b, rtol):
    assert a.keys() == b.keys()
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_atomic_matches_default(tmp_path, precision):
    _cuda()
    ref, err0 = _run(tmp_path, precision, {"TM_DETERMINISTIC": "1"})
    assert ATOMIC not in err0
    got, err = _run(tmp_path, precision, {"TM_CONV_ATOMIC": "1", "TM_DETERMINISTIC": "1"})  # (overrides it)
    assert ATOMIC in err
    _close(got, ref, 1e-11 if precision == "fp64" else 2e-5)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_basis_matches_default(tmp_path, precision):
    _cuda()
    ref, _ = _run(tmp_path, precision, {})
    got, err = _run(tmp_path, precision, {"TM_CONV_BASIS": "1"})
    # one basis per model it applies to (five), and the others refused for their reasons
    assert err.count(SPAN) == 5, err
    assert "conv basis: not used (weight columns do not have a low-rank basis" in err, err
    assert "conv basis: not used (weights are not spline tables)" in err, err
    _close(got, ref, 1e-9 if precision == "fp64" else 2e-5)
    # deterministic: a second process gives the same bits, and replay the same as the direct call
    (tmp_path / "again").mkdir()
    again, _ = _run(tmp_path / "again", precision, {"TM_CONV_BASIS": "1"})
    for k in got:
        assert np.array_equal(got[k], again[k]), k
        if "/run" in k:
            assert np.array_equal(got[k], got[k.rsplit("/run", 1)[0]]), k


def test_conv_atomic_and_basis_together(tmp_path):
    _cuda()
    ref, _ = _run(tmp_path, "fp64", {})
    got, err = _run(tmp_path, "fp64", {"TM_CONV_ATOMIC": "1", "TM_CONV_BASIS": "1"})
    assert ATOMIC in err and SPAN in err
    _close(got, ref, 1e-9)
