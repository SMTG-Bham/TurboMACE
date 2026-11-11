"""Split NVRTC conv kernels (TM_CONV_SPLIT, W3): each conv pass as one kernel per group of paths.

The forward pass writes disjoint output blocks per group and the sender pass (paths grouped by input block when
there are several) disjoint dE/dH blocks, so those keep their summation order; the receiver pass adds each
group's dE/dY and dE/dr in turn, which changes the summation order. Results must agree with the one-kernel path
to rounding, in both precisions, for spline and materialised weights (attention block, exact radial MLP), with
CUDA-graph replay and with three groups. The automatic default (fp64: receiver with one channel per thread where
C is a multiple of 64, sender split from TM_CONV_SPLIT_MIN rows) must agree with TM_CONV_SPLIT=0 (the previous
kernels) to rounding too. Each run is a fresh process (the switches are read once).
"""

import numpy as np
import pytest

from support.process_helpers import ROOT, python_env, run_python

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
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}{radial}/{k}"] = v
np.savez(sys.argv[1], **out)
'''

NAMES = [("residual", ""), ("plain_first", ""), ("three_layers", ""), ("hidden_l2", ""), ("density", ""),
         ("agnesi_zbl", ""), ("att", ""), ("residual", "exact")]


def _cuda():
    pytest.importorskip("torch")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")


def _run(tmp_path, precision, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items()))
    path = tmp_path / f"{precision}_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith("TM_CONV_SPLIT"):
            env.pop(k)
    env.update(env_extra)
    run_python(SCRIPT.replace("NAMES", repr(NAMES)), path, precision, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def _close(a, b, precision):
    assert a.keys() == b.keys()
    rtol = 1e-11 if precision == "fp64" else 2e-5
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_split_matches_one_kernel(tmp_path, precision):
    _cuda()
    ref = _run(tmp_path, precision, {"TM_CONV_SPLIT": "0"})
    _close(_run(tmp_path, precision, {"TM_CONV_SPLIT": "1"}), ref, precision)
    _close(_run(tmp_path, precision, {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_K": "3", "TM_GRAPH": "1"}), ref, precision)
    # auto (the default): fp64 receivers with one channel per thread; the test systems are under TM_CONV_SPLIT_MIN
    auto = _run(tmp_path, precision, {})
    _close(auto, ref, precision)
    if precision == "fp32":  # fp32 keeps the previous kernels
        for k in ref:
            assert np.array_equal(auto[k], ref[k]), k
    # auto with a row threshold every system meets: the fp64 sender pass split too
    _close(_run(tmp_path, precision, {"TM_CONV_SPLIT_REGS": "0", "TM_CONV_SPLIT_MIN": "0"}), ref, precision)


def test_conv_split_forward_is_bit_identical(tmp_path):
    """Forward groups write disjoint output blocks with the same per-component sums."""
    _cuda()
    ref = _run(tmp_path, "fp64", {"TM_CONV_SPLIT": "0"})
    got = _run(tmp_path, "fp64", {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_PASSES": "f"})
    for k in ref:
        assert np.array_equal(got[k], ref[k]), k
