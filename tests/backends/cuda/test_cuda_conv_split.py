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
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}{radial}/{k}"] = v
np.savez(sys.argv[1], **out)
'''

NAMES = [("hidden_l2", ""), ("att", ""), ("residual", "exact")]


def _cuda():
    pytest.importorskip("torch")
    skip_unless_cuda()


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


def test_conv_split_matches_one_kernel(tmp_path):
    _cuda()
    ref = _run(tmp_path, "fp64", {"TM_CONV_SPLIT": "0"})
    _close(_run(tmp_path, "fp64", {"TM_CONV_SPLIT": "1"}), ref, "fp64")
    _close(_run(tmp_path, "fp64", {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_K": "3", "TM_GRAPH": "1"}), ref, "fp64")
    # auto (the default): fp64 receivers with one channel per thread; the test systems are under TM_CONV_SPLIT_MIN
    _close(_run(tmp_path, "fp64", {}), ref, "fp64")
    # auto with a row threshold every system meets: the fp64 sender pass split too
    _close(_run(tmp_path, "fp64", {"TM_CONV_SPLIT_REGS": "0", "TM_CONV_SPLIT_MIN": "0"}), ref, "fp64")
    # forward groups write disjoint output blocks with the same per-component sums
    got = _run(tmp_path, "fp64", {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_PASSES": "f"})
    for k in ref:
        assert np.array_equal(got[k], ref[k]), k


def test_conv_split_fp32_matches_one_kernel(tmp_path):
    """fp32 builds no split kernels by default; forced, they agree with the one-kernel path to rounding."""
    _cuda()
    ref = _run(tmp_path, "fp32", {"TM_CONV_SPLIT": "0"})
    _close(_run(tmp_path, "fp32", {"TM_CONV_SPLIT": "1"}), ref, "fp32")


WIDE_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

out = {}
for name, hidden in (("scalar64", "64x0e"), ("vector64", "64x0e+64x1o")):
    tm = load(export_model(make_model(hidden=hidden, seed=3)), device="cuda", precision="fp64")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}/{k}"] = v
np.savez(sys.argv[1], **out)
'''


def _run_wide(tmp_path, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"wide_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_SPLIT", "TM_RECV_CPT", "TM_RECV_NARROW")):
            env.pop(k)
    env.update(env_extra)
    run_python(WIDE_SCRIPT, path, "fp64", cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def test_receiver_channels_per_conv_input(tmp_path):
    """The fp64 receiver takes one channel per thread only for convs whose input has l >= 1 components (#501
    follow-up): a 64-channel scalar model keeps two per thread in every layer, an l = 1 model one in its second layer.
    The default, the earlier rule (TM_RECV_NARROW_L0=1: one channel per thread for every conv) and the previous kernels
    (TM_CONV_SPLIT=0) agree to rounding."""
    _cuda()
    ref = _run_wide(tmp_path, {"TM_CONV_SPLIT": "0"})
    _close(_run_wide(tmp_path, {}), ref, "fp64")
    _close(_run_wide(tmp_path, {"TM_RECV_NARROW_L0": "1"}), ref, "fp64")
    _close(_run_wide(tmp_path, {"TM_RECV_CPT": "1"}), ref, "fp64")
