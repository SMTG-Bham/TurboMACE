"""Staged NVRTC conv forward (#759, TM_FWD_STAGE; default on in fp64, off in fp32): each warp stages its receiver's
edges in chunks (records, live edges by ballot, the per-edge coupling values in shared memory) and sums the edges in
list order.

It must agree with the previous generator (TM_FWD_STAGE=0) to rounding, also with the spline located in the kernel
(TM_CONV_LOC=0). Switches that only schedule the same sums must give the same bits (with TM_DETERMINISTIC=1, so that
the fp32 backward adds in a fixed order): the prefetch (TM_FWD_PF), the chunk size (TM_FWD_SB: chunk boundaries,
fully dead chunks) and the split forward kernels (TM_CONV_SPLIT=1). One graph is built with a cutoff past the
model's, so skin slots past the cutoff are dropped by the ballot. Spline weights, materialised weights (attention
block, exact radial MLP) and channel counts below a warp (lanes past C) are covered. Switches are read once per
process, so each configuration runs in a fresh subprocess, which runs both precisions (the stage kernels of each are
compiled apart, with statics of their own) and every model (exported once here); children are cached for the module,
so tests that ask for the same configuration share one (``support/cuda_conv_child.py``, #745)."""

import numpy as np
import pytest

from support import cuda_conv_child
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

SWITCHES = ("TM_PROFILE", "TM_FWD_STAGE", "TM_FWD_PF", "TM_FWD_SB", "TM_CONV_LOC", "TM_CONV_SPLIT", "TM_CONV_SPLIT_PASSES",
            "TM_FWD_J", "TM_FWD_JW", "TM_FWD_CPT", "TM_DETERMINISTIC", "TM_CONV_ATOMIC", "TM_DEBUG", "TM_CONV_ORDER",
            "TM_BSPLINE")
VARIANTS = (("residual", ""), ("corr4", ""), ("att", ""), ("hidden_l2", ""), ("residual", "exact"))
CASES = ((0.0, 1), (0.8, 1))  # 0.8: edges past the cutoff (dead slots of a skin list)


def _run(precision, env_overrides, again=False):
    return cuda_conv_child.run(tuple(sorted(env_overrides.items())), VARIANTS, CASES, SWITCHES, again)[precision]


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_fwd_stage_matches_previous_generator(precision):
    old, _ = _run(precision, {"TM_FWD_STAGE": "0"})
    _, err = _run(precision, {})  # the default: staged in fp64 only
    assert ("conv: forward staged (SB 16" in err) == (precision == "fp64"), err[-4000:]
    # the staged kernels did run, in every layer ("previous generator" also names the fp64 K-form receiver's fallback)
    _, err = _run(precision, {"TM_FWD_STAGE": "1"})
    assert "conv: forward staged (SB 16" in err and "conv: forward previous generator" not in err, err[-4000:]
    assert "using the generic kernel" not in err
    tol = 1e-12 if precision == "fp64" else 1e-4  # relative to max(1, |x|): the products' rounding order differs
    for env in ({}, {"TM_CONV_LOC": "0"}):
        new, _ = _run(precision, {"TM_FWD_STAGE": "1", **env})
        rel = np.abs(new - old) / np.maximum(1.0, np.abs(old))
        assert rel.max() <= tol, (env, rel.max(), np.abs(old).max())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("bspline", ["0", "1"])
def test_fwd_stage_schedule_switches_bit_identical(bspline, precision):
    det = {"TM_DETERMINISTIC": "1", "TM_FWD_STAGE": "1", "TM_BSPLINE": bspline}
    ref, _ = _run(precision, det)
    for env in ({"TM_FWD_PF": "1"}, {"TM_FWD_SB": "4"},
                {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_PASSES": "f"}):  # split: a component's sum is one kernel's
        got, _ = _run(precision, {**det, **env})
        assert np.array_equal(got, ref), (env, float(np.abs(got - ref).max()))
    # 32 edges: the second layers' coupling rows (4 warps) pass 48 KB, so their chunks are halved to 16
    got, err = _run(precision, {**det, "TM_FWD_SB": "32"})
    assert "conv: forward staged (SB 16" in err and "conv: forward staged (SB 32" in err, err[-4000:]
    assert np.array_equal(got, ref), float(np.abs(got - ref).max())


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_order_matches_list_order(precision):
    """TM_CONV_ORDER (default on): the forward of either generator walks each receiver's edges in spline-row order
    (edges past the cutoff last). It agrees with the list order (TM_CONV_ORDER=0) to rounding and gives the same bits
    from a second process (TM_DETERMINISTIC=1 for the fp32 backward); with the default atomic backward too."""
    tol = 1e-12 if precision == "fp64" else 1e-4
    old, _ = _run(precision, {"TM_CONV_ORDER": "0"})
    new, _ = _run(precision, {})
    rel = np.abs(new - old) / np.maximum(1.0, np.abs(old))
    assert rel.max() <= tol, ("atomic", rel.max())
    for stage in ("0", "1"):
        det = {"TM_DETERMINISTIC": "1", "TM_FWD_STAGE": stage}
        old, _ = _run(precision, {**det, "TM_CONV_ORDER": "0"})
        new, _ = _run(precision, det)
        again, _ = _run(precision, det, again=True)
        assert np.array_equal(new, again), stage
        rel = np.abs(new - old) / np.maximum(1.0, np.abs(old))
        assert rel.max() <= tol, (stage, rel.max())
