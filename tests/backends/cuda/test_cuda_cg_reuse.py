"""Check the guarded forward, receiver and sender paths against the original kernels."""

import numpy as np
import pytest
from support import cuda_conv_child
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]


@pytest.mark.parametrize("stage", ["0", "1"])
def test_cg_reuse(stage):
    def run(flag):
        env = {"TM_CG_REUSE": flag, "TM_FWD_STAGE": stage, "TM_DETERMINISTIC": "1"}
        return cuda_conv_child.run(
            tuple(sorted(env.items())),
            (("residual", ""), ("residual", "exact")),
            ((0.0, 1), (0.8, 2)),
            ("TM_CONV_ATOMIC", "TM_CONV_SPLIT", "TM_RECV_K", "TM_JIT"),
        )

    original, optimized = run("0"), run("1")
    for precision, tol in (("fp64", 1e-10), ("fp32", 1e-4)):
        reference, old_log = original[precision]
        values, log = optimized[precision]
        assert "generating guarded CG reuse" not in old_log
        assert "generating guarded CG reuse" in log, log[-4000:]
        assert "using the generic kernel" not in log, log[-4000:]
        np.testing.assert_allclose(values, reference, atol=tol, rtol=tol)


@pytest.mark.parametrize("stage", ["0", "1"])
def test_shared_angular_products(stage):
    def run(flag):
        env = {"TM_CONV_LEAN": flag, "TM_FWD_STAGE": stage, "TM_DETERMINISTIC": "1"}
        return cuda_conv_child.run(
            tuple(sorted(env.items())),
            (("residual", ""), ("three_layers", "")),
            ((0.0, 1), (0.8, 2)),
            ("TM_CG_REUSE", "TM_CONV_ATOMIC", "TM_CONV_SPLIT", "TM_RECV_K", "TM_JIT"),
        )

    original, shared = run("0"), run("1")
    for precision, tol in (("fp64", 1e-10), ("fp32", 1e-4)):
        reference, old_log = original[precision]
        values, log = shared[precision]
        assert "forward with shared angular products" not in old_log
        assert "forward with shared angular products" in log, log[-4000:]
        assert "using the generic kernel" not in log, log[-4000:]
        np.testing.assert_allclose(values, reference, atol=tol, rtol=tol)
