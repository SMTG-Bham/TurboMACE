"""Check the guarded forward, receiver and sender paths against the original kernels."""

import re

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


@pytest.mark.parametrize(("stage", "lean"), [("0", "0"), ("0", "1"), ("1", "1")])
def test_half_size_rows(stage, lean):
    def run(flag):
        env = {"TM_CONV_PACK": flag, "TM_CONV_LEAN": lean, "TM_FWD_STAGE": stage, "TM_DETERMINISTIC": "1"}
        return cuda_conv_child.run(
            tuple(sorted(env.items())),
            (("residual", ""), ("three_layers", "")),
            ((0.0, 1), (0.8, 2)),
            ("TM_CG_REUSE", "TM_CONV_ATOMIC", "TM_CONV_SPLIT", "TM_RECV_K", "TM_JIT"),
        )

    cubic, packed = run("0"), run("1")
    reference, old_log = cubic["fp32"]
    values, log = packed["fp32"]
    errors = [float(e) for e in re.findall(r"half-size forward rows .* largest error ([\d.e+-]+)", log)]
    assert errors and max(errors) < 2e-7, log[-4000:]
    assert "half-size" not in old_log and "half-size" not in packed["fp64"][1]
    assert "not used" not in log and "using the generic kernel" not in log, log[-4000:]
    np.testing.assert_allclose(values, reference, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(packed["fp64"][0], cubic["fp64"][0])


def test_half_size_rows_keep_to_the_budget(monkeypatch, capfd):
    """Both tables fit the radial budget, or the forward reads the cubic one. A second set of elements packs again."""
    from ase.build import bulk

    from turbomace import TurboMACE
    from turbomace._testing import make_model
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_DEBUG", "1")
    program = export_model(make_model(seed=3))
    first, second = bulk("CO", "zincblende", a=3.6, cubic=True), bulk("CH", "zincblende", a=3.6, cubic=True)
    for atoms in (first, second):
        atoms.rattle(0.1, seed=1)
    line = re.compile(r"half-size forward rows (\d+) bytes beside (\d+)")
    model = TurboMACE(program, device="cuda", precision="fp32")
    capfd.readouterr()
    want = [model.compute([atoms]) for atoms in (first, second, first)]
    found = line.findall(capfd.readouterr().err)
    assert len(found) >= 2
    extra, table = map(int, found[0])
    small = TurboMACE(program, device="cuda", precision="fp32", spline_mem_budget=table + extra // 2)
    got = small.compute([first])
    assert not line.search(capfd.readouterr().err)
    reference = TurboMACE(program).compute([first])
    for r in (want[0], want[2], got):
        for k in ("energy", "forces", "stress"):
            np.testing.assert_allclose(r[k], reference[k], atol=1e-4, rtol=1e-4, err_msg=k)
    np.testing.assert_allclose(want[1]["forces"], TurboMACE(program).compute([second])["forces"], atol=1e-4)
