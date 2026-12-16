"""CUDA float32 dead angular projections and contraction monomial remapping."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from turbomace import Program, load
from turbomace import _zero_projection as zp


def _program():
    p = Program(meta={}, ops=[], tensors={})
    ir = [[2, 0, 1], [2, 1, -1]]
    p.add_op("conv", ["h", "Y", "R"], "c",
             {"irreps_out": ir, "instructions": [{"out_block": 0}, {"out_block": 1}]},
             {f"{key}{i}": f"{key}{i}" for key in ("cg_idx", "cg_val") for i in range(2)})
    p.add_op("linear", ["c"], "m",
             {"irreps_in": ir, "irreps_out": ir, "paths": [[0, 0], [1, 1]]},
             {"w0": p.add_tensor("w", np.eye(2)), "w1": p.add_tensor("w", np.full((2, 2), 1e-90))})
    params = {
        "mono0": p.add_tensor("mon", [[0, -1], [2, 2], [0, 0]], dtype=np.int32),
        "uidx0": p.add_tensor("idx", [[0, 0, 0], [0, 1, 1], [0, 2, 2]], dtype=np.int32),
        "uval0": p.add_tensor("val", [2, 3, 4]),
        "w0": p.add_tensor("w", np.ones((1, 3, 2))),
    }
    p.add_op("symcon", ["m"], "out",
             {"irreps_in": ir, "irreps_out": ir[:1], "blocks": [{"L": 0, "n_mono": 3}]}, params)
    return p


def test_zero_projection_private_copy(tmp_path):
    p = _program()
    q = zp.prune_zero_projection(p)
    assert q is not p and len(q.ops[0].attrs["instructions"]) == 1
    s = q.ops[2]
    np.testing.assert_array_equal(q.tensors[s.params["uidx0"]], [[0, 0, 0], [0, 1, 2]])
    np.testing.assert_array_equal(q.tensors[s.params["uval0"]], [2, 4])
    for name, model in (("original", p), ("trimmed", q)):
        path = str(tmp_path / f"{name}.tmace")
        model.save(path)
        loaded = Program.load(path)
        assert loaded.ops == model.ops
        for key in model.tensors:
            np.testing.assert_array_equal(loaded.tensors[key], model.tensors[key])
    assert len(p.ops[0].attrs["instructions"]) == 2
    assert len(p.tensors) + 3 == len(q.tensors)


@pytest.mark.parametrize("guard", ["subnormal", "fanout", "bias", "permuted"])
def test_zero_projection_guards(guard):
    p = _program()
    if guard == "subnormal":
        p.tensors[p.ops[1].params["w1"]][0, 0] = 2.**-149
    elif guard == "fanout":
        p.add_op("linear", ["m"], "extra")
    elif guard == "bias":
        p.ops[1].params["b1"] = "bias"
    else:
        p.ops[1].attrs["paths"].reverse()
    assert zp.prune_zero_projection(p) is p


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_mp0_zero_projection(precision, monkeypatch, tmp_path):
    from ase.build import bulk

    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0")
    p = Program.load(path)
    if zp.prune_zero_projection(p) is p:
        pytest.skip("checkpoint has no dead angular projection")
    model = load(p, device="cuda", precision=precision)
    assert model.program is p
    saved = str(tmp_path / "model.tmace")
    model.program.save(saved)
    assert Program.load(saved).ops == p.ops
    with monkeypatch.context() as context:
        context.setattr(zp, "prune_zero_projection", lambda p: p)
        control = load(saved, device="cuda", precision=precision)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    for seed in (17, 20):
        atoms.rattle(.02, seed=seed)
        got, ref = model.compute(atoms), control.compute(atoms)
        assert abs(got["energy"] - ref["energy"]) / len(atoms) < 1e-6
        for key, atol in (("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(got[key], ref[key], atol=atol, rtol=0)


@pytest.mark.cuda
@requires_cuda
def test_mp0_fp64_unmodified(monkeypatch):
    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0")

    def reject(_):
        pytest.fail("fp64 attempted a float32 projection rewrite")

    monkeypatch.setattr(zp, "prune_zero_projection", reject)
    load(path, device="cuda", precision="fp64")
