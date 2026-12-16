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


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
@pytest.mark.parametrize("removed", [0, 1, 2, 3])
def test_mp0_packed_projection(monkeypatch, precision, removed):
    import torch
    from ase.build import bulk

    path = os.getenv("TM_REPEATED_MP0")
    if not path or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("requires MP-0 medium and SM100")
    p = Program.load(path)
    packed = zp.pack_angular_channels(p)
    if packed is p:
        pytest.skip("checkpoint lacks compact angular weights")
    left = next(op for op, new in zip(p.ops, packed.ops) if op is not new)
    changed = next(op for op in packed.ops if op.output == left.output)
    for k in ("w1", "w2", "w3"):
        w = packed.tensors[changed.params[k]]
        assert not w[:, 40:].astype(np.float32).any()
    assert zp.pack_angular_channels(packed) is packed
    monkeypatch.delenv("TM_PACK_ANGULAR", raising=False)
    baseline = load(p, device="cuda", precision=precision)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    # Exercise every possible remainder of the four-node channel mapping.
    if removed:
        del atoms[-removed:]
    atoms.rattle(.04, seed=17)
    ref = baseline.compute(atoms)
    monkeypatch.setenv("TM_PACK_ANGULAR", "1")
    candidate = load(p, device="cuda", precision=precision)
    assert candidate.program is p
    got = candidate.compute(atoms)
    assert abs(ref["energy"] - got["energy"]) / len(atoms) < 1.e-6
    for key, tol in (("forces", 1.e-5), ("stress", 1.e-7)):
        np.testing.assert_allclose(got[key], ref[key], atol=tol, rtol=0.)


def test_offline_angular_approximation(tmp_path):
    from bench.approximate_angular_projection import approximate_angular_projection

    p = _program()
    original = p.tensors[p.ops[1].params["w1"]]
    original.fill(1e-97)
    q = approximate_angular_projection(p)
    tag = "angular_projection_approximation"
    assert tag not in p.meta
    assert len(p.ops[1].attrs["paths"]) == 2 and len(q.ops[1].attrs["paths"]) == 1
    assert q.meta[tag] == {"approximate": True, "linear": "m", "removed_paths": 1, "max_abs_weight": 1e-97}
    q.save(str(tmp_path / "offline.tmace"))
    assert Program.load(str(tmp_path / "offline.tmace")).meta == q.meta
    np.testing.assert_array_equal(original, np.full((2, 2), 1e-97))
    with pytest.raises(ValueError, match="already"):
        approximate_angular_projection(q)


@pytest.mark.parametrize("guard", ["weight", "degree", "monomial", "coupling", "channels", "nan", "fanout"])
def test_offline_projection_reject(guard):
    from bench.approximate_angular_projection import approximate_angular_projection

    p = _program()
    w = p.tensors[p.ops[1].params["w1"]]
    w.fill(1e-97)
    params = p.ops[2].params
    if guard == "weight":
        w[0, 0] = 1e-78  # even a weight which vanishes in fp32 may fail the offline guard
    elif guard == "degree":
        key = params["mono0"]
        p.tensors[key] = np.pad(p.tensors[key], ((0, 0), (0, 2)), constant_values=-1)
    elif guard == "monomial":
        p.tensors[params["mono0"]][1, 1] = -1
    elif guard == "coupling":
        p.tensors[params["uval0"]][1] = 17.
    elif guard == "channels":
        p.tensors[params["w0"]][0, 1, 0] = 17.
    elif guard == "nan":
        w[0, 0] = np.nan
    elif guard == "fanout":
        p.add_op("linear", ["m"], "extra")
    with pytest.raises(ValueError):
        approximate_angular_projection(p)


@pytest.mark.cuda
@requires_cuda
def test_mp0_offline_projection(tmp_path):
    from ase.build import bulk
    from bench.approximate_angular_projection import approximate_angular_projection

    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0")
    p = Program.load(path)
    if zp.prune_zero_projection(p) is p:
        pytest.skip("checkpoint has no dead angular projection")
    saved = str(tmp_path / "offline.tmace")
    approximate_angular_projection(p).save(saved)
    original = load(p, device="cuda", precision="fp64")
    approximate = load(saved, device="cuda", precision="fp64")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 8
    atoms.rattle(.04, seed=111)
    ref = original.compute(atoms)
    got = approximate.compute(atoms)
    assert abs(got["energy"] - ref["energy"]) / len(atoms) < 1e-10
    for key, atol in (("forces", 1e-9), ("stress", 1e-10)):
        np.testing.assert_allclose(got[key], ref[key], atol=atol, rtol=0.)


def test_offline_export_is_separate(tmp_path):
    from bench.approximate_angular_projection import main

    p = _program()
    p.tensors[p.ops[1].params["w1"]].fill(1e-97)
    src, dst = (str(tmp_path / name) for name in ("original.tmace", "approx.tmace"))
    p.save(src)
    main([src, dst])
    assert Program.load(src).ops == p.ops
    assert Program.load(dst).meta["angular_projection_approximation"]["approximate"]
    with pytest.raises(SystemExit):
        main([src, src])
    with pytest.raises(SystemExit):
        main([src, dst])
