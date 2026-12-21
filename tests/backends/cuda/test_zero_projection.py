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


def _shared_radial():
    p = Program(meta={}, ops=[], tensors={})
    group = dict(col=4, ncol=8, acts=[{"fn": "silu"}, None], post="none",
                 bias=[False, False], ln_eps=[None, None])
    w = p.add_tensor("projection", np.arange(24).reshape(3, 8))
    p.add_op("radial", [], "R", {"n_out": 12, "groups": [dict(group, col=0, ncol=4), group]},
             {"g1_w1": w})
    for i, offset in enumerate((0, 7, 4)):
        p.add_op("conv", ["h", "Y", "R"], f"c{i}",
                 {"irreps_in": [[2, 0, 1]], "irreps_out": [[2, 0, 1]],
                  "instructions": [dict(in_block=0, out_block=0, w_off=offset)]})
    return p


def test_radial_prefix_all_readers():
    p = _shared_radial()
    q = zp.trim_radial_suffix(p)
    r = q.ops[0]
    assert r.attrs["n_out"] == 9 and r.attrs["groups"][-1]["ncol"] == 5
    assert q.ops[1:] == p.ops[1:]
    w = p.tensors[p.ops[0].params["g1_w1"]]
    np.testing.assert_array_equal(q.tensors[r.params["g1_w1"]], w[:, :5])
    assert p.ops[0].attrs["n_out"] == 12 and p.ops[0].attrs["groups"][-1]["ncol"] == 8
    assert w.shape == (3, 8)
    assert zp.trim_radial_suffix(q) is q


@pytest.mark.parametrize("guard", ["edge_sum", "normalization", "bias", "post", "full", "shape"])
def test_radial_prefix_guards(guard):
    p = _shared_radial()
    group = p.ops[0].attrs["groups"][-1]
    if guard == "edge_sum":
        p.add_op("edge_sum", ["R"], "rho", {"col": 11})
    elif guard == "normalization":
        group["ln_eps"][-1] = 1e-5
    elif guard == "bias":
        group["bias"][-1] = True
    elif guard == "post":
        group["post"] = "tanh_sq"
    elif guard == "full":
        p.ops[1].attrs["instructions"][0]["w_off"] = 10
    else:
        p.tensors[p.ops[0].params["g1_w1"]] = np.zeros((3, 7))
    assert zp.trim_radial_suffix(p) is p


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("elements", [None, [14], [8, 14]])
def test_mp0_exact_radial_prefix(elements, monkeypatch):
    from ase.build import bulk
    from turbomace.export import restrict_elements

    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0 medium")
    p = Program.load(path)
    if elements:
        p = restrict_elements(p, elements)
    widths = []
    trim = zp.trim_radial_suffix

    def record(program):
        result = trim(program)
        widths.append(tuple(next(op.attrs["n_out"] for op in p.ops if op.op == "radial")
                            for p in (program, result)))
        return result

    monkeypatch.setattr(zp, "trim_radial_suffix", record)
    model = load(p, device="cuda", precision="fp32", radial="exact")
    # MP-0's residual reads the original embedding even for restricted files.
    assert widths == [(1792, 768)]
    assert model.program is p
    monkeypatch.setattr(zp, "trim_radial_suffix", lambda program: program)
    control = load(p, device="cuda", precision="fp32", radial="exact")
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 3
    if elements != [14]:
        atoms.numbers[::2] = 8
    for seed in (17, 20):
        atoms.rattle(.02, seed=seed)
        got, ref = model.compute(atoms), control.compute(atoms)
        assert abs(got["energy"] - ref["energy"]) / len(atoms) < 1e-6
        for key, atol in (("forces", 1e-5), ("stress", 1e-7)):
            np.testing.assert_allclose(got[key], ref[key], atol=atol, rtol=0)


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

    def reject(_):
        pytest.fail("spline selection needs all radial columns")

    monkeypatch.setattr(zp, "trim_radial_suffix", reject)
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
def test_mp0_spline_prefix(tmp_path):
    """Compare packed and tight-budget rows with deterministic reductions."""
    from support.process_helpers import ROOT, python_env, run_python

    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0 medium")
    # CUDA caches the reduction mode on first use. An earlier automatic-list
    # test can have initialised the atomic path in the parent process.
    script = r"""
import os
import re
import sys
import numpy as np
import torch
from ase.build import bulk
from turbomace import load

atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 3
atoms.rattle(.03, seed=7)
path = sys.argv[1]

def evaluate(budget):
    # Capture native table diagnostics independently for each load.
    with open(sys.argv[2], "w+") as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            model = load(path, device="cuda", precision="fp32", spline_mem_budget=budget)
            result = model.compute(atoms)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        log.seek(0)
        return model, result, log.read()

model, first, debug = evaluate(1 << 30)
grid = re.search(r"1 pair tables x (\d+) intervals x 1792 cols", debug)
assert grid, debug
rows = int(grid[1])
marker = "packed 768 columns at stride 776"
l2 = getattr(torch.cuda.get_device_properties(0), "L2_cache_size", None)
if l2:
    assert (marker in debug) == (rows * 256 * 16 > l2)
control, ref, debug = evaluate(rows * 1792 * 16)
assert marker not in debug and grid[0] in debug, debug
assert model.spline_error == control.spline_error
for step in range(3):
    if step:
        atoms.positions[0, 0] += .001
        first, ref = model.compute(atoms), control.compute(atoms)
    for key in ("energy", "forces", "stress"):
        np.testing.assert_array_equal(first[key], ref[key])
"""
    env = python_env({"TM_DEBUG": "1", "TM_TABLE_DEVICE": "1", "TM_CUDA_QUINTIC": "0",
                      "TM_DETERMINISTIC": "1"}, remove=("TM_CONV_ATOMIC",))
    run_python(script, os.path.abspath(path), tmp_path / "spline.log", cwd=ROOT, env=env)


@pytest.mark.cuda
@requires_cuda
def test_mp0_shared_angular_projection(tmp_path):
    """Compare a shared pullback with separate projections, including skin and graph replay."""
    from support.process_helpers import ROOT, python_env, run_python

    path = os.getenv("TM_REPEATED_MP0")
    if not path:
        pytest.skip("requires TM_REPEATED_MP0 medium")
    script = """
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

m = load(sys.argv[1], device="cuda", precision="fp32")
out = {}
for n, repeat in ((215, (3, 3, 3)), (216, (3, 3, 3)), (511, (4, 4, 4)),
                  (1000, (5, 5, 5)), (1001, (5, 5, 6))):
    a = bulk("Si", "diamond", a=5.43, cubic=True).repeat(repeat)[:n]
    a.numbers[:] = np.random.default_rng(13).choice([1, 6, 8], n)
    a.rattle(.05, seed=13)
    graph, *_ = build_graph([a], m.r_max + .5, m.species_of)
    g = m.device_graph(graph, repeated=False)
    for i in range(6):
        a.positions[0, 0] += .003
        g.positions = a.positions.copy()
        result = m.compute_graph(g, forces=i != 4, virial=i != 3)
        for key, value in result.items():
            scale = n if key == "energy" else a.get_volume() if key == "dE_dstrain" else 1
            out[f"{n}/{i}/{key}"] = np.array(value) / scale
np.savez(sys.argv[2], **out)
"""
    runs = []
    # Keep both sides on the same species scan. Otherwise the medium
    # reverse kernel takes over before the shared projection on SM80/100.
    for tag, knobs in (("separate", {"TM_CONV_BASIS_J": "1"}), ("shared", {"TM_CONV_BASIS_SEG": "0"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **knobs},
                         remove=("TM_CONV_BASIS_J", "TM_CONV_BASIS", "TM_CONV_BASIS_SEG", "TM_CONV_BWD_FUSE",
                                 "TM_CONV_ATOMIC", "TM_TAIL_FOLD", "TM_DVEC_VIR", "TM_FORCES_WARP",
                                 "TM_TAIL_FUSE", "TM_TAIL_SMALL", "TM_PLAN", "TM_JIT"))
        dest = tmp_path / f"{tag}.npz"
        proc = run_python(script, os.path.abspath(path), dest, cwd=ROOT, env=env)
        marker = "conv basis: shared angular projection, N="
        sizes = {int(line.split(marker)[1]) for line in proc.stderr.splitlines() if marker in line}
        assert sizes == ({216, 511, 1000} if tag == "shared" else set()), proc.stderr
        with np.load(dest) as data:
            runs.append(dict(data))
    ref, got = runs
    assert ref and ref.keys() == got.keys()
    for key, value in ref.items():
        tol = {"energy": 1e-6, "forces": 1e-5, "dE_dstrain": 1e-7}[key.split("/")[-1]]
        np.testing.assert_allclose(got[key], value, atol=tol, rtol=0, equal_nan=False, err_msg=key)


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
