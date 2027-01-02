"""Stress precision check for a supplied MACE-POLAR export."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench import polar_precision as check
from support.tolerances import FP32_CONTRACT


def test_compressed_cells_are_independent():
    cells = dict(check.compressed_cells())
    assert len(cells) == 25
    base = cells["base"]
    assert base.pbc.all() and base.get_chemical_symbols() == ["H", "O"]
    sample = base.copy()
    sample.rattle(0.02, seed=2)
    np.testing.assert_array_equal(sample.positions, cells["rattle-0.02-seed-2"].positions)
    np.testing.assert_allclose(cells["scale-0.99"].positions, base.positions * 0.99)
    np.testing.assert_allclose(cells["scale-1.2"].cell, base.cell * 1.2)


def test_nearby_cells_are_independent():
    cases = dict(check.nearby_cells())
    original = dict(check.compressed_cells())["rattle-0.02-seed-2"]
    assert len(cases) == 12
    expected = original.copy()
    expected.rattle(.001, seed=32)
    np.testing.assert_array_equal(cases["nearby-0.001-seed-32"].positions, expected.positions)
    assert len({a.positions.tobytes() for a in cases.values()}) == 12
    holdout = {a.positions.tobytes() for _, a in check.holdout_cells()}
    assert len(holdout) == 64
    assert holdout.isdisjoint(a.positions.tobytes() for _, a in check.compressed_cells())
    assert holdout.isdisjoint(a.positions.tobytes() for a in cases.values())


@pytest.mark.parametrize("mode", check.WEIGHT_MODES)
def test_weight_control_payload_and_error_bound(mode):
    from turbomace import Program

    values = np.array([0., 2.**-150, -2.**-149, 2.**-126, 1 + 2.**-24,
                       -1 + 2.**-25, -np.pi, np.e, 5.e16])
    exact = np.array([1., 2.])
    indices = np.array([3], dtype=np.int32)
    p = Program({}, [], {"a": values.copy(), "b": exact, "c": indices})
    probe, info = check._round_weights(p, mode)
    high = values.astype(np.float32).astype(np.float64)
    got = probe.tensors["a"]
    assert got.dtype == np.float64 and info["converted"] == 2
    np.testing.assert_array_equal(p.tensors["a"], values)
    np.testing.assert_array_equal(probe.tensors["b"], exact)
    assert probe.tensors["c"] is indices
    assert info["original_tensor_bytes"] == values.nbytes + exact.nbytes + indices.nbytes
    raw = 4 * (values.size + exact.size) + indices.nbytes
    if mode == "fp32":
        np.testing.assert_array_equal(got, high)
        assert info["corrected"] == 0 and info["payload_bytes"] == raw
    else:
        bound = np.max(abs(values - high)) / 254
        if mode == "ulp-int8":
            bound = np.abs(np.spacing(high.astype(np.float32))).astype(np.float64) / (4 * 127)
            assert got[1] == 2.**-150  # midway between zero and the least fp32 subnormal
        assert np.all(abs(values - got) <= bound + abs(np.spacing(values)))
        assert info["corrected"] == 1
        assert info["payload_bytes"] == raw + values.size + (8 if mode == "tensor-int8" else 0)


def test_weight_control_requires_finite_fp32_and_fp64_source():
    from turbomace import Program

    for bad in (np.nan, np.inf, 1.e80):
        with pytest.raises(ValueError, match="finite fp32"):
            check._round_weights(Program({}, [], {"a": np.array([bad])}), "ulp-int8")
    with pytest.raises(ValueError, match="fp64 tensors"):
        check._round_weights(Program({}, [], {"a": np.zeros(2, dtype=np.float32)}), "fp32")


def test_weight_control_keeps_original_reference(tmp_path, monkeypatch):
    from support.synthetic_polar import make_synthetic_polar_program
    from turbomace import load
    from turbomace.reference.executor import compute_atoms

    p = make_synthetic_polar_program()
    key = next(op for op in p.ops if op.output == "h0").params["table"]
    p.tensors[key] += 1.23456789123e-8
    path, report = tmp_path / "input.tmace", tmp_path / "report.json"
    p.save(str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    validation = next(check.holdout_cells())
    case = next(check.compressed_cells())
    extra = next(check.nearby_cells())
    monkeypatch.setattr(check, "compressed_cells", lambda: [case])
    monkeypatch.setattr(check, "nearby_cells", lambda: [extra])
    monkeypatch.setattr(check, "holdout_cells", lambda: [validation])
    for mode in check.WEIGHT_MODES:
        args = ["--model", str(path), "--round-weights", mode, "--nearby", "--output", str(report)]
        with pytest.raises(ValueError, match="requires"):
            check.main(args)
        status = check.main([*args, "--precision", "fp64"])
        data = json.loads(report.read_text())
        assert status == int(not data["passed"])
        assert data["model_sha256"] == digest == hashlib.sha256(path.read_bytes()).hexdigest()
        probe, storage = check._round_weights(p, mode)
        assert data["weight_storage"] == storage and data["embedding_cast"] is None
        model = load(probe, device="cpu", precision="fp64", radial="exact")
        for label, atoms in (case, extra):
            expected = check.compare(model.compute([atoms]), compute_atoms(p, [atoms]), len(atoms))
            assert data["frames"][label] == expected
    assert check.main(["--model", str(path), "--holdout", "--precision", "fp64", "--output", str(report)]) == 0
    separate = json.loads(report.read_text())
    assert separate["panel"] == "holdout" and list(separate["frames"]) == [validation[0]]


def test_scaled_contract():
    assert tuple(check.LIMITS.values()) == FP32_CONTRACT
    ref = dict(energy=[-100.0], forces=np.full((2, 3), 20.0), stress=np.zeros((1, 3, 3)))
    got = dict(energy=[-99.999], forces=np.full((2, 3), 20.003), stress=np.zeros((1, 3, 3)))
    got["stress"][0, 1, 1] = 2.5e-5
    stats = check.compare(got, ref, 2)
    assert stats["energy_per_atom"]["scale"] == 50.0 and stats["energy_per_atom"]["passed"]
    assert stats["forces"]["scaled_error"] == pytest.approx(0.003 / 20) and stats["forces"]["passed"]
    assert stats["stress"]["index"] == [0, 1, 1] and not stats["stress"]["passed"]
    with pytest.raises(ValueError, match="shape"):
        check.compare(dict(got, stress=np.zeros((3, 3))), ref, 2)
    with pytest.raises(ValueError, match="nonfinite energy"):
        check.compare(got, dict(ref, energy=[np.inf]), 2)


def test_polar_precision_report(tmp_path, monkeypatch, capsys):
    from support.synthetic_polar import make_synthetic_polar_program
    from turbomace_doctor import benchmarks
    from turbomace import Program, _isa

    model = tmp_path / "model.tmace"
    report = tmp_path / "report.json"
    args = ["--model", str(model), "--output", str(report)]
    root = Path(__file__).resolve().parents[2]
    assert benchmarks.resolve("polar", ["--check-precision", *args], root) == ("bench.polar_precision", args)
    program = make_synthetic_polar_program()
    program.save(str(model))
    base = next(check.compressed_cells())
    monkeypatch.setattr(check, "compressed_cells", lambda: [base])
    assert check.main(args) == 0
    result = json.loads(report.read_text())
    assert result["passed"] and result["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert result["frames"]["base"]["stress"]["passed"]
    assert result["cpu_isa"] == _isa.name
    assert result["cpu_compile_features"] == list(_isa.cpu.cpu_compile_features)
    assert result["cpu_extension_sha256"] == hashlib.sha256(Path(_isa.cpu.__file__).read_bytes()).hexdigest()

    assert result["precision"] == "fp32" and result["contract"] == "FP32_CONTRACT"
    assert result["radial_check"]["passed"]
    assert result["radial_check"]["spline_table_bytes"] == 0

    spline = [*args, "--radial", "spline", "--precision", "fp64", "--spline-tol", "2e-7"]
    assert check.main(spline) == 0
    control = json.loads(report.read_text())
    assert control["passed"] and control["precision"] == "fp64"
    assert control["limits"] == result["limits"]
    path = control["radial_check"]
    assert path["passed"] and path["operators"] and path["spline_table_bytes"] > 0
    assert path["spline_tol"] == 2e-7 and path["sampled_spline_error"] > 0
    with pytest.raises(ValueError, match="--radial spline"):
        check.main([*args, "--require-table", "bspline"])
    monkeypatch.setenv("TM_BSPLINE", "0")
    monkeypatch.setenv("TM_XTABLE", "0")
    assert check.main([*spline, "--require-table", "cubic"]) == 0
    assert check.main([*spline, "--require-table", "bspline"]) == 1
    mismatch = json.loads(report.read_text())
    assert not any(mismatch["failures"].values()) and not mismatch["passed"]
    assert mismatch["radial_check"]["failed_frames"] == ["base"]
    assert mismatch["radial_check"]["required_table"] == "bspline"
    monkeypatch.setenv("TM_BSPLINE", "1")
    assert check.main([*spline, "--require-table", "bspline"]) == 0

    # Exact MLP outputs still meet every numerical limit, but did not exercise splines.
    from turbomace import TurboMACEWarning

    with pytest.warns(TurboMACEWarning, match="exact radial MLP"):
        assert check.main([*spline, "--spline-mem-budget", "1"]) == 1
    fallback = json.loads(report.read_text())
    path = fallback["radial_check"]
    assert not fallback["passed"] and not path["passed"]
    assert not any(fallback["failures"].values())
    assert path["spline_mem_budget"] == 1 and path["spline_table_bytes"] == 0
    assert path["notices"] and "FAILED to verify spline" in capsys.readouterr().out
    with pytest.raises(ValueError, match="finite and positive"):
        check.main([*spline, "--spline-tol", "nan"])

    # A nonfinite prediction must still give a valid report and a failed exit code.
    from turbomace import model as native

    def invalid(self, atoms):
        return dict(energy=[np.nan], forces=np.zeros((2, 3)), stress=np.zeros((1, 3, 3)))

    monkeypatch.setattr(native.TurboMACE, "compute", invalid)
    assert check.main(args) == 1
    result = json.loads(report.read_text())
    assert not result["passed"] and result["failures"]["energy_per_atom"] == 1
    assert result["frames"]["base"]["energy_per_atom"]["scaled_error"] is None
    assert "nonfinite at base" in capsys.readouterr().out
    program = Program.load(str(model))
    del program.meta["polar"]
    with pytest.raises(ValueError, match="MACE-POLAR"):
        check.run(program, "cpu", "exact")


def test_radial_path_requires_all_providers():
    memory = {"radial 2 quintic": 42, "radial 3 exact": 0, "spline_tables": 42}
    ops = [SimpleNamespace(op="radial", output=k) for k in ("first", "second")]
    model = SimpleNamespace(device="cuda:0", engine=SimpleNamespace(memory_report=lambda: memory),
                            program=SimpleNamespace(ops=ops), value_ids={"first": 2, "second": 3},
                            notices=[], spline_error=0.0, spline_tol=1e-7)
    assert not check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "exact")["passed"]
    del memory["radial 3 exact"]
    # This still balances every reported byte, but it no longer covers the program.
    assert not check._radial_path(model, "spline")["passed"]
    model.program.ops = ops[:1]
    assert check._radial_path(model, "spline")["passed"]
    assert check._radial_path(model, "spline", "quintic")["passed"]
    model.program.ops = ops
    for wrong in ("radial 4 bspline", "radial 2 bspline", "radial missing bspline", "radial 3 x bspline"):
        memory.update({wrong: 8, "spline_tables": 50})
        assert not check._radial_path(model, "spline")["passed"]
        del memory[wrong]
    memory.update({"radial 3 bspline": 8, "spline_tables": 50})
    assert check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "spline", "bspline")["passed"]
    assert not check._radial_path(model, "spline", "quintic")["passed"]
    memory.clear()
    assert not check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "exact")["passed"]

    model.device, model.radial = "hpu", "spline"
    assert check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "spline", "bspline")["passed"]
    assert not check._radial_path(model, "exact")["passed"]


def _single_radial(device, method, size=48, total=48):
    memory = {f"radial 2 {method}": size, "spline_tables": total}
    return SimpleNamespace(device=device, engine=SimpleNamespace(memory_report=lambda: memory),
                           program=SimpleNamespace(ops=[SimpleNamespace(op="radial", output="r")]),
                           value_ids={"r": 2}, notices=[], spline_error=0.0, spline_tol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda:2", "hip:1", "metal"])
@pytest.mark.parametrize("method", ["cubic", "quintic", "bspline", "xtable"])
def test_radial_methods_by_device(device, method):
    import re

    from turbomace._capabilities import feature

    note = feature("radial_spline")["cells"][device.partition(":")[0]]["note"]
    expected = method in re.findall(r"`([^`]+)`", note)
    model = _single_radial(device, method)
    for required in (None, method):
        path = check._radial_path(model, "spline", required)
        assert path["device"] == device and path["passed"] is expected
    assert check._radial_path(_single_radial(device, "exact", 0, 0), "exact")["passed"]


@pytest.mark.parametrize("size,total", [(True, 1), (48.5, 48), ("48", 48), (48, 48.0), (1, True)])
def test_radial_bytes_must_be_integers(size, total):
    model = _single_radial("hip:0", "cubic", size, total)
    result = check._radial_path(model, "spline")
    assert not result["passed"]
    assert result["operators"]["radial 2 cubic"] is size


@pytest.mark.parametrize("device,method", [
    ("cpu", "quintic"), ("hip:1", "bspline"), ("cuda:1", "xtable"), ("metal", "bspline"), ("hpu", "cubic"),
])
def test_impossible_table_request_precedes_model_load(monkeypatch, device, method):
    import turbomace

    monkeypatch.setattr(turbomace, "load", lambda *a, **k: pytest.fail("tried to load an unsupported backend"))
    with pytest.raises(ValueError, match="--require-table"):
        check.run(SimpleNamespace(meta={"polar": {}}), device, "spline", require_table=method)


def test_torch_rocm_uses_hip_table_options(monkeypatch):
    import sys

    import turbomace

    torch = SimpleNamespace(version=SimpleNamespace(hip="6.3"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(turbomace, "load", lambda *a, **k: pytest.fail("tried to load CUDA on ROCm"))
    with pytest.raises(ValueError, match="--require-table.*hip"):
        check.run(SimpleNamespace(meta={"polar": {}}), "cuda:2", "spline", require_table="bspline")


def test_repeated_radial_slot_cannot_certify_two_operators():
    model = _single_radial("hip:0", "cubic")
    model.program.ops.append(SimpleNamespace(op="radial", output="r2"))
    model.value_ids["r2"] = 2
    assert not check._radial_path(model, "spline")["passed"]


def test_earlier_table_fallback_is_not_hidden(monkeypatch):
    import turbomace
    from turbomace.reference import executor

    frames = list(check.compressed_cells())[:4]
    monkeypatch.setattr(check, "compressed_cells", lambda: frames)
    modes = iter(["bspline", "cubic", "quintic", "bspline"])
    engine = SimpleNamespace(memory_report=lambda: {f"radial 2 {next(modes)}": 40, "spline_tables": 40})
    zeros = dict(energy=[0], forces=np.zeros((2, 3)), stress=np.zeros((1, 3, 3)))
    model = SimpleNamespace(device="cpu", engine=engine, compute=lambda _: zeros,
                            program=SimpleNamespace(ops=[SimpleNamespace(op="radial", output="r")]), value_ids={"r": 2},
                            notices=[], spline_error=0.0, spline_tol=1e-7)
    monkeypatch.setattr(turbomace, "load", lambda *a, **k: model)
    monkeypatch.setattr(executor, "compute_atoms", lambda *a: zeros)
    report = check.run(SimpleNamespace(meta={"polar": {}}), "cpu", "spline", require_table="bspline")
    path = report["radial_check"]
    assert not report["passed"] and not any(report["failures"].values())
    assert path["failed_frames"] == [label for label, _ in frames[1:3]]
    assert path["reported_frame"] == frames[1][0] and path["operators"] == {"radial 2 cubic": 40}


def test_round_only_chosen_embedding_rows():
    from support.synthetic_polar import make_synthetic_polar_program

    p = make_synthetic_polar_program()
    op = next(op for op in p.ops if op.output == "h0")
    key = op.params["table"]
    table = p.tensors[key]
    table[:] = np.pi  # ensure that each row changes on a cast
    h, o = (list(p.meta["atomic_numbers"]).index(z) for z in (1, 8))
    for elements, rows in (("H", [h]), ("O", [o]), ("HO", [h, o])):
        probe, info = check._round_embedding(p, elements)
        expected = table.copy()
        expected[rows] = np.float32(np.pi)
        np.testing.assert_array_equal(probe.tensors[key], expected)
        np.testing.assert_array_equal(p.tensors[key], np.pi)
        assert all(probe.tensors[name] is value for name, value in p.tensors.items() if name != key)
        assert info["rows"] == rows and info["peak_cast_shift"] == abs(float(np.float32(np.pi)) - np.pi)
    for device, precision, radial in (("cuda", "fp64", "exact"), ("cpu", "fp32", "exact"), ("cpu", "fp64", "spline")):
        with pytest.raises(ValueError, match="--round-embedding requires"):
            check.run(p, device, radial, precision, round_embedding="H")
    with pytest.raises(ValueError, match="H, O or HO"):
        check._round_embedding(p, "C")
    with pytest.raises(ValueError, match="nonfinite"):
        table[h] = np.nan
        check._round_embedding(p, "H")
    p.tensors[key] = table.astype(np.float32)
    with pytest.raises(ValueError, match="fp64 embedding"):
        check._round_embedding(p, "H")
    other = next(x for x in p.ops if x.op == "embed" and x.output != "h0")
    other.params["table"] = key
    with pytest.raises(ValueError, match="separate"):
        check._round_embedding(p, "O")
    del op.params["table"]
    with pytest.raises(ValueError, match="single h0"):
        check._round_embedding(p, "O")


def test_cast_control_uses_unmodified_reference(tmp_path, capsys, monkeypatch):
    from support.synthetic_polar import make_synthetic_polar_program
    from turbomace import Program, load
    from turbomace.reference.executor import compute_atoms

    p = make_synthetic_polar_program()
    key = next(op for op in p.ops if op.output == "h0").params["table"]
    # Synthetic weights may already be fp32-representable. Force a nonzero change.
    p.tensors[key] += 1.23456789123e-8
    path, report = tmp_path / "input.tmace", tmp_path / "result.json"
    p.save(str(path))
    original = path.read_bytes()
    name, atoms = next(check.compressed_cells())
    monkeypatch.setattr(check, "compressed_cells", lambda: [(name, atoms)])
    status = check.main(["--model", str(path), "--precision", "fp64", "--round-embedding", "O",
                         "--output", str(report)])
    assert path.read_bytes() == original
    data = json.loads(report.read_text())
    assert status == int(not data["passed"]) and data["radial_check"]["passed"]
    assert data["embedding_cast"]["peak_cast_shift"] > 0
    assert data["embedding_cast"]["elements"] == "O"
    assert "rounded h0 rows for O" in capsys.readouterr().out
    copy = Program.load(str(path))
    o = list(copy.meta["atomic_numbers"]).index(8)
    copy.tensors[key][o] = copy.tensors[key][o].astype(np.float32)
    got = load(copy, device="cpu", precision="fp64", radial="exact").compute([atoms])
    assert data["frames"][name] == check.compare(got, compute_atoms(p, [atoms]), len(atoms))
    assert data["frames"][name]["energy_per_atom"]["absolute_error"] > 1e-12


@pytest.mark.parametrize("local", [False, True])
def test_split_stress_closes_on_the_unsplit_reference(tmp_path, monkeypatch, local):
    from support.synthetic_polar import make_synthetic_polar_program
    from turbomace.reference.executor import compute_atoms

    p = make_synthetic_polar_program(local_energy=local)
    source = tmp_path / "input.tmace"
    output = tmp_path / "stress.json"
    p.save(str(source))
    label, atoms = next(check.compressed_cells())
    monkeypatch.setattr(check, "compressed_cells", lambda: [(label, atoms)])
    expected = compute_atoms(p, [atoms])["stress"][0]
    status = check.main(["--model", str(source), "--output", str(output), "--split-stress"])
    doc = json.loads(output.read_text())
    row = doc["frames"][label]
    assert status == int(not doc["passed"])
    original = check.run(p, "cpu", "exact")
    assert row["stress"] == original["frames"][label]["stress"]
    split = doc["split_stress"]
    assert split["passed"] and split["frames"][label]["passed"]
    data = split["frames"][label]
    names = {"short_range", "electrostatic"} | ({"local_electron"} if local else set())
    assert set(data["fp32"]) == set(data["fp64"]) == names
    np.testing.assert_allclose(sum(np.asarray(x) for x in data["fp64"].values()), expected, rtol=0, atol=1e-10)
    np.testing.assert_allclose(data["reference"], expected, rtol=0, atol=1e-12)
    residual = sum(np.asarray(x) for x in data["fp32"].values()) - data["total"]
    assert data["fp32_residual"] == pytest.approx(np.abs(residual).max() / row["stress"]["scale"])
    assert np.abs(data["fp64"]["electrostatic"]).max() > 0
    assert "split_stress" not in original


def test_split_stress_rejects_malformed_partitions_and_other_modes():
    from support.synthetic_polar import make_synthetic_polar_program

    p = make_synthetic_polar_program()
    for device, precision, radial in [("cuda", "fp32", "exact"), ("cpu", "fp64", "exact"),
                                       ("cpu", "fp32", "spline")]:
        with pytest.raises(ValueError, match="--split-stress"):
            check.run(p, device, radial, precision, split_stress=True)
    total = p.ops[-1]
    inputs, attrs = list(total.inputs), dict(total.attrs)
    parts = dict(check._stress_programs(p))
    assert total.inputs == inputs and total.attrs == attrs
    assert all(probe.tensors is p.tensors for probe in parts.values())
    assert parts["short_range"].ops[-1].attrs["n_scaled"] == attrs["n_scaled"]
    assert parts["local_electron"].ops[-1].attrs["n_scaled"] == 0
    for changes in ({"n_scaled": 0}, {"n_scaled": len(inputs)}, {"n_heads": 1}):
        total.attrs = {**attrs, **changes}
        with pytest.raises(ValueError, match="energy"):
            dict(check._stress_programs(p))
    total.attrs = attrs
    total.inputs = inputs[:-1] + [inputs[0]]
    with pytest.raises(ValueError, match="energy"):
        dict(check._stress_programs(p))


def test_split_stress_never_masks_a_missing_term_or_nonfinite_derivative():
    eye = np.eye(3)
    parts = {"short_range": (eye * 17).tolist(), "electrostatic": (-eye * 14).tolist()}
    observed = (eye * 3.25).tolist()
    expected = (eye * 3).tolist()
    info = check._stress_residuals(parts, parts, observed, expected)
    assert info["passed"] and info["fp32_residual"] == pytest.approx(.25 / 3)
    assert info["fp64_residual"] == 0
    # Compare to the full reference scale, even when the terms nearly cancel.
    shifted = {**parts, "short_range": ((17 + 5e-8) * eye).tolist()}
    assert not check._stress_residuals(parts, shifted, observed, expected)["passed"]
    for bad in (None, [(np.nan * eye).tolist()], [[0.] * 3] * 2, (np.inf * np.ones((3, 3))).tolist()):
        broken = {**parts, "short_range": bad}
        for inputs in [(broken, parts, observed, expected), (parts, broken, observed, expected),
                       (parts, parts, bad, expected), (parts, parts, observed, bad)]:
            assert not check._stress_residuals(*inputs)["passed"]
    assert not check._stress_residuals({}, {}, observed, expected)["passed"]
    assert not check._stress_residuals(parts, {"short_range": expected}, observed, expected)["passed"]
