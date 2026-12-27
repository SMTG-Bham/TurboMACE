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
    model = SimpleNamespace(device="cuda:0", engine=SimpleNamespace(memory_report=lambda: memory),
                            notices=[], spline_error=0.0, spline_tol=1e-7)
    assert not check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "exact")["passed"]
    del memory["radial 3 exact"]
    assert check._radial_path(model, "spline")["passed"]
    memory.clear()
    assert not check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "exact")["passed"]

    model.device, model.radial = "hpu", "spline"
    assert check._radial_path(model, "spline")["passed"]
    assert not check._radial_path(model, "exact")["passed"]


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
