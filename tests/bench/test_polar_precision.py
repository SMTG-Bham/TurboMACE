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
    from turbomace import Program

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
