"""Stress precision check for a supplied MACE-POLAR export."""

import hashlib
import json
from pathlib import Path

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
