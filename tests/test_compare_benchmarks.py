"""The comparison benchmarks (bench/compare_serial.py, bench/compare_batched.py) run end to end."""

import json

import pytest

pytest.importorskip("mace")
pytest.importorskip("ase")


def test_compare_serial_reports_speedup_and_throughput(tmp_path, capsys):
    from bench import compare_serial

    out = tmp_path / "serial.json"
    payload = compare_serial.main(["--model", "synthetic:small", "--sizes", "8,64", "--tools", "mace:cpu,turbomace:cpu",
                                   "--steps", "2", "--warmup", "1", "--output", str(out)])
    text = capsys.readouterr().out
    assert "Speedup over serial mace:cpu:fp64" in text and "Throughput (atom-steps/s" in text
    rows = payload["results"]
    assert {r["atoms"] for r in rows} == {8, 64}
    tm = [r for r in rows if r["tool"] == "turbomace:cpu:fp64"]
    assert all(r["status"] == "ok" and r["atom_steps_per_s"] > 0 and r["speedup_vs_baseline"] > 1 for r in tm)
    assert all(r["max_abs_force"] < 1e-5 for r in tm)  # same weights; spline tables
    assert json.loads(out.read_text())["baseline"] == "mace:cpu:fp64"


def test_compare_serial_metric_selects_one_table(capsys):
    from bench import compare_serial

    compare_serial.main(["--model", "synthetic:small", "--sizes", "8", "--tools", "mace:cpu,turbomace:cpu",
                         "--steps", "1", "--warmup", "1", "--metric", "atom-steps"])
    text = capsys.readouterr().out
    assert "Throughput" in text and "Speedup over" not in text


def test_compare_serial_tool_spec_errors_are_reported_not_raised(capsys):
    from bench import compare_serial

    payload = compare_serial.main(["--model", "synthetic:small", "--sizes", "8", "--tools",
                                   "mace:cpu,turbomace:cpu:fp16", "--steps", "1", "--warmup", "1"])
    assert "skipping turbomace:cpu:fp16" in capsys.readouterr().err
    assert [r["tool"] for r in payload["results"]] == ["mace:cpu:fp64"]


def test_compare_batched_sweeps_cell_and_batch_sizes(tmp_path, capsys):
    pytest.importorskip("torch_sim")
    from bench import compare_batched

    out = tmp_path / "batched.json"
    payload = compare_batched.main([
        "--model", "synthetic:small", "--sizes", "8,64", "--batches", "1,3", "--device", "cpu", "--steps", "1",
        "--warmup", "1", "--tools", "mace-torchsim,turbomace-torchsim,turbomace-batch,turbomace-serial",
        "--output", str(out)])
    text = capsys.readouterr().out
    assert "Speedup over mace-torchsim@cpu" in text and "Throughput" in text
    rows = payload["results"]
    assert {(r["atoms"], r["batch"]) for r in rows} == {(8, 1), (8, 3), (64, 1), (64, 3)}
    for r in rows:
        assert r["status"] == "ok", r
        assert r["atoms_per_call"] == r["atoms"] * r["batch"]
        assert r["max_abs_force"] < 1e-5  # every tool agrees with batched mace-torch
    assert json.loads(out.read_text())["baseline"] == "mace-torchsim@cpu"
