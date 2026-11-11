"""The comparison benchmarks (bench/compare_serial.py, compare_batched.py, compare_md.py, sweep_md.py) run end to end."""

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


def test_compare_md_reports_speed_and_accuracy(tmp_path, capsys):
    from bench import compare_md

    out = tmp_path / "md.json"
    compare_md.main(["--model", "synthetic:small", "--count", "3", "--slow-count", "2", "--steps", "20",
                     "--timestep", "0.5", "--ensembles", "nve,nvt_langevin", "--tools", "turbomace,ase",
                     "--output", str(out)])
    assert "vs ASE VelocityVerlet" in capsys.readouterr().out
    rows = json.loads(out.read_text())["rows"]
    assert [(r["ensemble"], r["tool"]) for r in rows] == [("nve", "turbomace"), ("nve", "ase"),
                                                          ("nvt_langevin", "turbomace"), ("nvt_langevin", "ase")]
    nve, ase = rows[0], rows[1]
    assert nve["failed"] == 0 and nve["atom_steps_per_s"] > 0 and nve["syncs_per_step"] < 1.2
    assert nve["ase_dpos_100"] < 1e-8 and nve["ase_dE_100"] < 1e-8  # same trajectory as ASE
    assert nve["drift_eV_atom_ps"] is not None and ase["speedup_of_best_turbomace"] > 0
    assert rows[2]["T_mean"] > 0 and "dEpot_sigma" in rows[3] and not any("_epot" in r for r in rows)


def test_sweep_md_runs_sizes_and_variants(tmp_path):
    from bench import sweep_md

    out = tmp_path / "sweep.json"
    sweep_md.main(["--model", "synthetic:small", "--sizes", "8,64", "--total-atoms", "128", "--steps", "10",
                   "--device", "cpu", "--tools", "turbomace,turbomace-ase", "--slow-count", "1",
                   "--log-interval", "1,10", "--serial", "--output", str(out)])
    rows = json.loads(out.read_text())["rows"]
    ours = [r for r in rows if r["tool"] == "turbomace"]
    assert {(r["atoms"], r["batching"], r["log_interval"]) for r in ours} == {
        (8, "batched", 1), (8, "batched", 10), (8, "serial", 1), (64, "batched", 1), (64, "batched", 10),
        (64, "serial", 1)}
    assert all(r["failed"] == 0 and r["atom_steps_per_s"] > 0 for r in ours)
    assert sum(r["best"] for r in rows) == 2 and {r["tool"] for r in rows} == {"turbomace", "turbomace-ase"}


def test_published_benchmark_tables_match_the_archived_results():
    """README and docs tables are generated from bench/baselines by bench/report.py, never edited by hand."""
    from bench import report

    assert report.main(["--check"]) == 0
