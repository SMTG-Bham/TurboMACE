"""The comparison benchmarks (bench/compare_serial.py, compare_batched.py, compare_md.py, sweep_md.py) run end to end."""

import json

import pytest

pytest.importorskip("mace")
pytest.importorskip("ase")


def test_compare_serial_reports_speedup_and_throughput(tmp_path, capsys):
    from bench import compare_serial

    out = tmp_path / "serial.json"
    payload = compare_serial.main(["--model", "synthetic:small", "--sizes", "8", "--tools",
                                   "mace:cpu,turbomace:cpu,turbomace:cpu:fp16", "--steps", "2", "--warmup", "1",
                                   "--output", str(out)])
    captured = capsys.readouterr()
    assert "skipping turbomace:cpu:fp16" in captured.err  # tool spec errors are reported, not raised
    text = captured.out
    assert "Speedup over serial mace:cpu:fp64" in text and "Throughput (atom-steps/s" in text
    rows = payload["results"]
    assert {r["tool"] for r in rows} == {"mace:cpu:fp64", "turbomace:cpu:fp64"} and {r["atoms"] for r in rows} == {8}
    tm = [r for r in rows if r["tool"] == "turbomace:cpu:fp64"]
    assert all(r["status"] == "ok" and r["atom_steps_per_s"] > 0 and r["speedup_vs_baseline"] > 1 for r in tm)
    assert all(r["max_abs_force"] < 1e-5 for r in tm)  # same weights; spline tables
    assert json.loads(out.read_text())["baseline"] == "mace:cpu:fp64"


def test_batched_comparison_without_its_reference(tmp_path, capsys, monkeypatch):
    from bench import compare_batched

    run = compare_batched.make_runner

    def fail_baseline(spec, *args, **kwargs):
        if spec["tool"] == "mace-serial":
            raise RuntimeError("baseline unavailable")
        return run(spec, *args, **kwargs)

    monkeypatch.setattr(compare_batched, "make_runner", fail_baseline)
    out = tmp_path / "batched.json"
    compare_batched.main(["--model", "synthetic:small", "--tools", "mace-serial,turbomace-batch",
                          "--baseline", "mace-serial", "--sizes", "8", "--batches", "1", "--steps", "1",
                          "--warmup", "0", "--device", "cpu", "--output", str(out)])
    failed, measured = json.loads(out.read_text())["results"]
    assert "failed" in failed["status"]
    assert measured["status"] == "ok" and measured["atom_steps_per_s"] > 0
    assert measured["agreement_reference"] is None
    assert {"max_abs_force", "max_abs_energy_per_atom", "max_abs_stress", "speedup_vs_baseline"}.isdisjoint(measured)
    assert "unavailable" in capsys.readouterr().out.split("Agreement with mace-serial@cpu")[1]


def test_batched_comparison_uses_this_runs_checkpoint(monkeypatch):
    from bench import compare_batched, compare_common

    model = compare_common.load_mace_model("synthetic:small")
    monkeypatch.setattr(compare_common, "load_mace_model", lambda _: model)
    args = ["--model", "synthetic:small", "--tools", "mace-serial,turbomace-batch", "--baseline", "mace-serial",
            "--sizes", "8", "--batches", "2", "--steps", "1", "--warmup", "0", "--device", "cpu"]
    for offset in (0., 3.):
        model.atomic_energies_fn.atomic_energies.add_(offset)
        _, candidate = compare_batched.main(args)["results"]
        assert candidate["status"] == "ok" and candidate["agreement_reference"] == "mace-serial@cpu"
        assert candidate["max_abs_energy_per_atom"] < 1e-6 and candidate["max_abs_stress"] < 1e-7


def test_compare_batched_sweeps_cell_and_batch_sizes(tmp_path, capsys):
    pytest.importorskip("torch_sim")
    from bench import compare_batched

    out = tmp_path / "batched.json"
    payload = compare_batched.main([
        "--model", "synthetic:small", "--sizes", "8", "--batches", "1,3", "--device", "cpu", "--steps", "1",
        "--warmup", "1", "--tools", "mace-torchsim,turbomace-torchsim,turbomace-batch,turbomace-serial",
        "--output", str(out)])
    text = capsys.readouterr().out
    assert "Speedup over mace-torchsim@cpu" in text and "Throughput" in text
    rows = payload["results"]
    assert {(r["atoms"], r["batch"]) for r in rows} == {(8, 1), (8, 3)}
    for r in rows:
        assert r["status"] == "ok", r
        assert r["atoms_per_call"] == r["atoms"] * r["batch"]
        assert r["max_abs_force"] < 1e-5 and r["max_abs_stress"] < 1e-7
    assert json.loads(out.read_text())["baseline"] == "mace-torchsim@cpu"


def test_compare_md_reports_speed_and_accuracy(tmp_path, capsys):
    from bench import compare_md

    out = tmp_path / "md.json"
    compare_md.main(["--model", "synthetic:small", "--count", "2", "--slow-count", "1", "--steps", "20",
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
    sweep_md.main(["--model", "synthetic:small", "--sizes", "8", "--total-atoms", "128", "--steps", "10",
                   "--device", "cpu", "--tools", "turbomace,turbomace-ase", "--slow-count", "1",
                   "--log-interval", "1,10", "--serial", "--output", str(out)])
    rows = json.loads(out.read_text())["rows"]
    ours = [r for r in rows if r["tool"] == "turbomace"]
    assert {(r["atoms"], r["batching"], r["log_interval"]) for r in ours} == {
        (8, "batched", 1), (8, "batched", 10), (8, "serial", 1)}
    assert all(r["failed"] == 0 and r["atom_steps_per_s"] > 0 for r in ours)
    assert sum(r["best"] for r in rows) == 1 and {r["tool"] for r in rows} == {"turbomace", "turbomace-ase"}


def test_published_benchmark_tables_match_the_archived_results():
    """README and docs tables are generated from tests/fixtures/benchmarks by bench/report.py, never edited by hand."""
    from bench import report

    assert report.main(["--check"]) == 0


def test_driver_benchmarks_use_requested_file_head_and_elements(tmp_path):
    from bench.compare_relax import build_parser, model_factory
    from bench.sweep_relax import structures_of
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    model = make_model(zs=(1, 6), heads=["a", "b"], hidden="4x0e", num_interactions=1, correlation=2)
    path = str(tmp_path / "multi.tmace")
    export_model(model).save(path)
    make, elements = model_factory(build_parser().parse_args(["--model", path, "--head", "b"]))
    assert make().available_heads == ["b"]
    assert elements == [1, 6]
    atoms, = structures_of(8, 1, 0, elements)
    assert set(atoms.numbers) == {1, 6}
