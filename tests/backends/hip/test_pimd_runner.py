"""Check the resident qualification report and detect sampler regressions on a CPU."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from support.hip_drivers import CHECKPOINT

from turbomace import load


@pytest.fixture
def runner(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "scripts/hip/qualify_pimd.py"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("qualify_pimd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("TM_HIP_PIMD", "0")
    return module


@pytest.mark.parametrize("resident", [False, True])
def test_cpu_report(runner, tmp_path, resident):
    directory = tmp_path / "out"
    args = ["--model", str(CHECKPOINT), "--device", "cpu", "--output", str(directory), "--repeats", "1"]
    assert runner.main(args + (["--resident"] if resident else [])) == 0
    report = json.loads((directory / "qualification.json").read_text())
    assert report["status"] == "passed" and not report["native_hip_pimd_qualified"]
    assert report["modes"] == [] and ("cpu_sampler" in report) == resident
    if resident:
        result = report["cpu_sampler"]
        assert result["microbatches"]["force_batches"] == 8
        assert result["timed_max_absolute_errors"] == [result["max_absolute_errors"]["full"]]
        assert set(result["max_absolute_errors"]) == {"full", "microbatches", "checkpoint"}
        assert result["bead_atom_steps_per_second"] == pytest.approx(112 / result["wall_seconds"][0])
        assert result["memory"]["process_peak_rss_bytes"] > 0


def test_sampler_rejects_reordered_walkers_and_nonfinite_momenta(runner):
    from copy import deepcopy

    *_, results = runner.reference_frames(load(CHECKPOINT, radial="exact"))
    with pytest.raises(AssertionError, match="identity"):
        runner.check_sampler(results[::-1], results, "fp64")
    actual = deepcopy(results)
    actual[0].bead_momenta[1, 0, 0] = np.nan
    with pytest.raises(AssertionError, match="nonfinite"):
        runner.check_sampler(actual, results, "fp64")



@pytest.mark.parametrize("change", ["empty", "duplicate", "step", "trajectory", "bead_order", "centroid", "bad_log"])
def test_reference_rejects_matching_but_incomplete_checkpoints(runner, monkeypatch, change):
    from dataclasses import replace

    import turbomace.pimd as sampler

    cpu = load(CHECKPOINT, radial="exact")
    real = sampler.pimd

    def run(*args, **kwargs):
        returned = real(*args, **kwargs)
        if kwargs["steps"] == 2:
            return returned
        results = returned[0] if kwargs.get("return_stats") else returned
        r = results[0]
        if change == "empty":
            results.clear()
        elif change == "duplicate":
            results[0] = replace(r, structure_id=23)
        elif change == "step":
            results[0] = replace(r, steps=3)
        elif change == "trajectory":
            results[0] = replace(r, trajectory=r.trajectory[:, :1])
        elif change == "bead_order":
            results[0] = replace(r, trajectory=r.trajectory[:, ::-1])
        elif change == "centroid":
            results[0] = replace(r, centroid_momenta=np.full_like(r.centroid_momenta, np.inf))
        else:
            log = r.log.copy()
            log["potential"][1] = np.inf
            results[0] = replace(r, log=log)
        return returned

    monkeypatch.setattr(sampler, "pimd", run)
    with pytest.raises((AssertionError, RuntimeError), match="(identity|complete|shape|bead|finite|walkers)"):
        runner.reference_frames(cpu)


@pytest.mark.parametrize("name", ["rgyr", "centroid_momenta", "energy"])
def test_sampler_checks_final_energy_and_frame_observables(runner, name):
    from dataclasses import replace

    *_, results = runner.reference_frames(load(CHECKPOINT, radial="exact"))
    actual = results.copy()
    actual[0] = replace(actual[0], **{name: getattr(actual[0], name) + .1})
    with pytest.raises(AssertionError):
        runner.check_sampler(actual, results, "fp64")


def test_timed_sampler_repeat_must_match_cpu_even_if_close_to_warmup(runner, monkeypatch):
    from dataclasses import replace

    import turbomace.pimd as sampler

    cpu = load(CHECKPOINT, radial="exact")
    *_, settings, structures, reference = runner.reference_frames(cpu)
    real = sampler.pimd
    shifts = iter([.75e-8, 1.5e-8])

    def run(*args, **kwargs):
        results, stats = real(*args, **kwargs)
        if "checkpoint_dir" not in kwargs and "max_atoms" not in kwargs:
            momenta = results[0].bead_momenta.copy()
            momenta[0, 0, 0] += next(shifts)
            results[0] = replace(results[0], bead_momenta=momenta)
        return results, stats

    monkeypatch.setattr(sampler, "pimd", run)
    with pytest.raises(AssertionError, match="final_momenta_ase"):
        runner.resident_mode(cpu, structures, reference, settings, "fp64", repeats=1)


@pytest.mark.parametrize("over_limit", [False, True])
def test_cpu_precision_controls_keep_both_orders_and_failures(runner, tmp_path, monkeypatch, over_limit):
    import turbomace

    directory = tmp_path / "control"
    load_model = turbomace.load

    def candidate(*args, **kwargs):
        model = load_model(*args, **kwargs)
        if over_limit and model.precision == "fp32":
            compute = model.compute

            def biased(atoms, **options):
                values = compute(atoms, **options)
                values["energy"][0] += 1.e-3
                return values

            monkeypatch.setattr(model, "compute", biased)
        return model

    monkeypatch.setattr(turbomace, "load", candidate)
    args = ["--model", str(CHECKPOINT), "--device", "cpu", "--output", str(directory), "--repeats", "1",
            "--resident", "--check-precisions"]
    assert runner.main(args) == int(over_limit)
    report = json.loads((directory / "qualification.json").read_text())
    assert report["status"] == ("failed" if over_limit else "passed")
    assert report["modes"] == [] and not report["native_hip_pimd_qualified"]
    assert report["environment"]["device"] == "cpu"
    assert len(report["frames"]) == 24
    assert {f["structure_id"] for f in report["frames"]} == {11, 23}
    first, second = report["cpu_controls"]
    assert [first["precision"], second["precision"]] == ["fp64", "fp32"]
    assert first["status"] == "passed"
    assert second["status"] == report["status"]
    for mode in (first, second):
        assert mode["device"] == "cpu"
        for name, start in (("full_batch", (0, 0, 11)), ("reversed_chunked", (4, 3, 23))):
            rows = mode[name]
            assert len(rows) == 66
            r = rows[0]
            assert (r["step"], r["bead"], r["structure_id"]) == start
            assert r["name"] == "energy_eV_per_atom"
            for row in rows:
                assert abs(row["actual"] - row["expected"]) == row["absolute"]
                assert row["passed"] == (row["absolute"] <= row["limit"])
            assert r["passed"] == (mode is first or not over_limit)
        assert ("resident" in mode) == (mode is first or not over_limit)


def test_cpu_results_for_a_replaced_file_cannot_pass(runner, tmp_path, monkeypatch):
    path = tmp_path / "model.tmace"
    path.write_bytes(CHECKPOINT.read_bytes())
    original = runner.reference_frames

    def replace_model(cpu):
        path.write_bytes(b"replacement")
        return original(cpu)

    monkeypatch.setattr(runner, "reference_frames", replace_model)
    directory = tmp_path / "cpu"
    assert runner.main(["--model", str(path), "--device", "cpu", "--output", str(directory)]) == 1
    result = json.loads((directory / "qualification.json").read_text())
    assert result["status"] == "failed" and "model file changed" in result["error"]


def test_exported_program_preflight_needs_no_training_package(runner, tmp_path, monkeypatch):
    def preflight(device, *, needs_mace):
        assert device == "hip:2" and not needs_mace
        raise RuntimeError("test stopped after preflight")

    monkeypatch.setattr(runner.qualification, "preflight", preflight)
    directory = tmp_path / "hip"
    command = ["--model", str(CHECKPOINT), "--device", "hip:2", "--output", str(directory)]
    with pytest.raises(SystemExit):
        runner.main(command + ["--check-precisions"])
    assert not directory.exists()
    assert runner.main(command) == 1
    report = json.loads((directory / "qualification.json").read_text())
    assert report["status"] == "failed" and "test stopped after preflight" in report["error"]


@pytest.mark.parametrize("wrong_device", [False, True])
def test_frozen_report_routing_with_cpu_engines(runner, monkeypatch, tmp_path, wrong_device):
    """Check bookkeeping on a substitute. The native HIP engine still requires hardware."""
    from types import SimpleNamespace

    import turbomace
    from turbomace import _isa

    calls = []
    backend = SimpleNamespace(HipEngine=_isa.cpu.Engine, HipEngineF32=_isa.cpu.EngineF32,
                              check_device=calls.append, reset_peak_memory_stats=calls.append,
                              memory_stats=lambda index: {"index": index})

    def substitute(*args, device, **kwargs):
        model = load(*args, device="cpu", **kwargs)
        if device == "cpu":
            return model
        return SimpleNamespace(device="hip:0" if wrong_device else device, precision=model.precision,
                               radial=model.radial, engine=model.engine, is_hip=True, compute=model.compute)

    monkeypatch.setattr(turbomace, "load", substitute)
    monkeypatch.setattr(runner.qualification, "preflight", lambda *args, **kw: (backend, 2))
    monkeypatch.setattr(runner.qualification, "provenance", lambda hip, index: {"test_substitute": True})
    directory = tmp_path / "substitute"
    args = ["--model", str(CHECKPOINT), "--device", "hip:2", "--output", str(directory), "--repeats", "1"]
    assert runner.main(args) == int(wrong_device)
    report = json.loads((directory / "qualification.json").read_text())
    assert calls == [2, 2, 2]
    assert "cpu_controls" not in report and report["test_substitute"]
    assert len(report["modes"]) == 2 and not report["native_hip_pimd_qualified"]
    for mode in report["modes"]:
        if wrong_device:
            assert mode["status"] == "failed" and "wrong device" in mode["error"]
        else:
            assert mode["status"] == "passed" and mode["native_device_memory"] == {"index": 2}
            assert len(mode["full_batch"]) == 66 and len(mode["reversed_chunked"]) == 66


def test_cpu_split_exercises_one_public_call_per_bead(runner, monkeypatch):
    cpu = load(CHECKPOINT, radial="exact")
    frames, single, observables, settings, *_ = runner.reference_frames(cpu)
    calls = []
    original = cpu.compute

    def compute(atoms, **kwargs):
        calls.append(tuple(len(a) for a in atoms))
        return original(atoms, **kwargs)

    monkeypatch.setattr(cpu, "compute", compute)
    runner.qualify_mode(cpu, frames, single, observables, settings, "fp64", repeats=1)
    full = tuple(map(len, frames.values()))
    assert calls == [full, *((n,) for n in reversed(full)), full]
