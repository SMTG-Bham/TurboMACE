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
