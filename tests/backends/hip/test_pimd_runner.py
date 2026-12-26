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
