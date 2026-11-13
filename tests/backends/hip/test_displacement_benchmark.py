"""CPU-only checks of displacement benchmark accounting and numerical gates."""
from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "bench_displacements", Path(__file__).resolve().parents[3] / "scripts/hip/bench_displacements.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


@dataclass
class Stats:
    batches: int = 2
    evaluations: int = 3
    wall: float = .5
    batch_atoms: list = field(default_factory=lambda: [6, 3])
    batch_sizes: list = field(default_factory=lambda: [2, 1])
    cached: int = 0
    failed: int = 0


def test_rates_count_each_submitted_atom_geometry_and_separate_workflow_wall():
    record = bench.sample_record(Stats(), 1.)
    assert record["atom_steps_per_second"] == 18.
    assert record["geometries_per_second"] == 6.
    assert record["workflow_atom_steps_per_second"] == 9.
    summary = bench.summarize([record, bench.sample_record(Stats(wall=1.5), 3.)])
    assert summary["force_calls"] == 4 and summary["geometries"] == 6
    assert summary["atom_steps_per_second"] == 9.
    assert summary["workflow_atom_steps_per_second"] == 4.5


@pytest.mark.parametrize("changes", [dict(cached=1), dict(failed=1), dict(batches=0), dict(evaluations=4),
                                    dict(wall=0), dict(wall=float("nan"))])
def test_cached_failed_or_invalid_measurements_cannot_pass(changes):
    with pytest.raises(RuntimeError):
        bench.sample_record(Stats(**changes), 1.)


def test_cpu_parity_retains_existing_displacement_tolerances():
    reference = dict(energy=np.asarray(0.), matrix=np.zeros((2, 2)), band_squared=np.zeros(2))
    actual = {key: value.copy() for key, value in reference.items()}
    actual["matrix"][0, 0] = 6e-4
    assert not bench.compare_results(actual, reference, "fp32")["passed"]
    actual["matrix"][0, 0] = 1e-7
    comparison = bench.compare_results(actual, reference, "fp64")
    assert comparison["passed"]
    assert comparison["quantities"]["matrix"]["atol"] == 2e-7
    assert comparison["quantities"]["energy"]["atol"] == 1e-9
    assert comparison["quantities"]["band_squared"]["atol"] == 1e-10
    actual["energy"] = np.asarray(float("nan"))
    with pytest.raises(RuntimeError, match="nonfinite"):
        bench.compare_results(actual, reference, "fp64")
    with pytest.raises(RuntimeError, match="identical quantity keys"):
        bench.compare_results(dict(energy=np.asarray(0.)), reference, "fp64")
    with pytest.raises(RuntimeError, match="including energy and matrix"):
        bench.compare_results({}, {}, "fp64")


def test_workflows_use_constrained_water_and_replicated_carbon():
    model = object()
    vibrations, water = bench.workflow("vibrations", model, 8, 128)
    assert vibrations.max_batch == 8 and len(water) == 3
    np.testing.assert_array_equal(water.constraints[0].get_indices(), [0])
    phonons, carbon = bench.workflow("phonons", model, 8, 128)
    assert phonons.supercell == (2, 2, 2) and len(carbon) == 2 and carbon.pbc.all()


def test_worker_exception_writes_failed_report(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(bench.__file__).parent))
    report = tmp_path / "report.json"
    job = tmp_path / "job.json"
    job.write_text(json.dumps(dict(name="missing-device", report=str(report))))

    def unavailable(job, record):
        raise RuntimeError("AMD GPU unavailable")

    monkeypatch.setattr(bench, "run_worker", unavailable)
    assert bench.worker(job) == 1
    outcome = json.loads(report.read_text())
    assert outcome["status"] == "failed" and "AMD GPU unavailable" in outcome["error"]
