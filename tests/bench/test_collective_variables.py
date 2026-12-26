"""Check cost accounting for a resident force call and the Steinhardt CV."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from support.devices import requires_cuda

from bench import collective_variables as bench


@pytest.fixture(scope="module")
def copper(tmp_path_factory):
    from support.helpers import make_model
    from turbomace.export.mace_export import export_model

    path = tmp_path_factory.mktemp("cv") / "Cu.tmace"
    export_model(make_model(zs=(29,), seed=963)).save(str(path))
    return str(path)


def test_steinhardt_report(copper, tmp_path, monkeypatch):
    output = tmp_path / "measurements.json"
    # Run one real spawned process, then exercise the other cases in this process.
    isolate = bench._isolated_case
    runs = []

    def launch(*params):
        run = isolate if not runs else bench._steinhardt_case
        runs.append(params[1:])
        return run(*params)

    monkeypatch.setattr(bench, "_isolated_case", launch)
    bench.main(["--model", copper, "--device", "cpu", "--steinhardt", "32",
                "--warmup", "1", "--samples", "2", "--output", str(output)])
    report = json.loads(output.read_text())
    assert report["warmup"] == 1 and report["samples"] == 2
    assert len(report["model_sha256"]) == 64
    assert len(runs) == len(report["results"]) == 4
    q6 = {}
    for row in report["results"]:
        assert row["atoms"] == 32 and row["possible_directed_pairs"] == 32 * 31
        assert row["replay"] is row["gpu"] is row["model"]["engine_device_bytes"] is None
        assert 0. < row["q6"] < 1.
        q6[row["mode"], row["dtype"]] = row["q6"]
        for section in (row["eager"], row["model"]):
            assert len(section["samples_ms"]) == 2
            assert section["median_ms"] == np.median(section["samples_ms"]) > 0.
            assert section["process_peak_rss_bytes"] is None or section["process_peak_rss_bytes"] > 0
    for mode in ("local", "global"):
        assert q6[mode, "float32"] == pytest.approx(q6[mode, "float64"], abs=1.e-6)


def test_warmups_excluded(monkeypatch):
    args = SimpleNamespace(device="cpu", warmup=3, samples=2)
    times = iter([0., .001, .003, .006])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(times))
    calls = []
    assert bench._measure(lambda: calls.append(True), args) == {"median_ms": 2., "samples_ms": [1., 3.]}
    assert len(calls) == 5


@pytest.mark.parametrize("invalid", [["--samples", "0"], ["--warmup", "-1"], ["--steinhardt", "33"],
                                     ["--output", "unused"]])
def test_invalid_controls(invalid):
    with pytest.raises(SystemExit):
        bench.main(["--device", "cpu", "--model", "unused", *invalid])


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("mode", ["local", "global"])
def test_cuda_peaks_and_replay(copper, mode):
    args = SimpleNamespace(device="cuda", model=copper, warmup=3, samples=2)
    row = bench._steinhardt_case(args, 32, torch.float64, mode)
    assert row["model"]["engine_device_bytes"] > 0
    assert row["replay"]["median_ms"] > 0
    for name in ("model", "eager", "replay"):
        data = row[name]
        assert data["torch_peak_bytes"] == data["torch_base_bytes"] + data["torch_extra_peak_bytes"]
        assert data["torch_reserved_peak_bytes"] >= data["torch_peak_bytes"] > 0
