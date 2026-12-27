"""Bracket HIP workers with physical-device observations, without an AMD host."""
import json
from types import SimpleNamespace

import pytest

from bench import hip, hip_idle, suite


@pytest.fixture
def counters(tmp_path, monkeypatch):
    from turbomace import _hip_backend

    board = tmp_path / "0000:ca:00.1"
    board.mkdir()
    (board / "vendor").write_text("0x1002\n")
    (board / "gpu_busy_percent").write_text("0\n")
    # A remapped first logical device need not be the first PCI address.
    def lookup(index):
        assert index == 0
        return board.name.upper()

    monkeypatch.setattr(_hip_backend, "load_backend", lambda: SimpleNamespace(pci_bus_id=lookup))
    monkeypatch.setattr(hip_idle, "PCI_DEVICES", tmp_path)
    monkeypatch.setattr(hip_idle, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(hip_idle, "time", SimpleNamespace(sleep=lambda wait: None))
    return board


def test_idle_worker_windows(counters, monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(hip_idle.time, "sleep", lambda seconds: calls.append(seconds))

    def run(case, hip_events):
        calls.append("run")
        return {"status": "success", "events": hip_events}

    monkeypatch.setattr(suite, "_worker", run)
    monkeypatch.setenv(hip_idle.MARKER, "1")
    case, out = tmp_path / "case.json", tmp_path / "result.json"
    case.write_text(json.dumps({"device": "hip:0"}))
    assert suite.main(["_worker", str(case), str(out), "--hip-events", "2"]) == 0
    row = json.loads(out.read_text())
    assert calls == [.25] * 4 + ["run"] + [.25] * 4
    assert row["events"] == 2
    samples = row["hip_idle_samples"]
    assert hip_idle.valid(samples, "hip:0") and hip_idle.valid(samples, "hip")
    assert samples["pci_bus_id"] == counters.name
    assert not hip_idle.valid(samples, "hip:1")
    assert not hip_idle.valid(samples, "cuda:0")
    for bad in ([0], [0, 0, 1, 0], [0, 0, False, 0], None):
        assert not hip_idle.valid(dict(samples, after=bad), "hip:0")


@pytest.mark.parametrize("busy_index", [0, 3, 4, 7])
def test_reject_activity_in_either_window(counters, monkeypatch, busy_index):
    sequence = iter([int(i == busy_index) for i in range(8)])
    monkeypatch.setattr(hip_idle.time, "sleep", lambda _: (counters / "gpu_busy_percent").write_text(str(next(sequence))))
    ran = []
    row = hip_idle.bracket("hip", lambda: {"status": "success", "test": ran.append(1)})
    assert row["status"] == "error" and "GPU busy" in row["error"]
    assert not hip_idle.valid(row["hip_idle_samples"], "hip")
    assert bool(ran) == (busy_index >= 4)
    assert row["hip_idle_samples"]["before" if not ran else "after"][busy_index % 4] == 1


@pytest.mark.parametrize("value", ["101", "-1", "NaN", "0%", "", "0\n0"])
def test_invalid_or_missing_counter(counters, value):
    counter = counters / "gpu_busy_percent"
    counter.write_text(value)
    with pytest.raises(ValueError, match="gpu_busy_percent"):
        hip_idle.bracket("hip", lambda: pytest.fail("invalid evidence"))
    counter.unlink()
    with pytest.raises(FileNotFoundError):
        hip_idle.bracket("hip", lambda: pytest.fail("missing evidence"))


def test_invalid_or_unavailable_mapping(counters, monkeypatch):
    from turbomace import _hip_backend

    def unexpected():
        pytest.fail("benchmark ran")

    with pytest.raises(ValueError, match="HIP device"):
        hip_idle.bracket("cuda:0", unexpected)
    (counters / "vendor").write_text("0x10de")
    with pytest.raises(ValueError, match="AMD"):
        hip_idle.bracket("hip", unexpected)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: SimpleNamespace(pci_bus_id=lambda i: "../card0"))
    with pytest.raises(ValueError, match="PCI address"):
        hip_idle.bracket("hip", unexpected)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: object())
    with pytest.raises(ValueError, match="rebuild"):
        hip_idle.bracket("hip", unexpected)
    monkeypatch.setattr(hip_idle.sys, "platform", "darwin")
    with pytest.raises(ValueError, match="Linux"):
        hip_idle.bracket("hip", unexpected)


def test_unsuccessful_run_stays_unsuccessful(counters):
    row = hip_idle.bracket("hip:0", lambda: {"status": "error", "error": "accuracy"})
    assert row["error"] == "accuracy" and row["status"] == "error"
    assert "after" not in row["hip_idle_samples"]


def test_benchmark_requires_returned_samples(tmp_path, monkeypatch):
    args = ["--require-idle-samples", "--scopes", "resident"]
    with pytest.raises(SystemExit, match="2"):
        hip.main(args + ["--device", "cuda:0", "--list"])

    def worker(case, env, timeout):
        assert env[hip_idle.MARKER] == "1"
        return dict(status="success")

    monkeypatch.setattr(suite, "_source_metadata", lambda: {})
    monkeypatch.setattr(suite, "run_worker", worker)
    out = tmp_path / "report.json"
    assert hip.main(args + ["--precisions", "fp64", "--radials", "exact", "--repeats", "1",
                            "--output", str(out)]) == 1
    row, = json.loads(out.read_text())["results"]
    assert row["status"] == "error" and "idle samples" in row["error"]
