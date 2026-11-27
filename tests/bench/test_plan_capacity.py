"""Capacity results distinguish exhausted memory from an inconclusive calculation."""

import json
import sys
from unittest.mock import Mock

import pytest

from bench.plan import capacity, compete_report
from bench.plan.records import read_jsonl


def run_search(tmp_path, monkeypatch, outcomes, *extra):
    results = iter(outcomes)
    monkeypatch.setattr(capacity, "run_probe", lambda *args: next(results))
    path = tmp_path / "C1-tm.jsonl"
    code = capacity.main(["--package", "tm", "--out", str(path), "--calls", "1", "--start", "2000", *extra])
    return code, list(read_jsonl(path))


OK = {"status": "ok", "outputs": "efs", "call_s": [0.1]}
OOM = {"status": "oom", "reason": "device out of memory"}
INVALID = {"status": "failed", "reason": "non-finite stress at call 1"}


@pytest.mark.parametrize("outcomes,extra,last_ok", [
    ([INVALID], (), None),
    ([OK, INVALID], (), 2000),
    ([INVALID], ("--known-ok", "1500", "--known-bad", "3000"), 1500),
])
def test_numerical_failure_stops_search(tmp_path, monkeypatch, capsys, outcomes, extra, last_ok):
    code, rows = run_search(tmp_path, monkeypatch, outcomes, *extra)
    assert code == 1
    summary = rows[-1]
    assert summary["provenance"]["summary"] and summary["status"] == "failed"
    assert summary["reason"] == INVALID["reason"]
    assert summary["metric"] == {"max_atoms": None, "last_ok_atoms": last_ok}
    assert "MAX_ATOMS" not in capsys.readouterr().out
    monkeypatch.setattr(compete_report, "D", tmp_path)
    compete_report.capacity()
    report = capsys.readouterr().out
    assert "inconclusive" in report
    if last_ok:
        assert f"last pass {last_ok:,}" in report


def test_memory_bounds_refine_until_tolerance(tmp_path, monkeypatch, capsys):
    code, rows = run_search(tmp_path, monkeypatch, [OK, OOM, OK], "--tol", "0.5")
    assert code == 0
    assert [r["atoms"] for r in rows[:-1]] == [2000, 4000, 2828]
    assert rows[-1]["status"] == "ok" and rows[-1]["metric"]["max_atoms"] == 2828
    monkeypatch.setattr(compete_report, "D", tmp_path)
    compete_report.capacity()
    assert "| 2,828 |" in capsys.readouterr().out
    with (tmp_path / "C1-tm.jsonl").open("a") as stream:
        stream.write(json.dumps(rows[0]) + "\n")
    compete_report.capacity()
    assert "no summary" in capsys.readouterr().out


@pytest.mark.parametrize("output", [{"outputs": "ef"}, {"call_s": []}])
def test_incomplete_probe_cannot_count_as_a_pass(tmp_path, monkeypatch, output):
    code, rows = run_search(tmp_path, monkeypatch, [{**OK, **output}])
    assert code == 1 and rows[0]["status"] == "failed"
    assert "expected 1 E+F+S" in rows[0]["reason"]


def test_search_grows_requests_past_rounded_supercell_plateau(tmp_path, monkeypatch):
    code, rows = run_search(tmp_path, monkeypatch, [{**OK, "atoms": n} for n in (2000, 2000, 8000)],
                            "--max-atoms", "8000")
    assert code == 0
    assert [row["metric"]["atoms_requested"] for row in rows[:-1]] == [2000, 4000, 8000]
    assert rows[-1]["metric"]["max_atoms"] == 8000


@pytest.mark.parametrize("seconds", [float("nan"), 0., -0.1])
def test_invalid_call_time_is_inconclusive(tmp_path, monkeypatch, seconds):
    code, rows = run_search(tmp_path, monkeypatch, [{**OK, "call_s": [seconds]}])
    assert code == 1
    assert rows[0]["metric"]["ms_per_call"] is None
    assert "call time" in rows[-1]["reason"]


@pytest.mark.parametrize("extra", [("--growth", "1"), ("--growth", "nan"),
                                  ("--known-ok", "3000", "--known-bad", "2000")])
def test_capacity_rejects_invalid_search_settings(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(capacity, "run_probe", lambda *args: pytest.fail("launched worker"))
    with pytest.raises(SystemExit):
        capacity.main(["--package", "tm", "--out", str(tmp_path / "unused"), *extra])


def test_capacity_requires_evaluations_with_stress(tmp_path, monkeypatch):
    args = ["--package", "mt", "--out", str(tmp_path / "unused")]
    monkeypatch.setattr(capacity, "run_probe", lambda *args: pytest.fail("launched worker"))
    with pytest.raises(SystemExit):
        capacity.main([*args, "--calls", "0"])
    monkeypatch.setenv("PROBE_NOSTRESS", "1")
    with pytest.raises(SystemExit):
        capacity.main(args)


def test_md_capacity_and_jitter_report_separate_workloads(tmp_path, monkeypatch, capsys):
    target = tmp_path / "C1-tm.jsonl"
    run_search(tmp_path, monkeypatch, [OK], "--max-atoms", "2000")
    args = ["--package", "tm", "--out", str(target), "--start", "3000", "--max-atoms", "3000", "--md-steps", "100"]
    result = dict(OK, md_steps=100, md_steps_completed=100, failed_step=None, md_wall_s=10., call_s=[.1]*101)

    def worker(argv, *limits):
        assert "--calls" not in argv and argv[argv.index("--md-steps") + 1] == "100"
        return result

    monkeypatch.setattr(capacity, "run_probe", worker)
    assert capacity.main(args) == 0
    probe, summary = list(read_jsonl(target))[-2:]
    assert probe["metric"]["atom_steps_per_s"] == 30000 and probe["samples"] == 101
    assert summary["metric"]["max_atoms"] == 3000 and summary["provenance"]["md_steps"] == 100
    monkeypatch.setattr(compete_report, "D", tmp_path)
    compete_report.capacity()
    table = capsys.readouterr().out
    assert "jittered calls × 1 | 2,000" in table and "MD steps × 100 | 3,000" in table
    result.update(md_steps_completed=36, failed_step=37)
    assert capacity.main(args) == 1
    summary = list(read_jsonl(target))[-1]
    assert summary["metric"]["max_atoms"] is None and summary["metric"]["failed_step"] == 37
    assert summary["metric"]["md_steps_completed"] == 36


def test_crashed_md_worker_retains_last_completed_step(tmp_path, monkeypatch):
    psutil = Mock(Error=OSError)
    psutil.Process.return_value.memory_info.return_value.rss = 0
    psutil.Process.return_value.children.return_value = []
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setattr(capacity, "ENVS", tmp_path)
    (tmp_path / f"{capacity.ENV['tm']}.sh").write_text("echo 'MD_PROGRESS 42'\nexit 3\n")
    result = capacity.run_probe(["--package", "tm", "--md-steps", "100"], 10, 2)
    assert result["status"] == "failed" and "exit 3" in result["reason"]
    assert result["md_steps_completed"] == 42 and result["failed_step"] == 43


@pytest.mark.parametrize("script,timeout,rss,status,reason", [
    ("sleep 10", 0, 1e6, "failed", "timeout"),
    ("sleep 10", 10, 1e-10, "oom", "host RSS"),
    ("echo 'PROBE_JSON {\"status\": \"ok\"}'; exit 3", 10, 1e6, "failed", "exit 3"),
    ("echo 'PROBE_JSON {'", 10, 1e6, "failed", "PROBE_JSON"),
])
def test_worker_exits_and_monitor_limits(tmp_path, monkeypatch, script, timeout, rss, status, reason):
    # Use a fixed RSS sample so even the host-cap kill is repeatable on small machines.
    psutil = Mock(Error=OSError)
    process = psutil.Process.return_value
    process.memory_info.return_value.rss = 1024
    process.children.return_value = []
    monkeypatch.setitem(sys.modules, "psutil", psutil)
    monkeypatch.setattr(capacity, "ENVS", tmp_path)
    (tmp_path / f"{capacity.ENV['tm']}.sh").write_text(script + "\n")
    result = capacity.run_probe(["--package", "tm"], timeout, rss)
    assert result["status"] == status and reason in result["reason"]
