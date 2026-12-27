"""Benchmark helper reuse must preserve sampling, subprocess and result protocols."""

import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from bench.plan import common
from bench.plan.records import latest, read_jsonl, row_files


def test_ase_runner_keeps_measurement_outputs_separate_from_fidelity():
    calls = []
    calc = SimpleNamespace(reset=lambda: calls.append("reset"))
    atoms = SimpleNamespace(get_potential_energy=lambda: calls.append("energy") or 2.0,
                            get_forces=lambda: calls.append("forces") or [[1.0, 2.0, 3.0]],
                            get_stress=lambda: calls.append("stress") or [1, 2, 3, 4, 5, 6])
    call, mode, result = common.ase_runner(atoms, calc, False, False)
    call()
    assert calls == ["reset", "energy"] and atoms.calc is calc and mode == "wall"
    energy, forces, stress = result()
    assert calls[2:] == ["reset", "energy", "forces", "stress"]
    assert energy == 2.0
    np.testing.assert_array_equal(forces, [[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(stress, [[1, 6, 5], [6, 2, 4], [5, 4, 3]])


def test_cuda_sampling_preserves_each_warmup_and_sample_policy(monkeypatch):
    events = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            events.append("record")

        def synchronize(self):
            events.append("event-sync")

        def elapsed_time(self, other):
            return 2.0

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        Event=Event, synchronize=lambda: events.append("device-sync"))))
    monkeypatch.setattr(common, "n_samples", lambda _: 2)
    call = lambda: events.append("call")
    assert common.time_cuda(call) == [2.0, 2.0]
    assert events[:6] == ["call", "call", "call", "device-sync", "call", "device-sync"]
    assert events[6:] == ["record", "call", "record", "event-sync"] * 2


def test_worker_captures_exit_status_and_environment():
    code, out, err = common.run_worker_process(
        [sys.executable, "-c", "import os,sys; print(os.environ['TM_GRAPH']); print('diagnostic',file=sys.stderr); sys.exit(2)"],
        5, dict(os.environ, TM_GRAPH="0"))
    assert (code, out, err) == (2, "0\n", "diagnostic\n")


@pytest.mark.skipif(os.name != "posix", reason="benchmark workers use POSIX process groups")
def test_worker_timeout_drains_descendants():
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        common.run_worker_process([sys.executable, "-c", "import subprocess,sys,time; "
            "subprocess.Popen([sys.executable,'-c','import time; time.sleep(5)']); time.sleep(5)"], 0.1)
    assert time.monotonic() - start < 3


@pytest.mark.skipif(os.name != "posix", reason="benchmark workers use POSIX process groups")
@pytest.mark.parametrize("already_exited", [False, True])
def test_worker_timeout_reaps_without_waiting_for_pipe_eof(monkeypatch, already_exited):
    """A detached writer can keep either pipe open beyond the lifetime of the group."""
    command = [sys.executable, "-c", "pass" if already_exited else "import time; time.sleep(5)"]
    expired = subprocess.TimeoutExpired(command, 1, output=b"partial")
    workers = []

    def timed_out(proc, timeout=None):
        if timeout is None:
            pytest.fail("an inherited pipe need never reach EOF")
        workers.append(proc)
        if already_exited:
            proc.wait()
        raise expired

    def gone(pid, sig):
        assert pid == workers[0].pid
        raise ProcessLookupError

    monkeypatch.setattr(subprocess.Popen, "communicate", timed_out)
    if already_exited:
        monkeypatch.setattr(os, "killpg", gone)
    with pytest.raises(subprocess.TimeoutExpired) as error:
        common.run_worker_process(command, 1)
    assert error.value is expired
    worker, = workers
    assert worker.returncode == (0 if already_exited else -signal.SIGKILL)
    assert worker.stdout.closed and worker.stderr.closed


def test_driver_keeps_the_last_record(monkeypatch):
    rows = [{"status": "ok", "kernel": "first"}, {"status": "ok", "kernel": "second"}]
    output = "noise\n" + "\n".join("RESULT " + json.dumps(row) for row in rows)
    monkeypatch.setattr(common, "run_worker_process", lambda *args: (0, output, ""))
    assert common.run_case({"package": "tm"}) == rows[-1]


def test_cluster_fetch_skips_existing_and_fails_without_a_partial_file(tmp_path):
    """A checkpoint that exists is not fetched again. A failed fetch fails the call (the cluster jobs stop at it, see
    tests/bench/test_cluster_comparison_jobs.py) and publishes no file."""
    helper = Path(__file__).resolve().parents[2] / "scripts/cluster/fetch_model.sh"
    existing = tmp_path / "existing.model"
    existing.touch()
    # A shell function avoids any model import or network request.
    script = 'source "$1"; python() { echo called >&2; return 1; }; fetch medium "$2"'
    result = subprocess.run(["bash", "-c", script, "bash", str(helper), str(existing)], capture_output=True, text=True)
    assert result.returncode == 0 and result.stdout == result.stderr == ""
    result = subprocess.run(["bash", "-c", script, "bash", str(helper), str(tmp_path / "missing.model")],
                            capture_output=True, text=True)
    assert result.returncode != 0 and result.stdout == "" and result.stderr == "called\n"
    assert not (tmp_path / "missing.model").exists()


# ----------------------------------------------------------------------------------------------------
# Append order, strict parsing and rerun selection are reporting contracts.
# (was test_plan_records.py)

def test_row_files_and_records_preserve_filename_then_append_order(tmp_path):
    (tmp_path / "P1-z.jsonl").write_text('{"v": 3}\n')
    (tmp_path / "P1-a.jsonl").write_text('{"v": 1}\n\n{"v": 2}\n')
    (tmp_path / "P2-a.jsonl").write_text('{"v": 4}\n')
    files = row_files(tmp_path, "P1")
    assert [p.name for p in files] == ["P1-a.jsonl", "P1-z.jsonl"]
    assert [r["v"] for path in files for r in read_jsonl(path)] == [1, 2, 3]
    assert row_files(tmp_path, "missing") == []


def test_json_errors_and_explicit_blank_policy_are_retained(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"v": 1}\n\n')
    with pytest.raises(json.JSONDecodeError):
        list(read_jsonl(path, skip_blank=False))
    path.write_text('{"v": 1}\nmalformed\n')
    with pytest.raises(json.JSONDecodeError):
        list(read_jsonl(path))
    with pytest.raises(FileNotFoundError):
        list(read_jsonl(tmp_path / "missing.jsonl"))


def test_latest_keeps_last_value_and_first_key_position():
    records = [{"key": "b", "value": 1}, {"key": "a", "value": 2}, {"key": "b", "value": 3}]
    assert latest(records, lambda row: row["key"]) == [records[2], records[1]]
