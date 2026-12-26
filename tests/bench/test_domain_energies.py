"""bench/domain/check_energies.py: domain-decomposition runs of one structure agree in energy on every GPU
count, and the check fails on a difference a halo error would make."""
import json
from pathlib import Path

import pytest

from bench.domain import check_energies as ce

ROOT = Path(__file__).resolve().parents[2]
SULIS = ROOT / "tests" / "fixtures" / "benchmarks" / "sulis-dd-2026-11" / "records.jsonl"


def _rec(gpus, atoms, energies, tag="s"):
    data = dict(tag=tag, gpus=gpus, atoms=atoms, energy=[[10 * (i + 1), e, 300.0] for i, e in enumerate(energies)])
    return json.dumps(dict(job="1", log="x.log", kind="DD", data=data))


def _write(tmp_path, lines):
    p = tmp_path / "records.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_rounding_level_differences_pass(tmp_path):
    n = 1_000_000
    e = [-7.0e6, -6.9e6]
    p = _write(tmp_path, [_rec(g, n, [x + g * 1e-4 for x in e]) for g in (1, 3, 6, 9)])  # 1e-10 eV/atom per GPU
    assert ce.main([p, "--require", "1,3,6,9"]) == 0


def test_a_boundary_error_fails(tmp_path, capsys):
    n = 1_000_000
    e = [-7.0e6, -6.9e6]
    lines = [_rec(1, n, e), _rec(3, n, e), _rec(6, n, [e[0], e[1] + 0.05])]  # 5e-8 eV/atom at step 20
    assert ce.main([_write(tmp_path, lines)]) == 1
    assert "1,000,000 atoms, 6 GPUs" in capsys.readouterr().out


def test_missing_gpu_count_fails_require(tmp_path):
    n = 1_000_000
    p = _write(tmp_path, [_rec(g, n, [-7.0e6]) for g in (1, 3, 9)])
    assert ce.main([p]) == 0
    assert ce.main([p, "--require", "1,3,6,9"]) == 1


def test_job_logs_are_read(tmp_path):
    log = tmp_path / "tm_scale-123456.log"
    d = dict(tag="s345k-r1", gpus=1, atoms=344605, energy=[[10, -2744914.962303, 300.0]])
    # job scripts cut the line before its "imbalance" field, so it may lack the closing brace
    log.write_text("=== case\nDD " + json.dumps(d)[:-1] + "\nDD " + json.dumps(dict(d, gpus=3)) + "\n")
    runs = ce.load([str(log)])
    assert sorted(r["gpus"] for r in runs) == [1, 3]


@pytest.mark.parametrize("field,value", [
    ("atoms", 0), ("gpus", 1.5), ("energy", []), ("energy", [[10]]), ("energy", [[-1, 0.]]),
    ("energy", [[10, float("nan")]]), ("energy", [[10, float("inf")]]), ("energy", [[10, False]]),
    ("energy", [[10, 10.0], [10, 1.0]]), ("energy", [[20, 1.0]]), ("raw", "truncated"),
])
def test_invalid_repeat_cannot_hide_behind_a_passing_run(tmp_path, capsys, field, value):
    rec = json.loads(_rec(2, 100, [1.]))
    rec["data"][field] = value
    path = _write(tmp_path, [_rec(1, 100, [1.]), _rec(2, 100, [1.]), json.dumps(rec)])
    assert ce.main([path, "--require", "1,2"]) == 1
    assert "FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("flag,value", [("--require", "1,0"), ("--require", "x"), ("--require", "2,2"),
                                         ("--tol", "inf"), ("--tol", "nan"), ("--tol", "-1")])
def test_invalid_gate_arguments(flag, value):
    with pytest.raises(SystemExit):
        ce.main(["records.jsonl", flag, value])


def test_ignore_uninstrumented_runs_and_report_unreadable_input(tmp_path):
    old = json.loads(_rec(1, 10, [0.]))
    del old["data"]["energy"]
    assert ce.main([_write(tmp_path, [json.dumps(old)])]) == 1
    path = _write(tmp_path, [json.dumps(old), _rec(1, 10, [0.]), _rec(2, 10, [0.])])
    assert ce.main([path, "--require", "1,2", "--tol", "0"]) == 0
    assert ce.main([_write(tmp_path, ["{"])]) == 1


def test_sulis_set_agrees_on_1_3_6_9_gpus():
    """One recorded run per GPU count of two structures; the full record set is in the TurboMACE data store."""
    assert ce.main([str(SULIS), "--require", "1,3,6,9"]) == 0
