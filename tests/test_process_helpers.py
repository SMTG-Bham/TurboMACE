"""Keep process isolation and diagnostics intact when sharing test launchers."""

import os
import subprocess

import pytest

from support.process_helpers import ROOT, python_env, run_python


def test_python_environment_inherits_removes_and_overrides(monkeypatch):
    monkeypatch.setenv("TM_PROFILE", "1")
    monkeypatch.setenv("TM_GRAPH", "1")
    monkeypatch.setenv("PYTHONPATH", "existing")
    env = python_env({"TM_GRAPH": "0"}, remove=("TM_PROFILE", "TM_GRAPH"))
    result = run_python("import os, sys; print(os.environ['TM_GRAPH']); print(sys.argv[1]); "
                        "assert 'TM_PROFILE' not in os.environ", "argument with spaces", env=env, cwd=ROOT)
    assert result.stdout.splitlines() == ["0", "argument with spaces"]
    assert env["PYTHONPATH"] == str(ROOT / "tests") + os.pathsep + "existing"
    assert os.environ["TM_GRAPH"] == "1" and os.environ["TM_PROFILE"] == "1"


def test_python_failure_includes_both_output_streams():
    with pytest.raises(AssertionError, match="(?s)before failure.*reason"):
        run_python("import sys; print('before failure'); print('reason', file=sys.stderr); sys.exit(2)")


def test_python_options_and_timeout():
    result = run_python("import warnings; warnings.warn('hidden')", options=("-W", "ignore"))
    assert result.stderr == ""
    with pytest.raises(subprocess.TimeoutExpired):
        run_python("import time; time.sleep(10)", timeout=0.05)
