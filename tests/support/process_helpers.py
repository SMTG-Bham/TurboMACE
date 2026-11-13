"""Fresh-process checks for cached native options and standalone C++ invariants."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"


def python_env(overrides=None, *, remove=()):
    """Inherit the environment, remove cached switches, then apply explicit overrides."""
    env = os.environ.copy()
    for name in remove:
        env.pop(name, None)
    env.update(overrides or {})
    env["PYTHONPATH"] = str(TESTS) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_python(source, *args, env=None, timeout=600, cwd=None, options=()):
    """Run a fresh interpreter; retain both output streams for failure diagnostics."""
    result = subprocess.run([sys.executable, *options, "-c", source, *map(str, args)],
                            env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def run_native_test(tmp_path, source, *, flags=(), includes=(), sources=(), timeout=10):
    """Compile and run one standalone native test without requiring a CUDA toolkit."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is required for the native test")
    source = TESTS / "native" / source
    executable = tmp_path / source.stem
    command = [compiler, "-std=c++20", *flags, *(f"-I{ROOT / path}" for path in includes),
               str(source), *(str(ROOT / path) for path in sources), "-o", str(executable)]
    for command, limit in ((command, 60), ([str(executable)], timeout)):
        result = subprocess.run(command, capture_output=True, text=True, timeout=limit)
        assert result.returncode == 0, result.stdout + result.stderr
