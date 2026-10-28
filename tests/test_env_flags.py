"""TM_PROFILE: on when set to anything but ''/'0', identically on every backend (here: CPU)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent

CODE = """
from helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
tm = load(export_model(make_model()))
tm.compute(sample_structures()[0])
"""


def run(value):
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    env["PYTHONPATH"] = os.pathsep.join([str(HERE)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.pop("TM_PROFILE", None)
    if value is not None:
        env["TM_PROFILE"] = value
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE], env=env, cwd=HERE,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    return "fwd " in p.stderr


@pytest.mark.parametrize(("value", "profiled"), [(None, False), ("", False), ("0", False), ("1", True),
                                                 ("yes", True)])
def test_tm_profile_semantics(value, profiled):
    assert run(value) is profiled
