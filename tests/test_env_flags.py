"""TM_PROFILE: on when set to anything but ''/'0', identically on the CPU and CUDA engines."""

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
tm = load(export_model(make_model()), device={device!r})
for _ in range(3):  # the CUDA engine needs a warm-up call before it profiles steady state
    tm.compute(sample_structures()[0])
"""

MARKER = {"cpu": "fwd ", "cuda": "TOTAL"}


def run(device, value):
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    env["PYTHONPATH"] = os.pathsep.join([str(HERE)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env.pop("TM_PROFILE", None)
    if value is not None:
        env["TM_PROFILE"] = value
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE.format(device=device)], env=env,
                       cwd=HERE, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return MARKER[device] in p.stderr


def cuda_available():
    try:
        import torch
        import turbomace._core as core
    except ImportError:
        return False
    return core.has_cuda and torch.cuda.is_available()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize(("value", "profiled"), [(None, False), ("", False), ("0", False), ("1", True),
                                                 ("yes", True)])
def test_tm_profile_semantics(device, value, profiled):
    if device == "cuda" and not cuda_available():
        pytest.skip("needs CUDA build and device")
    assert run(device, value) is profiled
