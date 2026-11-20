"""TM_PROFILE: on when set to anything but ''/'0', identically on the CPU and CUDA engines."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]

CODE = """
import sys
import numpy as np
from turbomace import Graph, load

tm = load(sys.argv[1], device=sys.argv[3])
with np.load(sys.argv[2]) as saved:
    inputs = dict(saved)
inputs["n_systems"] = int(inputs["n_systems"])
inputs["version"] = int(inputs["version"])
graph = Graph(**inputs)
for _ in range(3):  # the CUDA engine needs a warm-up call before it profiles steady state
    tm.compute_graph(graph)
"""

MARKER = {"cpu": "fwd ", "cuda": "TOTAL"}


@pytest.fixture(scope="module")
def profile_inputs(tmp_path_factory):
    """Export once; each flag still gets a fresh process and native engine."""
    from support.helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    directory = tmp_path_factory.mktemp("profile-inputs")
    program_path = directory / "model.tmace"
    graph_path = directory / "graph.npz"
    program = export_model(make_model())
    program.save(str(program_path))
    tm = load(program)
    graph, _, _ = build_graph([sample_structures()[0]], tm.r_max, tm.species_of)
    np.savez(graph_path, **vars(graph))
    return program_path, graph_path


def run(device, value, profile_inputs):
    env = os.environ.copy()
    env.pop("TM_PROFILE", None)
    if value is not None:
        env["TM_PROFILE"] = value
    program_path, graph_path = profile_inputs
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", CODE,
                        str(program_path), str(graph_path), device], env=env,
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


# CPU TM_PROFILE=1: tests/backends/cpu/test_cpu_profile.py (one parser, env_flag, for both engines)
@pytest.mark.parametrize(("device", "value", "profiled"), [
    ("cpu", None, False), ("cpu", "", False), ("cpu", "0", False), ("cpu", "yes", True),
    pytest.param("cuda", "0", False, marks=pytest.mark.cuda), pytest.param("cuda", "1", True, marks=pytest.mark.cuda),
])
def test_tm_profile_semantics(device, value, profiled, profile_inputs):
    if device == "cuda" and not cuda_available():
        pytest.skip("needs CUDA build and device")
    assert run(device, value, profile_inputs) is profiled
