"""CUDA graph replay across neighbour-list versions (#23): a new version re-captures the pipeline and updates the
executable graph in place (cudaGraphExecUpdate) instead of instantiating it again. Energies, forces and virials must equal those
without graphs (TM_GRAPH=0) and with re-instantiation (TM_GRAPH_UPDATE=0). Environment switches are read once
per process, so each configuration runs in a fresh subprocess."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import turbomace._core as core

HAS_GPU = False
try:
    import torch

    HAS_GPU = bool(core.has_cuda and torch.cuda.is_available())
except ImportError:  # pragma: no cover
    pass

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not HAS_GPU, reason="needs a CUDA build and device")]

_CHILD = """
import sys, dataclasses, numpy as np
sys.path.insert(0, {tests!r})
from ase.build import bulk
from helpers import make_model
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
tm = load(export_model(make_model(seed=3)), device="cuda", precision={precision!r})
rng = np.random.default_rng(0)
base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
base.set_atomic_numbers(rng.choice([1, 6, 8], size=len(base)))
out = []
for step in range(6):  # a new neighbour list (edge count changes) every three calls
    a = base.copy()
    a.rattle(0.15, seed=step)
    g, cells, pbcs = build_graph([a], tm.r_max, tm.species_of)
    g = dataclasses.replace(g, version=next_graph_version())
    for _ in range(3):  # direct call, capture (instantiate or update), replay
        r = tm.compute_graph(g, cells=cells, pbc=pbcs)
        assert {{"energy", "forces"}} <= set(r) and len(r) >= 3, sorted(r)
        out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
    out.append(np.array([float(len(g.sender))]))
np.save({out!r}, np.concatenate(out))
"""


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = os.environ.copy()
        env.pop("TM_PROFILE", None)
        env.update(env_overrides)
        src = _CHILD.format(tests=tests, precision=precision, out=out)
        res = subprocess.run([sys.executable, "-W", "ignore", "-c", src], env=env, capture_output=True, text=True,
                             timeout=600)
        assert res.returncode == 0, res.stderr[-3000:]
        return np.load(out), res.stderr


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_graph_update_across_versions_matches_direct(precision):
    direct, _ = _run(precision, {"TM_GRAPH": "0"})
    updated, log = _run(precision, {"TM_GRAPH": "1", "TM_DEBUG": "1"})
    fresh, log0 = _run(precision, {"TM_GRAPH": "1", "TM_GRAPH_UPDATE": "0", "TM_DEBUG": "1"})
    # six versions: the first is instantiated, the next five are updated in place
    assert log.count("cuda graph: updated in place") == 5, log[-3000:]
    assert log0.count("cuda graph: instantiated") == 6 and "updated in place" not in log0
    tol = 1e-12 if precision == "fp64" else 1e-6
    scale = max(1.0, np.abs(direct).max())
    assert np.abs(updated - direct).max() <= tol * scale
    assert np.abs(fresh - direct).max() <= tol * scale
