"""CUDA readouts (#23, readout): the readout variants against the CPU engine, with receiver tiles and CUDA-graph
replay. The cases cover NonLinear and NonLinearBias readouts, every head of a multihead model, hidden MLP widths
(8, 24, 40, 64), one and three interaction layers, no scale/shift and the embedding readout (added outside
scale/shift). Parity of the default variants with mace-torch is tests/qualification/test_q1_parity.py.

``TM_GRAPH`` is read once per process, so the graph replay case runs in a fresh subprocess.
"""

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

CASES = {
    "residual": dict(),
    "mlp24": dict(mlp="24x0e"),
    "mlp40_bias": dict(mlp="40x0e", readout="NonLinearBiasReadoutBlock"),
    "mlp64_bias": dict(mlp="64x0e", readout="NonLinearBiasReadoutBlock"),
    "one_layer": dict(num_interactions=1, hidden="16x0e"),
    "three_layers": dict(num_interactions=3),
    "plain_mace": dict(scale_shift=False, pair_repulsion=True),
    "multihead_a": dict(readout="NonLinearBiasReadoutBlock", heads=["a", "b", "c"], head="a"),
    "multihead_c": dict(readout="NonLinearBiasReadoutBlock", heads=["a", "b", "c"], head="c"),
    "embedding": dict(embedding=True),
}

_CHILD = """
import sys, json, numpy as np
sys.path.insert(0, {tests!r})
from helpers import make_model, sample_structures, FEATURES
from turbomace import load
from turbomace.export.mace_export import export_model
kw = json.loads({kw!r})
head = kw.pop("head", None)
tm = load(export_model(make_model(seed=5, **kw), head=head), device={device!r}, precision={precision!r})
if {device!r} == "cuda":
    tm.engine.tile_rows = {tile}
structs = sample_structures(seed=2)
if kw.get("embedding"):
    for i, a in enumerate(structs):
        a.info.update({{k: v[i] for k, v in FEATURES.items()}})
out = {{}}
for _ in range(4):  # repeated calls: graph capture and replay where enabled
    r = tm.compute(structs)
for k in ("energy", "forces", "stress"):
    out[k] = r[k]
np.savez({out!r}, **out)
"""


def _child(name, device, precision, tile=0, env_overrides=None):
    import json
    tests = str(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npz")
        env = os.environ.copy()
        env.pop("TM_PROFILE", None)
        env.update(env_overrides or {})
        src = _CHILD.format(tests=tests, kw=json.dumps(CASES[name]), device=device, precision=precision,
                            tile=tile, out=out)
        res = subprocess.run([sys.executable, "-W", "ignore", "-c", src], env=env, capture_output=True,
                             text=True, timeout=600)
        assert res.returncode == 0, res.stderr[-3000:]
        return dict(np.load(out))


def _close(got, ref, tol, what):
    for k in ref:
        rel = np.abs(got[k] - ref[k]).max() / max(1.0, np.abs(ref[k]).max())
        assert rel <= tol, (what, k, rel)


@pytest.mark.parametrize("name", list(CASES))
def test_cuda_readout_matches_cpu(name):
    cpu = _child(name, "cpu", "fp64")
    _close(_child(name, "cuda", "fp64"), cpu, 1e-9, (name, "fp64"))
    _close(_child(name, "cuda", "fp32"), cpu, 2e-4, (name, "fp32"))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_readout_tiled_and_graph_replay(precision):
    ref = _child("multihead_c", "cuda", precision, 0, {"TM_GRAPH": "0"})
    tol = 1e-11 if precision == "fp64" else 2e-5
    for env, tile in (({"TM_GRAPH": "0"}, 3), ({"TM_GRAPH": "1"}, 0)):
        _close(_child("multihead_c", "cuda", precision, tile, env), ref, tol, (precision, tile, env))
