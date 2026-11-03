"""CUDA fused readout (#23): one kernel per readout and pass (CReadout) against the separate linear/act ops.

``TM_FUSE_READOUT`` is read once per process, so both paths run in fresh subprocesses. The cases cover
NonLinear and NonLinearBias readouts, every head of a multihead model, hidden widths that are padded
(8, 24, 40) or need two units per lane (64), one and three interaction layers, no scale/shift, the
embedding readout (added outside scale/shift), receiver tiles and CUDA-graph replay.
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
from turbomace.neighbors import build_graph
kw = json.loads({kw!r})
head = kw.pop("head", None)
tm = load(export_model(make_model(seed=5, **kw), head=head), device="cuda", precision={precision!r})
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


def _child(name, precision, tile, env_overrides):
    import json
    tests = str(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npz")
        env = os.environ.copy()
        env.pop("TM_PROFILE", None)
        env.update(env_overrides)
        src = _CHILD.format(tests=tests, kw=json.dumps(CASES[name]), precision=precision, tile=tile, out=out)
        res = subprocess.run([sys.executable, "-W", "ignore", "-c", src], env=env, capture_output=True,
                             text=True, timeout=600)
        assert res.returncode == 0, res.stderr[-3000:]
        return dict(np.load(out)), res.stderr


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", list(CASES))
def test_fused_readout_matches_separate_ops(name, precision):
    fused, log = _child(name, precision, 0, {"TM_DEBUG": "1"})
    separate, log0 = _child(name, precision, 0, {"TM_FUSE_READOUT": "0", "TM_DEBUG": "1"})
    kw = CASES[name]
    n_readouts = kw.get("num_interactions", 2) + int(bool(kw.get("embedding")))
    assert log.count("fused readout:") == n_readouts, log[-3000:]
    assert "fused readout:" not in log0
    tol = 1e-11 if precision == "fp64" else 2e-5
    for k in fused:
        rel = np.abs(fused[k] - separate[k]).max() / max(1.0, np.abs(separate[k]).max())
        assert rel <= tol, (name, precision, k, rel)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_fused_readout_tiled_and_graph_replay(precision):
    ref, _ = _child("multihead_c", precision, 0, {"TM_FUSE_READOUT": "0", "TM_GRAPH": "0"})
    tol = 1e-11 if precision == "fp64" else 2e-5
    for env, tile in (({"TM_GRAPH": "0"}, 3), ({"TM_GRAPH": "1"}, 0)):
        got, _ = _child("multihead_c", precision, tile, env)
        for k in got:
            rel = np.abs(got[k] - ref[k]).max() / max(1.0, np.abs(ref[k]).max())
            assert rel <= tol, (precision, tile, env, k, rel)


@pytest.mark.parametrize("name", ["mlp24", "multihead_c", "embedding"])
def test_warp_and_lane_kernels_agree(name):
    """Warp-per-row kernels (default for hidden widths up to 32) against the T-lane kernels."""
    warp, _ = _child(name, "fp64", 0, {})
    lane, _ = _child(name, "fp64", 0, {"TM_READOUT_WARP": "0"})
    for k in warp:
        rel = np.abs(warp[k] - lane[k]).max() / max(1.0, np.abs(lane[k]).max())
        assert rel <= 1e-11, (name, k, rel)
