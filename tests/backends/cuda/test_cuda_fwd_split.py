"""Edge-split NVRTC conv forward (TM_FWD_J, W3 small systems): on small graphs J warps share a (node, slab) and add
their partial sums in warp order. J = 1 is the one-warp kernel; J = 2 and 4 must agree with it to rounding, be
deterministic run to run, and give the same bits with and without CUDA-graph replay. Environment switches are read
once per process, so each configuration runs in a fresh subprocess."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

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
from support.helpers import make_model
from support.model_cases import VARIANTS
from turbomace import load, next_graph_version
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
out = []
rng = np.random.default_rng(0)
base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
base.set_atomic_numbers(rng.choice([1, 6, 8], size=len(base)))
base.rattle(0.15, seed=1)
for name in {variants!r}:
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r})
    g, cells, pbcs = build_graph([base], tm.r_max, tm.species_of)
    g = dataclasses.replace(g, version=next_graph_version())
    for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
        r = tm.compute_graph(g, cells=cells, pbc=pbcs)
        out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
np.save({out!r}, np.stack(out))
"""

VARIANTS = ["residual", "corr4", "att", "hidden_l2"]


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(env_overrides, remove=("TM_PROFILE", "TM_FWD_JW"))
        src = _CHILD.format(tests=tests, precision=precision, variants=VARIANTS, out=out)
        run_python(src, env=env, options=("-W", "ignore"))
        return np.load(out)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_fwd_split_matches_one_warp(precision):
    one = _run(precision, {"TM_FWD_J": "1", "TM_GRAPH": "0"})
    tol = 1e-11 if precision == "fp64" else 1e-4  # fp32: rounding of J partial sums, relative to max(1, |x|)
    for j in ("2", "4"):
        eager = _run(precision, {"TM_FWD_J": j, "TM_GRAPH": "0"})
        graph = _run(precision, {"TM_FWD_J": j, "TM_GRAPH": "1"})
        again = _run(precision, {"TM_FWD_J": j, "TM_GRAPH": "1"})
        assert np.array_equal(eager, graph) and np.array_equal(graph, again), j  # deterministic, same bits in graphs
        scale = np.maximum(1.0, np.abs(one))
        rel = np.abs(eager - one) / scale
        assert rel.max() <= tol, (j, rel.max(), np.abs(one).max())
