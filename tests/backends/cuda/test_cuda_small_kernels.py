"""Small-graph kernels that must not change a bit (round `small-md-2`): the block-per-node ZBL kernel (TM_ZBL_BLOCK: the
forward adds the edge values in the order of the warp-per-node kernel, the backward writes each edge's gradient once) and
the fused energy op (TM_ENERGY_FUSE: one kernel for the node-energy sum and one for its backward and the residual add's
backward, the same per-element arithmetic as the launches they replace). Energies, forces and the virial must agree with
the switch at ``0`` bit for bit, with and without CUDA-graph replay, also for nodes with more edges than the ZBL block has
threads (a compressed cell). Environment switches are read once per process: one subprocess per configuration."""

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
cases = []
for a in (3.57, 1.9):  # ordinary and compressed (more than 128 edges per node)
    at = bulk("C", "diamond", a=a, cubic=True) * (3, 3, 3)
    at.set_atomic_numbers(rng.choice([1, 6, 8], size=len(at)))
    at.rattle(0.12, seed=1)
    cases.append(at)
for name in {variants!r}:
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r})
    for at in cases:
        g, cells, pbcs = build_graph([at], tm.r_max, tm.species_of)
        g = dataclasses.replace(g, version=next_graph_version())
        for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
            r = tm.compute_graph(g, cells=cells, pbc=pbcs)
            out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
np.save({out!r}, np.stack(out))
"""

VARIANTS = ["agnesi_zbl", "residual", "corr4", "att", "nonlinear"]


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(env_overrides, remove=("TM_PROFILE", "TM_ZBL_BLOCK", "TM_ENERGY_FUSE"))
        src = _CHILD.format(tests=tests, precision=precision, variants=VARIANTS, out=out)
        run_python(src, env=env, options=("-W", "ignore"))
        return np.load(out)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_small_kernels_are_bit_identical(precision):
    ref = _run(precision, {"TM_ZBL_BLOCK": "0", "TM_ENERGY_FUSE": "0", "TM_GRAPH": "0"})
    for graph in ("0", "1"):
        new = _run(precision, {"TM_ZBL_BLOCK": "1", "TM_ENERGY_FUSE": "1", "TM_GRAPH": graph})
        assert np.array_equal(ref, new), (graph, np.abs(ref - new).max())
    assert np.array_equal(ref, _run(precision, {"TM_GRAPH": "1"}))  # the defaults
