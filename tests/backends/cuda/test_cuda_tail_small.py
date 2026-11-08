"""Forces and virial partials in one launch on small graphs (TM_TAIL_SMALL, round 6): ``k_forces_virial_small`` sums
each node's edges with a warp (fixed shuffle tree) and takes more virial chunks than the two-kernel path, so forces,
virial and stress agree with it (``TM_TAIL_SMALL=0``) to rounding, are deterministic and give the same bits with
and without CUDA-graph replay. The switch is read once per process: each configuration runs in a subprocess."""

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
from turbomace.neighbors import build_graph
from turbomace.export.mace_export import export_model
out = []
rng = np.random.default_rng(0)
base = bulk("C", "diamond", a=3.57, cubic=True) * (2, 2, 2)
base.set_atomic_numbers(rng.choice([1, 6, 8], size=len(base)))
base.rattle(0.15, seed=1)
for name in ("residual", "corr4"):
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r})
    g, cells, pbcs = build_graph([base, base], tm.r_max, tm.species_of)  # two systems: a block per system and chunk
    g = dataclasses.replace(g, version=next_graph_version())
    for _ in range(3):
        r = tm.compute_graph(g, cells=cells, pbc=pbcs)
        assert "dE_dstrain" in r, sorted(r)
        out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
np.save({out!r}, np.stack(out))
"""


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(env_overrides, remove=("TM_PROFILE",))
        run_python(_CHILD.format(tests=tests, precision=precision, out=out), env=env, options=("-W", "ignore"))
        return np.load(out)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_tail_small_matches_two_kernels(precision):
    ref = _run(precision, {"TM_TAIL_SMALL": "0", "TM_GRAPH": "0"})
    eager = _run(precision, {"TM_TAIL_SMALL": "1", "TM_GRAPH": "0"})
    graph = _run(precision, {"TM_TAIL_SMALL": "1", "TM_GRAPH": "1"})
    again = _run(precision, {"TM_TAIL_SMALL": "1", "TM_GRAPH": "1"})
    assert np.array_equal(eager, graph) and np.array_equal(graph, again)
    tol = 1e-11 if precision == "fp64" else 1e-4
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= tol, (rel.max(), np.abs(ref).max())
    assert not np.array_equal(eager, ref)  # the kernel did run
