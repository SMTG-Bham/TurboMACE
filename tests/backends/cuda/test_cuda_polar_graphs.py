"""CUDA-graph replay of polar models (#427, step 3).

The long-range ops' host geometry (k-vectors, per-system data, the field upload) is prepared before the pipeline, and
the per-system inputs (cells, periodicity, total charge, spin, external field) are part of the graph key, so a change
runs directly once and is captured on the next call instead of replaying stale values. A sequence of calls, each input
three times (direct, capture, replay) and then a new field, charge, cell and positions, must give the results of the
same sequence without graphs (TM_GRAPH=0), and the graphs must actually be captured. Environment switches are read
once per process, so each configuration runs in a fresh subprocess.
"""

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
import sys, dataclasses, numpy as np, torch
sys.path.insert(0, {tests!r})
from turbomace import load, next_graph_version
from turbomace._testing import make_polar_model
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
from support.polar_cases import structures, with_inputs
torch.set_default_dtype(torch.float64)
tm = load(export_model(make_polar_model(num_interactions=2, recursion_steps=2)), radial="exact", device="cuda",
          precision={precision!r})

def graph(a):  # a fixed neighbour list (one version) for the calls of one geometry
    g, cells, pbcs = build_graph([a], tm.r_max, tm.species_of)
    return dataclasses.replace(g, version=next_graph_version()), cells, pbcs

def kw(a, cells, pbcs):
    return dict(cells=cells, pbc=pbcs, total_charges=[a.info["total_charge"]], total_spins=[a.info["total_spin"]],
                external_fields=[a.info["external_field"]])

out = []
def calls(g, k):
    for _ in range(3):  # direct call, capture, replay
        r = tm.compute_graph(g, **k)
        out.append(np.concatenate([np.ravel(r[n]) for n in ("energy", "forces", "dE_dstrain")]))

for at in with_inputs(structures())[:2]:  # a crystal (k-space) and an open molecule (real space)
    g, cells, pbcs = graph(at)
    calls(g, kw(at, cells, pbcs))
    a = at.copy(); a.info["external_field"] = [0.05, -0.02, 0.03]
    calls(g, kw(a, cells, pbcs))  # the same graph, a new field: a new key, not a stale replay
    a.info["total_charge"] = at.info["total_charge"] + 1.0
    calls(g, kw(a, cells, pbcs))  # and a new charge
    moved = dataclasses.replace(g, positions=g.positions + 0.01 * np.random.default_rng(4).normal(size=g.positions.shape))
    calls(moved, kw(a, cells, pbcs))  # new positions, the same key: replayed
    if at.pbc.any():
        b = a.copy(); b.set_cell(at.cell.array * 1.01, scale_atoms=True)
        g2, cells2, pbcs2 = graph(b)
        calls(g2, kw(b, cells2, pbcs2))  # a new cell
np.save({out!r}, np.concatenate(out))
"""


def _run(precision, env_overrides):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(env_overrides, remove=("TM_PROFILE",))
        res = run_python(_CHILD.format(tests=tests, precision=precision, out=out), env=env, options=("-W", "ignore"))
        return np.load(out), res.stderr


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_polar_graph_replay_matches_direct_calls(precision):
    try:
        from turbomace._testing import make_polar_model  # noqa: F401
        from mace.modules.extensions import PolarMACE  # noqa: F401
        import graph_longrange  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"polar model unavailable ({exc})")
    direct, _ = _run(precision, {"TM_GRAPH": "0"})
    graphs, log = _run(precision, {"TM_GRAPH": "1", "TM_DEBUG": "1"})
    assert "cuda graph: instantiated" in log, log[-3000:]
    tol = 1e-12 if precision == "fp64" else 1e-6
    finite = np.isfinite(direct)
    assert np.array_equal(finite, np.isfinite(graphs))
    scale = max(1.0, np.abs(direct[finite]).max())
    assert np.abs(graphs[finite] - direct[finite]).max() <= tol * scale
