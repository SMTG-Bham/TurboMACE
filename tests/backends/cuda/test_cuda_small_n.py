"""Small-system switches of #502, each against its switch at ``0`` (environment switches are read once per process: one
subprocess per configuration), with and without CUDA-graph replay:

- bit for bit: the ZBL per-pair table (TM_ZBL_TABLE) and stored dV/dr (TM_ZBL_DV), gradients set by their first writer
  instead of a zeroing launch (TM_ZERO_FOLD: add, activation, energy and linear backward), the system tails folded
  into other launches (TM_TAIL_FOLD: the virial's chunk sums in the forces kernel, the energies and the energy
  gradient's seed in the backward pass's first zeroing launch), the symcon block size (TM_SYMCON_BLOCK);
- to rounding: the narrow readout linears (TM_LIN_NARROW: the 1x0e readouts on k_lin_narrow instead of cuBLAS).
"""

import functools
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

_SWITCHES = ("TM_ZBL_TABLE", "TM_ZBL_DV", "TM_ZERO_FOLD", "TM_TAIL_FOLD", "TM_LIN_NARROW", "TM_SYMCON_BLOCK",
             "TM_GRAPH")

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
for a, rep in ((3.57, 3), (1.9, 3), (3.57, 2)):  # ordinary, compressed (> 128 edges per node), two systems below
    at = bulk("C", "diamond", a=a, cubic=True) * (rep, rep, rep)
    at.set_atomic_numbers(rng.choice([1, 6, 8], size=len(at)))
    at.rattle(0.12, seed=1)
    cases.append([at])
cases.append([cases[2][0], cases[0][0]])  # a batch of two systems (per-system energies and virials)
for name in {variants!r}:
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r})
    for ats in cases:
        g, cells, pbcs = build_graph(ats, tm.r_max, tm.species_of)
        g = dataclasses.replace(g, version=next_graph_version())
        for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
            r = tm.compute_graph(g, cells=cells, pbc=pbcs)
            out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
        r = tm.compute_graph(g, cells=cells, pbc=pbcs, forces=False, virial=False)  # energy only
        out.append(np.ravel(r["energy"]))
np.save({out!r}, np.array(out, dtype=object), allow_pickle=True)
"""

VARIANTS = ["agnesi_zbl", "bias_readout_multihead", "residual", "scalar_only"]
_ALL_OFF = {"TM_ZBL_TABLE": "0", "TM_ZBL_DV": "0", "TM_ZERO_FOLD": "0", "TM_TAIL_FOLD": "0", "TM_LIN_NARROW": "0"}


@functools.cache
def _run_cached(precision, env_items):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(dict(env_items), remove=("TM_PROFILE",) + _SWITCHES)
        src = _CHILD.format(tests=tests, precision=precision, variants=VARIANTS, out=out)
        run_python(src, env=env, options=("-W", "ignore"))
        return list(np.load(out, allow_pickle=True))


def _run(precision, env):
    return _run_cached(precision, tuple(sorted(env.items())))


def _same(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("switch", ["TM_ZBL_TABLE", "TM_ZBL_DV", "TM_ZERO_FOLD", "TM_TAIL_FOLD"])
def test_switch_is_bit_identical(precision, switch):
    ref = _run(precision, {**_ALL_OFF, "TM_GRAPH": "0"})
    for graph in ("0", "1"):
        new = _run(precision, {**_ALL_OFF, switch: "1", "TM_GRAPH": graph})
        assert _same(ref, new), (switch, graph)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_symcon_block_is_bit_identical(precision):
    ref = _run(precision, {"TM_LIN_NARROW": "0", "TM_GRAPH": "0"})
    new = _run(precision, {"TM_LIN_NARROW": "0", "TM_SYMCON_BLOCK": "32", "TM_GRAPH": "1"})
    assert _same(ref, new)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_narrow_linear_matches_cublas(precision):
    ref = _run(precision, {**_ALL_OFF, "TM_GRAPH": "0"})
    rtol = 1e-12 if precision == "fp64" else 2e-5
    for graph in ("0", "1"):
        new = _run(precision, {**_ALL_OFF, "TM_LIN_NARROW": "1", "TM_GRAPH": graph})
        assert len(ref) == len(new)
        for x, y in zip(ref, new):
            scale = max(1.0, float(np.abs(x).max()))
            assert np.abs(x - y).max() <= rtol * scale, (graph, np.abs(x - y).max(), scale)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_bundle_default_matches_off(precision):
    """Every switch at its default against all off: the narrow linear's rounding only."""
    ref = _run(precision, {**_ALL_OFF, "TM_GRAPH": "0"})
    narrow = _run(precision, {**_ALL_OFF, "TM_LIN_NARROW": "1", "TM_GRAPH": "0"})
    for graph in ("0", "1"):
        new = _run(precision, {"TM_GRAPH": graph})
        assert _same(narrow, new), graph
    assert len(ref) == len(narrow)
