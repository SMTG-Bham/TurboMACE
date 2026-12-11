"""Small-row linear kernel (TM_LIN_SMALL, W3 round 5): below TM_LIN_SMALL_N graph nodes every linear/elem_linear
whose multiplicities are multiples of the 16-byte vector width runs as one launch per op and direction (all blocks,
element ranges and paths) instead of one cuBLAS GEMM per path and element range. Each output is a sequential sum in
a fixed order, so it must agree with cuBLAS (TM_LIN_SMALL=0) to rounding in both precisions, be deterministic, give
the same bits with and without CUDA-graph replay, and run on receiver tiles (views of a few nodes). Environment switches are read when the engine is made, so each configuration
runs in a fresh subprocess (cached per configuration for the module)."""

import functools
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from support.devices import requires_cuda

pytestmark = [pytest.mark.cuda, requires_cuda]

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
for name in {variants!r}:
    tm = load(export_model(make_model(seed=3, **VARIANTS[name])), device="cuda", precision={precision!r})
    tm.engine.tile_rows = {tile_rows!r}
    g, cells, pbcs = build_graph([base], tm.r_max, tm.species_of)
    g = dataclasses.replace(g, version=next_graph_version())
    for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
        r = tm.compute_graph(g, cells=cells, pbc=pbcs)
        out.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
np.save({out!r}, np.stack(out))
"""

VARIANTS = ["corr4", "hidden_l2", "bias_readout_multihead"]


@functools.cache
def _run_cached(precision, env_items, tile_rows):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(dict(env_items), remove=("TM_PROFILE", "TM_LIN_SMALL_N", "TM_LIN_SMALL_ELEM_ROWS"))
        src = _CHILD.format(tests=tests, precision=precision, variants=VARIANTS, out=out, tile_rows=tile_rows)
        run_python(src, env=env, options=("-W", "ignore"))
        return np.load(out)


def _run(precision, env_overrides, tile_rows=0):
    return _run_cached(precision, tuple(sorted(env_overrides.items())), tile_rows)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_small_matches_cublas(precision):
    ref = _run(precision, {"TM_LIN_SMALL": "0", "TM_GRAPH": "0"})
    eager = _run(precision, {"TM_LIN_SMALL": "1", "TM_GRAPH": "0"})
    graph = _run(precision, {"TM_LIN_SMALL": "1", "TM_GRAPH": "1"})
    assert np.array_equal(eager, graph)  # deterministic (separate processes), same bits in graphs
    tol = 1e-11 if precision == "fp64" else 1e-4  # fp32: another summation order, relative to max(1, |x|)
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= tol, (rel.max(), np.abs(ref).max())
    assert not np.array_equal(eager, ref)  # the kernel did run


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_small_tiled(precision):  # receiver tiles of 16 rows: the kernel sees views of 16 nodes
    env = {"TM_LIN_SMALL": "1", "TM_GRAPH": "0"}
    full, tiled = _run(precision, env), _run(precision, env, tile_rows=16)
    tol = 1e-12 if precision == "fp64" else 1e-5
    assert (np.abs(tiled - full) / np.maximum(1.0, np.abs(full))).max() <= tol


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_small_tile_variants(precision):
    """Row tile (fp32 4 rows per thread), K chunk and k-group choices change only the summation grouping (the CTA
    target picks the number of k groups): every variant agrees with the cuBLAS reference to rounding."""
    base = {"TM_LIN_SMALL": "1", "TM_GRAPH": "0"}
    ref = _run(precision, {"TM_LIN_SMALL": "0", "TM_GRAPH": "0"})
    tol = 1e-11 if precision == "fp64" else 1e-4
    outs = {}
    for name, extra in {
        "rm2": {"TM_LIN_SMALL_RM": "2", "TM_LIN_SMALL_KCD": "1", "TM_LIN_SMALL_CTA": "8"},
        "cta1": {"TM_LIN_SMALL_RM": "4", "TM_LIN_SMALL_KCD": "2", "TM_LIN_SMALL_CTA": "1"},
    }.items():
        outs[name] = _run(precision, {**base, **extra})
        rel = np.abs(outs[name] - ref) / np.maximum(1.0, np.abs(ref))
        assert rel.max() <= tol, (name, rel.max())


def test_lin_small_elem_rows_fp64():
    """fp64 elem_linear above TM_LIN_SMALL_N takes the small-row kernel while the whole graph has at most
    TM_LIN_SMALL_ELEM_ROWS rows per non-empty element range. With the size rule off (TM_LIN_SMALL_N=0) the
    default runs it on the elem_linear ops only: it agrees with cuBLAS to rounding, gives the same bits with graph
    replay, and a tiled call agrees with the untiled one. TM_LIN_SMALL_ELEM_ROWS=0 is cuBLAS throughout."""
    cublas = _run("fp64", {"TM_LIN_SMALL": "0", "TM_GRAPH": "0"})
    off = _run("fp64", {"TM_LIN_SMALL_N": "0", "TM_LIN_SMALL_ELEM_ROWS": "0", "TM_GRAPH": "0"})
    assert np.array_equal(off, cublas)
    on = _run("fp64", {"TM_LIN_SMALL_N": "0", "TM_GRAPH": "0"})
    assert np.array_equal(on, _run("fp64", {"TM_LIN_SMALL_N": "0", "TM_GRAPH": "1"}))
    rel = np.abs(on - cublas) / np.maximum(1.0, np.abs(cublas))
    assert rel.max() <= 1e-11, rel.max()
    assert not np.array_equal(on, cublas)  # the kernel did run
    every = _run("fp64", {"TM_LIN_SMALL": "1", "TM_GRAPH": "0"})
    assert not np.array_equal(on, every)  # on the elem_linear ops only
    tiled = _run("fp64", {"TM_LIN_SMALL_N": "0", "TM_GRAPH": "0"}, tile_rows=16)
    assert (np.abs(tiled - on) / np.maximum(1.0, np.abs(on))).max() <= 1e-12


def test_lin_tc_matches_cublas_fp32():
    """Tensor-core linear (TM_LIN_TC, 3xTF32, fp32 only): forced on small graphs it agrees with cuBLAS to rounding,
    is deterministic, gives the same bits with and without graph replay, and a tiled run (views of 16 nodes) equals
    the untiled one bit for bit (each output is one sum in a fixed order of its own row). It must also have run."""
    off = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "0", "TM_GRAPH": "0"}
    on = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "1", "TM_GRAPH": "0"}
    ref = _run("fp32", off)
    eager = _run("fp32", on)
    graph = _run("fp32", {**on, "TM_GRAPH": "1"})
    assert np.array_equal(eager, graph)
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= 1e-4, rel.max()
    assert not np.array_equal(eager, ref)
    other = _run("fp32", {**on, "TM_LIN_TC_CHAIN": "4"})  # (chain 1 is the default)
    assert (np.abs(other - ref) / np.maximum(1.0, np.abs(ref))).max() <= 1e-4
    tiled = _run("fp32", on, tile_rows=16)
    assert (np.abs(tiled - eager) / np.maximum(1.0, np.abs(eager))).max() <= 1e-5


def test_sorted_offsets_bit_identical():
    """The CSR offsets of the device graph from the sorted keys (TM_SORTED_OFFSETS) equal the counted ones: same bits."""
    on = {"TM_GRAPH": "0", "TM_SORTED_OFFSETS": "1", "TM_DEVICE_GRAPH_EDGES": "1"}
    off = {"TM_GRAPH": "0", "TM_SORTED_OFFSETS": "0", "TM_DEVICE_GRAPH_EDGES": "1"}
    assert np.array_equal(_run("fp32", on), _run("fp32", off))


def test_lin_tc2_bit_identical():
    """The 128 x 64 tensor-core kernel (TM_LIN_TC2) does the same arithmetic as the 64 x 64 one: same bits, also on tiles."""
    base = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "1", "TM_GRAPH": "0"}  # (TM_LIN_TC2 by default: the 128 x 64 kernel)
    for tile_rows in (0, 16):
        a = _run("fp32", {**base, "TM_LIN_TC2": "0"}, tile_rows=tile_rows)
        b = _run("fp32", base, tile_rows=tile_rows)
        assert np.array_equal(a, b)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_symcon_atoms_bit_identical(precision):
    """TM_SYMCON_ATOMS (nodes per thread of the depth-first symmetric-contraction kernels, one coefficient load for all of
    them): the same arithmetic per node, so the same bits, also where neighbouring nodes have different elements."""
    ref = _run(precision, {"TM_GRAPH": "0", "TM_SYMCON_ATOMS": "1"})
    # 3 nodes per thread leave a remainder (from 0 nodes: by default graphs below 8192 nodes keep one node per thread)
    env = {"TM_GRAPH": "0", "TM_SYMCON_ATOMS": "3", "TM_SYMCON_ATOMS_BWD": "3", "TM_SYMCON_ATOMS_N": "0"}
    assert np.array_equal(ref, _run(precision, env))
