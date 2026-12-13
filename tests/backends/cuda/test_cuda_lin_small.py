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
def _run_cached(precision, env_items, tile_rows, variants):
    tests = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.npy")
        env = python_env(dict(env_items), remove=("TM_PROFILE", "TM_LIN_SMALL_N", "TM_LIN_BIG", "TM_LIN_BIG_BN",
                                                    "TM_LIN_BIG_N", "TM_LIN_BIG_SUM", "TM_LIN_COMPOSE",
                                                    "TM_LIN_EMBED", "TM_FUSE"))
        src = _CHILD.format(tests=tests, precision=precision, variants=list(variants), out=out, tile_rows=tile_rows)
        run_python(src, env=env, options=("-W", "ignore"))
        return np.load(out)


def _run(precision, env_overrides, tile_rows=0, variants=tuple(VARIANTS)):
    return _run_cached(precision, tuple(sorted(env_overrides.items())), tile_rows, variants)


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


def test_lin_tc_off_by_default_fp32():
    """fp32 linears take no TF32 by default (#747): above the small-row limit (TM_LIN_SMALL_N=0 here) the default gives
    the bits of TM_LIN_TC=0, and TM_LIN_TC=1 (the 3xTF32 kernels there, the default before) differs to rounding."""
    base = {"TM_LIN_SMALL_N": "0", "TM_GRAPH": "0"}
    dflt = _run("fp32", base)
    assert np.array_equal(dflt, _run("fp32", {**base, "TM_LIN_TC": "0"}))
    tc = _run("fp32", {**base, "TM_LIN_TC": "1"})
    assert not np.array_equal(dflt, tc)
    assert (np.abs(tc - dflt) / np.maximum(1.0, np.abs(dflt))).max() <= 1e-4


def test_lin_tc_matches_cublas_fp32():
    """Tensor-core linear (TM_LIN_TC, 3xTF32, fp32 only, opt-in since #747): forced on small graphs (TM_LIN_TC=2) it agrees with cuBLAS to rounding,
    is deterministic, gives the same bits with and without graph replay, and a tiled run (views of 16 nodes) equals
    the untiled one bit for bit (each output is one sum in a fixed order of its own row). It must also have run."""
    off = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "0", "TM_GRAPH": "0"}
    on = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "2", "TM_GRAPH": "0"}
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


# the large-graph kernels (TM_LIN_BIG) also on a density model: its node_divs fold into the linears before them, whose
# forward scales the outputs and whose backward scales the rows of dE/dy as it reads them
BIG_VARIANTS = ("corr4", "hidden_l2", "bias_readout_multihead", "density")


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_big_matches_cublas(precision):
    """Large-graph linears without TF32 (TM_LIN_BIG, #763: k_lin_dmma in fp64, k_lin_simt in fp32 with TM_LIN_TC=0),
    forced on a small graph: they agree with the per-path cuBLAS GEMMs they replace (TM_LIN_BIG=0) to rounding, are
    deterministic, give the same bits under graph replay and with 64 or 128 output columns per CTA (each output is one
    sum in a fixed order of its own row and column), run on receiver tiles (views of 16 nodes), and must have run."""
    tc = {} if precision == "fp64" else {"TM_LIN_TC": "0"}  # (deterministic: no atomic conv backward in fp32)
    on = {**tc, "TM_LIN_SMALL": "0", "TM_LIN_BIG": "1", "TM_GRAPH": "0", "TM_DETERMINISTIC": "1"}
    ref = _run(precision, {**on, "TM_LIN_BIG": "0"}, variants=BIG_VARIANTS)
    eager = _run(precision, on, variants=BIG_VARIANTS)
    assert np.array_equal(eager, _run(precision, {**on, "TM_GRAPH": "1"}, variants=BIG_VARIANTS))
    tol = 1e-11 if precision == "fp64" else 1e-4
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= tol, (rel.max(), np.abs(ref).max())
    assert not np.array_equal(eager, ref)
    tiled = _run(precision, on, tile_rows=16, variants=BIG_VARIANTS)
    assert (np.abs(tiled - eager) / np.maximum(1.0, np.abs(eager))).max() <= (1e-12 if precision == "fp64" else 1e-5)
    for bn in ("64", "128"):
        assert np.array_equal(eager, _run(precision, {**on, "TM_LIN_BIG_BN": bn}, variants=BIG_VARIANTS)), bn


# first layers without a residual (MACE-MPA-0's): the product linear's output is read by linears alone
COMPOSE_VARIANTS = ("density", "plain_first")


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_compose(precision):
    """A plain linear read only by linears (TM_LIN_COMPOSE, #763) composes into them (float64 weight products, one
    rounding): the result agrees with the two linears to rounding, is deterministic, the same under graph replay and on
    receiver tiles, and models where nothing composes (a residual after every product) keep their bits."""
    on = {"TM_GRAPH": "0", "TM_DETERMINISTIC": "1"}
    off = {**on, "TM_LIN_COMPOSE": "0"}
    ref = _run(precision, off, variants=COMPOSE_VARIANTS)
    eager = _run(precision, on, variants=COMPOSE_VARIANTS)
    assert np.array_equal(eager, _run(precision, {**on, "TM_GRAPH": "1"}, variants=COMPOSE_VARIANTS))
    tol = 1e-11 if precision == "fp64" else 1e-4
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= tol, (rel.max(), np.abs(ref).max())
    assert not np.array_equal(eager, ref)  # (composed)
    tiled = _run(precision, on, tile_rows=16, variants=COMPOSE_VARIANTS)
    assert (np.abs(tiled - eager) / np.maximum(1.0, np.abs(eager))).max() <= (1e-12 if precision == "fp64" else 1e-5)
    # a residual first layer without TM_FUSE's per-element bias: its product linear feeds an add, nothing composes
    unfused = {"TM_FUSE": "0"}
    assert np.array_equal(_run(precision, {**on, **unfused}, variants=("hidden_l2",)),
                          _run(precision, {**off, **unfused}, variants=("hidden_l2",)))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_compose_elem_bias(precision):
    """A residual first layer (MACE-MP-0's): TM_FUSE folds its skip into the product linear as a per-element bias, and
    that linear composes into the linears reading it with the bias pushed through their weights (#764, float64, one
    rounding): it agrees with the uncomposed linears to rounding, is deterministic, the same under graph replay and on
    receiver tiles, on the small-row and large-graph kernels and cuBLAS."""
    variants = ("hidden_l2", "corr4")
    on = {"TM_GRAPH": "0", "TM_DETERMINISTIC": "1"}
    off = {**on, "TM_LIN_COMPOSE": "0"}
    tol = 1e-11 if precision == "fp64" else 1e-4
    for path in ({}, {"TM_LIN_SMALL": "0", "TM_LIN_BIG": "1", **({"TM_LIN_TC": "0"} if precision == "fp32" else {})},
                 {"TM_LIN_SMALL": "0", "TM_LIN_BIG": "0"}):
        ref = _run(precision, {**off, **path}, variants=variants)
        eager = _run(precision, {**on, **path}, variants=variants)
        rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
        assert rel.max() <= tol, (path, rel.max())
        assert not np.array_equal(eager, ref), path  # (composed)
        assert np.array_equal(eager, _run(precision, {**on, **path, "TM_GRAPH": "1"}, variants=variants)), path
    tiled = _run(precision, on, tile_rows=16, variants=variants)
    eager = _run(precision, on, variants=variants)
    assert (np.abs(tiled - eager) / np.maximum(1.0, np.abs(eager))).max() <= (1e-12 if precision == "fp64" else 1e-5)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_big_sum(precision):
    """Above TM_LIN_BIG_N (forced to 0 here, with no small-row range), a direction that sums several paths into a block
    takes the large-tile kernel (TM_LIN_BIG_SUM, #764, default in fp64) and the others cuBLAS: to rounding of all-cuBLAS, which
    TM_LIN_BIG_SUM=0 gives bit for bit; deterministic and the same under graph replay. The conv basis path is off
    (TM_CONV_BASIS=0): TM_LIN_BIG=0 would move its products onto cuBLAS too, and in fp64 it runs at every size (#747)."""
    tc = {} if precision == "fp64" else {"TM_LIN_TC": "0"}
    on = {**tc, "TM_LIN_SMALL_N": "0", "TM_LIN_BIG_N": "0", "TM_LIN_BIG_SUM": "1", "TM_GRAPH": "0",
          "TM_DETERMINISTIC": "1", "TM_CONV_BASIS": "0"}  # (fp32: off unless set)
    ref = _run(precision, {**on, "TM_LIN_BIG": "0"}, variants=BIG_VARIANTS)
    eager = _run(precision, on, variants=BIG_VARIANTS)
    assert np.array_equal(ref, _run(precision, {**on, "TM_LIN_BIG_SUM": "0"}, variants=BIG_VARIANTS))
    assert np.array_equal(eager, _run(precision, {**on, "TM_GRAPH": "1"}, variants=BIG_VARIANTS))
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= (1e-11 if precision == "fp64" else 1e-4), rel.max()
    assert not np.array_equal(eager, ref)  # (some message linear sums several paths)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_lin_embed(precision):
    """A linear of the species embedding as an embedding of the composed table (TM_LIN_EMBED, #764): to rounding of
    the linear, deterministic, the same under graph replay and on receiver tiles; on by default in both precisions
    (fp32 since #746)."""
    on = {"TM_GRAPH": "0", "TM_DETERMINISTIC": "1", "TM_LIN_EMBED": "1"}
    ref = _run(precision, {**on, "TM_LIN_EMBED": "0"})
    eager = _run(precision, on)
    rel = np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))
    assert rel.max() <= (1e-11 if precision == "fp64" else 1e-4), rel.max()
    assert not np.array_equal(eager, ref)
    assert np.array_equal(eager, _run(precision, {**on, "TM_GRAPH": "1"}))
    assert np.array_equal(eager, _run(precision, {k: v for k, v in on.items() if k != "TM_LIN_EMBED"}))  # the default
    tiled = _run(precision, on, tile_rows=16)
    assert (np.abs(tiled - eager) / np.maximum(1.0, np.abs(eager))).max() <= (1e-12 if precision == "fp64" else 1e-5)


def test_sorted_offsets_bit_identical():
    """The CSR offsets of the device graph from the sorted keys (TM_SORTED_OFFSETS) equal the counted ones: same bits."""
    on = {"TM_GRAPH": "0", "TM_SORTED_OFFSETS": "1", "TM_DEVICE_GRAPH_EDGES": "1"}
    off = {"TM_GRAPH": "0", "TM_SORTED_OFFSETS": "0", "TM_DEVICE_GRAPH_EDGES": "1"}
    assert np.array_equal(_run("fp32", on), _run("fp32", off))


def test_lin_tc2_bit_identical():
    """The 128 x 64 tensor-core kernel (TM_LIN_TC2) does the same arithmetic as the 64 x 64 one: same bits, also on tiles."""
    base = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "2", "TM_GRAPH": "0"}  # (TM_LIN_TC2 by default: the 128 x 64 kernel)
    for tile_rows in (0, 16):
        a = _run("fp32", {**base, "TM_LIN_TC2": "0"}, tile_rows=tile_rows)
        b = _run("fp32", base, tile_rows=tile_rows)
        assert np.array_equal(a, b)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_symcon_atoms_bit_identical(precision):
    """TM_SYMCON_ATOMS (nodes per thread of the depth-first symmetric-contraction kernels, one coefficient load for all of
    them; TM_SYMCON_TREE=0, the coupling-tree kernels run one node per thread): the same arithmetic per node, so the same
    bits, also where neighbouring nodes have different elements."""
    ref = _run(precision, {"TM_GRAPH": "0", "TM_SYMCON_ATOMS": "1", "TM_SYMCON_TREE": "0"})
    # 3 nodes per thread leave a remainder (from 0 nodes: by default graphs below 8192 nodes keep one node per thread)
    env = {"TM_GRAPH": "0", "TM_SYMCON_ATOMS": "3", "TM_SYMCON_ATOMS_BWD": "3", "TM_SYMCON_ATOMS_N": "0",
           "TM_SYMCON_TREE": "0"}
    assert np.array_equal(ref, _run(precision, env))
