"""CUDA kernel switches on small graphs, each against a reference setting, from one table (#743).

Each row names a switch setting, the setting it is compared with, the models and the structures. Every run is a
direct call, then (``TM_GRAPH=1``) the CUDA-graph capture and its replay, on graphs of a new version. A row either
gives the reference's bits, or agrees with it to rounding and gives the same bits with and without graph replay
(deterministic, and graphs change nothing). The switches are read once per process, so each distinct environment is
one child process; it runs both precisions and every model of the rows that use it (exported once here).

- ``TM_TAIL_SMALL`` (round 6): ``k_forces_virial_small`` sums each node's edges with a warp (fixed shuffle tree) and
  takes more virial chunks than the two-kernel path: forces, virial and stress to rounding.
- ``TM_ZBL_BLOCK`` and ``TM_ENERGY_FUSE`` (round ``small-md-2``): the block-per-node ZBL kernel adds the edge values in
  the order of the warp-per-node kernel and its backward writes each edge's gradient once; the fused energy op runs
  the per-element arithmetic of the launches it replaces. Bit for bit, also for nodes with more edges than the ZBL
  block has threads (a compressed cell).
- ``TM_FWD_J`` (W3 small systems): J warps share a (node, slab) of the NVRTC conv forward and add their partial sums
  in warp order; J = 4 against the one-warp kernel, to rounding.
- Small-system switches against all of them off: bit for bit the ZBL per-pair table (``TM_ZBL_TABLE``) and stored
  dV/dr (``TM_ZBL_DV``), gradients set by their first writer instead of a zeroing launch (``TM_ZERO_FOLD``: add,
  activation, energy and linear backward) and the system tails folded into other launches (``TM_TAIL_FOLD``: the
  virial's chunk sums in the forces kernel, the energies and the energy gradient's seed in the backward pass's first
  zeroing launch); to rounding the narrow readout linears (``TM_LIN_NARROW``: the 1x0e readouts on k_lin_narrow
  instead of cuBLAS); every switch at its default gives the narrow linear's bits.
"""

import functools
import json
import os
import pickle

import numpy as np
import pytest

from support.ab_runner import _workdir, model_file
from support.devices import requires_cuda
from support.process_helpers import python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

PRECISIONS = ("fp64", "fp32")
TOL = {"fp64": 1e-11, "fp32": 1e-4}  # to rounding: relative to max(1, |x|)

CHILD = r"""
import dataclasses, json, pickle, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
spec = json.loads(sys.argv[1])
with open(spec["structures"], "rb") as f:
    sets = pickle.load(f)
out = {}
for precision in spec["precisions"]:
    for name, path, set_name, energy_only, tile_rows in spec["jobs"]:
        tm = load(path, device="cuda", precision=precision)
        if tile_rows is not None:
            tm.engine.tile_rows = tile_rows
        rows = []
        for ats in sets[set_name]:
            g, cells, pbcs = build_graph(ats, tm.r_max, tm.species_of)
            g = dataclasses.replace(g, version=next_graph_version())
            for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
                r = tm.compute_graph(g, cells=cells, pbc=pbcs)
                rows.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
            out["%s|%s|%s|%s|keys" % (precision, name, set_name, tile_rows)] = np.array(sorted(r))
            if energy_only:
                r = tm.compute_graph(g, cells=cells, pbc=pbcs, forces=False, virial=False)
                rows.append(np.ravel(r["energy"]))
        for i, row in enumerate(rows):
            out["%s|%s|%s|%s|%d" % (precision, name, set_name, tile_rows, i)] = row
np.savez(spec["result"], **out)
"""


def _carbon(a, rep, rng, rattle):
    from ase.build import bulk

    at = bulk("C", "diamond", a=a, cubic=True) * (rep, rep, rep)
    at.set_atomic_numbers(rng.choice([1, 6, 8], size=len(at)))
    at.rattle(rattle, seed=1)
    return at


@functools.cache
def _structures():
    """The structure sets, as lists of graphs (a graph: a list of systems), pickled once per process."""
    small = _carbon(3.57, 2, np.random.default_rng(0), 0.15)
    rng = np.random.default_rng(0)
    # ordinary, compressed (more than 128 edges per node), and two systems below
    ordinary, compressed, two = (_carbon(a, rep, rng, 0.12) for a, rep in ((3.57, 3), (1.9, 3), (3.57, 2)))
    sets = {
        "small": [[small]],
        "pair": [[small, small]],  # two systems: a block per system and chunk
        "zbl": [[ordinary], [compressed]],
        "small_n": [[ordinary], [compressed], [two], [two, ordinary]],  # and a batch: per-system energies, virials
    }
    path = os.path.join(_workdir(), "kernel_switch_structures.pkl")
    with open(path, "wb") as f:
        pickle.dump(sets, f)
    return path


def _variant(name):
    from support.model_cases import VARIANTS

    return VARIANTS[name]


# The rows. ``ref``: the reference setting; ``runs``: the settings compared with it (TM_GRAPH 0 and 1 unless the row
# gives its own); ``exact``: bit for bit, else to rounding (TOL; ``rtol`` overrides it) with the same bits eager and
# replayed; ``differs``: the switch must change the result (the kernel ran).
_ALL_OFF = {"TM_ZBL_TABLE": "0", "TM_ZBL_DV": "0", "TM_ZERO_FOLD": "0", "TM_TAIL_FOLD": "0", "TM_LIN_NARROW": "0"}
SMALL_N_MODELS = ("agnesi_zbl", "bias_readout_multihead", "residual", "scalar_only")
ROWS = {
    "tail_small": dict(models=("residual",), structures="pair", ref={"TM_TAIL_SMALL": "0"},
                       run={"TM_TAIL_SMALL": "1"}, exact=False, differs=True, keys=("dE_dstrain",)),
    "zbl_block_energy_fuse": dict(models=("agnesi_zbl",), structures="zbl",
                                  ref={"TM_ZBL_BLOCK": "0", "TM_ENERGY_FUSE": "0"},
                                  run={"TM_ZBL_BLOCK": "1", "TM_ENERGY_FUSE": "1"}, exact=True),
    "fwd_split": dict(models=("residual", "corr4", "att", "hidden_l2"), structures="small", ref={"TM_FWD_J": "1"},
                      run={"TM_FWD_J": "4"}, exact=False),
    **{f"small_n_{s[3:].lower()}": dict(models=SMALL_N_MODELS, structures="small_n", energy_only=True, ref=_ALL_OFF,
                                        run={**_ALL_OFF, s: "1"}, exact=True)
       for s in ("TM_ZBL_TABLE", "TM_ZBL_DV", "TM_ZERO_FOLD", "TM_TAIL_FOLD")},
    "small_n_lin_narrow": dict(models=SMALL_N_MODELS, structures="small_n", energy_only=True, ref=_ALL_OFF,
                               run={**_ALL_OFF, "TM_LIN_NARROW": "1"}, exact=False, rtol={"fp64": 1e-12, "fp32": 2e-5},
                               same_bits_eager_and_replayed=False),
    # every switch at its default against all off: the narrow linear's bits
    "small_n_defaults": dict(models=SMALL_N_MODELS, structures="small_n", energy_only=True,
                             ref={**_ALL_OFF, "TM_LIN_NARROW": "1"}, run={}, exact=True),
}
SWITCHES = sorted({k for row in ROWS.values() for k in (*row["ref"], *row["run"])}
                  | {"TM_GRAPH", "TM_FWD_JW", "TM_PROFILE", "TM_LIN_SMALL_N", "TM_LIN_BIG", "TM_LIN_BIG_BN", "TM_LIN_BIG_N",
                     "TM_LIN_BIG_SUM", "TM_LIN_COMPOSE", "TM_LIN_EMBED", "TM_FUSE"})


def _models(row):
    return [(name, model_file((f"{name}_s3", dict(_variant(name), seed=3)))) for name in row["models"]]


@functools.cache
def _child(env_items, jobs, precisions=PRECISIONS):
    """One child process: ``jobs`` ((name, model file, structure set, energy-only, receiver tile rows or None), ...)
    at ``precisions`` under the inherited environment without any of the file's switches, plus ``env_items``.
    {key: array}."""
    result = os.path.join(os.path.dirname(_structures()), f"kernel_switch_{abs(hash((env_items, jobs, precisions)))}.npz")
    spec = dict(structures=_structures(), precisions=list(precisions), jobs=[list(j) for j in jobs], result=result)
    run_python(CHILD, json.dumps(spec), env=python_env(dict(env_items), remove=tuple(SWITCHES)),
               options=("-W", "ignore"), timeout=1800)
    with np.load(result) as f:
        return {k: f[k] for k in f.files}


def run(row, env):
    """The rows of ``row``'s models and structures under ``env``: {precision: [arrays, in the order models, graphs,
    calls]} and the output names per precision. One child per distinct environment: the rows that use an environment
    share it (their jobs are merged)."""
    want = tuple(sorted(env.items()))
    jobs = tuple(sorted({(n, p, r["structures"], bool(r.get("energy_only")), None)
                         for r in ROWS.values() for n, p in _models(r)
                         if want in {_env(r, "ref"), *(_env(r, "run", g) for g in ("0", "1"))}}))
    got = _child(want, jobs)
    rows, keys = {}, {}
    for precision in PRECISIONS:
        rows[precision] = []
        for name, _ in _models(row):
            prefix = f"{precision}|{name}|{row['structures']}|None|"
            n = sum(1 for k in got if k.startswith(prefix) and not k.endswith("|keys"))
            rows[precision] += [got[prefix + str(i)] for i in range(n)]
            keys[precision] = list(got[prefix + "keys"])
    return rows, keys


def _env(row, which, graph="0"):
    env = dict(row["ref"], TM_GRAPH="0") if which == "ref" else dict(row["run"], TM_GRAPH=graph)
    return tuple(sorted(env.items()))


@pytest.mark.parametrize("name", list(ROWS))
def test_kernel_switch(name):
    row = ROWS[name]
    ref, keys = run(row, dict(_env(row, "ref")))
    eager, _ = run(row, dict(_env(row, "run", "0")))
    graph, _ = run(row, dict(_env(row, "run", "1")))
    for precision in PRECISIONS:
        a, e, g = ref[precision], eager[precision], graph[precision]
        assert len(a) == len(e) == len(g) > 0, (name, precision)
        for k in row.get("keys", ()):
            assert k in keys[precision], (name, precision, keys[precision])
        if row["exact"]:
            for x, y, z in zip(a, e, g):
                assert np.array_equal(x, y) and np.array_equal(x, z), (name, precision)
            continue
        if row.get("same_bits_eager_and_replayed", True):  # deterministic (separate processes), same bits in graphs
            assert all(np.array_equal(y, z) for y, z in zip(e, g)), (name, precision)
        tol = row.get("rtol", TOL)[precision]
        for run_ in (e, g):
            for x, y in zip(a, run_):
                if "rtol" in row:  # relative to the row's largest value
                    scale = max(1.0, float(np.abs(x).max()))
                    assert np.abs(x - y).max() <= tol * scale, (name, precision, np.abs(x - y).max(), scale)
                else:
                    rel = np.abs(y - x) / np.maximum(1.0, np.abs(x))
                    assert rel.max() <= tol, (name, precision, rel.max())
        if row.get("differs"):  # the kernel did run
            assert not all(np.array_equal(x, y) for x, y in zip(a, e)), (name, precision)


# Linear kernels (TM_LIN_*): named tests, as their checks are not one switch against a reference. The small-row
# kernel (TM_LIN_SMALL, W3 round 5): below TM_LIN_SMALL_N graph nodes every linear/elem_linear whose multiplicities
# are multiples of the 16-byte vector width runs as one launch per op and direction (all blocks, element ranges and
# paths) instead of one cuBLAS GEMM per path and element range. Each output is a sequential sum in a fixed order, so
# it must agree with cuBLAS (TM_LIN_SMALL=0) to rounding in both precisions, be deterministic, give the same bits
# with and without CUDA-graph replay, and run on receiver tiles (views of a few nodes).
VARIANTS = ("corr4", "hidden_l2", "bias_readout_multihead")


def _run(precision, env_overrides, tile_rows=0, variants=VARIANTS):
    """The rows of ``variants`` (seed 3) on the small structure: three calls each, in model order. One child per
    distinct environment, tile size and model list (cached for the module), with both precisions, unless the
    environment sets a TF32 switch (``TM_LIN_TC*``: fp32 kernels only), when it runs fp32 alone."""
    precisions = ("fp32",) if any(k.startswith("TM_LIN_TC") for k in env_overrides) else PRECISIONS
    assert precision in precisions, (precision, env_overrides)
    jobs = tuple((n, model_file((f"{n}_s3", dict(_variant(n), seed=3))), "small", False, tile_rows) for n in variants)
    got = _child(tuple(sorted(env_overrides.items())), jobs, precisions)
    return np.stack([got[f"{precision}|{n}|small|{tile_rows}|{i}"] for n in variants for i in range(3)])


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
