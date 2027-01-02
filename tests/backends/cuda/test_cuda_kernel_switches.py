"""CUDA kernel switches, each against a reference setting (#743).

Most switches are read once per process, so each distinct environment is one child process, which runs both
precisions and every model that asks for that environment (exported once here, not in the child); children are
cached for the module, so tests and rows that ask for the same environment share one. The linear kernels' switches
(``PER_LOAD``) are read when a linear is prepared, so one child runs every setting of them whose other switches are
the same, loading the models again under each. The simple switches are rows
of one table (below); the linear kernels (TM_LIN_*), the conv kernels' launch bounds and split (TM_CONV_FWD_BOUNDS,
TM_CONV_SPLIT) and the wide-receiver fallbacks are named tests further down, each section with its notes.

Table: each row names a switch setting, the setting it is compared with, the models and the structures. Every run is a
direct call, then (``TM_GRAPH=1``) the CUDA-graph capture and its replay, on graphs of a new version. A row either
gives the reference's bits, or agrees with it to rounding and gives the same bits with and without graph replay
(deterministic, and graphs change nothing).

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
import re

import numpy as np
import pytest

from support.ab_runner import _digest, _workdir, model_file
from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

PRECISIONS = ("fp64", "fp32")
TOL = {"fp64": 1e-11, "fp32": 1e-4}  # to rounding: relative to max(1, |x|)

# The children import torch before turbomace, as the children that built their own models did: the CUDA module then
# finds cuBLAS through torch's wheel where no CUDA toolkit is on the library path, and it is the same cuBLAS, so fp32
# runs on cuBLAS keep their bits (with a toolkit's newer cuBLAS loaded instead they differ in the last bits).
TORCH_FIRST = "import torch  # noqa: F401 (first: its cuBLAS)\n"

CHILD = TORCH_FIRST + r"""
import dataclasses, json, os, pickle, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from turbomace import load, next_graph_version
from turbomace.neighbors import build_graph
spec = json.loads(sys.argv[1])
with open(spec["structures"], "rb") as f:
    sets = pickle.load(f)
out = {}
for li, (setting, precisions, jobs) in enumerate(spec["loads"]):
    for k in spec["per_load"]:  # (read when a linear is prepared: set before its models load)
        os.environ.pop(k, None)
    os.environ.update(setting)
    for precision in precisions:
        for name, path, set_name, energy_only, tile_rows in jobs:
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
                out["%d|%s|%s|%s|%s|keys" % (li, precision, name, set_name, tile_rows)] = np.array(sorted(r))
                if energy_only:
                    r = tm.compute_graph(g, cells=cells, pbc=pbcs, forces=False, virial=False)
                    rows.append(np.ravel(r["energy"]))
            for i, row in enumerate(rows):
                out["%d|%s|%s|%s|%s|%d" % (li, precision, name, set_name, tile_rows, i)] = row
np.savez(spec["result"], **out)
"""


def sample_structures():
    from support.helpers import sample_structures

    return sample_structures()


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
        "sample": [sample_structures()],  # one graph of the sample structures (the conv tests)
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
                  | {"TM_GRAPH", "TM_FWD_JW", "TM_PROFILE", "TM_LIN_SMALL_N", "TM_LIN_BIG", "TM_LIN_BIG_BN",
                     "TM_LIN_BIG_N", "TM_LIN_BIG_SUM", "TM_LIN_COMPOSE", "TM_LIN_EMBED", "TM_FUSE"})


def _models(row):
    return [(name, model_file((f"{name}_s3", dict(_variant(name), seed=3)))) for name in row["models"]]


# Switches a linear reads when it is prepared (CLinear's constructor and prepare(), cuda_node_ops.cu), not once per
# process: a child sets each of its settings of these in turn before loading the models (#743). TM_GRAPH and the
# other switches are read once per process, so a setting of them still takes a child of its own.
PER_LOAD = ("TM_LIN_NARROW", "TM_LIN_SMALL", "TM_LIN_SMALL_CTA", "TM_LIN_SMALL_KCD", "TM_LIN_SMALL_N",
            "TM_LIN_SMALL_RM", "TM_LIN_TC", "TM_LIN_TC2", "TM_LIN_TC_CHAIN")


def _split(env_items):
    """Sorted ``env_items`` as (the switches read once per process, the ``PER_LOAD`` settings)."""
    return (tuple(kv for kv in env_items if kv[0] not in PER_LOAD), tuple(kv for kv in env_items if kv[0] in PER_LOAD))


@functools.cache
def _child(env_items, loads):
    """One child process under the inherited environment without any of the file's switches, plus ``env_items``.
    ``loads``: ((``PER_LOAD`` settings, precisions, jobs), ...), each set in turn; a job is (name, model file,
    structure set, energy-only, receiver tile rows or None). {key: array}, each key led by its load's index."""
    result = os.path.join(_workdir(), f"kernel_switch_{_digest([env_items, loads])}.npz")
    spec = dict(structures=_structures(), per_load=PER_LOAD, result=result,
                loads=[[dict(s), list(p), [list(j) for j in jobs]] for s, p, jobs in loads])
    run_python(CHILD, json.dumps(spec), env=python_env(dict(env_items), remove=tuple(SWITCHES) + PER_LOAD),
               options=("-W", "ignore"), timeout=1800)
    with np.load(result) as f:
        return {k: f[k] for k in f.files}


def run(row, env):
    """The rows of ``row``'s models and structures under ``env``: {precision: [arrays, in the order models, graphs,
    calls]} and the output names per precision. One child per distinct environment apart from ``PER_LOAD``: the rows
    that use it share the child (their jobs are merged), with one load per ``PER_LOAD`` setting they ask for."""
    rest, setting = _split(tuple(sorted(env.items())))
    loads = {}
    for r in ROWS.values():
        for e in {_env(r, "ref"), *(_env(r, "run", g) for g in ("0", "1"))}:
            if _split(e)[0] == rest:
                loads.setdefault(_split(e)[1], set()).update(
                    (n, p, r["structures"], bool(r.get("energy_only")), None) for n, p in _models(r))
    order = sorted(loads)
    got = _child(rest, tuple((s, PRECISIONS, tuple(sorted(loads[s]))) for s in order))
    li = order.index(setting)
    rows, keys = {}, {}
    for precision in PRECISIONS:
        rows[precision] = []
        for name, _ in _models(row):
            prefix = f"{li}|{precision}|{name}|{row['structures']}|None|"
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


_RM2 = {"TM_LIN_SMALL_RM": "2", "TM_LIN_SMALL_KCD": "1", "TM_LIN_SMALL_CTA": "8"}
_CTA1 = {"TM_LIN_SMALL_RM": "4", "TM_LIN_SMALL_KCD": "2", "TM_LIN_SMALL_CTA": "1"}
_TC2 = {"TM_LIN_SMALL": "0", "TM_LIN_TC": "2"}
# The PER_LOAD settings the linear tests below run on VARIANTS, by the rest of their environment (one child each):
# (setting, precisions, receiver tile rows). The TF32 switches (TM_LIN_TC*) have fp32 kernels only.
LIN_LOADS = {
    (("TM_GRAPH", "0"),): (
        ({"TM_LIN_SMALL": "0"}, PRECISIONS, (0,)),
        ({"TM_LIN_SMALL": "1"}, PRECISIONS, (0, 16)),
        ({"TM_LIN_SMALL": "1", **_RM2}, PRECISIONS, (0,)),
        ({"TM_LIN_SMALL": "1", **_CTA1}, PRECISIONS, (0,)),
        ({"TM_LIN_SMALL_N": "0"}, ("fp32",), (0,)),
        ({"TM_LIN_SMALL_N": "0", "TM_LIN_TC": "0"}, ("fp32",), (0,)),
        ({"TM_LIN_SMALL_N": "0", "TM_LIN_TC": "1"}, ("fp32",), (0,)),
        ({"TM_LIN_SMALL": "0", "TM_LIN_TC": "0"}, ("fp32",), (0,)),
        (_TC2, ("fp32",), (0, 16)),
        ({**_TC2, "TM_LIN_TC_CHAIN": "4"}, ("fp32",), (0,)),
        ({**_TC2, "TM_LIN_TC2": "0"}, ("fp32",), (0, 16)),
    ),
    (("TM_GRAPH", "1"),): (({"TM_LIN_SMALL": "1"}, PRECISIONS, (0,)), (_TC2, ("fp32",), (0,))),
}


def _run(precision, env_overrides, tile_rows=0, variants=VARIANTS):
    """The rows of ``variants`` (seed 3) on the small structure: three calls each, in model order. One child per
    distinct environment apart from ``PER_LOAD``, model list and, for a setting not in ``LIN_LOADS``, ``PER_LOAD``
    setting and tile size (cached for the module); both precisions, except fp32 alone where a TF32 switch is set."""
    rest, setting = _split(tuple(sorted(env_overrides.items())))
    loads = [(tuple(sorted(s.items())), p, t) for s, p, t in LIN_LOADS.get(rest, ()) if variants == VARIANTS]
    li = next((i for i, (s, _, t) in enumerate(loads) if s == setting and tile_rows in t), None)
    if li is None:
        tc = any(k.startswith("TM_LIN_TC") for k in env_overrides)
        loads, li = [(setting, ("fp32",) if tc else PRECISIONS, (tile_rows,))], 0
    assert precision in loads[li][1], (precision, env_overrides)
    got = _child(rest, tuple((s, p, tuple((n, model_file((f"{n}_s3", dict(_variant(n), seed=3))), "small", False, t)
                                          for n in variants for t in ts)) for s, p, ts in loads))
    return np.stack([got[f"{li}|{precision}|{n}|small|{tile_rows}|{i}"] for n in variants for i in range(3)])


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
    for name, extra in {"rm2": _RM2, "cta1": _CTA1}.items():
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


def test_tcgen05_linears_fp32():
    """The tcgen05 kernel of data-centre Blackwell (TM_LIN_TC5, fp32), forced on a small graph: it agrees with the other
    fp32 kernels to rounding, gives the same bits under graph replay, takes receiver tiles (views of 16 nodes), and
    must have run."""
    import torch

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires tcgen05 (SM100 or SM103)")
    on = {"TM_LIN_TC5": "2", "TM_GRAPH": "0", "TM_DETERMINISTIC": "1"}
    ref = _run("fp32", {**on, "TM_LIN_TC5": "0"}, variants=BIG_VARIANTS)
    eager = _run("fp32", on, variants=BIG_VARIANTS)
    assert np.array_equal(eager, _run("fp32", {**on, "TM_GRAPH": "1"}, variants=BIG_VARIANTS))
    assert (np.abs(eager - ref) / np.maximum(1.0, np.abs(ref))).max() <= 1e-4
    assert not np.array_equal(eager, ref)
    tiled = _run("fp32", on, tile_rows=16, variants=BIG_VARIANTS)
    assert (np.abs(tiled - eager) / np.maximum(1.0, np.abs(eager))).max() <= 1e-5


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

# NVRTC conv kernels. Launch bounds of the forward kernels (TM_CONV_FWD_BOUNDS) change register allocation and
# instruction order only, so results must be bit-identical with and without them, in both precisions, for spline and
# materialised weights (attention block, exact radial MLP) and for the split forward kernels. Bounds so tight that
# the forward kernels spill make the layer compile again without them, with the same bits.
# Split kernels (TM_CONV_SPLIT, W3): each conv pass as one kernel per group of paths. The forward pass writes
# disjoint output blocks per group and the sender pass (paths grouped by input block when there are several)
# disjoint dE/dH blocks, so those keep their summation order; the receiver pass adds each group's dE/dY and dE/dr in
# turn, which changes the summation order. Results must agree with the one-kernel path to rounding, in both
# precisions, with CUDA-graph replay and with three groups. The automatic default (fp64: receiver with one channel
# per thread where C is a multiple of 64, sender split from TM_CONV_SPLIT_MIN rows) must agree with TM_CONV_SPLIT=0
# (the previous kernels) to rounding too. One child per distinct environment, both precisions in it.
CONV_MODELS = [("hidden_l2", ""), ("att", ""), ("residual", "exact")]
CONV_SWITCHES = ("TM_CONV_FWD_BOUNDS", "TM_CONV_SPLIT", "TM_DEBUG")

CONV_CHILD = TORCH_FIRST + r"""
import json, pickle, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from turbomace import load
from turbomace.neighbors import build_graph
spec = json.loads(sys.argv[1])
with open(spec["structures"], "rb") as f:
    sample = pickle.load(f)["sample"][0]
out = {}
for precision in spec["precisions"]:
    print("PRECISION " + precision, file=sys.stderr, flush=True)  # (the engine's TM_DEBUG lines follow)
    for name, path, radial in spec["models"]:
        kw = dict(radial="exact") if radial else {}
        tm = load(path, device="cuda", precision=precision, **kw)
        g, _, _ = build_graph(sample, tm.r_max, tm.species_of)
        for k, v in tm.compute_graph(g, node_energy=True).items():
            out["%s|%s%s/%s" % (precision, name, radial, k)] = v
np.savez(spec["result"], **out)
"""


@functools.cache
def _conv_child(env_items):
    result = os.path.join(_workdir(), f"conv_{_digest(env_items)}.npz")
    models = [(name, model_file(name), radial) for name, radial in CONV_MODELS]
    spec = dict(structures=_structures(), precisions=list(PRECISIONS), models=models, result=result)
    env = python_env()
    for k in list(env):
        if k.startswith(CONV_SWITCHES):
            env.pop(k)
    env.update(dict(env_items))
    err = run_python(CONV_CHILD, json.dumps(spec), env=env, cwd=ROOT, timeout=1800).stderr
    with np.load(result) as f:
        got = {k: f[k] for k in f.files}
    parts = re.split(r"^PRECISION (\w+)\n", err, flags=re.M)
    return got, {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _conv(precision, env_extra):
    """{output name: array} of the conv models at ``precision`` under ``env_extra``, and the child's stderr there."""
    got, errs = _conv_child(tuple(sorted(env_extra.items())))
    prefix = precision + "|"
    return {k[len(prefix):]: v for k, v in got.items() if k.startswith(prefix)}, errs[precision]


def _same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), (k, float(np.abs(a[k] - b[k]).max()))


def _close(a, b, precision):
    assert a.keys() == b.keys()
    rtol = 1e-11 if precision == "fp64" else 2e-5
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol * scale, (k, float(np.abs(a[k] - b[k]).max()))


@pytest.mark.parametrize("precision", PRECISIONS)
def test_fwd_bounds_bit_identical(precision):
    ref, _ = _conv(precision, {"TM_CONV_FWD_BOUNDS": "0"})
    _same(_conv(precision, {})[0], ref)
    # split forward kernels (one per group of paths) carry the bounds too
    _same(_conv(precision, {"TM_CONV_SPLIT": "1"})[0], _conv(precision, {"TM_CONV_SPLIT": "1",
                                                                       "TM_CONV_FWD_BOUNDS": "0"})[0])


@pytest.mark.parametrize("precision", PRECISIONS)
def test_fwd_bounds_spill_falls_back(precision):
    """Bounds of 16 blocks of 128 threads (at most 32 registers where an SM holds 2048 threads) make the forward
    kernels spill: each layer whose kernels spill is compiled again without bounds, with the bits of no bounds. With
    TM_DEBUG the engine reports the registers and local bytes of the forward kernels it compiled under bounds, so on a
    GPU where NVRTC fits them in registers (the RTX 4080 SUPER, sm_89, NVRTC 13.3) the test is skipped with that
    report instead of failing; the bits are compared there too."""
    ref, _ = _conv(precision, {"TM_CONV_FWD_BOUNDS": "0"})
    got, err = _conv(precision, {"TM_CONV_FWD_BOUNDS": "16", "TM_DEBUG": "1"})
    _same(got, ref)
    reports = re.findall(r"conv: forward kernels \(bounds 16 blocks\): (\d+) registers, (\d+) local bytes", err)
    assert reports, err[-3000:]  # the engine reports every forward compile under bounds
    spilled = sum(int(local) > 0 for _, local in reports)
    assert err.count("forward kernels spill under launch bounds: compiled without") == spilled, err[-3000:]
    if not spilled:
        regs = max(int(r) for r, _ in reports)
        pytest.skip(f"the forward kernels do not spill under 16-block bounds on this GPU ({len(reports)} compiles, "
                    f"at most {regs} registers, no local memory)")


def test_conv_split_matches_one_kernel():
    ref, _ = _conv("fp64", {"TM_CONV_SPLIT": "0"})
    _close(_conv("fp64", {"TM_CONV_SPLIT": "1"})[0], ref, "fp64")
    _close(_conv("fp64", {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_K": "3", "TM_GRAPH": "1"})[0], ref, "fp64")
    # auto (the default): fp64 receivers with one channel per thread; the test systems are under TM_CONV_SPLIT_MIN
    _close(_conv("fp64", {})[0], ref, "fp64")
    # auto with a row threshold every system meets: the fp64 sender pass split too
    _close(_conv("fp64", {"TM_CONV_SPLIT_REGS": "0", "TM_CONV_SPLIT_MIN": "0"})[0], ref, "fp64")
    # forward groups write disjoint output blocks with the same per-component sums
    got, _ = _conv("fp64", {"TM_CONV_SPLIT": "1", "TM_CONV_SPLIT_PASSES": "f"})
    for k in ref:
        assert np.array_equal(got[k], ref[k]), k


def test_conv_split_fp32_matches_one_kernel():
    """fp32 builds no split kernels by default; forced, they agree with the one-kernel path to rounding."""
    ref, _ = _conv("fp32", {"TM_CONV_SPLIT": "0"})
    _close(_conv("fp32", {"TM_CONV_SPLIT": "1"})[0], ref, "fp32")


WIDE_SCRIPT = r'''
import json, sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import build_graph

out = {}
for name, path in json.loads(sys.argv[3]):
    tm = load(path, device="cuda", precision="fp64")
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g, node_energy=True).items():
        out[f"{name}/{k}"] = v
np.savez(sys.argv[1], **out)
'''


WIDE_MODELS = (("scalar64", "64x0e"), ("vector64", "64x0e+64x1o"))


def _run_wide(tmp_path, env_extra):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"wide_{tag}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_CONV_SPLIT", "TM_RECV_CPT", "TM_RECV_NARROW")):
            env.pop(k)
    env.update(env_extra)
    models = [(name, model_file((name, dict(hidden=hidden, seed=3)))) for name, hidden in WIDE_MODELS]
    run_python(WIDE_SCRIPT, path, "fp64", json.dumps(models), cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path))


def test_receiver_channels_per_conv_input(tmp_path):
    """The fp64 receiver takes one channel per thread only for convs whose input has l >= 1 components (
    follow-up): a 64-channel scalar model keeps two per thread in every layer, an l = 1 model one in its second layer.
    The default, the earlier rule (TM_RECV_NARROW_L0=1: one channel per thread for every conv) and the previous kernels
    (TM_CONV_SPLIT=0) agree to rounding."""
    ref = _run_wide(tmp_path, {"TM_CONV_SPLIT": "0"})
    _close(_run_wide(tmp_path, {}), ref, "fp64")
    _close(_run_wide(tmp_path, {"TM_RECV_NARROW_L0": "1"}), ref, "fp64")
    _close(_run_wide(tmp_path, {"TM_RECV_CPT": "1"}), ref, "fp64")


# fp64 receiver kernels that do not fit one channel per thread (recv_cpt, recv_wide). The fp64 auto rule gives the
# NVRTC receiver pass one channel per thread, so a block has C threads (rounded up to a power of two). With 257-512
# channels and more than 128 registers per thread that exceeds the 64K registers of a block and the launch failed
# (MACE-POLAR-1: 512 threads x 134 registers, CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES). Such a layer is now compiled again
# with two channels per thread, giving results that agree with TM_RECV_CPT=2 and with the CPU engine. Where two
# channels per thread still do not fit (MACE-OMOL-0 extra large, 1024 channels: 512 threads x 164-226 registers), a
# layer whose C is a multiple of 128 is compiled once more with four (recv_wider), and the generic receiver
# (TM_JIT=0) runs in narrower blocks whose threads loop over channels. Spline and materialised (exact radial) weights.
# With neither wider form available, a receiver that cannot launch falls back to the generic kernels (#840).
RECV_SCRIPT = r'''
import sys
import numpy as np
from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import build_graph

device = sys.argv[2]
prog = sys.argv[3]  # the saved program (exported once, in the test process: about 15 s at 512 channels)
out = {}
for radial in ("", "exact"):
    kw = dict(radial="exact") if radial else {}
    tm = load(prog, device=device, precision="fp64", **kw)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    for k, v in tm.compute_graph(g).items():
        out[f"{radial or 'spline'}/{k}"] = v
np.savez(sys.argv[1], **out)
'''


def _run_recv(tmp_path, device, env_extra, hidden="512x0e+512x1o"):
    tag = "_".join(f"{k}{v}" for k, v in sorted(env_extra.items())) or "default"
    path = tmp_path / f"{device}_{tag}_{hidden.split('x')[0]}.npz"
    env = python_env()
    for k in list(env):
        if k.startswith(("TM_RECV_CPT", "TM_CONV_SPLIT", "TM_DEBUG", "TM_JIT", "TM_GRAPH")):
            env.pop(k)
    env.update(env_extra)
    prog = model_file((f"wide{hidden.split('x')[0]}",
                       dict(hidden=hidden, max_ell=3, correlation=2, num_interactions=2, seed=4)))
    result = run_python(RECV_SCRIPT, path, device, prog, cwd=ROOT, env=env, timeout=1800)
    return dict(np.load(path)), result.stderr


def test_fp64_receiver_falls_back_to_two_channels(tmp_path):
    got, err = _run_recv(tmp_path, "cuda", {"TM_DEBUG": "1"})
    assert "receiver kernels do not fit" in err
    # TM_RECV_CPT=2 widens every layer; the fallback only the ones that do not fit (here the exact-radial layer 1
    # receiver fits one channel per thread), so the summation order, and the last bit, can differ
    ref, _ = _run_recv(tmp_path, "cuda", {"TM_RECV_CPT": "2"})
    assert got.keys() == ref.keys()
    for k in got:
        scale = max(1.0, float(np.abs(ref[k]).max()))
        assert np.abs(got[k] - ref[k]).max() <= 1e-12 * scale, k
    cpu, _ = _run_recv(tmp_path, "cpu", {})
    for radial in ("spline", "exact"):
        for k in ("energy", "forces", "dE_dstrain"):
            a, b = got[f"{radial}/{k}"], cpu[f"{radial}/{k}"]
            scale = max(1.0, float(np.abs(b).max()))
            assert np.abs(a - b).max() <= 1e-9 * scale, (radial, k)


def test_fp64_receiver_without_a_wider_form_runs_the_generic_kernels(tmp_path):
    """257-512 channels that are not a multiple of 64 have neither the two- nor the four-channel form. Where such a
    layer's receiver kernels do not fit a block (300 channels on a B200: 512 threads x 252 registers), the layer runs
    on the generic kernels instead of failing its launch (#840), and agrees with the CPU engine."""
    hidden = "300x0e+300x1o"
    got, err = _run_recv(tmp_path, "cuda", {"TM_DEBUG": "1"}, hidden)
    cpu, _ = _run_recv(tmp_path, "cpu", {}, hidden)
    assert got.keys() == cpu.keys()
    for radial in ("spline", "exact"):
        for k in ("energy", "forces", "dE_dstrain"):
            a, b = got[f"{radial}/{k}"], cpu[f"{radial}/{k}"]
            scale = max(1.0, float(np.abs(b).max()))
            assert np.abs(a - b).max() <= 1e-9 * scale, (radial, k)
    if "receiver kernels do not fit 512 threads per block: generic kernels" not in err:
        pytest.skip("the 300-channel receiver kernels fit one block on this GPU, so the fallback did not run "
                    "(the results were checked against the CPU engine)")


@pytest.mark.slow  # the 1024-channel CPU reference takes several minutes
def test_fp64_receiver_falls_back_to_four_channels(tmp_path):
    """The NVRTC receiver with four channels per thread, and the generic receiver (TM_JIT=0) in blocks narrower than
    the channel count (each thread loops over channels; a 1024-thread block does not fit an SM), against the CPU."""
    hidden = "1024x0e+1024x1o"
    got, err = _run_recv(tmp_path, "cuda", {"TM_DEBUG": "1"}, hidden)
    assert "four channels per thread" in err
    generic, err = _run_recv(tmp_path, "cuda", {"TM_DEBUG": "1", "TM_JIT": "0", "TM_GRAPH": "0"}, hidden)
    assert "generic receiver blocks of 1024 threads do not fit an SM" in err
    cpu, _ = _run_recv(tmp_path, "cpu", {}, hidden)
    for res in (got, generic):
        assert res.keys() == cpu.keys()
        for radial in ("spline", "exact"):
            for k in ("energy", "forces", "dE_dstrain"):
                a, b = res[f"{radial}/{k}"], cpu[f"{radial}/{k}"]
                scale = max(1.0, float(np.abs(b).max()))
                assert np.abs(a - b).max() <= 1e-9 * scale, (radial, k)
