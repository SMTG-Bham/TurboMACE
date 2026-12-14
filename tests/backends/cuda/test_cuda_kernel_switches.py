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
    for name, path, set_name, energy_only in spec["jobs"]:
        tm = load(path, device="cuda", precision=precision)
        rows = []
        for ats in sets[set_name]:
            g, cells, pbcs = build_graph(ats, tm.r_max, tm.species_of)
            g = dataclasses.replace(g, version=next_graph_version())
            for _ in range(3):  # direct call, then (TM_GRAPH=1) capture and replay
                r = tm.compute_graph(g, cells=cells, pbc=pbcs)
                rows.append(np.concatenate([np.ravel(r[k]) for k in sorted(r)]))
            out["%s|%s|%s|keys" % (precision, name, set_name)] = np.array(sorted(r))
            if energy_only:
                r = tm.compute_graph(g, cells=cells, pbc=pbcs, forces=False, virial=False)
                rows.append(np.ravel(r["energy"]))
        for i, row in enumerate(rows):
            out["%s|%s|%s|%d" % (precision, name, set_name, i)] = row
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
                  | {"TM_GRAPH", "TM_FWD_JW", "TM_PROFILE"})


def _models(row):
    return [(name, model_file((f"{name}_s3", dict(_variant(name), seed=3)))) for name in row["models"]]


@functools.cache
def _child(env_items, jobs):
    """One child process: ``jobs`` ((name, model file, structure set, energy-only), ...) at both precisions under the
    inherited environment without any of the table's switches, plus ``env_items``. {key: array}."""
    result = os.path.join(os.path.dirname(_structures()), f"kernel_switch_{abs(hash((env_items, jobs)))}.npz")
    spec = dict(structures=_structures(), precisions=list(PRECISIONS), jobs=[list(j) for j in jobs], result=result)
    run_python(CHILD, json.dumps(spec), env=python_env(dict(env_items), remove=tuple(SWITCHES)),
               options=("-W", "ignore"), timeout=1800)
    with np.load(result) as f:
        return {k: f[k] for k in f.files}


def run(row, env):
    """The rows of ``row``'s models and structures under ``env``: {precision: [arrays, in the order models, graphs,
    calls]} and the output names per precision. One child per distinct environment: the rows that use an environment
    share it (their jobs are merged)."""
    want = tuple(sorted(env.items()))
    jobs = tuple(sorted({(n, p, r["structures"], bool(r.get("energy_only")))
                         for r in ROWS.values() for n, p in _models(r)
                         if want in {_env(r, "ref"), *(_env(r, "run", g) for g in ("0", "1"))}}))
    got = _child(want, jobs)
    rows, keys = {}, {}
    for precision in PRECISIONS:
        rows[precision] = []
        for name, _ in _models(row):
            prefix = f"{precision}|{name}|{row['structures']}|"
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
