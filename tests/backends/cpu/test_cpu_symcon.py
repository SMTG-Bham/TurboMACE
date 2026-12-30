"""CPU symmetric contraction kernels: the depth-first walk in channel chunks (default), the whole-row
per-block kernel (TM_SYMCON_DFS=0) and the opt-in chunked per-block kernel (TM_SYMCON_DFS=0 TM_SYMCON_CHUNK=32)
agree.
The switches are read once per process, so each setting runs in its own process, with every model of the file in it
(the models are exported once in the test process; the slow corr4_l3 runs only in its own test)."""

import json

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

SCRIPT = r"""
import json, sys
from support.helpers import sample_structures
from turbomace import load
result = {}
for name, path in json.loads(sys.argv[1]):
    out = result[name] = {}
    for p in ("fp64", "fp32"):
        res = load(path, precision=p).compute(sample_structures())
        out[p] = {k: res[k].tolist() for k in ("energy", "forces", "stress")}
print("@@" + json.dumps(result))
"""

CASES = {
    # correlation 4 at max_ell=2: 4 s and 0.8 GB to export; max_ell=3 needs 11 GB and 32 s (the Clebsch-Gordan
    # tensors), which killed the 7-16 GB GitHub runner, so that case is "slow"
    "corr4_l2": dict(hidden="8x0e+8x1o", max_ell=2, correlation=4),
    "corr4_l3": dict(hidden="8x0e+8x1o", max_ell=3, correlation=4),
    "hidden_l2": dict(hidden="16x0e+16x1o+16x2e", max_ell=2),
    "c24": dict(hidden="24x0e+24x1o", max_ell=3),  # walk chunk falls back to 8 channels
    "c96": dict(hidden="96x0e+96x1o", max_ell=3, correlation=[3, 2]),
}
VARIANTS = {
    "default": {},
    "chunked": {"TM_SYMCON_DFS": "0", "TM_SYMCON_CHUNK": "32"},
    "rows": {"TM_SYMCON_DFS": "0", "TM_SYMCON_CHUNK": "0"},
}
_RUNS = {}


def _run(name, env_add):
    """``name``'s results under ``env_add``. One fresh process per setting runs every model but the slow corr4_l3
    (which runs alone); a setting several tests use is run once per worker process."""
    from support.ab_runner import model_file

    group = ("corr4_l3",) if name == "corr4_l3" else tuple(n for n in MODELS if n != "corr4_l3")
    key = (group, tuple(sorted(env_add.items())))
    if key not in _RUNS:
        env = python_env(env_add, remove=("TM_SYMCON_DFS", "TM_SYMCON_CHUNK", "TM_SYMCON_TASKS", "TM_SYMCON_TABLE",
                                          "TM_SYMCON_REGACC", "TM_SYMCON_ALIGN", "TM_PROFILE"))
        r = run_python(SCRIPT, json.dumps([(n, model_file((n, MODELS[n]))) for n in group]), env=env)
        _RUNS[key] = json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("@@")][-1][2:])
    return _RUNS[key][name]


@pytest.mark.parametrize("case", [pytest.param(c, marks=pytest.mark.slow) if c == "corr4_l3" else c for c in CASES])
def test_cpu_symcon_kernels_agree(case):
    out = {v: _run(case, env) for v, env in VARIANTS.items()}
    for v in VARIANTS:
        for p, rel in (("fp64", 1e-12), ("fp32", 2e-6)):
            for key in ("energy", "forces", "stress"):
                x, y = np.asarray(out[v][p][key]), np.asarray(out["rows"][p][key])
                assert np.abs(x - y).max() <= rel * max(1.0, np.abs(y).max()), (v, p, key, np.abs(x - y).max())


def test_cpu_symcon_task_split_is_bit_identical():
    """TM_SYMCON_TASKS=n (default 8) sizes the dynamic grain from the node count and, below n nodes per thread, runs
    the walk over (node, channel chunk) tasks; 0 is the previous 16-node schedule, a huge n forces the task form.
    Each node's and chunk's arithmetic is unchanged, so all three give the same bits, here on several threads."""
    base = {"OMP_NUM_THREADS": "4"}
    ref = _run("c96", dict(base, TM_SYMCON_TASKS="0"))
    for tasks in (None, "1000000"):
        out = _run("c96", base if tasks is None else dict(base, TM_SYMCON_TASKS=tasks))
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (tasks, p, key)


@pytest.mark.parametrize(
    "case",
    [
        "c96",  # 32-channel chunks, three per row
        "c24",  # the default width falls back to 8 channels: the table is built for the chosen width
        "corr4_l2",  # correlation 4: a deeper walk
    ],
)
def test_cpu_symcon_chunk_table_is_bit_identical(case):
    """The walk's chunk-major coefficient table (default) holds the same values as the shared [slot][P][C]
    table (TM_SYMCON_TABLE=0) in another order and is read in the same arithmetic order: the same bits."""
    ref = _run(case, {"TM_SYMCON_TABLE": "0"})
    out = _run(case, {})
    for p in ("fp64", "fp32"):
        for key in ("energy", "forces", "stress"):
            assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (case, p, key)


# 128 channels: every walk width 8-64 divides C (in c96, 64 does not and the walk would fall back to the rows)
C128 = dict(hidden="128x0e+128x1o", max_ell=3, correlation=[3, 2])
MODELS = dict(CASES, c128=C128)


def test_cpu_symcon_chunk_width_is_bit_identical():
    """The walk's chunk width (TM_SYMCON_CHUNK=8/16/32/64) only changes how many channels one task carries:
    every channel's products and sums are lane-wise and in the same order, so all widths give the same bits. In
    AVX-512 builds this also compares the walk's 64-byte vectors with the 32-byte ones of 8 channels in fp32."""
    ref = _run("c128", {"TM_SYMCON_CHUNK": "32"})
    for w in ("8", "16", "64"):
        out = _run("c128", {"TM_SYMCON_CHUNK": w})
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (w, p, key)


@pytest.mark.parametrize(
    "case",
    [
        "c96",  # four output slots (0e + 1o), then one (0e)
        "corr4_l2",  # correlation 4: a deeper walk
        "hidden_l2",  # 0e + 1o + 2e: nine outputs, above kRegOut: accumulator rows either way
    ],
)
def test_cpu_symcon_register_accumulators_are_bit_identical(case):
    """The forward walk's register accumulators (default) add each output's pairs in the same walk order as
    the accumulator rows in memory (TM_SYMCON_REGACC=0): the same bits, also when forced on (=1)."""
    ref = _run(case, {"TM_SYMCON_REGACC": "0"})
    for ra in (None, "1"):
        out = _run(case, {} if ra is None else {"TM_SYMCON_REGACC": ra})
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (case, ra, p, key)


@pytest.mark.parametrize(
    "name,env",
    [
        ("c96", {}),  # 32-channel chunks; four output slots, then one
        ("corr4_l2", {}),  # correlation 4: a deeper walk
        ("hidden_l2", {}),  # nine outputs: accumulator rows in the forward walk
        ("c128", {"TM_SYMCON_CHUNK": "8"}),  # the narrowest and widest walk widths
        ("c128", {"TM_SYMCON_CHUNK": "64"}),
    ],
    ids=["c96", "corr4_l2", "hidden_l2", "c128_w8", "c128_w64"],
)
def test_cpu_symcon_aligned_buffers_are_bit_identical(name, env):
    """The walk's scratch rows and chunk-major coefficient table start on 64-byte lines (TM_SYMCON_ALIGN;
    default 3 = both). Only addresses change, so every setting gives the same bits as the plain addresses (=0)."""
    ref = _run(name, dict(env, TM_SYMCON_ALIGN="0"))
    for al in (None, "1", "2"):
        out = _run(name, env if al is None else dict(env, TM_SYMCON_ALIGN=al))
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (env, al, p, key)
