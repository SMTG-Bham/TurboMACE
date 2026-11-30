"""CPU symmetric contraction kernels (#23): the depth-first walk in channel chunks (default), the whole-row
per-block kernel (TM_SYMCON_DFS=0) and the opt-in chunked per-block kernel (TM_SYMCON_DFS=0 TM_SYMCON_CHUNK=32)
agree.
The switches are read once per process, so each variant runs in its own process."""

import json

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

SCRIPT = r"""
import json, sys
from support.helpers import make_model, sample_structures
from turbomace import load
from turbomace.export.mace_export import export_model
kw = json.loads(sys.argv[1])
prog = export_model(make_model(**kw))
out = {}
for p in ("fp64", "fp32"):
    res = load(prog, precision=p).compute(sample_structures())
    out[p] = {k: res[k].tolist() for k in ("energy", "forces", "stress")}
print("@@" + json.dumps(out))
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


def _run(kw, env_add):
    """One fresh process per (model, settings); a setting several tests use is run once per module."""
    key = (json.dumps(kw, sort_keys=True), tuple(sorted(env_add.items())))
    if key not in _RUNS:
        env = python_env(env_add, remove=("TM_SYMCON_DFS", "TM_SYMCON_CHUNK", "TM_SYMCON_TASKS", "TM_SYMCON_TABLE",
                                          "TM_SYMCON_REGACC", "TM_SYMCON_ALIGN", "TM_PROFILE"))
        r = run_python(SCRIPT, json.dumps(kw), env=env)
        _RUNS[key] = json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("@@")][-1][2:])
    return _RUNS[key]


@pytest.mark.parametrize("case", [pytest.param(c, marks=pytest.mark.slow) if c == "corr4_l3" else c for c in CASES])
def test_cpu_symcon_kernels_agree(case):
    out = {v: _run(CASES[case], env) for v, env in VARIANTS.items()}
    for v in VARIANTS:
        for p, rel in (("fp64", 1e-12), ("fp32", 2e-6)):
            for key in ("energy", "forces", "stress"):
                x, y = np.asarray(out[v][p][key]), np.asarray(out["rows"][p][key])
                assert np.abs(x - y).max() <= rel * max(1.0, np.abs(y).max()), (v, p, key, np.abs(x - y).max())


def test_cpu_symcon_task_split_is_bit_identical():
    """TM_SYMCON_TASKS=n (default 8) sizes the dynamic grain from the node count and, below n nodes per thread, runs
    the walk over (node, channel chunk) tasks; 0 is the previous 16-node schedule, a huge n forces the task form.
    Each node's and chunk's arithmetic is unchanged, so all three give the same bits, here on several threads."""
    kw = CASES["c96"]
    base = {"OMP_NUM_THREADS": "4"}
    ref = _run(kw, dict(base, TM_SYMCON_TASKS="0"))
    for tasks in (None, "1000000"):
        out = _run(kw, base if tasks is None else dict(base, TM_SYMCON_TASKS=tasks))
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
    """The walk's chunk-major coefficient table (#305, default) holds the same values as the shared [slot][P][C]
    table (TM_SYMCON_TABLE=0) in another order and is read in the same arithmetic order: the same bits."""
    ref = _run(CASES[case], {"TM_SYMCON_TABLE": "0"})
    out = _run(CASES[case], {})
    for p in ("fp64", "fp32"):
        for key in ("energy", "forces", "stress"):
            assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (case, p, key)


# 128 channels: every walk width 8-64 divides C (in c96, 64 does not and the walk would fall back to the rows)
C128 = dict(hidden="128x0e+128x1o", max_ell=3, correlation=[3, 2])


def test_cpu_symcon_chunk_width_is_bit_identical():
    """The walk's chunk width (TM_SYMCON_CHUNK=8/16/32/64, #306) only changes how many channels one task carries:
    every channel's products and sums are lane-wise and in the same order, so all widths give the same bits."""
    ref = _run(C128, {"TM_SYMCON_CHUNK": "32"})
    for w in ("8", "16", "64"):
        out = _run(C128, {"TM_SYMCON_CHUNK": w})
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
    """The forward walk's register accumulators (#306, default) add each output's pairs in the same walk order as
    the accumulator rows in memory (TM_SYMCON_REGACC=0): the same bits, also when forced on (=1)."""
    ref = _run(CASES[case], {"TM_SYMCON_REGACC": "0"})
    for ra in (None, "1"):
        out = _run(CASES[case], {} if ra is None else {"TM_SYMCON_REGACC": ra})
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (case, ra, p, key)


@pytest.mark.parametrize(
    "kw,env",
    [
        (CASES["c96"], {}),  # 32-channel chunks; four output slots, then one
        (CASES["corr4_l2"], {}),  # correlation 4: a deeper walk
        (CASES["hidden_l2"], {}),  # nine outputs: accumulator rows in the forward walk
        (C128, {"TM_SYMCON_CHUNK": "8"}),  # the narrowest and widest walk widths
        (C128, {"TM_SYMCON_CHUNK": "64"}),
    ],
    ids=["c96", "corr4_l2", "hidden_l2", "c128_w8", "c128_w64"],
)
def test_cpu_symcon_aligned_buffers_are_bit_identical(kw, env):
    """The walk's scratch rows and chunk-major coefficient table start on 64-byte lines (TM_SYMCON_ALIGN, #505;
    default 3 = both). Only addresses change, so every setting gives the same bits as the plain addresses (=0)."""
    ref = _run(kw, dict(env, TM_SYMCON_ALIGN="0"))
    for al in (None, "1", "2"):
        out = _run(kw, env if al is None else dict(env, TM_SYMCON_ALIGN=al))
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (env, al, p, key)
