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
    "walk_w8": {"TM_SYMCON_CHUNK": "8"},
    "chunked": {"TM_SYMCON_DFS": "0", "TM_SYMCON_CHUNK": "32"},
    "rows_default": {"TM_SYMCON_DFS": "0"},
    "rows": {"TM_SYMCON_DFS": "0", "TM_SYMCON_CHUNK": "0"},
}


def _run(kw, env_add, isa=None):
    env = python_env(env_add, remove=("TM_SYMCON_DFS", "TM_SYMCON_CHUNK", "TM_SYMCON_TASKS", "TM_SYMCON_TABLE", "TM_SYMCON_REGACC", "TM_PROFILE"))
    if isa:
        env["TM_ISA"] = isa
    r = run_python(SCRIPT, json.dumps(kw), env=env)
    return json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("@@")][-1][2:])


@pytest.mark.parametrize("case", [pytest.param(c, marks=pytest.mark.slow) if c == "corr4_l3" else c for c in CASES])
def test_cpu_symcon_kernels_agree(case):
    out = {v: _run(CASES[case], env) for v, env in VARIANTS.items()}
    for v in VARIANTS:
        for p, rel in (("fp64", 1e-12), ("fp32", 2e-6)):
            for key in ("energy", "forces", "stress"):
                x, y = np.asarray(out[v][p][key]), np.asarray(out["rows"][p][key])
                assert np.abs(x - y).max() <= rel * max(1.0, np.abs(y).max()), (v, p, key, np.abs(x - y).max())


@pytest.mark.parametrize("variant", ["default", "rows"])
def test_cpu_symcon_task_split_is_bit_identical(variant):
    """TM_SYMCON_TASKS=n (default 8) sizes the dynamic grain from the node count and, below n nodes per thread, runs
    the walk over (node, channel chunk) tasks; 0 is the previous 16-node schedule, a huge n forces the task form.
    Each node's and chunk's arithmetic is unchanged, so all three give the same bits, here on several threads."""
    kw = CASES["c96"]
    base = dict(VARIANTS[variant], OMP_NUM_THREADS="4")
    ref = _run(kw, dict(base, TM_SYMCON_TASKS="0"))
    for tasks in (None, "1000000"):
        out = _run(kw, base if tasks is None else dict(base, TM_SYMCON_TASKS=tasks))
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (variant, tasks, p, key)


@pytest.mark.parametrize(
    "case,variant",
    [
        ("c96", "default"),  # 32-channel chunks, three per row
        ("c96", "walk_w8"),  # TM_SYMCON_CHUNK=8: the table is built for the chosen width
        ("c24", "default"),  # the default width falls back to 8 channels
        ("corr4_l2", "default"),  # correlation 4: a deeper walk
        ("c96", "tasks"),  # (node, chunk) tasks on several threads
        ("c96", "rows"),  # row kernels: no chunk-major table is built
    ],
)
def test_cpu_symcon_chunk_table_is_bit_identical(case, variant):
    """The walk's chunk-major coefficient table (#305, default) holds the same values as the shared [slot][P][C]
    table (TM_SYMCON_TABLE=0) in another order and is read in the same arithmetic order: the same bits."""
    base = {"tasks": {"OMP_NUM_THREADS": "4", "TM_SYMCON_TASKS": "1000000"}}.get(variant, VARIANTS.get(variant, {}))
    ref = _run(CASES[case], dict(base, TM_SYMCON_TABLE="0"))
    out = _run(CASES[case], base)
    for p in ("fp64", "fp32"):
        for key in ("energy", "forces", "stress"):
            assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (case, variant, p, key)


# 128 channels: every walk width 8-64 divides C (in c96, 64 does not and the walk would fall back to the rows)
C128 = dict(hidden="128x0e+128x1o", max_ell=3, correlation=[3, 2])


@pytest.mark.parametrize("regacc", ["default", "0"])
def test_cpu_symcon_chunk_width_is_bit_identical(regacc):
    """The walk's chunk width (TM_SYMCON_CHUNK=8/16/32/64, #306) only changes how many channels one task carries:
    every channel's products and sums are lane-wise and in the same order, so all widths give the same bits."""
    base = {} if regacc == "default" else {"TM_SYMCON_REGACC": regacc}
    ref = _run(C128, dict(base, TM_SYMCON_CHUNK="32"))
    for w in ("8", "16", "64"):
        out = _run(C128, dict(base, TM_SYMCON_CHUNK=w))
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (regacc, w, p, key)


@pytest.mark.parametrize(
    "case,variant",
    [
        ("c96", "default"),  # four output slots (0e + 1o), then one (0e)
        ("c96", "walk_w8"),
        ("c24", "default"),  # the default width falls back to 8 channels
        ("corr4_l2", "default"),  # correlation 4: a deeper walk
        ("c96", "tasks"),  # (node, chunk) tasks on several threads
        ("hidden_l2", "default"),  # 0e + 1o + 2e: nine outputs, above kRegOut: accumulator rows either way
    ],
)
def test_cpu_symcon_register_accumulators_are_bit_identical(case, variant):
    """The forward walk's register accumulators (#306, default) add each output's pairs in the same walk order as
    the accumulator rows in memory (TM_SYMCON_REGACC=0): the same bits, also when forced on (=1)."""
    base = {"tasks": {"OMP_NUM_THREADS": "4", "TM_SYMCON_TASKS": "1000000"}}.get(variant, VARIANTS.get(variant, {}))
    ref = _run(CASES[case], dict(base, TM_SYMCON_REGACC="0"))
    for ra in (None, "1"):
        out = _run(CASES[case], base if ra is None else dict(base, TM_SYMCON_REGACC=ra))
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[p][key]), np.asarray(ref[p][key])), (case, variant, ra, p, key)
