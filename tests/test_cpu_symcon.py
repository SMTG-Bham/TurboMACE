"""CPU symmetric contraction kernels (#23): the depth-first walk in channel chunks (default), the whole-row
per-block kernel (TM_SYMCON_DFS=0) and the opt-in chunked per-block kernel (TM_SYMCON_DFS=0 TM_SYMCON_CHUNK=32)
agree.
The switches are read once per process, so each variant runs in its own process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = r"""
import json, sys
from helpers import make_model, sample_structures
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
    "corr4_l3": dict(hidden="8x0e+8x1o", max_ell=3, correlation=4),
    "hidden_l2": dict(hidden="16x0e+16x1o+16x2e", max_ell=2),
    "c24": dict(hidden="24x0e+24x1o", max_ell=3),  # walk chunk falls back to 8 channels
    "c96": dict(hidden="96x0e+96x1o", max_ell=3, correlation=[3, 2]),
}
VARIANTS = {
    "default": {},
    "walk_w8": {"TM_SYMCON_CHUNK": "8"},
    "walk_2nodes": {"TM_SYMCON_NODES": "2"},
    "walk_2nodes_w8": {"TM_SYMCON_NODES": "2", "TM_SYMCON_CHUNK": "8"},
    "chunked": {"TM_SYMCON_DFS": "0", "TM_SYMCON_CHUNK": "32"},
    "rows_default": {"TM_SYMCON_DFS": "0"},
    "rows": {"TM_SYMCON_DFS": "0", "TM_SYMCON_CHUNK": "0"},
}


def _run(kw, env_add, isa=None):
    tests = Path(__file__).resolve().parent
    env = os.environ.copy()
    for k in ("TM_SYMCON_DFS", "TM_SYMCON_CHUNK", "TM_SYMCON_NODES", "TM_PROFILE"):
        env.pop(k, None)
    env.update(env_add)
    if isa:
        env["TM_ISA"] = isa
    env["PYTHONPATH"] = str(tests) + os.pathsep + env.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", SCRIPT, json.dumps(kw)], env=env, capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("@@")][-1][2:])


@pytest.mark.parametrize("case", list(CASES))
def test_cpu_symcon_kernels_agree(case):
    out = {v: _run(CASES[case], env) for v, env in VARIANTS.items()}
    for v in VARIANTS:
        for p, rel in (("fp64", 1e-12), ("fp32", 2e-6)):
            for key in ("energy", "forces", "stress"):
                x, y = np.asarray(out[v][p][key]), np.asarray(out["rows"][p][key])
                assert np.abs(x - y).max() <= rel * max(1.0, np.abs(y).max()), (v, p, key, np.abs(x - y).max())
    # two same-element rows per walk (TM_SYMCON_NODES=2) repeat each row's arithmetic: bit-identical
    for a, b in (("walk_2nodes", "default"), ("walk_2nodes_w8", "walk_w8")):
        for p in ("fp64", "fp32"):
            for key in ("energy", "forces", "stress"):
                assert np.array_equal(np.asarray(out[a][p][key]), np.asarray(out[b][p][key])), (a, p, key)
