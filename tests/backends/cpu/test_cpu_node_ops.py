"""CPU node operations (#307): the unfused ``GateOp`` (``TM_NL_FUSE=0``) with its per-op scratch and first-writer
store, ``ZblOp`` with the dV/dr kept from the forward, and the single-pass ``EnergyOp``.

The previous code is not in the tree, so the bit-for-bit claim against it is checked in a job that builds the base
and the candidate (``scratch/.../cmp307.py``); this test pins what stays true in the tree: repeated calls, a call
after ``release_workspace`` and runs with different thread counts are bit-identical. The unfused gate against the
fused ``nl_gate`` is tests/backends/test_kernel_nonlinear_gate.py::test_cpu_fused_matches_unfused."""

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

SCRIPT = r"""
import sys, numpy as np
sys.path.insert(0, {tests!r})
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph
out = {{}}
for name in {names!r}:
    prog = export_model(make_model(**VARIANTS[name]))
    for precision in ("fp64", "fp32"):
        tm = load(prog, precision=precision, radial="exact")
        g, _, _ = build_graph(sample_structures() * 2, tm.r_max, tm.species_of)
        r1 = tm.compute_graph(g)
        r2 = tm.compute_graph(g)
        tm.engine.release_workspace()
        r3 = tm.compute_graph(g)
        for tag, r in (("a", r1), ("b", r2), ("c", r3)):
            out[f"{{name}}/{{precision}}/{{tag}}_energy"] = r["energy"]
            out[f"{{name}}/{{precision}}/{{tag}}_forces"] = r["forces"]
            out[f"{{name}}/{{precision}}/{{tag}}_virial"] = r["dE_dstrain"]
np.savez({out!r}, **out)
"""

CASES = ["nonlinear_mixed", "agnesi_zbl"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Every case and precision with TM_NL_FUSE=0, on one and on four threads (one fresh process each)."""
    from pathlib import Path

    tests = str(Path(__file__).resolve().parents[2])
    out = {}
    for threads in ("1", "4"):
        path = tmp_path_factory.mktemp("node-ops") / f"threads{threads}.npz"
        env = python_env({"TM_NL_FUSE": "0", "OMP_NUM_THREADS": threads}, remove=("TM_PROFILE",))
        run_python(SCRIPT.format(tests=tests, names=CASES, out=str(path)), env=env)
        out[threads] = dict(np.load(path))
    return out


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", CASES)
def test_repeat_release_and_threads_are_bit_identical(runs, name, precision):
    one, many = runs["1"], runs["4"]
    for k in ("energy", "forces", "virial"):
        a = f"{name}/{precision}/a_{k}"
        for tag in ("b", "c"):  # second call (scratch and dV reused), call after release_workspace
            b = f"{name}/{precision}/{tag}_{k}"
            assert np.array_equal(one[a], one[b]), (k, tag)
            assert np.array_equal(many[a], many[b]), (k, tag)
        assert np.array_equal(one[a], many[a]), k
