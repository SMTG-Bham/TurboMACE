"""CPU node operations (#307): the unfused ``GateOp`` (``TM_NL_FUSE=0``) with its per-op scratch and first-writer
store, ``ZblOp`` with the dV/dr kept from the forward, and the single-pass ``EnergyOp``.

The previous code is not in the tree, so the bit-for-bit claim against it is checked in a job that builds the base
and the candidate (``scratch/.../cmp307.py``); these tests pin what stays true in the tree: repeated calls, a call
after ``release_workspace`` and runs with different thread counts are bit-identical, the unfused gate agrees with
the fused ``nl_gate`` to rounding, and forces match central differences."""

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
tm = load(export_model(make_model(**VARIANTS[{name!r}])), precision={precision!r}, radial="exact")
g, _, _ = build_graph(sample_structures() * 2, tm.r_max, tm.species_of)
r1 = tm.compute_graph(g)
r2 = tm.compute_graph(g)
tm.engine.release_workspace()
r3 = tm.compute_graph(g)
out = {{}}
for tag, r in (("a", r1), ("b", r2), ("c", r3)):
    out[tag + "_energy"] = r["energy"]
    out[tag + "_forces"] = r["forces"]
    out[tag + "_virial"] = r["dE_dstrain"]
np.savez({out!r}, **out)
"""

CASES = ["nonlinear", "nonlinear_mixed", "agnesi_zbl", "plain_mace"]


def _run(tmp_path, name, precision, **env):
    from pathlib import Path

    out = tmp_path / ("run_" + "_".join([name, precision, *(f"{k}{v}" for k, v in sorted(env.items()))]) + ".npz")
    tests = str(Path(__file__).resolve().parents[2])
    e = python_env(env, remove=("TM_PROFILE", "TM_NL_FUSE", "OMP_NUM_THREADS"))
    e.update({k: str(v) for k, v in env.items()})
    run_python(SCRIPT.format(tests=tests, name=name, precision=precision, out=str(out)), env=e)
    return dict(np.load(out))


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", CASES)
def test_repeat_release_and_threads_are_bit_identical(tmp_path, name, precision):
    one = _run(tmp_path, name, precision, TM_NL_FUSE=0, OMP_NUM_THREADS=1)
    many = _run(tmp_path, name, precision, TM_NL_FUSE=0, OMP_NUM_THREADS=4)
    for k in ("energy", "forces", "virial"):
        for tag in ("b", "c"):  # second call (scratch and dV reused), call after release_workspace
            assert np.array_equal(one["a_" + k], one[tag + "_" + k]), (k, tag)
            assert np.array_equal(many["a_" + k], many[tag + "_" + k]), (k, tag)
        assert np.array_equal(one["a_" + k], many["a_" + k]), k


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("name", ["nonlinear", "nonlinear_mixed"])
def test_unfused_gate_matches_fused_nl_gate(tmp_path, name, precision):
    unfused = _run(tmp_path, name, precision, TM_NL_FUSE=0)
    fused = _run(tmp_path, name, precision, TM_NL_FUSE=1)
    rel = 1e-11 if precision == "fp64" else 2e-5
    for k in ("energy", "forces", "virial"):
        d = np.abs(unfused["a_" + k] - fused["a_" + k]).max()
        assert d <= rel * max(1.0, np.abs(fused["a_" + k]).max()), (k, d)


@pytest.mark.parametrize("name", ["nonlinear_mixed", "agnesi_zbl"])
def test_unfused_gate_and_zbl_forces_match_finite_differences(monkeypatch, name):
    from support.helpers import make_model, sample_structures
    from support.model_cases import VARIANTS
    from turbomace import load
    from turbomace.export.mace_export import export_model

    monkeypatch.setenv("TM_NL_FUSE", "0")
    tm = load(export_model(make_model(**VARIANTS[name])), radial="exact")
    at = sample_structures()[0]
    ref = tm.compute(at)["forces"]
    h = 1e-4
    for i in (0, len(at) - 1):
        for k in range(3):
            e = []
            for sgn in (1, -1):
                s = at.copy()
                s.positions[i, k] += sgn * h
                e.append(tm.compute(s, forces=False, stress=False)["energy"])
            fd = -(e[0] - e[1]) / (2 * h)
            assert abs(fd - ref[i, k]) < 1e-7 * max(1.0, np.abs(ref).max()), (i, k, fd, ref[i, k])
