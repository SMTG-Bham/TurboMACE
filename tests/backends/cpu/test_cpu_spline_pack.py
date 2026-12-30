"""Packed fp64 spline table on the CPU (TM_SPLINE_PACK): rows of [double A, double B, float C, float D]
(24 bytes per column instead of 32). The grid search and the stored-table error include the float rounding of C and
D, so the packed table meets spline_tol like the double one; results change at the level of the spline tolerance
(another grid), not beyond the fp64 accuracy targets. TM_SPLINE_PACK=0 is the double table of main. fp32 is unchanged.
The knot continuity of the packed rows and the lossless copy are checked in tests/native/spline_accuracy_test.cpp.
"""
import json

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

CHILD = r"""
import json, sys, warnings
import numpy as np
from support.model_cases import VARIANTS
from support.helpers import sample_structures
from turbomace import load
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
warnings.simplefilter("ignore")
variant, precision, radial, tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
structs = sample_structures()
tm = load(export_model(make_model(**VARIANTS[variant])), radial=radial, precision=precision, spline_tol=tol)
r = tm.compute(structs, forces=True, stress=True)
print("RESULT" + json.dumps({"e": np.ravel(r["energy"]).tolist(), "f": np.ravel(r["forces"]).tolist(),
      "s": np.ravel(r["stress"]).tolist(), "n": [len(s) for s in structs],
      "serr": float(tm.spline_error) if radial == "spline" else 0.0, "notices": list(tm.notices)}))
"""


@pytest.fixture(autouse=True)
def cubic_tables(monkeypatch):
    """Packed rows are a layout of the cubic tables."""
    monkeypatch.setenv("TM_BSPLINE", "0")


def run(variant, precision="fp64", radial="spline", tol=1e-7, pack=True):
    env = python_env({} if pack else {"TM_SPLINE_PACK": "0"}, remove=("TM_SPLINE_PACK",))
    p = run_python(CHILD, variant, precision, radial, tol, env=env)
    out = json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0][6:])
    return {k: np.array(v) if k in ("e", "f", "s", "n") else v for k, v in out.items()}


@pytest.mark.parametrize("variant", ["residual", "agnesi_zbl", "soft_transform", "density", "gaussian_basis"])
def test_packed_table_meets_the_tolerance_and_the_fp64_targets(variant):
    packed, double, exact = run(variant), run(variant, pack=False), run(variant, radial="exact")
    assert not any("packed fp64" in n for n in packed["notices"])  # the default tolerance keeps the packed table
    assert 0 < packed["serr"] <= 1e-7 and double["serr"] <= 1e-7
    # against the exact radial MLP: no worse than the double table, up to the fp64 targets of docs/accuracy.md
    # (energy 5e-10 eV/atom, forces 1e-6 eV/A, stress 1e-8; relative to the size of the synthetic forces)
    for key, target, per in (("e", 5e-10, packed["n"]), ("f", 1e-6, 1), ("s", 1e-8, 1)):
        scale = np.maximum(1.0, np.abs(exact[key]))
        d_pack = np.max(np.abs(packed[key] - exact[key]) / per / scale)
        d_double = np.max(np.abs(double[key] - exact[key]) / per / scale)
        assert d_pack <= max(target, 1.5 * d_double), (key, d_pack, d_double)
    # against the double table: within the tolerance-level difference of two spline grids
    assert np.max(np.abs(packed["e"] - double["e"]) / packed["n"]) <= 5e-10
    assert np.max(np.abs(packed["f"] - double["f"]) / np.maximum(1.0, np.abs(double["f"]))) <= 1e-6


def test_tolerance_below_the_float_floor_falls_back_to_the_double_table():
    packed, double = run("residual", tol=1e-12), run("residual", tol=1e-12, pack=False)
    assert sum("packed fp64 table" in n for n in packed["notices"]) >= 1
    assert not any("packed fp64" in n for n in double["notices"])
    for key in ("e", "f", "s"):  # the refused table is the double table: bit-identical results
        assert packed[key].tobytes() == double[key].tobytes()
    assert packed["serr"] == double["serr"]


def test_fp32_is_unchanged():
    a, b = run("residual", precision="fp32"), run("residual", precision="fp32", pack=False)
    for key in ("e", "f", "s"):
        assert a[key].tobytes() == b[key].tobytes()
    assert a["serr"] == b["serr"]
