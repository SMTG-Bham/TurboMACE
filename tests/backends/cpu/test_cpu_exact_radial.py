"""CPU exact radial MLP materialised by batched GEMMs, and the batched spline-table build (#23 follow-up).

The switches (TM_REX, TM_REX_MB, TM_TABLE_BATCH, TM_TABLE_LEVEL, TM_TABLE_PAR, TM_TABLE_SIMD) are read once per process, so each variant runs in its own
subprocess and the results are compared here: the batched paths reorder floating-point sums only.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python

ROOT = Path(__file__).resolve().parents[3]

CHILD = r"""
import json, sys, warnings
import numpy as np
sys.path.insert(0, %(tests)r)
from support.helpers import make_model, sample_structures
from support.model_cases import VARIANTS
from turbomace import load
from turbomace.export.mace_export import export_model
warnings.simplefilter("ignore")
kw = dict(VARIANTS[%(variant)r]); zs = kw.get("zs", (1, 6, 8))
prog = export_model(make_model(**kw))
tm = load(prog, radial=%(radial)r, precision=%(precision)r)
out = []
for at in sample_structures(zs):
    r = tm.compute(at, forces=True, stress=True)
    out.append({"e": float(np.sum(r["energy"])), "f": np.asarray(r["forces"]).tolist(),
                "s": np.asarray(r["stress"]).tolist()})
print("RESULT" + json.dumps(out))
"""


def run(variant, radial, precision, env):
    code = CHILD % {"tests": str(ROOT / "tests"), "variant": variant, "radial": radial, "precision": precision}
    p = run_python(code, env=python_env(env))
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0]
    return json.loads(line[6:])


def close(a, b, tol_e, tol_f):
    for x, y in zip(a, b):
        assert abs(x["e"] - y["e"]) <= tol_e * max(1.0, abs(y["e"]))
        assert np.allclose(x["f"], y["f"], rtol=0, atol=tol_f * max(1.0, np.abs(y["f"]).max()))
        assert np.allclose(x["s"], y["s"], rtol=0, atol=tol_f * max(1.0, np.abs(y["s"]).max()))


@pytest.mark.parametrize("variant", ["density", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed",
                                     "chebyshev_basis", "gaussian_basis"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_materialised_exact_matches_per_edge(variant, precision):
    """Materialised weights (default) against the per-edge evaluation (TM_REX=0) and the over-budget path."""
    # fp32: the materialised MLP runs in float (as CUDA fp32), the per-edge path in float64 rounded to float; the
    # fp32 contract against mace-torch is 2e-5 eV/atom and 2e-4 eV/A (these are whole-structure energies)
    tol = (1e-11, 1e-10) if precision == "fp64" else (2e-5, 2e-4)
    ref = run(variant, "exact", precision, {"TM_REX": "0"})
    close(run(variant, "exact", precision, {}), ref, *tol)
    close(run(variant, "exact", precision, {"TM_REX_MB": "0"}), ref, *tol)  # over the budget: per edge


@pytest.mark.parametrize("variant", ["residual", "density", "nonlinear_mixed", "att_mixed"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_reads_materialised_weights_in_place(variant, precision):
    """The conv reads the materialised exact weights where they are stored (#291; TM_CONV_INPLACE=0 copies each
    edge's row into scratch): the same values, so bit-identical; the spline path keeps its copy."""
    for radial in ("exact", "spline"):
        assert run(variant, radial, precision, {}) == run(variant, radial, precision, {"TM_CONV_INPLACE": "0"}), radial


@pytest.mark.parametrize("variant", ["residual", "agnesi_zbl", "soft_transform", "nonlinear"])
def test_batched_table_build_matches_per_distance(variant):
    """Spline tables built from batched GEMMs against the per-distance build (TM_TABLE_BATCH=0)."""
    ref = run(variant, "spline", "fp64", {"TM_TABLE_BATCH": "0"})
    close(run(variant, "spline", "fp64", {}), ref, 1e-10, 1e-8)


@pytest.mark.parametrize("variant", ["residual", "agnesi_zbl"])
def test_table_search_and_alloc_switches_bit_identical(variant):
    """Level-synchronous interval search (TM_TABLE_LEVEL) and the uninitialised table fill (TM_TABLE_PAR) change
    only the task order: the same evaluations and maxima, so bit-identical tables and results."""
    ref = run(variant, "spline", "fp64", {"TM_TABLE_LEVEL": "0", "TM_TABLE_PAR": "0", "TM_TABLE_SIMD": "0"})
    assert run(variant, "spline", "fp64", {}) == ref
