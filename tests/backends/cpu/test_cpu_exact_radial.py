"""CPU exact radial MLP materialised by batched GEMMs, and the batched spline-table build (#23 follow-up).

The switches (TM_REX, TM_REX_MB, TM_TABLE_BATCH, TM_TABLE_LEVEL, TM_TABLE_PAR, TM_TABLE_SIMD) are read once per process, so each
setting runs in its own subprocess (every model and precision of that setting in one process, each model exported once
for the module) and the results are compared here: the batched paths reorder floating-point sums only.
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
from support.helpers import sample_structures
from turbomace import load
warnings.simplefilter("ignore")
results = {}
for name, path, radial, precision in json.loads(sys.argv[1]):
    tm = load(path, radial=radial, precision=precision)
    out = []
    for at in sample_structures():
        r = tm.compute(at, forces=True, stress=True)
        out.append({"e": float(np.sum(r["energy"])), "f": np.asarray(r["forces"]).tolist(),
                    "s": np.asarray(r["stress"]).tolist()})
    results[f"{name}/{radial}/{precision}"] = out
print("RESULT" + json.dumps(results))
"""

EXACT = ["density", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed", "chebyshev_basis", "gaussian_basis"]
TABLES = ["residual", "agnesi_zbl", "soft_transform", "nonlinear"]
SWITCHED = ["residual", "agnesi_zbl"]
EXACT_JOBS = [(v, "exact", p) for v in EXACT for p in ("fp64", "fp32")]
# each setting: the (variant, radial, precision) runs whose results the tests below compare
SETTINGS = {
    "default": ({}, EXACT_JOBS + [(v, "spline", "fp64") for v in TABLES]),
    "per_edge": ({"TM_REX": "0"}, EXACT_JOBS),
    "over_budget": ({"TM_REX_MB": "0"}, EXACT_JOBS),
    "per_distance": ({"TM_TABLE_BATCH": "0"}, [(v, "spline", "fp64") for v in TABLES]),
    "serial_search": ({"TM_TABLE_LEVEL": "0", "TM_TABLE_PAR": "0", "TM_TABLE_SIMD": "0"},
                      [(v, "spline", "fp64") for v in SWITCHED]),
}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """``get(setting)``: the results of one setting, computed once per module."""
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("exact-radial")
    paths = {}
    for name in dict.fromkeys(EXACT + TABLES):
        paths[name] = str(directory / f"{name}.tmace")
        export_model(make_model(**VARIANTS[name])).save(paths[name])
    cache = {}

    def get(setting):
        if setting not in cache:
            env, jobs = SETTINGS[setting]
            code = CHILD % {"tests": str(ROOT / "tests")}
            p = run_python(code, json.dumps([(v, paths[v], radial, prec) for v, radial, prec in jobs]),
                           env=python_env(env))
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0]
            cache[setting] = json.loads(line[6:])
        return cache[setting]

    return get


def close(a, b, tol_e, tol_f):
    for x, y in zip(a, b):
        assert abs(x["e"] - y["e"]) <= tol_e * max(1.0, abs(y["e"]))
        assert np.allclose(x["f"], y["f"], rtol=0, atol=tol_f * max(1.0, np.abs(y["f"]).max()))
        assert np.allclose(x["s"], y["s"], rtol=0, atol=tol_f * max(1.0, np.abs(y["s"]).max()))


@pytest.mark.parametrize("variant", EXACT)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_materialised_exact_matches_per_edge(results, variant, precision):
    """Materialised weights (default) against the per-edge evaluation (TM_REX=0) and the over-budget path."""
    # fp32: the materialised MLP runs in float (as CUDA fp32), the per-edge path in float64 rounded to float; the
    # fp32 contract against mace-torch is 2e-5 eV/atom and 2e-4 eV/A (these are whole-structure energies)
    tol = (1e-11, 1e-10) if precision == "fp64" else (2e-5, 2e-4)
    key = f"{variant}/exact/{precision}"
    ref = results("per_edge")[key]
    close(results("default")[key], ref, *tol)
    close(results("over_budget")[key], ref, *tol)  # over the budget: per edge


@pytest.mark.parametrize("variant", TABLES)
def test_batched_table_build_matches_per_distance(results, variant):
    """Spline tables built from batched GEMMs against the per-distance build (TM_TABLE_BATCH=0)."""
    key = f"{variant}/spline/fp64"
    close(results("default")[key], results("per_distance")[key], 1e-10, 1e-8)


@pytest.mark.parametrize("variant", SWITCHED)
def test_table_search_and_alloc_switches_bit_identical(results, variant):
    """Level-synchronous interval search (TM_TABLE_LEVEL) and the uninitialised table fill (TM_TABLE_PAR) change
    only the task order: the same evaluations and maxima, so bit-identical tables and results."""
    key = f"{variant}/spline/fp64"
    assert results("default")[key] == results("serial_search")[key]
