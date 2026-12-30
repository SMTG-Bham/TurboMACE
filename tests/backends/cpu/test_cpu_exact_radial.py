"""CPU exact radial MLP: the last layer per block of edges, the weights materialised by batched GEMMs
(TM_REX_BLOCK=0), and the batched build of cubic spline tables (TM_BSPLINE=0).

The switches (TM_REX, TM_REX_BLOCK, TM_REX_ROWS, TM_REX_KERNEL, TM_REX_MB, TM_CONV_INPLACE, TM_TABLE_BATCH,
TM_TABLE_LEVEL, TM_TABLE_PAR, TM_GRID_NEIGHBOUR) are read once per process, so each setting runs in its own subprocess
(every model and precision of that setting in one process, each model exported once for the module) and the results are
compared here: the batched paths reorder floating-point sums only.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from support.process_helpers import python_env, run_python
from support.isa_helpers import isa_params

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
INPLACE = ["residual", "density", "nonlinear_mixed", "att_mixed"]
EXACT_JOBS = [(v, "exact", p) for v in EXACT for p in ("fp64", "fp32")]
INPLACE_EXACT = [(v, "exact", p) for v in INPLACE for p in ("fp64", "fp32")]
INPLACE_JOBS = INPLACE_EXACT + [(v, "spline", p) for v in INPLACE for p in ("fp64", "fp32")]
CUBIC = {"TM_BSPLINE": "0", "TM_GRID_NEIGHBOUR": "0"}  # searched level by level
# each setting: the (variant, radial, precision) runs whose results the tests below compare
SETTINGS = {
    "default": ({}, list(dict.fromkeys(EXACT_JOBS + INPLACE_JOBS))),
    "per_edge": ({"TM_REX": "0"}, EXACT_JOBS),
    "materialised": ({"TM_REX_BLOCK": "0"}, list(dict.fromkeys(EXACT_JOBS + INPLACE_EXACT))),
    "inplace_copy": ({"TM_CONV_INPLACE": "0"}, INPLACE_JOBS),
    "materialised_inplace_copy": ({"TM_REX_BLOCK": "0", "TM_CONV_INPLACE": "0"}, INPLACE_EXACT),
    "batched": (CUBIC, [(v, "spline", "fp64") for v in TABLES]),
    "per_distance": ({**CUBIC, "TM_TABLE_BATCH": "0"}, [(v, "spline", "fp64") for v in TABLES]),
    "serial_search": ({**CUBIC, "TM_TABLE_LEVEL": "0", "TM_TABLE_PAR": "0"},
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
    for name in dict.fromkeys(EXACT + TABLES + INPLACE):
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
    """The blocked last layer (default) and the materialised weights (TM_REX_BLOCK=0) against the per-edge
    evaluation (TM_REX=0)."""
    # fp32: the batched MLP runs in float (as CUDA fp32), the per-edge path in float64 rounded to float; the
    # fp32 contract against mace-torch is 2e-5 eV/atom and 2e-4 eV/A (these are whole-structure energies)
    tol = (1e-11, 1e-10) if precision == "fp64" else (2e-5, 2e-4)
    key = f"{variant}/exact/{precision}"
    ref = results("per_edge")[key]
    close(results("default")[key], ref, *tol)
    close(results("materialised")[key], ref, *tol)



# The blocked path. Each model is exported once; every switch setting gets one fresh process that runs all
# models on a plain neighbour list and on one with a 0.6 A skin (edges past the cutoff, which the blocks leave out).
BLOCK_CASES = ["residual", "density", "agnesi_zbl", "no_apply_cutoff", "nonlinear_mixed", "chebyshev_basis"]

BLOCK_SCRIPT = r'''
import sys, warnings
import numpy as np
from support.helpers import sample_structures
from turbomace import load
from turbomace.neighbors import build_graph

warnings.simplefilter("ignore")
out = {}
for precision in ("fp64", "fp32"):
    for name, path, zs in CASES:
        tm = load(path, radial="exact", precision=precision)
        for skin in (0.0, 0.6):
            g, _, _ = build_graph(sample_structures(zs), tm.r_max + skin, tm.species_of)
            for k, v in tm.compute_graph(g, node_energy=True).items():
                out[f"{precision}/{name}/skin{skin}/{k}"] = v
        assert not tm.notices, tm.notices
np.savez(sys.argv[1], **out)
'''


@pytest.fixture(scope="module")
def block_programs(tmp_path_factory):
    from support.helpers import make_model
    from support.model_cases import VARIANTS
    from turbomace.export.mace_export import export_model

    directory = tmp_path_factory.mktemp("rex-programs")
    cases = []
    for name in BLOCK_CASES:
        kw = dict(VARIANTS[name])
        path = directory / f"{name}.tmace"
        export_model(make_model(**kw)).save(str(path))
        cases.append((name, str(path), tuple(kw.get("zs", (1, 6, 8)))))
    return cases


_BLOCK_RUNS = {}


def run_block(tmp_path, cases, env):
    """Every case at both precisions in one fresh process with ``env``; made once per worker process."""
    key = tuple(sorted(env.items()))
    if key not in _BLOCK_RUNS:
        path = tmp_path / f"rex_{len(_BLOCK_RUNS)}.npz"
        run_python(BLOCK_SCRIPT.replace("CASES", repr(cases)), path, cwd=ROOT, env=python_env(env), timeout=1800)
        _BLOCK_RUNS[key] = dict(np.load(path))
    return _BLOCK_RUNS[key]


def same_bits(a, b, what):
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), (k, what, float(np.abs(a[k] - b[k]).max()))


def close_block(a, b, rtol):
    """``rtol``: {precision: relative tolerance}."""
    assert a.keys() == b.keys()
    for k in a:
        scale = max(1.0, float(np.abs(b[k]).max()))
        assert np.abs(a[k] - b[k]).max() <= rtol[k.split("/")[0]] * scale, (k, float(np.abs(a[k] - b[k]).max()) / scale)


@pytest.mark.parametrize("isa", isa_params())
def test_blocked_exact_kernel_same_bits_for_any_blocks_and_threads(tmp_path, block_programs, isa):
    """The last layer on the packed-weight kernel (TM_REX_KERNEL=1, the default in the v3 and v4 builds): every
    weight is one fixed sum whatever rows share its matrix product, so neither the block size (TM_REX_ROWS) nor the
    thread count changes a bit, with the fused receiver pass and with the sender pass (TM_CONV_FUSE=0, blocks by
    sender), in each ISA build, fp64 and fp32 (in one process)."""
    env = {"TM_ISA": isa, "TM_REX_KERNEL": "1", "OMP_NUM_THREADS": "4"}
    ref = run_block(tmp_path, block_programs, env)
    for extra in ({"TM_REX_ROWS": "1"}, {"TM_REX_ROWS": "5"}, {"TM_REX_ROWS": "0"}, {"OMP_NUM_THREADS": "1"},
                  {"OMP_NUM_THREADS": "16"}):
        same_bits(run_block(tmp_path, block_programs, {**env, **extra}), ref, extra)
    env["TM_CONV_FUSE"] = "0"
    ref = run_block(tmp_path, block_programs, env)
    for extra in ({"TM_REX_ROWS": "5"}, {"OMP_NUM_THREADS": "1"}):
        same_bits(run_block(tmp_path, block_programs, {**env, **extra}), ref, ("unfused", extra))


@pytest.mark.parametrize("isa", isa_params())
def test_blocked_exact_against_materialised(tmp_path, block_programs, isa):
    """The blocked path against the materialised weights (TM_REX_BLOCK=0), to rounding: the default (vector
    activations in the hidden layers; last layer on the kernel in the v3 and v4 builds, through the BLAS in the
    baseline build), and the BLAS last layer with scalar activations, which repeats the materialised path's sums
    over other row sets (bit-identical only where the BLAS rounds a row independently of the other rows of its
    call, so not asserted). The BLAS path keeps its bits across thread counts, since a block follows from the graph
    alone. No per-edge fallback: a model over the old budget (TM_REX_BLOCK=0 with TM_REX_MB=0) takes the blocked
    path, bit for bit. Also covers TM_REX_BLOCK=0 alone for test_cpu_exact_radial_partial_fusion (#740)."""
    env = {"TM_ISA": isa, "OMP_NUM_THREADS": "4"}
    got = run_block(tmp_path, block_programs, env)
    close_block(got, run_block(tmp_path, block_programs, {**env, "TM_REX_BLOCK": "0"}),
                {"fp64": 1e-12, "fp32": 2e-5})
    blas = {**env, "TM_REX_KERNEL": "0", "TM_ACT_SIMD": "0"}
    got_blas = run_block(tmp_path, block_programs, blas)
    close_block(got_blas, run_block(tmp_path, block_programs, {**blas, "TM_REX_BLOCK": "0"}),
                {"fp64": 1e-13, "fp32": 2e-5})
    same_bits(run_block(tmp_path, block_programs, {**blas, "OMP_NUM_THREADS": "1"}), got_blas, "threads")
    over = {**env, "TM_REX_BLOCK": "0", "TM_REX_MB": "0"}
    same_bits(run_block(tmp_path, block_programs, over), got, "over the budget")


@pytest.mark.parametrize("variant", INPLACE)
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_conv_reads_materialised_weights_in_place(results, variant, precision):
    """The conv reads the exact weights where they are (TM_CONV_INPLACE=0 copies each edge's row into
    scratch): the materialised arrays (TM_REX_BLOCK=0) or, by default, the thread's block of the last layer.
    The same values, so bit-identical; the spline path keeps its copy. att_mixed's edge MLP weights are read in place
    too: this also covers the Att conv check that test_kernel_attention.py made (#740)."""
    for radial, base, copy in (("exact", "default", "inplace_copy"),
                               ("exact", "materialised", "materialised_inplace_copy"),
                               ("spline", "default", "inplace_copy")):
        key = f"{variant}/{radial}/{precision}"
        assert results(base)[key] == results(copy)[key], (radial, base)


@pytest.mark.parametrize("variant", TABLES)
def test_batched_table_build_matches_per_distance(results, variant):
    """Spline tables built from batched GEMMs against the per-distance build (TM_TABLE_BATCH=0)."""
    key = f"{variant}/spline/fp64"
    close(results("batched")[key], results("per_distance")[key], 1e-10, 1e-8)


@pytest.mark.parametrize("variant", SWITCHED)
def test_table_search_and_alloc_switches_bit_identical(results, variant):
    """Level-synchronous interval search (TM_TABLE_LEVEL) and the uninitialised table fill (TM_TABLE_PAR) change
    only the task order: the same evaluations and maxima, so bit-identical tables and results."""
    key = f"{variant}/spline/fp64"
    assert results("batched")[key] == results("serial_search")[key]
