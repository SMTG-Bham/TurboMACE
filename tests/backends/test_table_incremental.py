"""Spline tables of a changing element set: the build that reuses the tables of earlier calls (TM_TABLE_INCR)
against the full rebuild (TM_TABLE_INCR=0), on the CPU and on CUDA. The tables themselves (TM_TABLE_HASH: a hash of
the table bytes, the pair index and the grids, with the stored-table error) and every result must be bit-identical.
The CPU builds its B-spline tables by default and cubic tables with TM_BSPLINE=0.

On CUDA this is the host build (TM_TABLE_DEVICE=0), which reuses the rows of the pairs it has, as on the CPU. The GPU
build has a separate comparison against a fresh device build below.
"""
import json
import re

import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

CHILD = r"""
import json, sys, warnings
import numpy as np
from ase import Atoms
sys.path.insert(0, %(tests)r)
from support.model_cases import VARIANTS
from turbomace import load
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
warnings.simplefilter("ignore")
kw = dict(VARIANTS[%(variant)r]); kw["zs"] = (1, 6, 7, 8, 9)
prog = export_model(make_model(**kw))
tm = load(prog, device=%(device)r, radial="spline", precision=%(precision)r, spline_mem_budget=8 << 30)
out = []
for zs, budget in zip(%(stages)r, %(budgets)r, strict=True):
    if budget is not None:
        tm.engine.set_options(True, tm.spline_tol, budget)
    if %(replace)r:
        tm.engine.set_present_elements(tm.species_of(np.unique(zs)).tolist())
    pos = np.array([[0.0, 0, 0], [1.1, 0.2, 0.1], [0.3, 1.2, 0.1], [1.4, 1.5, 0.3], [2.6, 0.1, 1.0], [0.2, 2.5, 1.9]])
    at = Atoms(numbers=(list(zs) * 3)[:6], positions=pos[:6] * 1.1, cell=[4.2, 4.4, 4.6], pbc=True)
    r = tm.compute(at, forces=True, stress=True)
    out.append({"e": float(np.sum(r["energy"])).hex(), "f": [float(x).hex() for x in np.ravel(r["forces"])],
                "s": [float(x).hex() for x in np.ravel(r["stress"])], "serr": float(tm.spline_error).hex()})
print("RESULT" + json.dumps(out))
"""

STAGES = [(1, 6), (1, 6, 8), (1, 6, 7, 8), (1, 6, 7, 8, 9)]
# on the CPU the hidden layer of the first convolution has a table of its own, where that reads features by element
TABLES = {("cpu", "agnesi_zbl"): 2}
GROUPS = [(1, 6, 7, 8, 9), (1, 8), (6, 9), (1, 6, 7, 8), (1, 6, 7, 8, 9)]  # sets that lose elements and grow again


def run(device, variant, precision, env, stages=STAGES, budgets=None, replace=False):
    """``replace``: the engine holds the elements of each stage alone, as MD and relaxation drivers set them for a
    group of structures, instead of all elements so far."""
    code = CHILD % {"tests": str(ROOT / "tests"), "device": device, "variant": variant, "precision": precision,
                    "stages": stages, "budgets": budgets or [None] * len(stages), "replace": replace}
    env = dict(env, TM_TABLE_HASH="1", TM_PROFILE="1")
    if device == "cuda":
        env["TM_TABLE_TRACE"] = "1"
        env.setdefault("TM_TABLE_DEVICE", "0")
        env.setdefault("TM_TABLE_DIRECT", "1")
        env.setdefault("TM_TABLE_PAR", "1")
    p = run_python(code, env=python_env(env))
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0]
    hashes = re.findall(r"TABLE_HASH (\w+) rows (\d+) tables (\d+) err (\S+)", p.stderr)
    reused = [int(m) for m in re.findall(r"\((\d+) reused,", p.stderr)]
    if device == "cuda" and env["TM_TABLE_DEVICE"] == "0":
        from bench.cuda_spline_tables import parse_profile

        profile = parse_profile(p.stderr)
        direct = precision == "fp32" and all(env.get(k) != "0" for k in ("TM_TABLE_PAR", "TM_TABLE_DIRECT"))
        tables = [t for t in profile["tables"] if t["radial"] != "exact"]
        for trace, radial, (_, rows, *_) in zip(profile["host_tables"], tables, hashes, strict=True):
            assert trace["radial"] == radial["radial"]
            if "TM_CUDA_QUINTIC" in env:
                assert trace["radial"] == ("quintic" if env["TM_CUDA_QUINTIC"] == "1" else "cubic")
            assert trace["rows"] == int(rows) and trace["direct"] == direct
            width = trace["columns"] * (6 if trace["radial"] == "quintic" else 4)
            assert trace["bytes"] == radial["bytes"] == int(rows) * width * (4 if precision == "fp32" else 8)
            assert trace["capacity"] >= trace["bytes"] > 0
            if direct:
                assert trace["capacity"] == trace["bytes"]
        assert ("direct fp32 upload" in p.stderr) == direct
        if env.get("TM_TABLE_DIRECT") == "0" and env.get("TM_TABLE_PAR") == "1":
            assert "spline tables: host layout " in p.stderr
    return json.loads(line[6:]), hashes, reused


@pytest.mark.parametrize("variant,precision", [("agnesi_zbl", "fp64"), ("nonlinear", "fp64"), ("agnesi_zbl", "fp32")])
@pytest.mark.parametrize("device,tables", [("cpu", "bspline"), ("cpu", "cubic"),
                                           pytest.param("cuda", "cubic", marks=[pytest.mark.cuda, requires_cuda])])
def test_incremental_tables_bit_identical(device, tables, variant, precision):
    env = {"TM_BSPLINE": "1" if tables == "bspline" else "0"}
    ref, ref_hashes, ref_reused = run(device, variant, precision, dict(env, TM_TABLE_INCR="0"))
    new, new_hashes, new_reused = run(device, variant, precision, env)
    assert len(new_hashes) == len(STAGES) * TABLES.get((device, variant), 1) and new_hashes == ref_hashes
    assert new == ref
    assert not any(ref_reused)
    assert any(new_reused)  # the reuse path ran (without it the comparison would be a rebuild against a rebuild)
    print(device, tables, variant, precision, "reused per build:", new_reused)


@pytest.mark.parametrize("variant,precision", [("agnesi_zbl", "fp64"), ("nonlinear", "fp64"), ("agnesi_zbl", "fp32")])
@pytest.mark.parametrize("device,tables", [("cpu", "bspline"), ("cpu", "cubic"),
                                           pytest.param("cuda", "cubic", marks=[pytest.mark.cuda, requires_cuda])])
def test_incremental_tables_with_fewer_elements(device, tables, variant, precision):
    """Without some of its elements a set can have smaller column scales. Rows searched with the larger scales may
    then miss the tolerance, so the build must search them again instead of keeping them."""
    env = {"TM_BSPLINE": "1" if tables == "bspline" else "0"}
    ref, ref_hashes, _ = run(device, variant, precision, dict(env, TM_TABLE_INCR="0"), GROUPS, replace=True)
    new, new_hashes, new_reused = run(device, variant, precision, env, GROUPS, replace=True)
    assert len(new_hashes) == len(GROUPS) * TABLES.get((device, variant), 1) and new_hashes == ref_hashes
    assert new == ref
    assert any(new_reused)  # the last set only adds an element and still keeps rows


@pytest.mark.parametrize("variant", ["agnesi_zbl", "nonlinear"])
def test_packed_fill_bit_identical(variant):
    """The fp64 build writes the packed rows during its fill and a larger element set copies the packed rows it
    keeps; TM_TABLE_PACK_FILL=0 fills the double table, packs it after and unpacks it before the next build. The
    hash covers the rows as the double table holds them, so both must give the same hashes and results."""
    ref, ref_hashes, ref_reused = run("cpu", variant, "fp64", {"TM_BSPLINE": "0", "TM_TABLE_PACK_FILL": "0"})
    new, new_hashes, new_reused = run("cpu", variant, "fp64", {"TM_BSPLINE": "0"})
    assert len(new_hashes) == len(STAGES) * TABLES.get(("cpu", variant), 1) and new_hashes == ref_hashes
    assert new == ref
    assert new_reused == ref_reused and any(new_reused)


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("variant", ["agnesi_zbl", "nonlinear"])
def test_cuda_direct_host_fill(variant):
    """The float upload rows and the previous interleave agree throughout incremental growth."""
    old = run("cuda", variant, "fp32", {"TM_TABLE_PAR": "0"})
    parallel = run("cuda", variant, "fp32", {"TM_TABLE_PAR": "1", "TM_TABLE_DIRECT": "0"})
    new = run("cuda", variant, "fp32", {"TM_TABLE_PAR": "1"})
    assert len(new[1]) == len(STAGES) and any(new[2])
    assert new == parallel == old


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("order", ["0", "1"])
def test_cuda_host_table_retry(order):
    """A budget fallback drops the old rows. Restoring the budget must upload the same table again."""
    def retry(direct):
        return run("cuda", "nonlinear", "fp32",
                   {"TM_TABLE_DIRECT": direct, "TM_CUDA_QUINTIC": order, "TM_CONV_ATOMIC": "0",
                    "TM_DETERMINISTIC": "1"}, [STAGES[0]] + [STAGES[-1]] * 3, [None, None, 1, 8 << 30])

    out, hashes, reuse = retry("1")
    assert len(hashes) == 3 and hashes[1] == hashes[2]
    assert float.fromhex(out[2]["serr"]) == 0 and float.fromhex(out[3]["serr"]) > 0
    assert out[1] == out[3]
    assert (out, hashes, reuse) == retry("0")


@pytest.mark.cuda
@requires_cuda
@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("bspline", ["0", "1"])
def test_cuda_device_reuse(bspline, precision):
    """Device reuse follows the full grid search and must retain the measured error."""
    import numpy as np

    def prepared(incr, stages=STAGES, budgets=None):
        return run("cuda", "nonlinear", precision,
                   {"TM_TABLE_DEVICE": "1", "TM_TABLE_INCR": incr, "TM_TABLE_CACHE": "0",
                    "TM_BSPLINE": bspline, "TM_CONV_ATOMIC": "0", "TM_DETERMINISTIC": "1"}, stages, budgets)

    ref, old_hashes, old_counts = prepared("0")
    out, hashes, counts = prepared("1")
    assert len(hashes) == len(STAGES) and hashes == old_hashes
    assert all(len(signature) == 64 for signature, *_ in hashes)  # SHA-256 of the logical device rows
    # The final table must also match an engine that never owned the smaller
    # sets, even when the input supplies the same elements in reverse order.
    # Repeat the final geometry after a one-byte budget forced exact
    # evaluation. Restoring the budget must invalidate the exact graph.
    final = STAGES[-1]
    replay, fresh, no_reuse = prepared("1", [final[::-1], final, final, final], [None, None, 1, 8 << 30])
    assert fresh == hashes[-1:] * 2 and no_reuse == [0, 0]
    assert float.fromhex(replay[2]["serr"]) == 0 and float.fromhex(replay[3]["serr"]) > 0
    assert replay[1] == replay[3]
    assert len(counts) == len(STAGES) and not any(old_counts)
    assert counts[0] == 0 and any(counts)
    tol = 1e-12 if precision == "fp64" else 1e-6
    for actual, expected in zip(out + [replay[1]], ref + [ref[-1]], strict=True):
        for key in ("e", "f", "s", "serr"):
            def values(row):
                return [float.fromhex(x) for x in np.atleast_1d(row[key])]
            np.testing.assert_allclose(values(actual), values(expected), atol=tol, rtol=tol)
