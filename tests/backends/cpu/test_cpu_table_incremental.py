"""Spline tables of a growing element set: the build that reuses the tables of earlier calls (TM_TABLE_INCR, #295)
against the full rebuild (TM_TABLE_INCR=0). The tables themselves (TM_TABLE_HASH: a hash of the table bytes, the
pair index and the grids, with the stored-table error) and every result must be bit-identical.
"""
import json
import re
from pathlib import Path

import pytest

from support.process_helpers import python_env, run_python

ROOT = Path(__file__).resolve().parents[3]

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
tm = load(prog, radial="spline", precision=%(precision)r, spline_mem_budget=8 << 30)
out = []
for zs in %(stages)r:
    pos = np.array([[0.0, 0, 0], [1.1, 0.2, 0.1], [0.3, 1.2, 0.1], [1.4, 1.5, 0.3], [2.6, 0.1, 1.0], [0.2, 2.5, 1.9]])
    at = Atoms(numbers=(list(zs) * 3)[:6], positions=pos[:6] * 1.1, cell=[4.2, 4.4, 4.6], pbc=True)
    r = tm.compute(at, forces=True, stress=True)
    out.append({"e": float(np.sum(r["energy"])).hex(), "f": [float(x).hex() for x in np.ravel(r["forces"])],
                "s": [float(x).hex() for x in np.ravel(r["stress"])], "serr": float(tm.spline_error).hex()})
print("RESULT" + json.dumps(out))
"""

STAGES = [(1, 6), (1, 6, 8), (1, 6, 7, 8), (1, 6, 7, 8, 9)]


def run(variant, precision, env):
    code = CHILD % {"tests": str(ROOT / "tests"), "variant": variant, "precision": precision, "stages": STAGES}
    p = run_python(code, env=python_env(dict(env, TM_TABLE_HASH="1", TM_PROFILE="1")))
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0]
    hashes = re.findall(r"TABLE_HASH (\w+) rows (\d+) tables (\d+) err (\S+)", p.stderr)
    reused = [int(m) for m in re.findall(r"\((\d+) reused,", p.stderr)]
    return json.loads(line[6:]), hashes, reused


@pytest.mark.parametrize("variant,precision", [("agnesi_zbl", "fp64"), ("nonlinear", "fp64"), ("agnesi_zbl", "fp32")])
def test_incremental_tables_bit_identical(variant, precision):
    ref, ref_hashes, ref_reused = run(variant, precision, {"TM_TABLE_INCR": "0"})
    new, new_hashes, new_reused = run(variant, precision, {})
    assert len(new_hashes) == len(STAGES) and new_hashes == ref_hashes
    assert new == ref
    assert not any(ref_reused)
    assert any(new_reused)  # the reuse path ran (without it the comparison would be a rebuild against a rebuild)
    print(variant, precision, "reused per build:", new_reused)


@pytest.mark.parametrize("variant", ["agnesi_zbl", "nonlinear"])
def test_packed_fill_bit_identical(variant):
    """#505: the fp64 build writes the packed rows during its fill and a larger element set copies the packed rows it
    keeps; TM_TABLE_PACK_FILL=0 fills the double table, packs it after and unpacks it before the next build (before
    #505). The hash covers the rows as the double table holds them, so both must give the same hashes and results."""
    ref, ref_hashes, ref_reused = run(variant, "fp64", {"TM_TABLE_PACK_FILL": "0"})
    new, new_hashes, new_reused = run(variant, "fp64", {})
    assert len(new_hashes) == len(STAGES) and new_hashes == ref_hashes
    assert new == ref
    assert new_reused == ref_reused and any(new_reused)
