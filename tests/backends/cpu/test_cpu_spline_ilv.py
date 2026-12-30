"""Interleaved fp32 spline rows (TM_SPLINE_ILV) against the four-array rows (TM_SPLINE_ILV=0), and the group padding
of the interleaved rows (TM_SPLINE_ILV_PAD) against none: the same floats and the same expression, so results must
be bit-identical to the four-array rows on the same conv path. Density blocks put one-column radial groups in front
of the conv's (MACE-MPA-0: layer 2 at column 513); the padding starts each group on a 16-column chunk, so the tiled
conv keeps its kernel there instead of the per-edge path. Unpadded, that case takes the per-edge path, which on x86
rounds differently from the tiled kernel whatever the row layout, so it is compared with the four-array rows'
per-edge path (TM_CONV_TILE=0). The backward kernels that read the rows are left out of that comparison
(TM_CONV_BWD_ROWS=0): unpadded they run in the first conv only.
"""
import json

import pytest

from support.process_helpers import python_env, run_python

CHILD = r"""
import json, warnings
import numpy as np
from ase import Atoms
from support.model_cases import VARIANTS
from turbomace import load
from turbomace._testing import make_model
from turbomace.export.mace_export import export_model
warnings.simplefilter("ignore")
kw = dict(VARIANTS[%(variant)r]); kw["zs"] = (1, 6, 8)
tm = load(export_model(make_model(**kw)), radial="spline", precision="fp32")
pos = np.array([[0.0, 0, 0], [1.1, 0.2, 0.1], [0.3, 1.2, 0.1], [1.4, 1.5, 0.3], [2.6, 0.1, 1.0], [0.2, 2.5, 1.9]])
at = Atoms(numbers=[1, 6, 8, 1, 6, 8], positions=pos * 1.1, cell=[4.2, 4.4, 4.6], pbc=True)
r = tm.compute(at, forces=True, stress=True)
print("RESULT" + json.dumps({"e": float(np.sum(r["energy"])).hex(), "f": [float(x).hex() for x in np.ravel(r["forces"])],
                             "s": [float(x).hex() for x in np.ravel(r["stress"])]}))
"""


@pytest.fixture(autouse=True)
def cubic_tables(monkeypatch):
    """Interleaved rows are a layout of the cubic tables."""
    monkeypatch.setenv("TM_BSPLINE", "0")


def run(variant, ilv, pad, **switches):
    extra = {"TM_SPLINE_ILV": ilv, "TM_SPLINE_ILV_PAD": pad, "TM_DEBUG": "1", **switches}
    env = python_env(extra)
    p = run_python(CHILD % {"variant": variant}, env=env)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")][0]
    return json.loads(line[6:]), p.stderr


@pytest.mark.parametrize("variant", ["residual", "density"])
def test_interleaved_rows_bit_identical_and_tiled(variant):
    ref, _ = run(variant, "0", "1")
    unpadded, err0 = run(variant, "1", "0")
    padded, err1 = run(variant, "1", "1")
    assert "interleaved fp32 rows" in err1
    assert "not a multiple of the vector width" not in err1
    assert padded == ref
    if variant == "density":  # the case the padding is for: without it, the conv takes the per-edge path, which on
        # x86 rounds differently from the tiled kernel (also with the four-array rows): compare it with the per-edge
        # path of those rows
        assert "not a multiple of the vector width" in err0
        unpadded, _ = run(variant, "1", "0", TM_CONV_BWD_ROWS="0")
        ref_edge, _ = run(variant, "0", "1", TM_CONV_TILE="0", TM_CONV_BWD_ROWS="0")
        assert unpadded == ref_edge
    else:
        assert unpadded == ref
