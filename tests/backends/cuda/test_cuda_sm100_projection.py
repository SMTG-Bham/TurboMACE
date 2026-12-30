"""SM100 mixed shared projection. Exercise graph replacement and the opt-out."""

import os
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import os, sys
import numpy as np
from ase import Atoms
from turbomace import load

options = dict(precision="fp64", radial="exact") if sys.argv[2] == "ref" else dict(precision="mixed")
model = load(os.environ["TM_OMAT_TMACE"], device="cuda", **options)
unit = Atoms("SrTiO3", cell=[3.905]*3, pbc=True,
             scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
data = {}
for i, n in enumerate((1024, 1025, 1025, 1025, 1024)):
    print("PROJECTION CASE", i, file=sys.stderr, flush=True)
    # Species tables can retain previously seen species. Change composition
    # at fixed size to check selection uses the current graph.
    if i == 2:
        a = Atoms("Sr", cell=[4.8]*3, pbc=True) * (5, 5, 41)
    else:
        a = unit * (5, 1, 41)
    del a[n:]
    a.rattle(.025, seed=19+i)
    for j in range(6):
        a.positions[17, 0] += .002
        if j == 4:
            a.positions[2] += a.cell[1]
            a.cell[1, 0] += .01
        r = model.compute(a, forces=True, stress=True)
        for key in ("energy", "forces", "stress"):
            data[f"{i}/{j}/{key}"] = np.copy(r[key]) / (len(a) if key == "energy" else 1)
np.savez(sys.argv[1], **data)
"""


def test_mixed_projection_crossover(tmp_path):
    import torch

    if not os.getenv("TM_OMAT_TMACE"):
        pytest.skip("requires the OMAT medium spline export")
    sm100 = torch.cuda.get_device_capability() == (10, 0)
    controls = [k for k in os.environ if k.startswith(
        ("TM_GRAPH", "TM_MX_", "TM_LIN_", "TM_SM100_", "TM_CONV_", "TM_DETERMINISTIC", "TM_PROFILE"))]
    for name, overrides in (("ref", {}), ("old", {"TM_SM100_MIXED_PROJECTION": "0"}),
                            ("explicit", {"TM_MX_LIN": "h"}), ("width", {"TM_MX_BN": "128"}), ("auto", {})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", **overrides}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", name, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        cases = child.stderr.split("PROJECTION CASE ")[1:]
        assert len(cases) == 5, child.stderr[-2000:]
        for i, section in enumerate(cases):
            expected = sm100 and name == "auto" and i in (1, 3)
            for bwd in (0, 1):
                marker = f"SM100 mixed projection 3xTF32, N=1025, backward={bwd}"
                assert (marker in section) == expected, section[-2000:]
            if not expected:
                assert "SM100 mixed projection 3xTF32" not in section
    limits = {"energy": 1e-6, "forces": 1e-5, "stress": 1e-7}
    with np.load(tmp_path / "auto.npz") as auto:
        for name in ("ref", "old", "explicit", "width"):
            with np.load(tmp_path / f"{name}.npz") as other:
                assert auto.files == other.files and len(auto.files) == 90
                for k in auto.files:
                    np.testing.assert_allclose(auto[k], other[k], atol=limits[k.split("/")[-1]],
                                               rtol=0, equal_nan=False, err_msg=f"{name}: {k}")
