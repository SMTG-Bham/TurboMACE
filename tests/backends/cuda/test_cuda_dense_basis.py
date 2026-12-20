"""CUDA dense first-layer basis selection, replay and fallback checks."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[2], device="cuda", precision="fp32")
unit = bulk("MgO", "rocksalt", a=4.21, cubic=True)
out = {}
for i, (n, scale) in enumerate([(63, 1.), (128, 1.65), (64, 1.), (128, 1.), (199, 1.), (64, 1.)]):
    a = unit * (2 if n <= 64 else (4, 2, 2) if n == 128 else 3)
    del a[n:]
    a.set_cell(a.cell * scale, scale_atoms=True)
    a.rattle(.01, seed=7)
    graph, *_ = build_graph([a], model.r_max + .04, model.species_of)
    assert (80 * n <= len(graph.sender) <= 128 * n) == (scale == 1.)
    print("BASIS CASE", i, file=sys.stderr, flush=True)
    dg = model.device_graph(graph, repeated=False)
    for j, dx in enumerate((0., .01, 0.)):
        pos = graph.positions.copy()
        pos[0, 0] += dx
        dg.positions = pos
        result = model.compute_graph(dg, forces=True, virial=True)
        for key, value in result.items():
            scale_out = a.get_volume() if key == "dE_dstrain" else len(a) if key == "energy" else 1
            assert np.isfinite(value).all()
            out[f"{i}/{j}/{key}"] = np.array(value) / scale_out
    assert not np.array_equal(out[f"{i}/0/forces"], out[f"{i}/1/forces"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("checkpoint", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_dense_basis(tmp_path, checkpoint):
    """Change graph size and density before replaying the original graph."""
    if not os.getenv(checkpoint):
        pytest.skip(f"requires {checkpoint} pointing to the medium model")
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT"))]
    for name, opts in (("auto", {}), ("reference", {"TM_CONV_BASIS_MIN": "200"}), ("det", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ[checkpoint], cwd=ROOT, env=env)
        selected = ["conv basis: in use" in c for c in child.stderr.split("BASIS CASE ")[1:]]
        # The basis diagnostic prints only on its first use.
        expected = [False, False, True, False, False, False]
        assert selected == (expected if name == "auto" else [False] * len(expected)), child.stderr
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "reference.npz") as ref:
        assert got.files == ref.files and got.files
        for k in got.files:
            tol = {"forces": 1e-5, "energy": 1e-6}.get(k.split("/")[-1], 1e-7)
            np.testing.assert_allclose(got[k], ref[k], atol=tol, rtol=0, err_msg=k)
    with np.load(tmp_path / "det.npz") as det:
        for k in det.files:
            if "/0/" in k:
                np.testing.assert_array_equal(det[k], det[k.replace("/0/", "/2/")], err_msg=k)
