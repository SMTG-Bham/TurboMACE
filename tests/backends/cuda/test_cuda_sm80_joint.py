"""SM80 joint angular receiver selection, replay and fallback checks."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys
import numpy as np
from ase import Atoms
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[2], device="cuda", precision="fp32")
sto = sys.argv[3] == "sto"
unit = (Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
              cell=[3.905]*3, pbc=True) if sto else bulk("Si", "diamond", a=5.43, cubic=True))
out = {}
for i, (repeat, scale) in enumerate([(2, 1.), (5, 1.), (5, 1.8), (5, 1.), (7, 1.), (8, 1.), (8, 1.8), (2, 1.)]):
    a = unit * repeat
    del a[-1]
    a.set_cell(a.cell * scale, scale_atoms=True)
    a.rattle(.03, seed=7)
    graph, *_ = build_graph([a], model.r_max + .1, model.species_of)
    if repeat >= 5:
        assert (len(graph.sender) >= 32 * len(a)) == (scale == 1.)
    print("JOINT CASE", i, file=sys.stderr, flush=True)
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


@pytest.mark.parametrize("material,checkpoint", [("si", "TM_REPEATED_MPA0"), ("sto", "TM_OMAT_TMACE")])
def test_sm80_small_joint_receiver(tmp_path, material, checkpoint):
    """Check changing density and size, an explicit override and deterministic replay."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv(checkpoint):
        pytest.skip(f"requires SM80 and {checkpoint} pointing to the medium model")
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT"))]
    for name, opts in (("auto", {}), ("reference", {"TM_CONV_ATOMIC": "1"}), ("det", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ[checkpoint], material, cwd=ROOT, env=env)
        # The joint kernel covers partial tiles and rows past the small
        # graph cutoff. Explicit schedules retain the per-warp path.
        cases = child.stderr.split("JOINT CASE ")[1:]
        small = ["SM80 small joint receiver" in c for c in cases]
        sums = ["SM80 joint block sums" in c for c in cases]
        assert len(cases) == 8
        expected = [1, 3, 4] if material == "sto" else [1, 3]
        assert [i for i, yes in enumerate(small) if yes] == (expected if name == "auto" else []), child.stderr
        assert [i for i, yes in enumerate(sums) if yes] == ([4, 5] if name == "auto" else []), child.stderr
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "reference.npz") as ref:
        assert got.files == ref.files and got.files
        for k in got.files:
            np.testing.assert_allclose(got[k], ref[k], atol=1e-5 if k.endswith("/forces") else 1e-6, rtol=0, err_msg=k)
    with np.load(tmp_path / "det.npz") as det:
        for k in det.files:
            if "/0/" in k:
                np.testing.assert_array_equal(det[k], det[k.replace("/0/", "/2/")], err_msg=k)
