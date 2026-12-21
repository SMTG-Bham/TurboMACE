"""Check receiver changes when the same model alternates between short and padded lists."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_PROGRAM = """
import os, sys
import numpy as np
from ase import Atoms
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_OMAT_TMACE"], device="cuda", precision=sys.argv[2])
unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
             scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]])
a = unit * 5
a.rattle(.03, seed=0)
out = {}
for j, skin in enumerate((.04, 1., 1.8, .04, 1.)):
    g, *_ = build_graph([a], model.r_max + skin, model.species_of)
    degree = len(g.sender)/len(a)
    assert (64 < degree <= 96 if skin == .04 else 96 < degree <= 128 if skin == 1. else degree > 128)
    print("SKIN CASE", j, file=sys.stderr, flush=True)
    dg = model.device_graph(g, repeated=False)
    for step in range(4):
        x = a.positions.copy()
        x[-1, 0] += .003 * step
        dg.positions = x
        result = model.compute_graph(dg, forces=True, virial=True)
        for key, value in result.items():
            scale = len(a) if key == "energy" else a.get_volume() if key == "dE_dstrain" else 1
            out[f"{j}/{step}/{key}"] = np.array(value) / scale
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["mixed", "fp32"])
def test_padded_receiver(tmp_path, precision):
    import torch

    sm = torch.cuda.get_device_capability()
    if sm not in ((8, 0), (10, 0)) or not os.getenv("TM_OMAT_TMACE"):
        pytest.skip("requires SM80 or SM100 and the OMAT-0 export")
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_MX_", "TM_LIN_")))
    for name, tuning in (("auto", {}), ("original", {"TM_CONV_ATOMIC": "1", "TM_LIN_SMALL_N": "768"})):
        env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_GRAPH": "1", **tuning}, remove=remove)
        child = run_python(_PROGRAM, tmp_path / f"{name}.npz", precision, cwd=ROOT, env=env)
        cases = child.stderr.split("SKIN CASE ")[1:]
        assert len(cases) == 5
        if name == "original":
            assert all("small joint receiver" not in line for line in cases)
        elif 4 * torch.cuda.get_device_properties(0).multi_processor_count < 625:
            if sm == (10, 0):
                for i in (1, 4):
                    assert "compact joint gradient" in cases[i], cases[i]
                    assert "padded receiver, J=4" in cases[i], cases[i]
                for i in (0, 2, 3):
                    assert "padded receiver, J=4" not in cases[i], cases[i]
                # The existing full-precision path can contract denser rows.
                if precision == "mixed":
                    assert "compact joint gradient" not in cases[2], cases[2]
            elif precision == "mixed":
                assert "small joint receiver" in cases[0], cases[0]
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "original.npz") as ref:
        assert got.files == ref.files and got.files
        for key in ref.files:
            tol = 2.e-5 if key.endswith("forces") else 1.e-6
            np.testing.assert_allclose(got[key], ref[key], rtol=0., atol=tol, err_msg=key)
