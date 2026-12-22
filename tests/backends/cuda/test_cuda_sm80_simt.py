"""Fixed-width SM80 SIMT products with full and partial species tiles."""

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

m = load(sys.argv[2], device="cuda", precision="fp32")
sto = sys.argv[3] == "sto"
unit = (Atoms("SrTiO3", scaled_positions=[[0,0,0],[.5,.5,.5],[.5,.5,0],[.5,0,.5],[0,.5,.5]],
              cell=[3.905]*3, pbc=True) if sto else bulk("Si", "diamond", a=5.43, cubic=True))
out = {}
for n in ((1080, 1715, 5000) if sto else (1023, 1024, 1728, 2048, 2049, 4095, 4096, 4097)):
    if n >= 4095:
        a = unit * (10 if sto else 8 if n <= 4096 else (8, 8, 9))
    else:
        a = unit * (6 if n in (1080, 1728) else 7)
    del a[n:]
    a.rattle(.03, seed=5)
    g, *_ = build_graph([a], m.r_max + .1, m.species_of)
    dg = m.device_graph(g, repeated=False)
    for i in range(2):
        dg.positions = g.positions + np.random.default_rng(i).uniform(-.003, .003, (n, 3))
        result = m.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for key, value in result.items():
            assert np.isfinite(value).all()
            out[f"{n}/{i}/{key}"] = np.copy(value)
    assert not np.array_equal(out[f"{n}/0/forces"], out[f"{n}/1/forces"])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("material,checkpoint", [("si", "TM_REPEATED_MPA0"), ("sto", "TM_OMAT_TMACE")])
def test_sm80_simt_tiles(tmp_path, material, checkpoint):
    """Explicit 64-column tiles use the generic kernel with the same K traversal."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv(checkpoint):
        pytest.skip(f"requires SM80 and {checkpoint}")
    controls = [key for key in os.environ if key.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_", "TM_SM80_"))]
    for name, opts in (("auto", {}), ("generic", {"TM_LIN_BIG_BN": "64"})):
        env = python_env({"TM_DETERMINISTIC": "1", "TM_GRAPH": "0", **opts}, remove=controls)
        run_python(_RUN, tmp_path / f"{name}.npz", os.environ[checkpoint], material, cwd=ROOT, env=env)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "generic.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
