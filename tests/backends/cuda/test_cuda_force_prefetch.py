"""The short CUDA force gather keeps the original strided order."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]


_RUN = r"""
import sys
import numpy as np
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

program = export_model(make_model(zs=(14,), r_max=6., seed=9))
results = {}
for precision in ("mixed", "fp32"):
    m = load(program, device="cuda", precision=precision)
    for n, a in ((127, 5.43), (215, 4.1), (215, 5.43)):
        atoms = bulk("Si", "diamond", a=a, cubic=True) * 3
        del atoms[n:]
        atoms.rattle(.05, seed=91)
        g, *_ = build_graph([atoms], m.r_max + .2, m.species_of)
        # Leave the last valid warp empty and the next warp out of bounds.
        keep = (g.receiver != n - 1) & (g.sender != n - 1)
        g.sender, g.receiver, g.shifts = g.sender[keep], g.receiver[keep], g.shifts[keep]
        assert 32*n <= len(g.sender) <= 128*n
        if a == 4.1:
            d = np.linalg.norm(g.positions[g.receiver] - g.positions[g.sender] + g.shifts, axis=1)
            for ids in (g.sender, g.receiver):
                assert np.bincount(ids[d < m.r_max]).max() > 96
        dg = m.device_graph(g, repeated=False)
        for i, offset in enumerate((0., .01, -.02, 0.)):
            dg.positions = g.positions.copy()
            dg.positions[0, 1] += offset
            out = m.compute_graph(dg, forces=True, virial=True)
            np.testing.assert_array_equal(out["forces"][-1], np.zeros(3))
            for k, v in out.items():
                assert np.isfinite(v).all()
                results[f"{precision}/{n}/{a}/{i}/{k}"] = v.copy()
np.savez(sys.argv[1], **results)
"""


def test_force_prefetch_exact(tmp_path):
    import torch

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)):
        pytest.skip("requires SM80 or SM100")
    controls = ("TM_FORCE_PREFETCH", "TM_TAIL_SMALL", "TM_TAIL_FUSE", "TM_FORCES_WARP",
                "TM_SPH_FIXL", "TM_PROFILE", "TM_DVEC_VIR")
    for value in ("0", "1"):
        env = python_env({"TM_FORCE_PREFETCH": value, "TM_DEBUG": "1", "TM_GRAPH": "1",
                          "TM_CONV_BWD_FUSE": "0", "TM_DETERMINISTIC": "1"}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{value}.npz", env=env, cwd=ROOT)
        assert ("forces: prefetch ticket, N=215" in child.stderr) == (value == "1"), child.stderr[-2000:]
        assert "forces: prefetch ticket, N=127" not in child.stderr
    with np.load(tmp_path / "0.npz") as ref, np.load(tmp_path / "1.npz") as got:
        assert ref.files and ref.files == got.files
        for key in ref.files:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
