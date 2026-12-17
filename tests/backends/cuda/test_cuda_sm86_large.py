"""Check forward and receiver scheduling on a partial tile and graph replay on SM86."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import sys
import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from support.helpers import make_model
from turbomace import load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph

torch.set_default_dtype(torch.float64)
program = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(14,),
                                  r_max=6.0, radial_MLP=(64, 64, 64)))
model = load(program, device="cuda", precision="fp32")
isolated = Atoms("Si", cell=[24, 24, 24])
outputs = {}
for index, repeat in enumerate((4, 11, 4)):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * repeat
    atoms.rattle(0.03, seed=9)
    graph, _, _ = build_graph([atoms, isolated], model.r_max + 0.02, model.species_of)
    dg = model.device_graph(graph)
    for step in range(3):
        x = graph.positions.copy()
        x[0, 0] += step * 0.0001
        dg.positions = x
        out = model.compute_graph(dg, forces=True, virial=True)
        np.testing.assert_array_equal(out["forces"][-1], np.zeros(3))
        for key, value in out.items():
            assert np.isfinite(value).all()
            outputs[f"{index}/{step}/{key}"] = value
np.savez(sys.argv[1], **outputs)
"""


def test_sm86_large_replay(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (8, 6):
        pytest.skip("requires SM86")
    for name, override in [("auto", {}), ("linear", {"TM_FWD_CPT": "1", "TM_RECV_STAGE": "32"})]:
        env = python_env(
            {"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **override},
            remove=[k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT",
                                                          "TM_SPLINE_PLANES", "TM_MX_H16"))],
        )
        result = run_python(_RUN, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
        for schedule in ("SM86 slab grid", "SM86 split receiver"):
            assert (f"{schedule}, N=10649" in result.stderr) == (name == "auto"), result.stderr
            assert f"{schedule}, N=513" not in result.stderr

    with np.load(tmp_path / "linear.npz") as ref, np.load(tmp_path / "auto.npz") as got:
        assert got.files == ref.files
        for key in ref.files:
            if key.endswith("/energy") or key.endswith("/node_energy"):
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            else:
                # Atomic gradient updates may arrive in a different order.
                scale = max(1.0, np.abs(ref[key]).max())
                assert np.abs(got[key] - ref[key]).max() <= 2e-5 * scale, key
