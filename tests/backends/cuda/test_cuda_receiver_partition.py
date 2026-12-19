"""Exercise the 128-channel receiver split with odd degrees and an empty row."""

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
program = export_model(make_model(seed=9, hidden="128x0e+128x1o", zs=(14,), r_max=6.0))
atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 4
atoms.rattle(0.08, seed=9)
isolated = Atoms("Si", cell=[24, 24, 24])
outputs = {}
for precision in ("fp32", "mixed", "fp64"):
    model = load(program, device="cuda", precision=precision)
    graph, _, _ = build_graph([atoms, isolated], model.r_max, model.species_of)
    degree = np.bincount(graph.receiver, minlength=513)
    assert degree[-1] == 0 and np.any(degree % 2) and 32 <= degree.mean() <= 64
    dg = model.device_graph(graph)
    for step in range(3):
        dg.positions = graph.positions.copy()
        dg.positions[0, 0] += step * 0.0001
        out = model.compute_graph(dg, forces=True, virial=True)
        np.testing.assert_array_equal(out["forces"][-1], np.zeros(3))
        for key, value in out.items():
            outputs[f"{precision}/{step}/{key}"] = value
np.savez(sys.argv[1], **outputs)
"""


def test_receiver_partition_and_replay(tmp_path):
    """Compare floating-point atomics with the deterministic path on the same graphs."""
    for atomic in ("0", "1"):
        env = python_env({"TM_CONV_ATOMIC": atomic, "TM_GRAPH": "1", "TM_DETERMINISTIC": "1"},
                         remove=("TM_FWD_J", "TM_FWD_JW", "TM_FWD_STAGE", "TM_JIT"))
        if atomic == "0":
            # Keep the reference on the unstaged mixed path across graph replays.
            env["TM_FWD_STAGE"] = "0"
        run_python(_RUN, tmp_path / f"{atomic}.npz", cwd=ROOT, env=env)

    with np.load(tmp_path / "0.npz") as ref, np.load(tmp_path / "1.npz") as got:
        assert got.files == ref.files
        for key in ref.files:
            scale = max(1.0, np.abs(ref[key]).max())
            tol = 1e-11 if key.startswith("fp64/") else 2e-5
            assert np.abs(got[key] - ref[key]).max() <= tol * scale, key
