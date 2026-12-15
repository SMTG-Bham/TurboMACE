"""Check dense SM80 and SM100 mixed linear dispatch against the original crossover."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = """
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed")
outputs = {}
for i, (lattice, contact) in enumerate(((5.43, False), (4.20, False), (4.20, True), (5.43, False))):
    atoms = bulk("Si", "diamond", a=lattice, cubic=True) * 4
    atoms.rattle(0.02, seed=917)
    if contact:
        delta = atoms.positions[1] - atoms.positions[0]
        atoms.positions[1] = atoms.positions[0] + delta * (1.30 / np.linalg.norm(delta))
    g, _, _ = build_graph([atoms], model.r_max + 0.015, model.species_of)
    dense = len(g.sender) > 64 * len(atoms)
    assert dense == (lattice == 4.20)
    result = model.compute_graph(model.device_graph(g, repeated=False), forces=True, virial=True, node_energy=True)
    for name, value in result.items():
        assert np.isfinite(value).all()
        if dense:
            outputs[f"{i}/{name}"] = value.copy()
np.savez(sys.argv[1], **outputs)
"""


def test_mixed_dense_crossover(tmp_path):
    """Change density at fixed size. Run each selector in its own interpreter."""
    import torch

    if torch.cuda.get_device_capability() not in ((8, 0), (10, 0)) or not os.environ.get("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 or SM100 and TM_REPEATED_MPA0")
    # Keep automatic atomic reductions active on SM80 to exercise its crossover.
    remove = tuple(k for k in os.environ if k.startswith(("TM_LIN_", "TM_MX_", "TM_CONV_")))
    for name, overrides in (("auto", {}), ("old", {"TM_LIN_SMALL_N": "768"})):
        env = python_env(overrides, remove=remove + ("TM_DETERMINISTIC", "TM_PROFILE", "TM_GRAPH"))
        run_python(_RUN, tmp_path / f"{name}.npz", cwd=ROOT, env=env)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "old.npz") as ref:
        for case in (1, 2):
            for field in ("energy", "node_energy"):
                key = f"{case}/{field}"
                np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
            # Atomic receivers can reorder force contributions between processes.
            for field in ("forces", "dE_dstrain"):
                key = f"{case}/{field}"
                relative = np.linalg.norm(got[key] - ref[key]) / np.linalg.norm(ref[key])
                assert relative < 2e-5, (key, relative)
