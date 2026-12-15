"""SM80 mixed basis products, with complete and partial row and species ranges."""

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
from bench.ase_overhead import srtio3
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="mixed")
out = {}
for count in (511, 512, 513, 4096, 624, 2559):
    if count in (624, 2559):
        atoms = srtio3(5 if count == 624 else 8)
        atoms.numbers[atoms.numbers == 38] = 56
        del atoms[0]
    else:
        atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (8 if count == 4096 else 5 if count == 513 else 4)
        del atoms[count:]
        atoms.rattle(0.02, seed=0)
    assert len(atoms) == count
    graph, _, _ = build_graph([atoms], model.r_max + 0.012, model.species_of)
    dg = model.device_graph(graph, repeated=False)
    for step, delta in enumerate((0., .001, -.001, 0.)):
        pos = atoms.positions.copy()
        pos[0, 0] += delta
        dg.positions = pos
        results = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for field, value in results.items():
            assert np.isfinite(value).all()
            out[f"{count}/{step}/{field}"] = value.copy()
np.savez(sys.argv[1], **out)
"""


def test_sm80_mixed_basis_identical(tmp_path):
    """Select the general kernel with the usual basis threshold explicitly set."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.environ.get("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0")
    remove = tuple(key for key in os.environ if key.startswith(("TM_MX_", "TM_LIN_", "TM_CONV_")))
    for arm, overrides in (("auto", {}), ("general", {"TM_MX_BASIS_MIN": "300"})):
        env = python_env({"TM_DETERMINISTIC": "1", "TM_GRAPH": "1", **overrides},
                         remove=remove + ("TM_PROFILE",))
        run_python(_RUN, tmp_path / f"{arm}.npz", cwd=ROOT, env=env)
    with np.load(tmp_path / "auto.npz") as got, np.load(tmp_path / "general.npz") as ref:
        assert got.files == ref.files
        for key in ref.files:
            np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
