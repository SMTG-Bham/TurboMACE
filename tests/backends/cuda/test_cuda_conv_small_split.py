"""Check SM100 forward reductions across the four-row occupancy boundary."""

import os
import sys

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_CHILD = """
import os, sys
import numpy as np
import torch
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
sm = torch.cuda.get_device_properties(0).multi_processor_count
data = {}
for count in (4 * sm, 4 * sm + 1, 6 * sm, 6 * sm + 1):
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (5, 5, 5)
    del a[count:]
    a.numbers[::3] = 6
    a.rattle(.03, seed=37)
    graph, *_ = build_graph([a], model.r_max + .08, model.species_of)
    assert 32 * count <= len(graph.sender) <= 64 * count
    dg = model.device_graph(graph, repeated=False)
    for step in range(4):
        x = a.positions.copy()
        x[0, 1] += step * .005
        dg.positions = x
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for name, value in result.items():
            data[f"{count}/{step}/{name}"] = value.copy()
np.savez(sys.argv[1], **data)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_small_forward_split(tmp_path, precision):
    """Compare automatic selection with a single warp on a changing device graph."""
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    for tag, extra in (("auto", {}), ("one", {"TM_FWD_J": "1"})):
        env = python_env({"TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **extra},
                         remove=("TM_FWD_J", "TM_FWD_JW", "TM_FWD_CPT", "TM_CONV_FWD_BOUNDS",
                                 "TM_FWD_STAGE", "TM_CONV_ATOMIC", "TM_CONV_SPLIT", "TM_MX_H16"))
        child = run_python(_CHILD, tmp_path / f"{tag}.npz", precision, cwd=ROOT, env=env,
                           options=("-S",) if sys.flags.no_site else ())
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr[-2000:]
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "one.npz") as one:
        assert auto.files == one.files
        for key in auto.files:
            x, y = auto[key], one[key]
            assert np.isfinite(x).all()
            np.testing.assert_allclose(x, y, atol=2e-5 * max(1., np.abs(y).max()), rtol=0, err_msg=key)
