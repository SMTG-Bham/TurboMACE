"""SM100 ordered fp32 forward dispatch and parity across the medium window."""

import os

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

model = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision="fp32")
sm = torch.cuda.get_device_properties(0).multi_processor_count
data = {}
for count in (6 * sm, 6 * sm + 1, 8 * sm, 8 * sm + 1, 10 * sm, 10 * sm + 1, 24 * sm - 1, 24 * sm):
    print(f"case {count}", file=sys.stderr, flush=True)
    side = int(np.ceil((count / 8) ** (1 / 3)))
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * side
    del atoms[count:]
    atoms.rattle(.05, seed=13)
    graph, *_ = build_graph([atoms], model.r_max, model.species_of)
    assert 32 * count <= len(graph.sender) <= 64 * count
    dg = model.device_graph(graph, repeated=False)
    for step in range(3):
        x = atoms.positions.copy()
        x[0, 1] += step * .005
        dg.positions = x
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for name, value in result.items():
            data[f"{count}/{step}/{name}"] = value.copy()
np.savez(sys.argv[1], **data)
"""


def test_medium_paired_forward(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM100 and a 128-channel MPA-0 style program in TM_REPEATED_MPA0")
    for tag, extra in (("auto", {}), ("one", {"TM_FWD_CPT": "1"})):
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", **extra},
                         remove=("TM_CONV_ATOMIC", "TM_FWD_J", "TM_FWD_JW", "TM_FWD_CPT", "TM_FWD_STAGE",
                                 "TM_CONV_FWD_BOUNDS", "TM_CONV_ORDER", "TM_CONV_LOC", "TM_CONV_SPLIT", "TM_JIT"))
        log = run_python(_CHILD, tmp_path / f"{tag}.npz", cwd=ROOT, env=env).stderr
        sections = log.split("case ")[1:]
        assert len(sections) == 8
        for i, segment in enumerate(sections):
            assert ("SM100 medium paired fp32 forward" in segment) == (tag == "auto" and 0 < i < len(sections) - 1)
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "one.npz") as one:
        assert auto.files == one.files
        for key in auto.files:
            x, y = auto[key], one[key]
            assert np.isfinite(x).all()
            np.testing.assert_allclose(x, y, atol=2e-5 * max(1., np.abs(y).max()), rtol=0, err_msg=key)
