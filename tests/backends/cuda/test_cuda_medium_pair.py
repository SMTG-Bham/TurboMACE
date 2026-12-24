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
            assert ("SM100 shared ordered forward" in segment) == (tag == "auto" and i in (1, 2))
            assert ("SM100 medium paired fp32 forward" in segment) == (tag == "auto" and i in (0, 3, 4, 5, 6))
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "one.npz") as one:
        assert auto.files == one.files
        for key in auto.files:
            x, y = auto[key], one[key]
            assert np.isfinite(x).all()
            np.testing.assert_allclose(x, y, atol=2e-5 * max(1., np.abs(y).max()), rtol=0, err_msg=key)


_DOUBLE = """
import os, sys
import numpy as np
from ase import Atoms
from turbomace import load
from turbomace.neighbors import build_graph

model = load(os.environ["TM_OMAT_TMACE"], device="cuda", precision="fp64")
unit = Atoms("SrTiO3", cell=[3.905] * 3, pbc=True,
             scaled_positions=[[0,0,0], [.5,.5,.5], [.5,.5,0], [.5,0,.5], [0,.5,.5]])
data = {}
for i, (side, skin) in enumerate(((4,.04), (5,.04), (7,.04), (5,1.), (5,1.8), (5,.04))):
    atoms = unit * side
    atoms.rattle(.03, seed=13)
    graph, *_ = build_graph([atoms], model.r_max + skin, model.species_of)
    degree = len(graph.sender) / len(atoms)
    assert (64 < degree <= 96 if skin < 1 else degree > 96)
    print(f"FP64 CASE {len(atoms)} {degree}", file=sys.stderr, flush=True)
    dg = model.device_graph(graph, repeated=False)
    for step in range(4):
        x = atoms.positions.copy()
        x[0,1] += .002 * step
        dg.positions = x
        result = model.compute_graph(dg, forces=True, virial=True, node_energy=True)
        for key, value in result.items():
            data[f"{i}/{step}/{key}"] = np.array(value) / (len(atoms) if key == "energy" else 1)
np.savez(sys.argv[1], **data)
"""


def test_medium_fp64_pair_and_receiver(tmp_path):
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv("TM_OMAT_TMACE"):
        pytest.skip("requires SM100 and the OMAT-0 export")
    sm = torch.cuda.get_device_properties(0).multi_processor_count
    remove = tuple(k for k in os.environ if k.startswith(("TM_CONV_", "TM_FWD_", "TM_RECV_", "TM_SPLINE_")))
    for tag, extra in (("auto", {}), ("one", {"TM_FWD_CPT": "1"})):
        # The limits count stored edges, so the inactive ones stay in the rows.
        env = python_env({"TM_GRAPH": "1", "TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0", **extra},
                         remove=remove)
        log = run_python(_DOUBLE, tmp_path / f"{tag}.npz", cwd=ROOT, env=env).stderr
        sections = log.split("FP64 CASE ")[1:]
        assert len(sections) == 6
        for section in sections:
            count, degree = section.splitlines()[0].split()
            split_pair = 4 * sm < int(count) <= 8 * sm and 64 < float(degree) <= 128
            enabled = tag == "auto" and 3 * sm <= int(count) < 24 * sm and (float(degree) <= 96 or split_pair)
            assert ("SM100 medium paired fp64 forward" in section) == enabled
            assert ("SM100 split fp64 pair" in section) == (enabled and split_pair)
            recv = tag == "auto" and int(count) >= 3 * sm and float(degree) <= 128
            assert ("SM100 joint fp64 receiver" in section) == recv
            if recv:
                split = 1 if int(count) > 8 * sm else 4
                assert f"SM100 joint fp64 receiver, J={split}" in section
                assert "compact joint gradient" in section
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "one.npz") as one:
        assert auto.files and auto.files == one.files
        for key in auto.files:
            np.testing.assert_allclose(auto[key], one[key], rtol=0., atol=1.e-10, err_msg=key)
