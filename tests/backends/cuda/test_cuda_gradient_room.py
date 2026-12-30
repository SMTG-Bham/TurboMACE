"""The edge gradient of the harmonics holds four columns where the compact receiver writes it, and grows for the calls
that write whole rows (TM_GY_ROOM)."""

import json
import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import json, sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[2], device="cuda", precision=sys.argv[3])
out = {}
# compact, whole rows (more than 128 edges per atom, below 2,048 atoms) that need a larger buffer, compact again
for i, (repeat, scale) in enumerate([(7, 1.), (5, .88), (7, 1.)]):
    a = bulk("MgO", "rocksalt", a=4.21 * scale, cubic=True) * repeat
    del a[-1]
    a.rattle(.03, seed=7)
    graph, *_ = build_graph([a], model.r_max, model.species_of)
    assert (len(graph.sender) > 128 * len(a)) == (scale < 1)
    print("ROOM CASE", i, file=sys.stderr, flush=True)
    dg = model.device_graph(graph, repeated=False)
    for step, dx in enumerate((0., .01, 0., .01, .02)):
        x = graph.positions.copy()
        x[0, 0] += dx
        dg.positions = x
        result = model.compute_graph(dg, forces=True, virial=True)
        for key, value in result.items():
            assert np.isfinite(value).all()
            size = a.get_volume() if key == "dE_dstrain" else len(a) if key == "energy" else 1
            out[f"{i}/{step}/{key}"] = np.array(value) / size
    report = model.engine.memory_report()
    held, = [v for k, v in report.items() if k.startswith("value 0 ")]
    row = [len(graph.sender), held, report["cuda_graph_captures"], report["cuda_graph_replays"]]
    print("ROOM", json.dumps(row), file=sys.stderr, flush=True)
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_gradient_room(tmp_path, precision):
    """The same results with the smaller buffer, which grows on an engine that has already captured a graph."""
    import torch

    sm80 = torch.cuda.get_device_capability() == (8, 0)
    if not sm80 and torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("compact joint receiver requires SM80 or SM100")
    if not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires TM_REPEATED_MPA0 pointing to the medium model")
    controls = [k for k in os.environ if k.startswith(("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_MX_", "TM_JIT", "TM_GY_"))]
    room = {}
    for name, value in (("short", "1"), ("whole", "0")):
        # (identical-run mode, which the suite sets, never uses the compact receiver)
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_PROFILE": "0",
                          "TM_DETERMINISTIC": "0", "TM_GY_ROOM": value,
                          **({"TM_RECV_COMPACT_GY": "1"} if sm80 else {})}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", os.environ["TM_REPEATED_MPA0"], precision, cwd=ROOT, env=env)
        cases = child.stderr.split("ROOM CASE ")[1:]
        assert ["compact joint gradient" in case for case in cases] == [True, False, True], child.stderr
        rows = [json.loads(line[5:]) for line in child.stderr.splitlines() if line.startswith("ROOM [")]
        assert len(rows) == 3, child.stderr
        # A different graph size must actually capture and replay after each transition.
        captures = replays = 0
        for _, _, c, r in rows:
            assert c > captures and r > replays, rows
            captures, replays = c, r
        room[name] = [(n, held) for n, held, _, _ in rows]
    # 64 bytes an edge for the harmonics and 16 or 64 for their gradient, with up to a quarter more for growth
    (first, compact), (second, grown), (third, retained) = room["short"]
    assert first == third > second
    assert [n for n, _ in room["whole"]] == [first, second, third]
    assert 80 * first <= compact <= 105 * first
    # With fewer edges, 128 * second can be below even the compact allocation.
    # The forward rows stay allocated for the larger graph. The gradient must
    # grow for the second call and keep that space when compact rows return.
    assert grown > compact and grown >= 64 * (first + second)
    assert retained == grown
    for edges, held in room["whole"]:
        assert 128 * edges <= held
    with np.load(tmp_path / "short.npz") as got, np.load(tmp_path / "whole.npz") as ref:
        assert got.files == ref.files and got.files
        for key in got.files:
            tol = 1e-5 if key.endswith("/forces") else 1e-7 if key.endswith("/dE_dstrain") else 1e-6
            np.testing.assert_allclose(got[key], ref[key], rtol=0, atol=tol, err_msg=key)
