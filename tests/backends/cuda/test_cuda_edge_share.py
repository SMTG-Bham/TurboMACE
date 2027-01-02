"""Working memory in the buffer of dE/dvec (TM_EDGE_SHARE): on lists of more than 524,288 edges the device builds of the
graph sort in it, and the forward pass keeps its ordered spline records there, unless the backward pass reads them again.
The kernels are the same, and so are their results."""

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys
import numpy as np
from turbomace import load
from turbomace.neighbors import build_graph
from support.helpers import sample_structures

out = {}
cell = sample_structures()[0]
cases = {"first": [cell * (8, 8, 7)], "larger": [cell * (8, 8, 8)], "batch": [cell * (8, 7, 4), cell * (7, 8, 4)],
         "skin": [cell * (8, 8, 7)], "large": [cell * (17, 17, 17)]}  # 7,168, 8,192, 7,168, 7,168 and 78,608 atoms
for precision in sys.argv[3].split(","):
    model = load(sys.argv[2], device="cuda", precision=precision)
    graphs = {k: model.device_graph(build_graph(cases[k], model.r_max + .4 * (k == "skin"), model.species_of)[0],
                                    repeated=False) for k in sys.argv[4].split(",")}
    for step, (name, graph) in enumerate([*graphs.items(), *graphs.items()]):  # (each step builds its list again)
        assert len(graph.sender) > 1 << 19
        energy = model.compute_graph(graph, forces=False, virial=False)["energy"]
        for call in range(3):  # (the first one has no virial)
            r = model.compute_graph(graph, virial=call > 0, node_energy=True)
        assert np.abs(r["energy"] - energy).max() <= 1e-4 * np.abs(energy).max()
        for k in ("energy", "node_energy", "forces", "dE_dstrain"):
            out[f"{precision}/{step}/{name}/{k}"] = np.array(r[k])
        m = model.engine.memory_report()
        out[f"{precision}/{step}/{name}/memory"] = [m[k] for k in (
            "graph_scratch_lent", "conv_order_shared", "graph_scratch", "conv_spline_loc", "edge_geometry")]
    del model
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("cases, precisions, opts", [
    ("first,larger,batch", "fp32,fp64,mixed", {"TM_DETERMINISTIC": "1", "TM_CONV_FIXED": "1"}),
    ("first,skin,batch", "fp32,fp64", {"TM_DETERMINISTIC": "0", "TM_CONV_FIXED": "1"}),
    ("first,large", "fp32", {"TM_DETERMINISTIC": "1", "TM_CONV_FIXED": "1"})])
def test_shared_buffer_keeps_the_results(tmp_path, variant_cases, cases, precisions, opts):
    variant_cases("residual")[0][0].save(str(tmp_path / "model.tmace"))
    got = {}
    for on in ("0", "1"):
        env = python_env({"TM_EDGE_SHARE": on, **opts}, remove=["TM_GRAPH_SCRATCH", "TM_CONV_ORDER", "TM_CONV_LOC"])
        run_python(_RUN, tmp_path / f"{on}.npz", tmp_path / "model.tmace", precisions, cases, cwd=ROOT, env=env, timeout=900)
        with np.load(tmp_path / f"{on}.npz") as f:
            got[on] = {k: f[k] for k in f.files}
    assert got["0"].keys() == got["1"].keys()
    for key, v in got["1"].items():
        ref = got["0"][key]
        if key.endswith("memory"):
            lent, order, scratch, records, edges = v
            step, name = key.split("/")[1:3]
            assert list(ref[:2]) == [0, 0] and (lent > 0 or step == "0"), key  # (the first list has nothing to borrow yet)
            assert scratch <= ref[2] + 4096 and records <= ref[3] and edges <= 1.2 * ref[4], key
            assert not order or records < .5 * ref[3], key
            assert order or name != "large", key  # (on every GPU: no receiver pass on so many atoms reads the records)
        elif opts["TM_DETERMINISTIC"] == "1":
            np.testing.assert_array_equal(v, ref, err_msg=key)
        else:
            tol = 1e-11 if key.startswith("fp64") else 3e-6
            np.testing.assert_allclose(v, ref, rtol=0, atol=tol * max(1, np.abs(ref).max()), err_msg=key)
