"""Gradients in the place of their values (TM_GRAD_IN_PLACE): the symmetric contraction's backward writes the gradient of its
input over the input, in untiled calls on more than 4,096 atoms. The kernels and their results are the same."""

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
for precision in ("fp32", "fp64", "mixed"):
    model = load(sys.argv[2], device="cuda", precision=precision)
    graph = build_graph([sample_structures()[0] * (7, 7, 7)], model.r_max, model.species_of)[0]  # 5,488 atoms
    for _ in range(2):  # (the second call reuses the plan)
        r = model.compute_graph(graph, node_energy=True)
    for k in ("energy", "node_energy", "forces", "dE_dstrain"):
        out[f"{precision}/{k}"] = np.array(r[k])
    out[f"{precision}/arena"] = model.engine.memory_report()["node_arena_used"]
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("variant, smaller, opts", [
    ("residual", False, {}), ("density", False, {}), ("nonlinear", False, {}), ("three_layers", False, {}),
    ("three_layers", True, {"TM_CONV_BLOCKS": "3"}), ("three_layers", True, {"TM_AUTO_CKPT": "1"})])
def test_gradients_in_place_keep_the_bits(tmp_path, variant_cases, variant, smaller, opts):
    variant_cases(variant)[0][0].save(str(tmp_path / "model.tmace"))
    got = {}
    for on in ("0", "1"):
        env = python_env({"TM_GRAD_IN_PLACE": on, "TM_DETERMINISTIC": "1", "TM_CONV_FIXED": "1", **opts},
                         remove=["TM_CONV_BLOCKS", "TM_CONV_ATOMIC", "TM_AUTO_CKPT"])
        run_python(_RUN, tmp_path / f"{on}.npz", tmp_path / "model.tmace", cwd=ROOT, env=env, timeout=900)
        with np.load(tmp_path / f"{on}.npz") as f:
            got[on] = {k: f[k] for k in f.files}
    for key, v in got["1"].items():
        if key.endswith("arena"):
            assert (v < got["0"][key]) if smaller else (v <= got["0"][key]), key
        else:
            np.testing.assert_array_equal(v, got["0"][key], err_msg=key)
