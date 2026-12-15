"""Forward slab ordering on Ampere, including a partial final receiver tile."""

import os

import numpy as np
import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import os
import sys
import numpy as np
from ase.build import bulk
from turbomace import load
from turbomace.neighbors import build_graph

m = load(os.environ["TM_REPEATED_MPA0"], device="cuda", precision=sys.argv[2])
out = {}
for n in (2047, 2048, 2049, 4091, 2047):
    print("SLAB CASE", n, file=sys.stderr, flush=True)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (8, 8, (n + 511) // 512)
    if len(a) > n:
        del a[np.random.default_rng(91).choice(len(a), len(a) - n, replace=False)]
    a.rattle(.05, seed=7)
    graph, *_ = build_graph([a], m.r_max + .12, m.species_of)
    view = m.device_graph(graph, repeated=False)
    for step in (0, 1, 0):
        xyz = graph.positions.copy()
        xyz[1, 0] += step * .03
        view.positions = xyz
        result = m.compute_graph(view, forces=True, virial=True, node_energy=True)
        for k, v in result.items():
            out[f"{len(out)}/{k}"] = np.copy(v)
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
def test_sm80_forward_slab_tiles(tmp_path, precision):
    """Changing the warp assignment preserves per-channel arithmetic and the ordered receiver lists."""
    import torch

    if torch.cuda.get_device_capability() != (8, 0) or not os.getenv("TM_REPEATED_MPA0"):
        pytest.skip("requires SM80 and TM_REPEATED_MPA0 pointing to the exported MPA-0 model")
    controls = ("TM_CONV_ATOMIC", "TM_CONV_SPLIT", "TM_FWD_CPT", "TM_FWD_STAGE", "TM_FWD_SB", "TM_FWD_PF",
                "TM_FWD_J", "TM_FWD_JW", "TM_CONV_FWD_BOUNDS", "TM_CONV_LOC", "TM_CONV_ORDER", "TM_SPLINE_PLANES", "TM_MX_H16")
    for name, opts in (("auto", {}), ("original", {"TM_FWD_CPT": "1"}), ("det", {"TM_DETERMINISTIC": "1"})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", "TM_DETERMINISTIC": "0", **opts}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{name}.npz", precision, cwd=ROOT, env=env)
        taken = ["SM80 slab grid" in case for case in child.stderr.split("SLAB CASE ")[1:]]
        assert taken == ([False, True, True, True, False] if name == "auto" else [False] * 5)
    with np.load(tmp_path / "auto.npz") as auto, np.load(tmp_path / "original.npz") as old:
        assert auto.files == old.files and auto.files
        for key in auto.files:
            if key.endswith(("/energy", "/node_energy")):
                np.testing.assert_array_equal(auto[key], old[key], err_msg=key)
            else:  # floating-point receiver atomics can change the final bits
                tol = 1e-11 if precision == "fp64" else 3e-6
                np.testing.assert_allclose(auto[key], old[key], rtol=tol, atol=tol, err_msg=key)
