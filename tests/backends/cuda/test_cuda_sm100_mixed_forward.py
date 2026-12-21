"""SM100 mixed forward switches spline storage at the ordered-pair boundary."""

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

kw = dict(precision="fp64", radial="exact") if sys.argv[2] == "exact" else dict(precision="mixed")
model = load(os.environ[sys.argv[3]], device="cuda", **kw)
out = {}
for i, n in enumerate(map(int, sys.argv[4:])):
    print("PAIR CASE", n, file=sys.stderr, flush=True)
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (4, 4, (n + 127) // 128)
    del a[n:]
    a.rattle(.04, seed=807)
    g, *_ = build_graph([a], model.r_max + .12, model.species_of)
    graph = model.device_graph(g, repeated=False)
    for frame, shift in enumerate((0., .025, 0.)):
        xyz = g.positions.copy()
        xyz[1, 0] += shift
        graph.positions = xyz
        result = model.compute_graph(graph, forces=True, virial=True)
        for k in ("energy", "forces", "dE_dstrain"):
            assert np.isfinite(result[k]).all()
            out[f"{i}/{frame}/{k}"] = np.copy(result[k])
np.savez(sys.argv[1], **out)
"""


@pytest.mark.parametrize("model", ["TM_REPEATED_MPA0", "TM_REPEATED_MP0"])
def test_ordered_mixed_forward(tmp_path, model):
    import torch

    if torch.cuda.get_device_capability() != (10, 0) or not os.getenv(model):
        pytest.skip(f"requires SM100 and {model} pointing to the exported model")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    threshold = 24 * sms
    sizes = (3 * sms - 1, 3 * sms, 512, 4 * sms, 4 * sms + 1, threshold - 1, threshold, threshold + 1, 512)
    controls = ("TM_DETERMINISTIC", "TM_MX_H16", "TM_CONV_ORDER", "TM_CONV_LOC", "TM_CONV_SPLIT",
                "TM_FWD_J", "TM_FWD_JW", "TM_FWD_CPT", "TM_FWD_STAGE", "TM_FWD_SB", "TM_FWD_PF",
                "TM_CONV_FWD_BOUNDS", "TM_JIT", "TM_CONV_ATOMIC")
    marker = "SM100 ordered mixed forward with fp32 coefficients"
    for tag, override in (("auto", {}), ("compact", {"TM_MX_H16": "2"}),
                          ("deterministic", {"TM_DETERMINISTIC": "1"}), ("exact", {})):
        env = python_env({"TM_DEBUG": "1", "TM_GRAPH": "1", **override}, remove=controls)
        child = run_python(_RUN, tmp_path / f"{tag}.npz", tag, model, *map(str, sizes), cwd=ROOT, env=env)
        assert "using the generic CUDA kernels" not in child.stderr, child.stderr[-2000:]
        if tag == "auto":
            # MP-0 exports with a two-path second layer cannot use the
            # ten-path kernel. Check their fallback against exact fp64 too.
            two_paths = model == "TM_REPEATED_MP0" and "conv: n_ins 2 " in child.stderr
            if not two_paths and marker not in child.stderr and "generating paired fp32 receiver FMAs" not in child.stderr:
                pytest.skip("requires a CUDA 13 build with paired kernels")
            # The automatic mixed program should compile once, including on a cold cache.
            assert "forward kernels spill under launch bounds" not in child.stderr, child.stderr[-4000:]
        cases = child.stderr.split("PAIR CASE ")[1:]
        assert len(cases) == len(sizes), child.stderr
        for n, case in zip(sizes, cases):
            tile = model == "TM_REPEATED_MPA0" and 2 * sms < n <= 4 * sms
            assert ("SM100 shared ordered forward" in case) == (tag == "auto" and tile), (tag, n, case)
            density = model == "TM_REPEATED_MPA0" and 4 * sms < n < threshold
            paired = tag == "auto" and not two_paths and (density or n >= threshold)
            assert (marker in case) == paired, (tag, n, case)
    with np.load(tmp_path / "exact.npz") as ref:
        for tag in ("auto", "compact", "deterministic"):
            with np.load(tmp_path / f"{tag}.npz") as got:
                assert ref.files == got.files and ref.files
                for key in ref.files:
                    n = sizes[int(key.split("/")[0])]
                    limit = 1e-6 * n if key.endswith("/energy") else 2e-5 * np.abs(ref[key]).max()
                    error = np.abs(got[key] - ref[key]).max()
                    assert error <= limit, (tag, n, key, error, limit)
