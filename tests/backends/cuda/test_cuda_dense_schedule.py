"""Binary spline scheduling on fixed and padded CUDA neighbour lists."""

import os

import pytest

from support.devices import requires_cuda
from support.process_helpers import ROOT, python_env, run_python

pytestmark = [pytest.mark.cuda, requires_cuda]

_RUN = r"""
import sys

import numpy as np
from ase.build import bulk

from turbomace import load
from turbomace.neighbors import build_graph

model = load(sys.argv[1], device="cuda", precision="fp32", radial="spline")
for n, scale, padding in [(895, 1., .04), (896, 1., .04), (1000, 1., .61),
                          (1000, 1.4, .04), (1000, 1., .04), (1000, 1., 1.)]:
    a = bulk("MgO", "rocksalt", a=4.21 * scale, cubic=True) * ((4, 4, 7) if n < 1000 else 5)
    del a[n:]
    a.rattle(.035, seed=13)
    graph, *_ = build_graph([a], model.r_max + padding, model.species_of)
    dense = 80 * n <= len(graph.sender) <= 128 * n
    assert dense == (scale == 1. and padding < 1.)
    print("DENSE CASE", n, len(graph.sender), file=sys.stderr, flush=True)
    dg = model.device_graph(graph, repeated=False)
    for step, offset in enumerate((0., .001, 0.)):
        pos = graph.positions.copy()
        pos[-1, 0] += offset
        dg.positions = pos
        result = model.compute_graph(dg, forces=True, virial=True)
        assert all(np.isfinite(v).all() for v in result.values())
        if step == 0:
            first = {k: v.copy() for k, v in result.items()}
        elif step == 1:
            assert not np.array_equal(result["forces"], first["forces"])
        else:
            for name in first:
                scale_out = n if name == "energy" else a.get_volume() if name == "dE_dstrain" else 1.
                np.testing.assert_allclose(result[name], first[name], atol=scale_out * 1e-5, rtol=0)
"""


@pytest.mark.parametrize("key", ["TM_REPEATED_MPA0", "TM_OMAT_TMACE"])
def test_dense_schedule(key):
    import torch

    if not os.getenv(key):
        pytest.skip(f"set {key} to the medium export")
    # Native convolution caches the deterministic setting on first use. The limits below count stored edges, inactive
    # ones included, so keep them in the rows (TM_SKIN_ROWS).
    env = python_env({"TM_DEBUG": "1", "TM_DETERMINISTIC": "0", "TM_SKIN_ROWS": "0"},
                     remove=[k for k in os.environ if k.startswith(
                         ("TM_FWD_", "TM_RECV_", "TM_CONV_", "TM_JIT", "TM_GRAPH"))])
    child = run_python(_RUN, os.path.abspath(os.environ[key]), cwd=ROOT, env=env)
    cases = child.stderr.split("DENSE CASE ")[1:]
    assert len(cases) == 6, child.stderr
    sm = torch.cuda.get_device_capability()
    count = torch.cuda.get_device_properties(0).multi_processor_count
    for case in cases:
        header, _, log = case.partition("\n")
        n, edges = map(int, header.split())
        dense = 80 * n <= edges <= 128 * n
        if sm == (8, 0):
            assert ("SM80 slab grid" in log) == (dense and n >= 896)
        if sm == (10, 0):
            # The original paired rule also admits rows with 32–64 neighbours.
            ordinary = 32 * n <= edges <= 64 * n
            assert ("SM100 medium paired" in log) == (6 * count < n <= 12 * count and (dense or ordinary))
            assert ("SM100 dense receiver" in log) == (dense and 6 * count < n < 8 * count)
