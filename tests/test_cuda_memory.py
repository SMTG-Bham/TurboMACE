"""CudaEngine.memory_report: byte counts by buffer category after an evaluation (#20)."""

import numpy as np
import pytest

from turbomace import _core

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_memory_report_counts_engine_buffers(precision):
    import torch
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    from helpers import make_model, sample_structures
    from turbomace import load
    from turbomace.export.mace_export import export_model
    from turbomace.neighbors import build_graph

    tm = load(export_model(make_model()), device="cuda", precision=precision)
    g, _, _ = build_graph(sample_structures(), tm.r_max, tm.species_of)
    tm.compute_graph(g)
    rep = tm.engine.memory_report()
    assert rep["n_nodes"] == len(g.positions) and rep["n_edges"] == len(g.sender)
    for key in ("node_values", "edge_values", "graph", "edge_geometry", "device_used", "device_total"):
        assert rep[key] > 0, key
    per_value = sum(v for k, v in rep.items() if k.startswith("value "))
    assert per_value == rep["node_values"] + rep["edge_values"]
    # Y (values[0]) holds data and gradient for every edge: at least 2 * nY * E elements
    item = 4 if precision == "fp32" else 8
    n_y = (tm.program.sh_lmax + 1) ** 2 if hasattr(tm.program, "sh_lmax") else 1
    assert rep["value 0 sph"] >= 2 * n_y * rep["n_edges"] * item
    assert np.isfinite(rep["device_used"] / rep["device_total"])
