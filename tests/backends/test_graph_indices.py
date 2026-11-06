"""Invalid graph rebuilds fail before indexing and preserve the previous cache."""

from dataclasses import replace

import numpy as np
import pytest

from support.helpers import make_model
from turbomace import Graph, _core, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def program():
    return export_model(make_model(hidden="4x0e+4x1o", max_ell=1))


@pytest.fixture(params=[
    ("cpu", "fp64"),
    pytest.param(("cuda", "fp64"), marks=pytest.mark.cuda),
    pytest.param(("cuda", "fp32"), marks=pytest.mark.cuda),
], ids=["cpu", "cuda-fp64", "cuda-fp32"])
def models(request, program):
    device, precision = request.param
    if device == "cuda":
        import torch

        if not (_core.has_cuda and torch.cuda.is_available()):
            pytest.skip("needs CUDA build and device")
    kwargs = dict(device=device, precision=precision,
                  radial="exact" if device == "cpu" else "spline")
    return load(program, **kwargs), load(program, **kwargs)


@pytest.fixture
def graph():
    return Graph(
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0],
                            [10.0, 0.0, 0.0], [11.0, 0.0, 0.1]]),
        species=np.array([0, 1, 2, 0], dtype=np.int32),
        system=np.array([0, 0, 1, 1], dtype=np.int32),
        sender=np.array([0, 1, 2, 3], dtype=np.int32),
        receiver=np.array([1, 0, 3, 2], dtype=np.int32),
        shifts=np.zeros((4, 3)), n_systems=2, version=41,
    )


@pytest.mark.parametrize("field,value,error", [
    ("species", -1, "species index out of range for atom 0"),
    ("species", 3, "species index out of range for atom 0"),
    ("system", -1, "system index out of range for atom 0"),
    ("system", 2, "system index out of range for atom 0"),
    ("sender", -1, "sender index out of range for edge 0"),
    ("sender", 4, "sender index out of range for edge 0"),
    ("receiver", -1, "receiver index out of range for edge 0"),
    ("receiver", 4, "receiver index out of range for edge 0"),
    ("receiver", 2, "edge 0 connects different systems"),
])
def test_invalid_rebuild_preserves_cached_graph(models, graph, field, value, error):
    model, fresh = models
    expected = fresh.compute_graph(graph, node_energy=True)
    model.compute_graph(graph, node_energy=True)
    bad_values = getattr(graph, field).copy()
    bad_values[0] = value
    malformed = replace(graph, **{field: bad_values}, version=42)
    with pytest.raises(RuntimeError, match=error):
        model.compute_graph(malformed, node_energy=True)
    # Reuse the old version: failed validation must not partially overwrite its metadata.
    actual = model.compute_graph(graph, node_energy=True)
    for key, reference in expected.items():
        np.testing.assert_array_equal(actual[key], reference)


def test_valid_rebuild_after_rejection(models, graph):
    model, fresh = models
    malformed = replace(graph, system=np.array([0, 0, 2, 2], dtype=np.int32))
    with pytest.raises(RuntimeError, match="system index out of range for atom 2"):
        model.compute_graph(malformed)
    expected = fresh.compute_graph(graph)
    actual = model.compute_graph(graph)
    for key, reference in expected.items():
        np.testing.assert_array_equal(actual[key], reference)
