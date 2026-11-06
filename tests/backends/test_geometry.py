"""Geometry rejection is checked on every evaluation, including cached graph reuse."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from support.helpers import make_model
from turbomace import Graph, _core, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def program():
    return export_model(make_model(hidden="4x0e+4x1o", max_ell=1))


@pytest.fixture(scope="module", params=[
    ("cpu", "fp64"), ("cpu", "fp32"),
    pytest.param(("cuda", "fp64"), marks=pytest.mark.cuda),
    pytest.param(("cuda", "fp32"), marks=pytest.mark.cuda),
    pytest.param(("metal", "fp32"), marks=pytest.mark.metal),
    pytest.param(("mps", "fp32"), marks=pytest.mark.metal),
], ids=["cpu-fp64", "cpu-fp32", "cuda-fp64", "cuda-fp32", "metal-host", "metal-mps"])
def model(request, program):
    device, precision = request.param
    if device == "cuda" and not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    if device in ("metal", "mps") and not getattr(_core, "has_metal", False):
        pytest.skip("needs Metal build and device")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("needs torch MPS")
    tm = load(program, device="metal" if device == "mps" else device, precision=precision,
              radial="exact" if device == "cpu" else "spline")
    return tm, device, precision


@pytest.fixture
def graph():
    # Atom 2 is isolated so the finite-position check cannot rely solely on edges.
    return Graph(positions=np.array([[0., 0., 0.], [1., 0.1, 0.], [10., 0., 0.]]),
                 species=np.array([0, 1, 2], dtype=np.int32), system=np.zeros(3, dtype=np.int32),
                 sender=np.array([0, 1], dtype=np.int32), receiver=np.array([1, 0], dtype=np.int32),
                 shifts=np.zeros((2, 3)), n_systems=1, version=73)


def evaluate(model, graph, route, derivatives=True, check_geometry=True):
    tm, device, _ = model
    if route == "graph":
        if device == "mps":
            pytest.skip("resident MPS path uses compute_torch")
        return tm.compute_graph(graph, forces=derivatives, virial=derivatives, node_energy=True)
    dev = device if device in ("cuda", "mps") else "cpu"
    real = torch.float32 if device == "mps" else torch.float64
    result = tm.compute_torch(
        torch.as_tensor(graph.positions, dtype=real, device=dev),
        torch.as_tensor(graph.species, dtype=torch.int32, device=dev),
        torch.as_tensor(graph.system, dtype=torch.int32, device=dev),
        torch.as_tensor(graph.sender, dtype=torch.int32, device=dev),
        torch.as_tensor(graph.receiver, dtype=torch.int32, device=dev),
        torch.as_tensor(graph.shifts, dtype=real, device=dev),
        graph.n_systems, version=graph.version, forces=derivatives, virial=derivatives,
        node_energy=True, check_geometry=check_geometry)
    return {key: value.cpu().numpy() for key, value in result.items()}


@pytest.mark.parametrize("route", ["graph", "torch"])
@pytest.mark.parametrize("case,error", [
    ("nan_position", "nonfinite"), ("inf_isolated", "nonfinite"),
    ("nan_shift", "nonfinite"), ("inf_shift", "nonfinite"),
    ("collision", "coincident"), ("image_collision", "coincident"),
    ("tiny", "too small"), ("overflow", "nonfinite"),
])
def test_rejected_geometry_then_valid_cached_retry(model, graph, route, case, error):
    # Warm repeated evaluations also exercise CUDA graph replay when enabled.
    for _ in range(4):
        expected = evaluate(model, graph, route)
    positions, shifts = graph.positions.copy(), graph.shifts.copy()
    if case == "nan_position":
        positions[0, 0] = np.nan
    elif case == "inf_isolated":
        positions[2, 2] = np.inf
    elif case == "nan_shift":
        shifts[0, 0] = np.nan
    elif case == "inf_shift":
        shifts[1, 2] = -np.inf
    elif case == "collision":
        positions[1] = positions[0]
    elif case == "image_collision":
        shifts[0] = positions[0] - positions[1]
        shifts[1] = -shifts[0]
    elif case == "tiny":
        positions[1] = [1e-30 if model[1] == "mps" else 1e-200, 0., 0.]
    elif case == "overflow":
        positions[1] = [1e30 if model[1] == "mps" else 1e200, 0., 0.]
    malformed = replace(graph, positions=positions, shifts=shifts)
    with pytest.raises(RuntimeError, match=error):
        evaluate(model, malformed, route)
    actual = evaluate(model, graph, route)
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


@pytest.mark.parametrize("route", ["graph", "torch"])
def test_energy_only_rejects_geometry(model, graph, route):
    positions = graph.positions.copy()
    positions[2, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        evaluate(model, replace(graph, positions=positions), route, derivatives=False)
    assert np.isfinite(evaluate(model, graph, route, derivatives=False)["energy"]).all()


@pytest.mark.parametrize("route", ["graph", "torch"])
def test_small_positive_distance_is_not_regularized(model, graph, route):
    positions = graph.positions.copy()
    positions[1] = [1e-8, 0., 0.]
    result = evaluate(model, replace(graph, positions=positions), route)
    assert all(np.isfinite(value).all() for value in result.values())


@pytest.mark.parametrize("route", ["graph", "torch"])
def test_nonfinite_positions_with_no_edges(model, graph, route):
    graph = replace(graph, sender=np.empty(0, dtype=np.int32), receiver=np.empty(0, dtype=np.int32),
                    shifts=np.empty((0, 3)))
    positions = graph.positions.copy()
    positions[1, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        evaluate(model, replace(graph, positions=positions), route)
    assert np.isfinite(evaluate(model, graph, route)["energy"]).all()


@pytest.mark.parametrize("separation", [1e-40, 1e-50])
def test_precision_bounds_follow_consumed_geometry(model, graph, separation):
    _, device, precision = model
    if device == "mps" and separation == 1e-50:
        pytest.skip("the input itself rounds to exact zero in float32")
    positions = graph.positions.copy()
    positions[1] = [separation, 0., 0.]
    tiny = replace(graph, positions=positions)
    rejects = (device == "cpu" and precision == "fp32") or device == "mps"
    rejects |= device == "metal" and separation == 1e-50
    if rejects:
        with pytest.raises(RuntimeError, match="too small"):
            evaluate(model, tiny, "torch")
    else:
        assert all(np.isfinite(value).all() for value in evaluate(model, tiny, "torch").values())
    if device == "cpu" and precision == "fp32":
        # This path uses double radial geometry and never consumes a float inverse radius.
        result = evaluate(model, tiny, "torch", derivatives=False)
        assert np.isfinite(result["energy"]).all()
    assert np.isfinite(evaluate(model, graph, "torch")["energy"]).all()


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_cuda_async_call_can_be_checked_explicitly(program, graph, precision):
    if not (_core.has_cuda and torch.cuda.is_available()):
        pytest.skip("needs CUDA build and device")
    tm = load(program, device="cuda", precision=precision)
    positions = graph.positions.copy()
    positions[2, 0] = np.nan
    evaluate((tm, "cuda", precision), replace(graph, positions=positions), "torch", check_geometry=False)
    with pytest.raises(RuntimeError, match="nonfinite"):
        tm.engine.check_geometry()
    evaluate((tm, "cuda", precision), graph, "torch")
