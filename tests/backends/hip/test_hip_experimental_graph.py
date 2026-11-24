"""Opt-in graph hardware gate. Defining these tests is not GPU qualification."""
from copy import deepcopy
import os

import numpy as np
import pytest

pytestmark = pytest.mark.hip


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_experimental_graph_staging_replay_and_invalidation(variant_cases, precision, radial):
    if os.environ.get("TM_HIP_EXPERIMENTAL_GRAPH") != "1" or os.environ.get("TM_GRAPH") == "0":
        pytest.skip("explicit experimental graph opt-in is required for this hardware gate")
    native = pytest.importorskip("turbomace._hip")
    if not native.device_count():
        pytest.skip("an AMD GPU is required")
    assert not getattr(native, "has_graph", False), "experimental replay must not advertise qualified graph capability"
    from turbomace import Graph, load
    program, oracle = variant_cases("residual")[0]
    sender, receiver = oracle["edge_index"]
    system = oracle["batch"].astype(np.int32)
    shifts = np.einsum("ei,eij->ej", oracle["unit_shifts"], oracle["cell"][system[receiver]])
    graph = Graph(positions=oracle["positions"].copy(), species=oracle["species"].astype(np.int32),
                  system=system, sender=sender.astype(np.int32), receiver=receiver.astype(np.int32),
                  shifts=shifts, n_systems=int(oracle["n_systems"]), version=700)
    candidate = load(deepcopy(program), device="hip", precision=precision, radial=radial)
    reference = load(deepcopy(program), device="hip", precision=precision, radial=radial)
    tolerance = 1e-10 if precision == "fp64" else 2e-6  # Existing HIP path parity gates.

    def compare(node_energy=True):
        direct = deepcopy(graph)
        direct.version = -1  # Rebuild/invalidate every call: this model always runs the eager warm path.
        expected = reference.compute_graph(direct, node_energy=node_energy)
        actual = candidate.compute_graph(graph, node_energy=node_energy)
        assert actual.keys() == expected.keys()
        for name in expected:
            assert np.isfinite(actual[name]).all()
            np.testing.assert_allclose(actual[name], expected[name], rtol=tolerance, atol=tolerance)
        return actual

    for _ in range(4):
        compare()
    stats = candidate.engine.memory_report()
    assert stats["experimental_graph_captures"] > 0, "capture fallback alone cannot qualify graph execution"
    assert stats["experimental_graph_replays"] > 0
    graph.positions = graph.positions.copy()
    graph.positions[0, 0] += 0.015  # Same topology version, fresh pointer and live geometry.
    changed = compare()
    repeated = compare()
    for name in changed:
        np.testing.assert_array_equal(changed[name], repeated[name])
    graph.version += 1
    compare(node_energy=False)
    compare(node_energy=False)
    candidate.engine.release_workspace()  # Captured workspace must drain before being released.
    compare()
    compare()
