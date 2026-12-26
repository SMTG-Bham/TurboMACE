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


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
def test_direct_io_pointer_replacement_and_node_energy_fallback(variant_cases, precision, radial):
    """Stable caller pointers can replay. Replacing a pointer must not write to old storage."""
    if os.environ.get("TM_HIP_EXPERIMENTAL_GRAPH") != "1" or os.environ.get("TM_GRAPH") == "0":
        pytest.skip("explicit experimental graph opt-in is required for this hardware gate")
    torch = pytest.importorskip("torch")
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("direct IO requires ROCm PyTorch and an AMD GPU")
    from turbomace import load

    program, oracle = variant_cases("residual")[0]
    sender, receiver = oracle["edge_index"]
    model = load(deepcopy(program), device="hip", precision=precision, radial=radial)
    reference = load(deepcopy(program), device="hip", precision=precision, radial=radial)
    assert not model.engine.static_io
    model.engine.static_io = True
    device = "cuda:0"
    s = int(oracle["n_systems"])
    x, species, system, src, dst, images, cell = [
        torch.as_tensor(a, device=device).contiguous() for a in
        (oracle["positions"], oracle["species"].astype(np.int32), oracle["batch"].astype(np.int32),
         sender.astype(np.int32), receiver.astype(np.int32), oracle["unit_shifts"].astype(np.int32), oracle["cell"])]
    out = [torch.empty(size, device=device, dtype=torch.float64) for size in ((s,), x.shape, (s, 3, 3))]
    tol = 1e-10 if precision == "fp64" else 2e-6

    def compare(node=False, force=True):
        io = [out[0], out[1] if force else None, out[2]]
        x[0, 0] += 0.0001
        args = (x, species, system, src, dst, images, s)
        kw = dict(cells=cell, forces=force, virial=True, node_energy=node, check_geometry=False)
        expected = reference.compute_torch(*args, **kw, version=-1)
        actual = model.compute_torch(*args, **kw, out=io, version=902)
        assert actual.keys() == expected.keys()
        for k in actual:
            torch.testing.assert_close(actual[k], expected[k], rtol=tol, atol=tol)
        assert actual["energy"].data_ptr() == io[0].data_ptr()

    def direct_replays():
        return model.engine.memory_report()["experimental_graph_direct_replays"]

    for _ in range(4):
        compare()
    report = model.engine.memory_report()
    assert direct_replays() > 0 and report["experimental_graph_staging_bytes"] == 0
    assert report["experimental_graph_staging_bytes_avoided"] > 0
    for change in ("energy", "positions", "cells", "shifts", "forces", "virial"):
        before = direct_replays()
        if change == "positions":
            x = x.clone()
        elif change == "cells":
            cell = cell.clone()
            cell[0, 0, 0] += 0.002
        elif change == "shifts":
            images = images.clone()
        else:
            idx = ("energy", "forces", "virial").index(change)
            old = out[idx]
            snapshot = old.clone()
            out[idx] = torch.full_like(old, float("nan"))
        compare()
        assert direct_replays() == before, change
        for _ in range(3):
            compare()
        assert direct_replays() > before
        if change in ("energy", "forces", "virial"):
            assert torch.equal(old, snapshot)
    compare(force=False)
    before = direct_replays()
    for _ in range(4):
        compare(node=True)
    assert direct_replays() == before
    assert model.engine.memory_report()["experimental_graph_staging_bytes"] > 0

    caller = torch.cuda.Stream(device=device)
    caller.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(caller):
        for _ in range(4):
            compare()
    torch.cuda.current_stream(device).wait_stream(caller)
    assert direct_replays() > before
    model.engine.static_io = False
    before = direct_replays()
    for _ in range(3):
        compare()
    assert direct_replays() == before
    model.engine.check_geometry()
