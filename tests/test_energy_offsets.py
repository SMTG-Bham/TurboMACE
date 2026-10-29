"""Atomic offsets must not round away fp32 interactions before float64 output assembly."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from helpers import make_model, sample_structures
from test_export_reference import VARIANTS
from turbomace import _core, load
from turbomace.export.mace_export import export_model
from turbomace.neighbors import build_graph


CUDA = pytest.mark.skipif(not (_core.has_cuda and torch.cuda.is_available()), reason="needs CUDA")
METAL = pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs Metal")
BACKENDS = [
    ("cpu", "fp64"), ("cpu", "fp32"),
    pytest.param("cuda", "fp64", marks=[pytest.mark.cuda, CUDA]),
    pytest.param("cuda", "fp32", marks=[pytest.mark.cuda, CUDA]),
    pytest.param("metal", "fp32", marks=[pytest.mark.metal, METAL]),
]


@pytest.fixture(scope="module", params=["residual", "agnesi_zbl"])
def offset_program(request):
    program = export_model(make_model(**VARIANTS[request.param]))
    head = next(op for op in program.ops if op.op == "energy")
    program.tensors[head.params["e0"]] = np.zeros_like(program.tensors[head.params["e0"]])
    head.attrs["shift"] = 0.0
    return program


def shifted_program(program, magnitude):
    shifted = deepcopy(program)
    head = next(op for op in shifted.ops if op.op == "energy")
    n = shifted.tensors[head.params["e0"]].size
    # Fractions also test that the model's offsets themselves are not narrowed to float32.
    offsets = magnitude * (np.arange(n) + 1) + 0.125
    shifted.tensors[head.params["e0"]] = offsets
    head.attrs["shift"] = -magnitude / 4 + 0.0625
    return shifted, offsets + head.attrs["shift"]


@pytest.mark.parametrize("device,precision", BACKENDS)
@pytest.mark.parametrize("magnitude", [2.0**24, 2.0**28])
def test_energy_offsets_preserve_interactions_and_derivatives(offset_program, device, precision, magnitude):
    shifted, offsets = shifted_program(offset_program, magnitude)
    base = load(offset_program, device=device, precision=precision)
    changed = load(shifted, device=device, precision=precision)
    graph, _, _ = build_graph(sample_structures()[::-1], base.r_max, base.species_of)
    graph.version = 71
    displaced = deepcopy(graph)
    displaced.positions[0, 0] += 0.01
    node_offset = offsets[graph.species]
    system_offset = np.bincount(graph.system, weights=node_offset, minlength=graph.n_systems)
    # Bound only float64 final assembly/reduction; no tolerance proportional to float32 offsets.
    node_tol = 8 * np.finfo(np.float64).eps * max(1.0, np.abs(node_offset).max())
    total_tol = 16 * np.finfo(np.float64).eps * max(1.0, np.abs(system_offset).max())
    results = []
    # CUDA: direct warmup, capture, then replay with changed geometry and the same cache key.
    for current in (graph, graph, displaced):
        a = base.compute_graph(current, forces=True, virial=True, node_energy=True)
        b = changed.compute_graph(current, forces=True, virial=True, node_energy=True)
        np.testing.assert_allclose(b["node_energy"] - node_offset, a["node_energy"], rtol=0, atol=node_tol)
        np.testing.assert_allclose(b["energy"] - system_offset, a["energy"], rtol=0, atol=total_tol)
        np.testing.assert_array_equal(b["forces"], a["forces"])
        np.testing.assert_array_equal(b["dE_dstrain"], a["dE_dstrain"])
        results.append((a, b))
    a0, b0 = results[0]
    a1, b1 = results[-1]
    np.testing.assert_allclose(b1["energy"] - b0["energy"], a1["energy"] - a0["energy"],
                               rtol=0, atol=2 * total_tol)


@pytest.mark.metal
@METAL
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs torch MPS")
def test_resident_mps_energy_offsets_have_float32_output_bound(offset_program):
    shifted, _ = shifted_program(offset_program, 2.0**28)
    tm = load(shifted, device="metal", precision="fp32")
    graph, _, _ = build_graph(sample_structures()[::-1], tm.r_max, tm.species_of)
    expected = tm.compute_graph(graph, forces=False, virial=False, node_energy=True)
    args = [torch.as_tensor(np.ascontiguousarray(getattr(graph, key)), device="mps", dtype=dtype)
            for key, dtype in (("positions", torch.float32), ("species", torch.int32),
                               ("system", torch.int32), ("sender", torch.int32),
                               ("receiver", torch.int32), ("shifts", torch.float32))]
    result = tm.compute_torch(*args, graph.n_systems, forces=False, virial=False, node_energy=True)
    for key in ("energy", "node_energy"):
        assert result[key].dtype == torch.float32
        actual = result[key].cpu().double().numpy()
        # The resident API returns one float32 value: sub-ULP interactions are not representable.
        ulp = np.abs(np.spacing(expected[key].astype(np.float32)).astype(np.float64))
        assert np.all(np.abs(actual - expected[key]) <= ulp + 2e-4)
