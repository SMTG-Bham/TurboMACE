"""Atomic energy offsets and float32 resolution.

Atomic offsets must not round away fp32 interactions before float64 output assembly. Large per-atom reference
energies must not cost a float32 engine its energy resolution: foundation models carry atomic reference energies
of hundreds to thousands of eV per atom, and the engines keep them (and the output shift) out of the float32 node
energy and add them in float64, so the energy error is that of the interaction part, whatever the offset."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from support.helpers import mace_oracle, make_model, sample_structures
from support.model_cases import VARIANTS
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


# ---------------------------------------------------------------- large offsets (eV per atom)

OFFSET = -3000.0  # eV per atom: the float32 spacing near 3000 is 2.4e-4 eV, 3 orders above the interaction error


@pytest.fixture(scope="module")
def case():
    model = make_model()
    with torch.no_grad():
        model.atomic_energies_fn.atomic_energies += OFFSET
    return export_model(model), mace_oracle(model, sample_structures())


def _configs():
    out = [("cpu", "fp64", 1e-8), ("cpu", "fp32", 2e-6)]
    try:
        import turbomace._core as core

        if core.has_metal and core.metal_devices():
            out.append(("metal", "fp32", 2e-6))
    except Exception:
        pass
    return out


@pytest.mark.parametrize("device,precision,tol", _configs())
def test_energy_per_atom_error_is_independent_of_the_offset(case, device, precision, tol):
    prog, o = case
    n = np.bincount(o["batch"])
    out = load(prog, device=device, precision=precision).compute(sample_structures(), node_energy=True)
    assert np.abs((out["energy"] - o["energy"]) / n).max() < tol
    sizes = np.cumsum([0] + list(n))
    sums = [out["node_energy"][i:j].sum() for i, j in zip(sizes[:-1], sizes[1:])]
    np.testing.assert_allclose(sums, out["energy"], atol=1e-9 * abs(OFFSET) * n.max())  # per-atom energies keep it


def test_forces_and_stress_do_not_depend_on_the_offset(case):
    prog, o = case
    base = load(export_model(make_model()), precision="fp32").compute(sample_structures())
    out = load(prog, precision="fp32").compute(sample_structures())
    np.testing.assert_allclose(out["forces"], base["forces"], atol=2e-4)
    np.testing.assert_allclose(out["stress"], base["stress"], atol=2e-5)


@pytest.mark.metal
def test_metal_zero_copy_energy_keeps_the_offset(case):
    import turbomace._core as core

    if not (core.has_metal and core.metal_devices() and torch.backends.mps.is_available()):
        pytest.skip("needs a Metal device and torch MPS")
    prog, o = case
    tm = load(prog, device="metal", precision="fp32")
    snd, rcv = o["edge_index"]
    shifts = np.einsum("ei,eij->ej", o["unit_shifts"], o["cell"][o["batch"][snd]])
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a)).to(device="mps", dtype=dt)  # noqa: E731
    res = tm.compute_torch(t(o["positions"], torch.float32), t(o["species"], torch.int32), t(o["batch"], torch.int32),
                           t(snd, torch.int32), t(rcv, torch.int32), t(shifts, torch.float32), o["n_systems"],
                           node_energy=True)
    n = np.bincount(o["batch"])
    e = res["energy"].cpu().double().numpy()
    # the float32 output itself has a resolution of ~2.4e-4 eV near |E| ~ 3000 * N: compare to that, not to 1e-6
    assert np.abs(e - o["energy"]).max() < 3 * np.spacing(np.float32(np.abs(o["energy"]).max()))
    ne = res["node_energy"].cpu().double().numpy()
    assert np.abs(ne.sum() - o["energy"].sum()) < 1e-3 * len(ne)
