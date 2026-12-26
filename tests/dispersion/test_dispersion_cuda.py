"""Native dispersion qualification against pinned oracles and resident execution."""

import json

import numpy as np
import pytest
import torch

from support.dispersion_helpers import (BOHR, HARTREE, FIXTURES, fixture_config as _fixture_config,
                                       fixture_geometry as _geometry)

from turbomace import Dispersion, _core


@pytest.fixture(params=[pytest.param("cuda", marks=pytest.mark.cuda), pytest.param("hip", marks=pytest.mark.hip)])
def gpu(request):
    if request.param == "hip":
        if not torch.version.hip or not torch.cuda.is_available():
            pytest.skip("needs ROCm PyTorch and an AMD device")
        return f"hip:{torch.cuda.current_device()}"
    if torch.version.hip or not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available():
        pytest.skip("needs native CUDA dispersion build and device")
    return torch.cuda.current_device()


def _fixture(model, group, name, parameter_set):
    version = "1.6.0" if model == "d3" else "4.2.0"
    path = FIXTURES / f"dft{model}-{version}" / f"{group}.jsonl"
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("name") == name and row.get("parameter_set") == parameter_set:
            assert not row.get("known_issue")
            return row
    raise AssertionError(f"missing oracle case {model}/{group}/{name}/{parameter_set}")


def _stats(context):
    return context.stats() if callable(context.stats) else context.stats


def _resident(context, positions, cell, pbc, *, forces=True, virial=True,
              node_energy=True, charges=False, stream=None, initial=0.0,
              accumulate=False):
    stream = torch.cuda.current_stream() if stream is None else stream
    n = len(positions)
    with torch.cuda.stream(stream):
        x = torch.as_tensor(positions, dtype=torch.float64, device="cuda").contiguous()
        outputs = {"energy": torch.full((), initial, dtype=torch.float64, device="cuda")}
        for key, shape, wanted in (("forces", (n, 3), forces), ("virial", (3, 3), virial),
                                   ("node_energy", (n,), node_energy), ("charges", (n,), charges)):
            if wanted:
                outputs[key] = torch.full(shape, initial, dtype=torch.float64, device="cuda")
        ptr = lambda key: outputs[key].data_ptr() if key in outputs else 0
        context.compute_ptr(x.data_ptr(), np.ascontiguousarray(cell, dtype=np.float64), list(pbc),
                            ptr("energy"), ptr("forces"), ptr("virial"), ptr("node_energy"),
                            ptr("charges"), stream.cuda_stream, accumulate)
        # A consumer queued immediately on the caller stream must see the results.
        copies = {key: value.clone() for key, value in outputs.items()}
    stream.synchronize()
    return {key: value.cpu().numpy() for key, value in copies.items()}


def _assert_outputs(actual, expected, keys=None, atol=2e-9):
    for key in expected if keys is None else keys:
        np.testing.assert_allclose(actual[key], expected[key], rtol=2e-10, atol=atol, err_msg=key)


ORACLE_CASES = [
    ("d3", "molecules", "water", "P1"),
    ("d3", "molecules", "water_dimer", "P2"),
    ("d3", "trimers", "cno_scalene", "P6"),
    ("d3", "periodic", "skewed_triclinic", "P1"),
    ("d3", "partial_pbc", "carbon_wire", "P1"),
    ("d4", "molecules", "water", "Q1"),
    ("d4", "molecules", "water_dimer", "Q2"),
    ("d4", "trimers", "cno_scalene", "Q6"),
    ("d4", "ions", "ammonium", "Q2"),
    ("d4", "periodic", "skewed_triclinic", "Q2"),
    ("d4", "periodic", "skewed_triclinic_unwrapped", "Q1"),
    ("d4", "eeq_stress", "hydrogen_cluster_indefinite", "Q1"),
]


@pytest.mark.parametrize("model,group,name,parameter_set", ORACLE_CASES,
                         ids=["-".join(case) for case in ORACLE_CASES])
def test_native_and_resident_match_pinned_dispersion_oracles(model, group, name, parameter_set, gpu):
    row = _fixture(model, group, name, parameter_set)
    config = _fixture_config(model, row)
    positions, cell, pbc = _geometry(row)
    host = config.create_context(row["numbers"], device=gpu).evaluate(positions, cell, pbc, True, True, True)
    actual = _resident(config.create_context(row["numbers"], device=gpu), positions, cell, pbc, charges=model == "d4")
    reference = {"energy": row["energy"] * HARTREE,
                 "forces": -np.array(row["gradient"]) * HARTREE / BOHR,
                 "virial": np.array(row["virial"]) * HARTREE}
    if model == "d4":
        reference["charges"] = row["charges"]
    _assert_outputs(host, reference)
    _assert_outputs(actual, reference)
    _assert_outputs(actual, host, keys=actual.keys())
    np.testing.assert_allclose(actual["node_energy"].sum(), actual["energy"], rtol=0, atol=2e-10)


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_explicit_neighbor_invalidation_preserves_skin_capacity_and_outputs(model, gpu):
    row = _fixture(model, "molecules", "water_dimer", "P2" if model == "d3" else "Q2")
    positions, cell, pbc = _geometry(row)
    context = _fixture_config(model, row, skin=1.0).create_context(row["numbers"], device=gpu)
    expected = _resident(context, positions, cell, pbc, charges=model == "d4")
    initial = _stats(context)
    assert initial["rebuilds"] == 1
    assert initial["capacity_edges"] > 0

    _assert_outputs(_resident(context, positions, cell, pbc, charges=model == "d4"), expected)
    cached = _stats(context)
    assert cached["rebuilds"] == 1
    assert cached["capacity_edges"] == initial["capacity_edges"]

    context.invalidate_neighbors()
    assert _stats(context) == cached  # Invalidation itself queues no evaluation.
    _assert_outputs(_resident(context, positions, cell, pbc, charges=model == "d4"), expected)
    rebuilt = _stats(context)
    assert rebuilt["rebuilds"] == 2
    assert rebuilt["capacity_edges"] == initial["capacity_edges"]

    _assert_outputs(_resident(context, positions, cell, pbc, charges=model == "d4"), expected)
    reused = _stats(context)
    assert reused["rebuilds"] == 2
    assert reused["capacity_edges"] == initial["capacity_edges"]


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_changing_cell_cache_matches_forced_rebuild_and_survives_output_changes(model, gpu):
    """A barostat strain may reuse edges, but must update physical cell values."""
    row = _fixture(model, "periodic", "skewed_triclinic", "P1" if model == "d3" else "Q1")
    positions, cell, pbc = _geometry(row)
    cached = _fixture_config(model, row, skin=1.0).create_context(row["numbers"], device=gpu)
    rebuilt = _fixture_config(model, row, skin=0).create_context(row["numbers"], device=gpu)
    for step in range(5):
        strain = np.array([[1 + step * 1e-5, step * 3e-6, 0], [0, 1 - step * 1e-5, 0], [0, 0, 1]])
        moved = positions @ strain + step * 1e-4 * np.sin(np.arange(positions.size).reshape(positions.shape))
        changed_cell = cell @ strain
        expected = _resident(rebuilt, moved, changed_cell, pbc, charges=model == "d4")
        actual = _resident(cached, moved, changed_cell, pbc, charges=model == "d4")
        _assert_outputs(actual, expected)
    assert _stats(cached)["rebuilds"] == 1
    assert _stats(rebuilt)["rebuilds"] == 5
    # Crossing the skin must rebuild and still agree, including EEQ cell updates.
    positions[0, 0] += 0.8
    _assert_outputs(_resident(cached, positions, cell, pbc), _resident(rebuilt, positions, cell, pbc))
    assert _stats(cached)["rebuilds"] == 2


@pytest.mark.parametrize("model", ["d3", "d4"])
@pytest.mark.parametrize("forces,virial,node_energy", [(False, False, False), (True, True, True)])
def test_optional_device_outputs_and_nondefault_stream(model, forces, virial, node_energy, gpu):
    row = _fixture(model, "molecules", "water_dimer", "P2" if model == "d3" else "Q2")
    positions, cell, pbc = _geometry(row)
    config = _fixture_config(model, row)
    expected = config.create_context(row["numbers"], device=gpu).evaluate(positions, cell, pbc, True, True, True)
    context = config.create_context(row["numbers"], device=gpu)
    stream = torch.cuda.Stream()
    for _ in range(2):
        actual = _resident(context, positions, cell, pbc, forces=forces, virial=virial,
                           node_energy=node_energy, charges=model == "d4", stream=stream)
        _assert_outputs(actual, expected, keys=actual.keys())
    assert _stats(context)["rebuilds"] == 1


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_context_can_alternate_streams_with_pending_output_consumers(model, gpu):
    """Workspace reuse must wait for scatter on the preceding caller stream."""
    row = _fixture(model, "molecules", "water_dimer", "P2" if model == "d3" else "Q2")
    positions, cell, pbc = _geometry(row)
    config = _fixture_config(model, row)
    context = config.create_context(row["numbers"], device=gpu)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    variants, references = [], []
    for step in range(2):
        moved = positions.copy()
        moved[0, 0] += step * .03
        variants.append(moved)
        references.append(config.create_context(row["numbers"], device=gpu).evaluate(moved, cell, pbc, True, True, True))
    pending = []
    for stream, moved, expected in zip(streams, variants, references):
        with torch.cuda.stream(stream):
            x = torch.tensor(moved, dtype=torch.float64, device="cuda")
            outputs = {key: torch.empty(shape, dtype=torch.float64, device="cuda")
                       for key, shape in (("energy", ()), ("forces", x.shape), ("virial", (3, 3)),
                                          ("node_energy", (len(x),)))}
            context.compute_ptr(x.data_ptr(), cell, pbc, outputs["energy"].data_ptr(),
                                outputs["forces"].data_ptr(), outputs["virial"].data_ptr(),
                                outputs["node_energy"].data_ptr(), 0, stream.cuda_stream, False)
            consumed = {key: value.clone() for key, value in outputs.items()}
        pending.append((x, outputs, consumed, expected))  # Retain every asynchronous buffer.
    for stream, (_, _, consumed, expected) in zip(streams, pending):
        stream.synchronize()
        _assert_outputs({key: value.cpu().numpy() for key, value in consumed.items()}, expected,
                        keys=consumed.keys())


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_index_gather_scatter_and_accumulation_preserve_other_systems(model, gpu):
    row = _fixture(model, "molecules", "water", "P2" if model == "d3" else "Q2")
    positions, cell, pbc = _geometry(row)
    config = _fixture_config(model, row)
    expected = config.create_context(row["numbers"], device=gpu).evaluate(positions, cell, pbc, True, True, True)
    indices = np.array([5, 1, 3], dtype=np.int32)
    global_positions = np.zeros((7, 3))
    global_positions[indices] = positions
    context = config.create_context(row["numbers"], device=gpu, indices=indices)
    actual = _resident(context, global_positions, cell, pbc, charges=model == "d4", initial=.25, accumulate=True)
    for key in ("energy", "virial"):
        np.testing.assert_allclose(actual[key], np.asarray(expected[key]) + .25, rtol=2e-10, atol=2e-9)
    for key in ("forces", "node_energy"):
        target = np.full_like(actual[key], .25)
        target[indices] += expected[key]
        np.testing.assert_allclose(actual[key], target, rtol=2e-10, atol=2e-9)
    if model == "d4":
        target = np.full(7, .25)
        target[indices] = expected["charges"]
        np.testing.assert_allclose(actual["charges"], target, rtol=0, atol=2e-10)


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_nonfinite_device_geometry_rejected_without_poisoning_context(model, gpu):
    row = _fixture(model, "molecules", "water", "P1" if model == "d3" else "Q1")
    positions, cell, pbc = _geometry(row)
    context = _fixture_config(model, row).create_context(row["numbers"], device=gpu)
    expected = _resident(context, positions, cell, pbc)
    for value in (np.nan, np.inf):
        broken = positions.copy()
        broken[0, 0] = value
        with pytest.raises((ValueError, RuntimeError), match="finite|geometry"):
            _resident(context, broken, cell, pbc)
        _assert_outputs(_resident(context, positions, cell, pbc), expected)


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_host_metadata_validation_and_device_context_reuse(model, gpu):
    row = _fixture(model, "molecules", "water", "P1" if model == "d3" else "Q1")
    positions, cell, pbc = _geometry(row)
    context = _fixture_config(model, row).create_context(row["numbers"], device=gpu)
    with pytest.raises((ValueError, RuntimeError)):
        context.evaluate(positions[:-1], cell, pbc, True, True, False)
    with pytest.raises((ValueError, RuntimeError)):
        context.evaluate(positions, np.eye(2), pbc, True, True, False)
    with pytest.raises((ValueError, RuntimeError)):
        context.evaluate(positions, cell, [True] * 3, True, True, False)
    # Host/device calls may alternate on one persistent context.
    host = context.evaluate(positions, cell, pbc, True, True, True)
    actual = _resident(context, positions + .001, cell, pbc, charges=model == "d4")
    expected = context.evaluate(positions + .001, cell, pbc, True, True, True)
    _assert_outputs(actual, expected, keys=actual.keys())
    _assert_outputs(actual, host, keys=("energy", "forces", "node_energy"))


def test_d4_minres_charge_update_and_resident_parity(gpu):
    """120 atoms selects MINRES rather than the <=111-atom shared-memory LU."""
    row = _fixture("d4", "molecules", "water", "Q1")
    water, cell, pbc = _geometry(row)
    offsets = np.array([(i % 4, (i // 4) % 5, i // 20) for i in range(40)]) * 3.2
    positions = (water[None] + offsets[:, None]).reshape(-1, 3)
    numbers = np.tile(row["numbers"], 40)
    config = Dispersion(model="d4", method="pbe", atm=False, cutoff={"cn": 6, "disp2": 8, "disp3": 5})
    context = config.create_context(numbers, device=gpu, charge=.5)
    for charge in (.5, -1.0):
        context.set_charge(charge)
        expected = config.create_context(numbers, device=gpu, charge=charge).evaluate(positions, cell, pbc, True, True, True)
        actual = _resident(context, positions, cell, pbc, charges=True)
        _assert_outputs(actual, expected, keys=actual.keys(), atol=5e-9)
        np.testing.assert_allclose(actual["charges"].sum(), charge, rtol=0, atol=1e-10)


def test_d4_resident_partial_periodicity_matches_the_host(gpu):
    """A slab through the resident (device) path equals the host evaluation."""
    row = _fixture("d4", "molecules", "water", "Q1")
    positions, _, _ = _geometry(row)
    cell, pbc = np.eye(3) * 15, [True, True, False]
    config = _fixture_config("d4", row)
    host = config.create_context(row["numbers"], device="cpu").evaluate(positions, cell, pbc, True, True, True)
    actual = _resident(config.create_context(row["numbers"], device=gpu), positions, cell, pbc, charges=True)
    for key in ("energy", "forces", "virial", "node_energy"):
        np.testing.assert_allclose(actual[key], host[key], rtol=1e-9, atol=1e-10, err_msg=key)


@pytest.mark.parametrize("model", ["d3", "d4"])
def test_resident_empty_system_has_zero_outputs(model, gpu):
    context = Dispersion(model=model, method="pbe").create_context(np.array([], dtype=np.int32), device=gpu)
    actual = _resident(context, np.empty((0, 3)), np.zeros((3, 3)), [False] * 3, charges=model == "d4")
    assert actual["energy"] == 0
    np.testing.assert_array_equal(actual["virial"], np.zeros((3, 3)))
    assert actual["forces"].shape == (0, 3)
    assert actual["node_energy"].shape == (0,)
