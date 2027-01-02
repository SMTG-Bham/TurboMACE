"""Native dispersion qualification against pinned oracles and resident execution."""

import json

import numpy as np
import pytest
import torch

from support.dispersion_helpers import (BOHR, HARTREE, FIXTURES, fixture_config as _fixture_config,
                                       fixture_geometry as _geometry)

from turbomace import Dispersion, _core
from turbomace.dispersion import _DispersionState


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
def test_contexts_of_small_molecules_share_their_memory(model, cuda):
    """A memory pool takes 32 MiB at least, so the contexts of a batch have one together and give it back at the end."""
    row = _fixture(model, "molecules", "water_dimer", "P2" if model == "d3" else "Q2")
    positions, cell, pbc = _geometry(row)
    config = _fixture_config(model, row)
    first = config.create_context(row["numbers"], device=0)  # (the kernels are loaded with it)
    expected = _resident(first, positions, cell, pbc)
    torch.cuda.synchronize()
    before = torch.cuda.mem_get_info()[0]
    contexts = [config.create_context(row["numbers"], device=0) for _ in range(64)]
    for context in contexts:
        _assert_outputs(_resident(context, positions, cell, pbc), expected)
    assert before - torch.cuda.mem_get_info()[0] < 256 << 20
    large = config.create_context(np.tile(row["numbers"], 400), device=0)
    places = np.concatenate([positions + [12.0 * k, 0.0, 0.0] for k in range(400)])
    _resident(large, places, cell, pbc)
    del large, context, contexts
    torch.cuda.synchronize()
    _assert_outputs(_resident(first, positions, cell, pbc), expected)
    assert before - torch.cuda.mem_get_info()[0] < 64 << 20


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


# --------------------------------------------------------------------------- D3 of a whole batch in one set of kernels


@pytest.fixture
def cuda():
    if (torch.version.hip or not getattr(_core, "has_dispersion", False) or not torch.cuda.is_available()
            or not getattr(_core, "has_host_dispersion", False)):
        pytest.skip("needs native CUDA and host dispersion builds and a device")
    return torch.cuda.current_device()


def _structures():
    """Cells of every kind, some equal ones in a row, molecules and an empty system: (numbers, positions, cell, pbc)."""
    from ase import Atoms
    from ase.build import bulk, molecule

    cu, salt = bulk("Cu", cubic=True), bulk("NaCl", "rocksalt", a=5.6, cubic=True) * (2, 1, 1)
    cu.rattle(0.05, seed=1)
    salt.rattle(0.1, seed=2)
    water = molecule("H2O")
    water.positions += 100
    slab = Atoms("COHAu", [[0, 0, 0], [1.2, 0, 0], [2, 1.5, 0.5], [0, 3, 2.5]], cell=[[6, 0, 0], [2, 5, 0], [0, 0, 0]],
                 pbc=(True, True, False))
    wire = Atoms("CHC", [[0, 0, 0], [1.1, 0, 0], [0, 1.4, 3]], cell=[20, 20, 4], pbc=(False, False, True))
    return [(a.numbers.astype(np.int32), a.positions.copy(), np.array(a.cell.array), np.array(a.pbc)) for a in
            (cu, cu, salt, bulk("Ti"), water, slab, Atoms(), wire, molecule("C60"))]


def _batch_call(batch, positions, forces=True, virial=True, node_energy=True, stream=None, initial=0.25):
    """The outputs of one call, which adds to ``initial``."""
    stream = torch.cuda.current_stream() if stream is None else stream
    shapes = {"energy": (batch["n"],), "forces": positions.shape if forces else None,
              "virial": (batch["n"], 3, 3) if virial else None, "node_energy": (len(positions),) if node_energy else None}
    with torch.cuda.stream(stream):
        x = torch.tensor(positions, dtype=torch.float64, device="cuda")
        out = {k: torch.full(shape, initial, dtype=torch.float64, device="cuda") for k, shape in shapes.items() if shape}
        batch["native"].compute_ptr(x.data_ptr(), *(out[k].data_ptr() if k in out else 0 for k in shapes),
                                    stream.cuda_stream)
        copies = {k: v.clone() for k, v in out.items()}
    stream.synchronize()
    return {k: v.cpu().numpy() - initial for k, v in copies.items()}


def _new_batch(config, structures, order, device):
    numbers = np.concatenate([s[0] for s in structures])[order]
    system = np.repeat(np.arange(len(structures)), [len(s[0]) for s in structures])[order].astype(np.int32)
    native = _core.DispersionBatch(np.ascontiguousarray(numbers), np.ascontiguousarray(system), len(structures),
                                   config.resolved_parameters, device)
    return {"native": native, "n": len(structures)}


@pytest.mark.parametrize("tiles", [1, 100000])
def test_batch_of_d3_matches_the_host_lists(tiles, cuda, monkeypatch):
    """Interleaved atoms, moving cells (within and beyond the margin of the tables of images) and every set of outputs,
    with the pairs in tiles and with stored sums for each pair."""
    monkeypatch.setenv("TM_D3_IMAGES", "0")  # the host evaluates neighbour lists
    monkeypatch.setenv("TM_D3_TILES", str(tiles))
    config = Dispersion(method="pbe", cutoff={"cn": 9, "disp2": 14, "disp3": 6})
    structures, rng = _structures(), np.random.default_rng(5)
    sizes = [len(s[0]) for s in structures]
    order = rng.permutation(sum(sizes))
    batch = _new_batch(config, structures, order, cuda)
    hosts = [config.create_context(s[0], device="cpu") for s in structures]
    pbc = np.array([s[3] for s in structures])
    streams = [None, torch.cuda.Stream()]
    for step, strain in enumerate((0.0, 0.0, 0.002, 0.05)):
        positions, cells, expected = [], [], []
        for (_, x, cell, axes), host in zip(structures, hosts):
            deformation = np.eye(3) + strain * rng.normal(size=(3, 3))
            positions.append((x + 0.02 * step * rng.normal(size=x.shape)) @ deformation)
            cells.append(cell @ deformation)
            expected.append(host.evaluate(np.ascontiguousarray(positions[-1]), cells[-1], axes.tolist(), True, True, True))
        reference = {"energy": np.array([e["energy"] for e in expected]),
                     "forces": np.concatenate([e["forces"] for e in expected])[order],
                     "virial": np.array([e["virial"] for e in expected]),
                     "node_energy": np.concatenate([e["node_energy"] for e in expected])[order]}
        assert batch["native"].set_cells(np.ascontiguousarray(cells), pbc)
        x = np.concatenate(positions)[order]
        for wanted in ((True, True, True), (True, False, False), (False, True, False), (False, False, True)):
            actual = _batch_call(batch, x, *wanted, stream=streams[step % 2])
            _assert_outputs(actual, reference, keys=actual.keys())
        batch["native"].check()
    stats = batch["native"].stats
    assert stats["evaluations"] == 16 and 2 <= stats["rebuilds"] <= 3  # none for the unchanged and the small strain


@pytest.mark.parametrize("single", [0, 1])
def test_batch_of_d3_in_tiles(single, cuda, monkeypatch):
    """Without stored sums of the pairs: little memory, and results that repeat bit for bit."""
    from ase.build import bulk

    config = Dispersion(method="pbe")
    rng = np.random.default_rng(9)
    structures = []
    for atoms in (bulk("MgO", "rocksalt", a=4.21, cubic=True) * (4, 4, 3), bulk("C", "diamond", a=3.57) * (6, 6, 4)):
        x = atoms.positions + rng.normal(scale=0.1, size=atoms.positions.shape)
        structures.append((atoms.numbers.astype(np.int32), x, np.array(atoms.cell), np.ones(3, dtype=bool)))
    order = rng.permutation(sum(len(s[0]) for s in structures))
    hosts = [config.create_context(s[0], device="cpu").evaluate(s[1], s[2], [True] * 3, True, True, True) for s in structures]
    reference = {"energy": np.array([e["energy"] for e in hosts]), "virial": np.array([e["virial"] for e in hosts]),
                 "forces": np.concatenate([e["forces"] for e in hosts])[order],
                 "node_energy": np.concatenate([e["node_energy"] for e in hosts])[order]}
    monkeypatch.setenv("TM_D3_TILES", "256")
    monkeypatch.setenv("TM_D3_FP32", str(single))
    batch = _new_batch(config, structures, order, cuda)
    assert batch["native"].set_cells(np.array([s[2] for s in structures]), np.ones((2, 3), dtype=bool))
    x, stream = np.concatenate([s[1] for s in structures])[order], torch.cuda.Stream()
    first, again = (_batch_call(batch, x, True, True, True, stream=stream) for _ in range(2))
    batch["native"].check()
    for key, value in reference.items():
        assert np.array_equal(first[key], again[key]), key
        np.testing.assert_allclose(first[key], value, rtol=0, atol=(1e-5 if single else 1e-11) * np.abs(value).max(), err_msg=key)
    assert batch["native"].stats["device_bytes"] < 4_000_000  # the sums of all pairs would take 118 MB


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("cells", [(3, 3, 3), (2, 4, 4), (3, 3, 4), (4, 4, 3), (4, 4, 4), (5, 5, 9)])
def test_threads_of_a_pair(cells, single, cuda):
    """Copper in cells of 108 to 900 atoms, whose pairs take 32, 16, 8, 4, 2 and 2 (in fp32: 1) threads each."""
    from ase.build import bulk

    config, atoms = Dispersion(method="pbe"), bulk("Cu", cubic=True) * cells
    atoms.rattle(0.1, seed=4)
    n, numbers, cell = len(atoms), atoms.numbers.astype(np.int32), np.array(atoms.cell)
    native = _core.DispersionBatch(numbers, np.zeros(n, dtype=np.int32), 1, config.resolved_parameters, cuda, single_pairs=single)
    assert native.set_cells(cell[None], np.ones((1, 3), dtype=bool))
    expected = config.create_context(numbers, device="cpu").evaluate(atoms.positions, cell, [True] * 3, True, True, True)
    for forces, virial in ((True, True), (True, False), (False, False)):
        actual = _batch_call({"native": native, "n": 1}, atoms.positions, forces, virial, True)
        native.check()
        for key, value in actual.items():
            np.testing.assert_allclose(value.reshape(np.shape(expected[key])), expected[key], rtol=0,
                                       atol=(1e-5 if single else 1e-11) * np.abs(expected[key]).max() + 1e-12, err_msg=key)


@pytest.mark.parametrize("single", [False, True])
def test_tiles_match_the_kernels_of_large_cells(single, cuda):
    """Systems above the limit of stored sums, next to each other in a batch."""
    from ase.build import bulk

    config, rng, structures = Dispersion(method="pbe"), np.random.default_rng(3), []
    for atoms in (bulk("Cu", cubic=True) * (6, 6, 8), bulk("MgO", "rocksalt", a=4.21, cubic=True) * (8, 8, 7)):  # 1,152 and 3,584
        x = atoms.positions + rng.normal(scale=0.1, size=atoms.positions.shape)
        structures.append((atoms.numbers.astype(np.int32), x, np.array(atoms.cell), np.ones(3, dtype=bool)))
    system = np.repeat([0, 1], [len(s[0]) for s in structures]).astype(np.int32)
    native = _core.DispersionBatch(np.concatenate([s[0] for s in structures]), system, 2, config.resolved_parameters, cuda,
                                   single_pairs=single)
    assert native.max_atoms(1152) >= 3584 > native.max_atoms(100)
    assert native.set_cells(np.array([s[2] for s in structures]), np.ones((2, 3), dtype=bool))
    actual = _batch_call({"native": native, "n": 2}, np.concatenate([s[1] for s in structures]), True, True, True)
    native.check()
    expected = [config.create_context(s[0], device=cuda, single_pairs=single).evaluate(s[1], s[2], [True] * 3, True, True, True)
                for s in structures]
    for key, value in actual.items():
        reference = np.array([e[key] for e in expected]) if key in ("energy", "virial") else np.concatenate([e[key] for e in expected])
        np.testing.assert_allclose(value, reference, rtol=0, atol=(1e-5 if single else 1e-11) * np.abs(reference).max(), err_msg=key)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("species", [(8, 1), (22, 38, 8, 6, 1, 79, 17)])
@pytest.mark.parametrize("model", ["d3", "d4"])
def test_three_body_term_matches_the_host(model, species, single, cuda, monkeypatch):
    """Rows of several tiles, with few species (in shared memory) and with many (read from global memory)."""
    from ase.build import bulk

    monkeypatch.setenv("TM_D3_FP32", str(int(single)))
    rng = np.random.default_rng(4)
    atoms = bulk("Cu", cubic=True) * (3, 2, 2)
    x, numbers = atoms.positions + rng.normal(scale=0.15, size=(48, 3)), rng.choice(species, size=48).astype(np.int32)
    config, pairs = (Dispersion(model=model, method="pbe", atm=atm, cutoff={"cn": 6, "disp2": 8, "disp3": 7}) for atm in (True, False))
    gpu, host, without = (c.create_context(numbers, device=d).evaluate(x, np.array(atoms.cell), [True] * 3, True, True, True)
                          for c, d in ((config, cuda), (config, "cpu"), (pairs, "cpu")))
    for key in ("energy", "forces", "virial", "node_energy"):
        scale = np.abs(host[key] - without[key]).max()  # of the three-body term
        assert scale > 0
        np.testing.assert_allclose(gpu[key], host[key], rtol=0, atol=(1e-5 if single else 1e-9) * scale + 1e-10, err_msg=key)


def test_batch_of_d3_with_many_pairs(cuda, monkeypatch):
    """Systems that need the pair sums in parts, with a thread per pair instead of a warp."""
    from ase.build import bulk

    monkeypatch.setenv("TM_D3_IMAGES", "0")
    config = Dispersion(method="pbe", cutoff={"cn": 9, "disp2": 14, "disp3": 6})
    structures = []
    for seed, repeat in enumerate(((8, 8, 7), (3, 3, 3), (8, 8, 7))):  # 1,792 atoms make 1.6 million pairs
        a = bulk("Cu", cubic=True) * repeat
        a.rattle(0.05, seed=seed)
        structures.append((a.numbers.astype(np.int32), a.positions, np.array(a.cell.array), np.array(a.pbc)))
    batch = _new_batch(config, structures, np.arange(sum(len(s[0]) for s in structures)), cuda)
    assert batch["native"].set_cells(np.array([s[2] for s in structures]), np.array([s[3] for s in structures]))
    actual = _batch_call(batch, np.concatenate([s[1] for s in structures]))
    expected = [config.create_context(s[0], device="cpu").evaluate(s[1], s[2], [True] * 3, True, True, True)
                for s in structures]
    np.testing.assert_allclose(actual["energy"], [e["energy"] for e in expected], rtol=1e-12)
    np.testing.assert_allclose(actual["virial"], [e["virial"] for e in expected], rtol=1e-9, atol=1e-8)
    for key in ("forces", "node_energy"):
        np.testing.assert_allclose(actual[key], np.concatenate([e[key] for e in expected]), rtol=0, atol=1e-10)


def test_batch_of_d3_reports_coincident_and_nonfinite_sites(cuda):
    config = Dispersion(method="pbe", cutoff={"cn": 6, "disp2": 8, "disp3": 6})
    x = np.array([[0.0, 0, 0], [1.5, 0, 0]])
    structure = (np.array([29, 29], dtype=np.int32), x, np.eye(3) * 3, np.ones(3, dtype=bool))
    batch = _new_batch(config, [structure], np.arange(2), cuda)
    assert batch["native"].set_cells(np.eye(3)[None] * 3, np.ones((1, 3), dtype=bool))
    good = _batch_call(batch, x)
    for broken in ([3.0, 0, 0], [np.nan, 0, 0]):
        _batch_call(batch, np.array([[0.0, 0, 0], broken]))
        with pytest.raises((ValueError, RuntimeError), match="coincid|closer than|not finite"):
            batch["native"].check()
        batch["native"].check()  # reported once
        _assert_outputs(_batch_call(batch, x), good, atol=0)


def test_state_takes_one_evaluator_for_a_batch_of_d3(cuda, monkeypatch):
    """The model's state: one evaluator while the atoms are the same, contexts for the forms it does not take."""
    species, system = np.array([0, 1, 1, 0]), np.array([1, 0, 1, 0])
    args = (species, system, 2, 5, np.eye(3)[None].repeat(2, axis=0) * 9, [True] * 3)
    state = _DispersionState(Dispersion(method="pbe"), [1, 8], cuda)
    assert state.prepare(*args)[0] == [] and state.batch is not None
    batch = state.batch
    state.prepare(*args[:3], 6, *args[4:])
    assert state.batch is batch and len(state.stats) == 1
    for config in (Dispersion(method="pbe", atm=True), Dispersion(method="pbe", damping="zero")):
        state = _DispersionState(config, [1, 8], cuda)
        assert len(state.prepare(*args)[0]) == 2 and state.batch is None
    monkeypatch.setenv("TM_D3_IMAGES", "0")
    state = _DispersionState(Dispersion(method="pbe"), [1, 8], cuda)
    assert len(state.prepare(*args)[0]) == 2 and state.batch is None


# --------------------------------------------------------------------------- isolated molecules in one context


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("form", [{"model": "d4"}, {"atm": True}, {"damping": "zero"}, {"model": "d2"}], ids=str)
def test_molecules_in_one_context_match_a_context_for_each(form, single, cuda):
    """Interleaved atoms of molecules of several sizes and charges, moves within and beyond the skin, and every set of
    outputs. The reference is a context for each, and the host's for the first geometry."""
    from ase.build import molecule

    from turbomace.dispersion import _Molecules

    config, d4, rng = Dispersion(method="pbe", **form), form.get("model") == "d4", np.random.default_rng(4)
    molecules = [molecule(name) for name in ("CH3CH2OH", "H2O", "C6H6", "CH4", "C60", "H2O", "bicyclobutane")]
    sizes, charges = [len(m) for m in molecules], np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.5, 0.0]) * d4
    order = rng.permutation(sum(sizes))
    system = np.repeat(np.arange(len(sizes)), sizes)[order].astype(np.int32)
    numbers = np.concatenate([m.numbers for m in molecules])[order].astype(np.int32)
    options = {"single_pairs": True} if single else {}
    together = _Molecules(config, numbers, system, len(sizes), cuda, options)
    assert together.set_cells(np.zeros((len(sizes), 3, 3)), np.zeros((len(sizes), 3), dtype=bool))
    if d4:
        together.set_charges(charges)
    batch = {"native": together, "n": len(sizes)}
    places = [np.flatnonzero(system == s).astype(np.int32) for s in range(len(sizes))]
    contexts = [config.create_context(numbers[at], cuda, charge=q if d4 else None, **options)
                for at, q in zip(places, charges)]
    start = np.concatenate([m.positions for m in molecules])[order]
    for step, move in enumerate((0.0, 0.01, 0.2)):
        x = np.ascontiguousarray(start + move * rng.normal(size=start.shape))
        for device in (cuda, "cpu")[:1 + (step == 0 and not single)]:
            each = contexts if device == cuda else [config.create_context(numbers[at], device, charge=q if d4 else None)
                                                    for at, q in zip(places, charges)]
            results = [c.evaluate(np.ascontiguousarray(x[at]), np.zeros((3, 3)), [False] * 3, True, True, True)
                       for c, at in zip(each, places)]
            reference = {"energy": np.array([r["energy"] for r in results]), "forces": np.zeros_like(x),
                         "virial": np.array([r["virial"] for r in results]), "node_energy": np.zeros(len(x))}
            for r, at in zip(results, places):
                reference["forces"][at], reference["node_energy"][at] = r["forces"], r["node_energy"]
            for wanted in ((True, True, True), (True, False, False), (False, False, True)):
                actual = _batch_call(batch, x, *wanted)
                _assert_outputs(actual, reference, keys=actual.keys())
    assert together.stats["rebuilds"] == 2


def test_molecules_in_one_context_report_their_errors(cuda):
    from turbomace.dispersion import _Molecules

    numbers, system = np.array([8, 1, 8, 1], dtype=np.int32), np.array([0, 0, 1, 1], dtype=np.int32)
    batch = {"native": _Molecules(Dispersion(model="d4", method="pbe"), numbers, system, 2, cuda, {}), "n": 2}
    batch["native"].set_charges(np.zeros(2))
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1.1, 0]])  # (sites of two molecules may coincide)
    good = _batch_call(batch, x)
    for broken, message in ((x[2], "closer than"), ([np.nan, 0, 0], "finite")):
        y = x.copy()
        y[3] = broken
        with pytest.raises((ValueError, RuntimeError), match=message):
            _batch_call(batch, y)
    np.testing.assert_array_equal(_batch_call(batch, x)["energy"], good["energy"])
    context = _core.DispersionContext(numbers, "d4", Dispersion(model="d4", method="pbe").resolved_parameters, cuda,
                                      molecules=[0, 2, 4])
    with pytest.raises((ValueError, RuntimeError), match="without periodic axes|resident"):
        context.evaluate(x, np.zeros((3, 3)), [False] * 3)
    with pytest.raises((ValueError, RuntimeError), match="total charge"):
        context.set_charges([0.0])
    with pytest.raises((ValueError, RuntimeError), match="first atoms"):
        _core.DispersionContext(numbers, "d3", Dispersion(method="pbe", atm=True).resolved_parameters, cuda,
                                molecules=[0, 3])


@pytest.mark.parametrize("form", [{"model": "d4"}, {"atm": True}, {"damping": "zero"}, {"atm": True, "skin": 0.0}], ids=str)
def test_contexts_of_a_batch_evaluate_in_parts(form, cuda):
    """The first parts of all contexts, then the rest of each, and the checks at the end: the same results as one call for
    each, with the list kept, built again or refused, and with positions that change before a call without its first part."""
    config, rng = Dispersion(method="pbe", cutoff={"cn": 9, "disp2": 14, "disp3": 8}, **form), np.random.default_rng(6)
    structures = [s for s in _structures() if len(s[0]) and (config.model != "d4" or not s[3].any() or np.linalg.det(s[2]))]
    numbers, first = [s[0] for s in structures], np.cumsum([0] + [len(s[0]) for s in structures])
    places = [np.arange(a, b, dtype=np.int32) for a, b in zip(first, first[1:])]
    parts, whole = ([config.create_context(z, cuda, indices=at) for z, at in zip(numbers, places)] for _ in range(2))
    cells, pbc = [np.ascontiguousarray(s[2]) for s in structures], [s[3].tolist() for s in structures]
    start = np.concatenate([s[1] for s in structures])

    class Batch:
        def __init__(self, contexts, first_parts):
            self.contexts, self.first_parts = contexts, first_parts

        def compute_ptr(self, x, energy, forces, virial, node_energy, stream):
            for c, cell, axes in zip(self.contexts, cells, pbc):
                if self.first_parts:
                    c.prepare_ptr(x, cell, axes, stream)
            for s, (c, cell, axes) in enumerate(zip(self.contexts, cells, pbc)):
                c.compute_ptr(x, cell, axes, energy + 8 * s, forces, virial + 72 * s if virial else 0, node_energy, 0, stream,
                              True, prepared=self.first_parts, deferred=self.first_parts)
            for c in self.contexts:
                c.check()

    for move in (0.0, 0.01, 0.01, 0.3, 0.0):
        x = np.ascontiguousarray(start + move * rng.normal(size=start.shape))
        new, old = (_batch_call({"native": Batch(c, c is parts), "n": len(structures)}, x) for c in (parts, whole))
        _assert_outputs(new, old, atol=1e-11)
    assert [c.stats["rebuilds"] for c in parts] == [c.stats["rebuilds"] for c in whole]
    plain, moved = Batch(parts, False), x + 0.02
    moved[::2] += 0.01
    for c, cell, axes in zip(parts, cells, pbc):
        device = torch.tensor(x, dtype=torch.float64, device="cuda")
        c.prepare_ptr(device.data_ptr(), cell, axes, torch.cuda.current_stream().cuda_stream)
    _assert_outputs(_batch_call({"native": plain, "n": len(structures)}, moved),
                    _batch_call({"native": Batch(whole, False), "n": len(structures)}, moved), atol=1e-11)
