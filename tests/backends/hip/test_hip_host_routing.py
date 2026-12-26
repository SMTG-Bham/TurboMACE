"""Exercise Python-to-native HIP routing with an explicitly non-numerical recorder."""

from types import SimpleNamespace

import numpy as np
import pytest


class RecordingOutOfMemory(RuntimeError):
    pass


class RecordingEngine:
    """Record the native protocol; sentinel outputs only, no CPU or GPU inference."""

    spline_error = 0.0
    notices = []

    def __init__(self, n_values, n_elements, sh_lmax, r_max, device=0):
        self.constructor = (n_values, n_elements, sh_lmax, r_max, device)
        self.calls = []
        self.inputs = {}
        self.releases = 0

    def release_workspace(self):
        self.releases += 1

    def set_options(self, spline, tol, budget):
        self.options = (spline, tol, budget)

    def add_op(self, *args):
        self.calls.append(("add_op", args))

    def set_present_elements(self, elements):
        self.elements = list(elements)

    def set_input(self, index, values, per_system=False):
        self.inputs[index] = (np.array(values, copy=True), per_system)

    def compute(self, pos, species, system, sender, receiver, shifts, n_systems, version,
                forces, virial, energy, force_out, virial_out, node_energy):
        self.calls.append(("compute", (pos.copy(), species.copy(), system.copy(), sender.copy(),
                                        receiver.copy(), shifts.copy(), n_systems, version, forces, virial)))
        assert pos.dtype == shifts.dtype == np.float64
        assert species.dtype == system.dtype == sender.dtype == receiver.dtype == np.int32
        assert all(x.flags.c_contiguous for x in (pos, species, system, sender, receiver, shifts))
        energy[:] = 7.0
        if force_out is not None:
            force_out[:] = 2.0
        if virial_out is not None:
            virial_out[:] = 3.0
        if node_energy is not None:
            node_energy[:] = 7.0 / len(pos)


class RecordingEngineF32(RecordingEngine):
    pass


@pytest.fixture
def hip_factory(monkeypatch):
    from turbomace import Program, _hip_backend, load

    devices = []

    def device_info(index):
        devices.append(index)
        return {"total_memory": 16 << 30}

    backend = SimpleNamespace(has_inference=True, HipEngine=RecordingEngine, HipEngineF32=RecordingEngineF32,
                              device_info=device_info, OutOfMemoryError=RecordingOutOfMemory,
                              mem_get_info=lambda index: (8 << 30, 16 << 30))
    monkeypatch.setattr(_hip_backend, "import_module", lambda name: backend)

    def create(**options):
        program = Program({"r_max": 4.5, "sh_lmax": 0, "atomic_numbers": [1]}, [], {})
        return load(program, device=options.pop("device", "hip"), **options)

    return create, devices


@pytest.fixture
def graph():
    from turbomace import Graph

    return Graph(positions=np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32),
                 species=np.array([0, 0], dtype=np.int64), system=np.array([0, 0], dtype=np.int64),
                 sender=np.array([0, 1], dtype=np.int64), receiver=np.array([1, 0], dtype=np.int64),
                 shifts=np.zeros((2, 3), dtype=np.float32), n_systems=1, version=17)


@pytest.mark.parametrize("device,index,precision,engine,radial", [
    ("hip", 0, "fp64", RecordingEngine, "spline"), ("hip:00", 0, "fp32", RecordingEngineF32, "exact"),
    ("hip:2", 2, "fp64", RecordingEngine, "exact")])
def test_native_engine_selection_and_budget(hip_factory, device, index, precision, engine, radial):
    create, devices = hip_factory
    model = create(device=device, precision=precision, radial=radial, elements=[1])
    assert type(model.engine) is engine
    assert model.is_hip and not model.is_cuda and not model.is_metal
    assert model.device == f"hip:{index}"
    assert model.engine.constructor[1:] == (1, 0, 4.5, index)
    assert model.engine.options == (radial == "spline", 1e-7, 1 << 30)
    assert model.engine.elements == [0]
    assert devices == [index]


@pytest.mark.parametrize("forces,virial,node_energy", [(False, False, False), (True, True, True)])
def test_graph_uses_host_binding_and_preserves_output_contract(hip_factory, graph, forces, virial, node_energy):
    model = hip_factory[0]()
    result = model.compute_graph(graph, forces=forces, virial=virial, node_energy=node_energy)
    assert set(result) == {"energy"} | ({"forces"} if forces else set()) | (
        {"dE_dstrain"} if virial else set()) | ({"node_energy"} if node_energy else set())
    np.testing.assert_array_equal(result["energy"], [7.0])
    if forces:
        np.testing.assert_array_equal(result["forces"], np.full((2, 3), 2.0))
    if virial:
        np.testing.assert_array_equal(result["dE_dstrain"], np.full((1, 3, 3), 3.0))
    if node_energy:
        np.testing.assert_array_equal(result["node_energy"], [3.5, 3.5])
    assert all(x.dtype == np.float64 for x in result.values())
    call, arrays = model.engine.calls[-1]
    assert call == "compute" and arrays[6:] == (1, 17, forces, virial)


def test_host_feature_rows_are_given_to_native_input_setter(hip_factory, monkeypatch):
    from turbomace import embedding

    model = hip_factory[0]()
    model._hx_id = 9
    model._hx_per_system = True
    calls = []

    def embed(n_systems, features):
        calls.append(n_systems)
        return np.array([[features["charge"][0], 2.0]])

    monkeypatch.setattr(embedding, "graph_embedding", lambda program, n, features: embed(n, features))
    model._set_features(np.array([0, 0]), 1, {"charge": np.array([1.0])})
    rows, per_system = model.engine.inputs[9]
    assert per_system
    np.testing.assert_array_equal(rows, [[1.0, 2.0]])
    model._set_features(np.array([0, 0]), 1, {"charge": np.array([1.0])})
    assert calls == [1]
    model._set_features(np.array([0, 0]), 1, {"charge": np.array([3.0])})
    np.testing.assert_array_equal(model.engine.inputs[9][0], [[3.0, 2.0]])


def test_failed_feature_upload_invalidates_old_python_rows(hip_factory, monkeypatch):
    from turbomace import embedding

    model = hip_factory[0]()
    model._hx_id, model._hx_per_system = 9, True
    monkeypatch.setattr(embedding, "graph_embedding", lambda program, n, feats: feats["charge"].reshape(n, 1))
    system = np.array([0, 0])
    model._set_features(system, 1, {"charge": np.array([1.0])})
    original = model.engine.set_input

    def failed_upload(*args):
        model.engine.inputs.clear()  # native growth released its old allocation
        raise RecordingOutOfMemory("input allocation failed")

    monkeypatch.setattr(model.engine, "set_input", failed_upload)
    with pytest.raises(RecordingOutOfMemory):
        model._set_features(system, 1, {"charge": np.array([2.0])})
    monkeypatch.setattr(model.engine, "set_input", original)
    model._set_features(system, 1, {"charge": np.array([1.0])})
    np.testing.assert_array_equal(model.engine.inputs[9][0], [[1.0]])


@pytest.fixture
def recorded_batches(hip_factory, monkeypatch):
    """Non-numerical chunk recorder; real inference is tested on AMD separately."""
    from ase import Atoms

    model = hip_factory[0]()
    structures = []
    for index, count in enumerate((2, 3, 1, 4, 2)):
        atoms = Atoms("H" * count, positions=np.arange(count * 3).reshape(-1, 3), cell=[20, 20, 20], pbc=True)
        atoms.info["charge"] = index + 1
        structures.append(atoms)
    calls = []
    state = {"limit": None, "error": None, "systems_limit": None}

    def compute(chunk, graph, cells, pbcs, forces, stress, node_energy, single):
        ids = [a.info["charge"] for a in chunk]
        calls.append(ids)
        if state["error"] is not None:
            raise state["error"]
        if state["systems_limit"] is not None and len(chunk) > state["systems_limit"]:
            raise RecordingOutOfMemory("per-system metadata allocation refused")
        if state["limit"] is not None and len(graph.positions) > state["limit"]:
            raise RecordingOutOfMemory("native allocation refused")
        atom_ids = np.repeat(ids, [len(a) for a in chunk]).astype(float)
        values = {"energy": np.asarray(ids, dtype=float)}
        if forces:
            values["forces"] = np.repeat(atom_ids[:, None], 3, axis=1)
        if stress:
            values["dE_dstrain"] = np.repeat(np.asarray(ids, dtype=float)[:, None], 9, axis=1).reshape(-1, 3, 3)
        if node_energy:
            values["node_energy"] = atom_ids
        return model._finish(values, cells, pbcs, forces, stress, node_energy, single)

    monkeypatch.setattr(model, "_compute_built", compute)
    return model, structures, calls, state


@pytest.mark.parametrize("forces,stress,node_energy", [(False, False, False), (True, True, True)])
def test_host_batches_preserve_order_and_optional_outputs(recorded_batches, forces, stress, node_energy):
    model, structures, calls, _ = recorded_batches
    options = dict(forces=forces, stress=stress, node_energy=node_energy)
    expected = model.compute(structures, max_atoms=100, **options)
    calls.clear()
    actual = model.compute(iter(structures), max_atoms=4, **options)
    assert calls == [[1], [2, 3], [4], [5]]
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    # An oversized structure stays intact; single-Atoms and one-item list shapes remain distinct.
    one = model.compute(structures[0], max_atoms=1, **options)
    batch = model.compute([structures[0]], max_atoms=1, **options)
    assert np.ndim(one["energy"]) == 0 and batch["energy"].shape == (1,)
    empty = model.compute([], max_atoms=1, **options)
    assert empty["energy"].shape == (0,)


def test_typed_oom_halves_batches_without_losing_results(recorded_batches, monkeypatch):
    import torch

    model, structures, calls, state = recorded_batches
    expected = model.compute(structures, max_atoms=100, node_energy=True)
    calls.clear()
    state["limit"] = 4
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("HIP must use its own allocator"))
    actual = model.compute(structures, max_atoms=100, node_energy=True)
    assert calls[:3] == [[1, 2, 3, 4, 5], [1, 2], [1]]
    assert model.engine.releases == 2
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])
    state["limit"] = 1
    with pytest.raises(RecordingOutOfMemory):
        model.compute(structures[0])
    assert model.engine.releases == 4
    state["limit"] = None
    assert model.compute(structures[0])["energy"] == 1


def test_oom_retries_drop_unused_species_tables_in_input_order(recorded_batches, monkeypatch):
    model, structures, _, _ = recorded_batches
    structures = structures[:2]
    structures[1].numbers[:] = 6
    monkeypatch.setattr(model, "species_of", lambda numbers: (np.asarray(numbers) == 6).astype(np.int32))
    original = model._compute_built
    attempts = []
    model.engine.set_present_elements([0, 1])

    def limited(*args):
        attempts.append(list(model.engine.elements))
        if len(model.engine.elements) > 1:
            raise RecordingOutOfMemory("retained species tables exhaust the device")
        return original(*args)

    monkeypatch.setattr(model, "_compute_built", limited)
    actual = model.compute(structures, max_atoms=100)
    assert attempts == [[0, 1], [0], [1]]
    np.testing.assert_array_equal(actual["energy"], [1, 2])
    model.engine.set_present_elements([0, 1])
    attempts.clear()
    assert model.compute(structures[0])["energy"] == 1
    assert attempts == [[0, 1], [0]]


@pytest.mark.parametrize("completed_prefix", [False, True])
def test_oom_groups_remaining_species_and_restores_variable_atom_rows(recorded_batches, monkeypatch, completed_prefix):
    from ase import Atoms

    model, originals, calls, _ = recorded_batches
    structures = []
    # Interleaved species, varying atom counts, two empty systems and distinct
    # per-system features: output order cannot be reconstructed by equal slices.
    for index, (species, count) in enumerate(((1, 2), (6, 3), (1, 1), (6, 4), (1, 0), (1, 0))):
        atoms = Atoms(numbers=[species]*count, positions=np.arange(count*3).reshape(-1, 3),
                      cell=[20, 20, 20], pbc=True)
        atoms.info["charge"] = index + 1
        structures.append(atoms)
    if completed_prefix:
        prefix = originals[-1].copy()
        prefix.info["charge"] = 99
        structures.insert(0, prefix)
    monkeypatch.setattr(model, "species_of", lambda numbers: (np.asarray(numbers) == 6).astype(np.int32))
    options = dict(forces=True, stress=True, node_energy=True)
    expected = model.compute(structures, max_atoms=100, **options)
    calls.clear()
    original = model._compute_built
    attempts = []
    failed = False

    def mixed_budget(chunk, *args):
        nonlocal failed
        ids = [atoms.info["charge"] for atoms in chunk]
        attempts.append(ids)
        if not failed and (not completed_prefix or 99 not in ids):
            failed = True
            raise RecordingOutOfMemory("mixed-species allocation failed")
        return original(chunk, *args)

    monkeypatch.setattr(model, "_compute_built", mixed_budget)
    actual = model.compute(structures, max_atoms=2 if completed_prefix else 100, **options)
    assert attempts[0] == ([99] if completed_prefix else [1, 2, 3, 4, 5, 6])
    expected_execution = ([99] if completed_prefix else []) + [1, 3, 2, 4, 5, 6]
    assert [identity for chunk in calls for identity in chunk] == expected_execution
    assert model.engine.releases == 1
    for chunk in calls:
        atom_sets = {tuple(np.unique(atoms.numbers)) for atoms in structures if atoms.info["charge"] in chunk}
        assert len(atom_sets) == 1
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_unrelated_runtime_errors_are_not_retried(recorded_batches):
    model, structures, calls, state = recorded_batches
    state["error"] = RuntimeError("out of memory is part of this unrelated diagnostic")
    with pytest.raises(RuntimeError, match="unrelated diagnostic"):
        model.compute(structures, max_atoms=100)
    assert len(calls) == 1 and model.engine.releases == 0


@pytest.mark.parametrize("last_count", [0, 1])
def test_oom_makes_progress_with_empty_systems(recorded_batches, last_count):
    from ase import Atoms

    model, _, calls, state = recorded_batches
    structures = [Atoms(cell=[20, 20, 20], pbc=True),
                  Atoms("H" * last_count, cell=[20, 20, 20], pbc=True)]
    for index, atoms in enumerate(structures):
        atoms.info["charge"] = index + 1
    state["systems_limit"] = 1
    actual = model.compute(structures, max_atoms=2)
    assert calls == [[1, 2], [1], [2]]
    np.testing.assert_array_equal(actual["energy"], [1, 2])
    assert model.engine.releases == 1


def test_invalid_hip_atom_budget_is_rejected_before_execution(recorded_batches):
    model, structures, calls, _ = recorded_batches
    with pytest.raises(ValueError, match="max_atoms"):
        model.compute(structures, max_atoms=0)
    assert not calls


def test_automatic_budget_uses_native_free_memory_and_device(hip_factory, monkeypatch):
    import torch
    from turbomace import _hip_backend
    from turbomace._memory import _auto_max_atoms

    model = hip_factory[0](device="hip:2")
    backend = _hip_backend.load_backend()
    queries = []
    available = [8 << 30]

    def query(index):
        queries.append(index)
        return available[0], 16 << 30

    monkeypatch.setattr(backend, "mem_get_info", query)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *args: pytest.fail("HIP must query its own runtime"))
    roomy = _auto_max_atoms(model.device, "hip", model)
    available[0] = 16 << 20  # external allocations reduce the admissible batch
    constrained = _auto_max_atoms(model.device, "hip", model)
    assert 1 <= constrained < roomy
    model.precision = "fp32"
    assert _auto_max_atoms(model.device, "hip", model) >= constrained
    available[0] = 0
    assert _auto_max_atoms(model.device, "hip", model) == 1
    assert queries == [2] * 4


def test_roomy_mi210_budget_does_not_force_an_extra_8192_atom_call(hip_factory, monkeypatch):
    from turbomace import _hip_backend
    from turbomace._memory import _auto_max_atoms

    model = hip_factory[0](device="hip")
    monkeypatch.setattr(_hip_backend.load_backend(), "mem_get_info", lambda index: (64 << 30, 64 << 30))
    assert _auto_max_atoms(model.device, "hip", model) >= 8192


def test_invalid_dispersion_is_rejected_before_native_loading(monkeypatch):
    from turbomace import Program, _hip_backend, load

    def no_import(name):
        raise AssertionError("unsupported dispersion reached the native module")

    monkeypatch.setattr(_hip_backend, "import_module", no_import)
    with pytest.raises(TypeError, match="dispersion"):
        load(Program({}, [], {}), device="hip", dispersion=object())


@pytest.fixture
def host_correction_recorder(monkeypatch):
    """Sentinel host accumulation, not a numerical D3/D4 implementation."""
    import ctypes
    from turbomace import Dispersion, _core

    contexts = []

    class Context:
        def __init__(self, numbers, device, charge, indices):
            assert device == "cpu"  # a HIP model must never request CUDA dispersion
            self.numbers, self.indices, self.charge = numbers.copy(), indices.copy(), charge
            self.calls = []

        def set_charge(self, value):
            self.charge = value

        @property
        def stats(self):
            return {"calls": len(self.calls)}

        def compute_ptr(self, pos, cell, pbc, energy, force, virial, node, charges, stream, accumulate):
            self.calls.append((cell.copy(), pbc, bool(force), bool(virial), bool(node)))
            assert accumulate and stream == charges == 0 and pos
            array = lambda p, n: np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_double)), (n,))
            correction = float(self.numbers.sum()) + self.charge
            array(energy, 1)[0] += correction
            extent = int(self.indices.max()) + 1 if len(self.indices) else 0
            if force:
                array(force, extent * 3).reshape(-1, 3)[self.indices] += 1
            if virial:
                array(virial, 9)[:] += 2
            if node and len(self.indices):
                array(node, extent)[self.indices] += correction / len(self.indices)

    def create(config, numbers, device=0, *, charge=None, indices=None):
        context = Context(numbers, device, charge, indices)
        contexts.append(context)
        return context

    monkeypatch.setattr(_core, "has_host_dispersion", True)
    monkeypatch.setattr(Dispersion, "create_context", create)
    return contexts


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("forces,virial,node", [(False, False, False), (True, True, True)])
def test_hip_adds_explicit_host_correction_once(hip_factory, graph, host_correction_recorder,
                                              kind, forces, virial, node):
    from turbomace import Dispersion

    model = hip_factory[0](dispersion=Dispersion(model=kind, method="pbe", atm=True))
    cell, pbc = np.eye(3)[None] * 10, np.zeros((1, 3), dtype=bool)
    kwargs = dict(cells=cell, pbc=pbc, forces=forces, virial=virial, node_energy=node)
    if kind == "d4":
        kwargs["total_charges"] = [1.0]
    result = model.compute_graph(graph, **kwargs)
    correction = 3 if kind == "d4" else 2
    np.testing.assert_array_equal(result["energy"], [7 + correction])
    if forces:
        np.testing.assert_array_equal(result["forces"], np.full((2, 3), 3))
    if virial:
        np.testing.assert_array_equal(result["dE_dstrain"], np.full((1, 3, 3), 5))
    if node:
        np.testing.assert_array_equal(result["node_energy"], np.full(2, 3.5 + correction / 2))
    context, = host_correction_recorder
    assert context.calls[0][2:] == (forces, virial, node)
    # Same graph keeps its context, but charge and geometry remain per-call inputs.
    kwargs["cells"] = cell * 2
    if kind == "d4":
        kwargs["total_charges"] = [-1.0]
    again = model.compute_graph(graph, **kwargs)
    assert len(host_correction_recorder) == 1 and len(context.calls) == 2
    np.testing.assert_array_equal(context.calls[-1][0], cell[0] * 2)
    np.testing.assert_array_equal(again["energy"], [8 if kind == "d4" else 9])


def test_hip_host_dispersion_capability_and_geometry_errors(hip_factory, graph, monkeypatch,
                                                         host_correction_recorder):
    from turbomace import Dispersion, _core

    config = Dispersion(model="d4", method="pbe")
    model = hip_factory[0](dispersion=config)
    with pytest.raises(ValueError, match="requires cells and pbc"):
        model.compute_graph(graph)
    assert not host_correction_recorder
    monkeypatch.setattr(_core, "has_host_dispersion", False)
    with pytest.raises(RuntimeError, match="without dispersion support"):
        hip_factory[0](dispersion=config)


@pytest.mark.parametrize("kind", ["d3", "d4"])
@pytest.mark.parametrize("native", [True, False])
def test_hip_recorded_mace_plus_real_host_dispersion(hip_factory, graph, kind, native, monkeypatch):
    """Real host numerics with a recorded MACE sentinel; this is not GPU parity."""
    from turbomace import Dispersion, _core
    if not getattr(_core, "has_host_dispersion", False):
        pytest.skip("needs compiled host dispersion")
    config = Dispersion(model=kind, method="pbe", atm=True,
                        cutoff={"cn": 4, "disp2": 5, "disp3": 4})
    monkeypatch.delenv("TM_HIP_DISPERSION", raising=False)
    if native:
        from turbomace import _hip_backend
        from turbomace.dispersion import _host_module

        monkeypatch.setenv("TM_HIP_DISPERSION", "1")
        with pytest.raises(RuntimeError, match="rebuild"):
            hip_factory[0](dispersion=config)
        backend = _hip_backend.load_backend()
        backend.has_experimental_dispersion = True

        def context(numbers, model, params, device, *args, **kwargs):
            assert device == 0
            return _host_module().HostDispersionContext(numbers, model, params, *args, **kwargs)

        backend.DispersionContext = context
    model = hip_factory[0](dispersion=config)
    assert model._dispersion_state.device == ("hip:0" if native else "cpu")
    monkeypatch.delenv("TM_HIP_DISPERSION", raising=False)
    cell, pbc = np.eye(3) * 10, [False] * 3
    charge = 0.5 if kind == "d4" else 0.0
    correction = config.create_context([1, 1], device="cpu", charge=charge).evaluate(
        graph.positions.astype(np.float64), cell, pbc, True, True, True)
    result = model.compute_graph(graph, cells=cell, pbc=pbc, total_charges=[charge], node_energy=True)
    for key, baseline, term in (("energy", 7, "energy"), ("forces", 2, "forces"),
                                ("dE_dstrain", 3, "virial"), ("node_energy", 3.5, "node_energy")):
        expected = np.broadcast_to(baseline + correction[term], result[key].shape)
        np.testing.assert_allclose(result[key], expected, rtol=0, atol=1e-13)


def test_hip_host_correction_chunk_charges_and_resident_rejection(hip_factory, host_correction_recorder):
    from ase import Atoms
    from turbomace import Dispersion
    torch = pytest.importorskip("torch")
    model = hip_factory[0](dispersion=Dispersion(model="d4", method="pbe"))
    atoms = [Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[10] * 3) for _ in range(3)]
    for index, structure in enumerate(atoms):
        structure.info["total_charge"] = index - 1
    result = model.compute(atoms, max_atoms=2, node_energy=True)
    np.testing.assert_array_equal(result["energy"], [8, 9, 10])
    assert sum(len(c.calls) for c in host_correction_recorder) == 3
    # A requested resident path must fail rather than copy to host or omit D3/D4.
    with pytest.raises(NotImplementedError, match="resident tensor"):
        model.compute_torch(torch.empty((2, 3), device="meta"), None, None, None, None, None, 1)
    assert sum(len(c.calls) for c in host_correction_recorder) == 3


def test_prepared_device_graphs_are_explicitly_unsupported(hip_factory):
    model = hip_factory[0]()
    with pytest.raises(NotImplementedError, match="prepare_graph"):
        model.prepare_graph(None, None, None, None, None, 1, 1)
    with pytest.raises(NotImplementedError, match="cell lists"):
        model.set_cell_list({})
    with pytest.raises(NotImplementedError, match="counts-only"):
        model.prepare_graph_counts(None, None, {}, 1, 1)


def _torch_inputs(graph, torch):
    return [torch.tensor(getattr(graph, name), dtype=dtype) for name, dtype in (
        ("positions", torch.float64), ("species", torch.int32), ("system", torch.int32),
        ("sender", torch.int32), ("receiver", torch.int32), ("shifts", torch.float64))]


def test_cpu_tensors_use_native_host_staging(hip_factory, graph):
    torch = pytest.importorskip("torch")
    model = hip_factory[0]()
    result = model.compute_torch(*_torch_inputs(graph, torch), 1, node_energy=True)
    assert all(t.device.type == "cpu" and t.dtype == torch.float64 for t in result.values())
    assert result["energy"].item() == 7.0
    assert model.engine.calls[-1][0] == "compute"


def test_resident_tensors_and_unimplemented_torch_modes_raise(hip_factory, graph):
    torch = pytest.importorskip("torch")
    model = hip_factory[0]()
    args = _torch_inputs(graph, torch)
    with pytest.raises(NotImplementedError, match="resident tensor"):
        model.compute_torch(torch.empty((2, 3), device="meta"), *args[1:], 1)
    with pytest.raises(NotImplementedError, match="integer image"):
        model.compute_torch(*args[:-1], args[-1].to(torch.int32), 1)
    with pytest.raises(NotImplementedError, match="prepared graphs"):
        model.compute_torch(*args[:3], None, None, None, 1)
    with pytest.raises(NotImplementedError, match="out="):
        model.compute_torch(*args, 1, out=(None, None, None))
    assert not model.engine.calls


def test_ase_uses_host_neighbors_and_stress_conversion(hip_factory):
    ase = pytest.importorskip("ase")
    from turbomace.ase import TurboMACECalculator

    model = hip_factory[0]()
    atoms = ase.Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[5, 5, 5], pbc=True)
    atoms.calc = TurboMACECalculator(model)
    assert atoms.get_potential_energy() == 7.0
    np.testing.assert_array_equal(atoms.get_forces(), np.full((2, 3), 2.0))
    np.testing.assert_allclose(atoms.get_stress(voigt=False), np.full((3, 3), 3.0 / 125.0))
    np.testing.assert_array_equal(atoms.get_potential_energies(), [3.5, 3.5])
    with pytest.raises(NotImplementedError, match="NVIDIA"):
        TurboMACECalculator(model, neighbor_backend="cuda")


def test_multigpu_hip_host_dispatch_without_cuda_context(hip_factory, monkeypatch):
    from turbomace import MultiGPU
    import torch

    def forbidden(*args, **kwargs):
        raise AssertionError("HIP host dispatch must not enter a Torch CUDA context")
    monkeypatch.setattr(torch.cuda, "device", forbidden)
    model = hip_factory[0]()
    multi = MultiGPU([model])
    groups, values = multi._run(lambda m, items, indices: (m, items, indices), [1], [1])
    assert groups == [[0]] and values[0] == (model, [1], [0])
    for driver in (multi.md, multi.relax):
        with pytest.raises(NotImplementedError, match="HIP MultiGPU"):
            driver([])
    with pytest.raises(ValueError, match="one model per device"):
        MultiGPU([model, model])


def test_torchsim_rejects_hip_before_device_conversion_or_loading(hip_factory):
    pytest.importorskip("torch_sim")
    from turbomace.torchsim import TorchSimModel

    with pytest.raises(NotImplementedError, match="HIP backend"):
        TorchSimModel(hip_factory[0]())
    with pytest.raises(NotImplementedError, match="HIP backend"):
        TorchSimModel("not-a-model.tmace", device="hip:0")


def test_simulation_and_domains_fail_before_device_or_halo_work(hip_factory):
    pytest.importorskip("torch")
    from turbomace._simulation import _SimulationConfig
    from turbomace.domain_decomposition.driver import DomainSystem

    model = hip_factory[0]()
    config = _SimulationConfig()
    config._configure(model, {"domains": None})
    with pytest.raises(NotImplementedError, match="HIP MD/relaxation"):
        config._resolve_model()
    with pytest.raises(NotImplementedError, match="domain decomposition"):
        DomainSystem(model, None, None)


def test_ase_opt_in_hip_list_uses_selected_device_and_skin_versions(hip_factory, monkeypatch):
    from ase import Atoms
    from turbomace import neighbors
    from turbomace.ase import TurboMACECalculator

    calls = []

    def search(atoms, cutoff, *, images, device):
        calls.append((device, cutoff))
        assert images
        return neighbors._single_nl(atoms, cutoff, "native", images=True)

    model = hip_factory[0](device="hip:2")
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], cell=[6, 6, 6], pbc=True)
    monkeypatch.setattr(neighbors, "_hip_nl_numpy", search)
    atoms.calc = TurboMACECalculator(model, neighbor_backend="hip", skin=.5)
    assert atoms.get_potential_energy() == 7.
    builder = atoms.calc.neighbors
    first = builder.version
    atoms.positions[1, 0] += .01
    atoms.get_forces()
    assert builder.version == first and calls == [(2, model.r_max + .5)]
    atoms.positions[1, 0] += .6
    atoms.get_forces()
    assert builder.version != first and calls == [(2, model.r_max + .5)] * 2
    atoms.pbc = [True, True, False]
    atoms.get_forces()
    assert builder.n_builds == 3


def test_hip_neighbor_selection_fails_before_nvidia_access(monkeypatch):
    torch = pytest.importorskip("torch")
    from turbomace import neighbors

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("NVIDIA access"))
    assert neighbors.torchsim_neighbor_list("hip") is neighbors.hip_neighbor_list
    with pytest.raises(RuntimeError, match="ROCm PyTorch"):
        neighbors.hip_neighbor_list(None, None, None, 2., None)
    with pytest.raises(RuntimeError, match="ROCm PyTorch"):
        neighbors._single_nl(None, 2., "hip")
    monkeypatch.setattr(torch.version, "hip", "6.3")
    with pytest.raises(ValueError, match="ROCm positions"):
        neighbors.hip_neighbor_list(torch.zeros(2, 3), None, None, 2., None)
