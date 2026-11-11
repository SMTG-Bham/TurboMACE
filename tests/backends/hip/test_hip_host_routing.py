"""Exercise Python-to-native HIP routing with an explicitly non-numerical recorder."""

from types import SimpleNamespace

import numpy as np
import pytest


class RecordingEngine:
    """Record the native protocol; sentinel outputs only, no CPU or GPU inference."""

    spline_error = 0.0
    notices = []

    def __init__(self, n_values, n_elements, sh_lmax, r_max, device=0):
        self.constructor = (n_values, n_elements, sh_lmax, r_max, device)
        self.calls = []
        self.inputs = {}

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
                              device_info=device_info)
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


@pytest.mark.parametrize("device,index", [("hip", 0), ("hip:00", 0), ("hip:2", 2)])
@pytest.mark.parametrize("precision,engine", [("fp64", RecordingEngine), ("fp32", RecordingEngineF32)])
@pytest.mark.parametrize("radial", ["spline", "exact"])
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


@pytest.mark.parametrize("forces,virial,node_energy", [(False, False, False), (False, True, True),
                                                     (True, False, True), (True, True, False)])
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


def test_dispersion_is_rejected_before_native_loading(monkeypatch):
    from turbomace import Program, _hip_backend, load

    def no_import(name):
        raise AssertionError("unsupported dispersion reached the native module")

    monkeypatch.setattr(_hip_backend, "import_module", no_import)
    with pytest.raises(NotImplementedError, match="dispersion"):
        load(Program({}, [], {}), device="hip", dispersion=object())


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


def test_multigpu_rejects_hip_before_a_cuda_context(hip_factory):
    from turbomace import MultiGPU

    with pytest.raises(NotImplementedError, match="HIP MultiGPU"):
        MultiGPU([hip_factory[0]()])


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
