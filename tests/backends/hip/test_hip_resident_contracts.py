"""Host-side dispatch, storage and failure-lifetime tests; no AMD execution claim."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import torch

from turbomace import _hip_backend
from turbomace import _hip_torch as resident


@pytest.fixture
def backend(monkeypatch):
    calls = []
    value = SimpleNamespace(has_resident=True, has_prepared_graph=True, has_caller_streams=True,
                            resident_api_version=1, device_count=lambda: 2,
                            runtime_version=lambda: calls.append("runtime") or 60342134)
    monkeypatch.setattr(_hip_backend, "load_backend", lambda: value)
    monkeypatch.setattr(torch.version, "hip", "6.3.42134")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    return value, calls


def test_rocm_dispatch_capabilities_and_runtime_cache(backend, monkeypatch):
    extension, calls = backend
    model = SimpleNamespace(device="hip:1")
    assert _hip_backend.canonical_device("cuda:1") == "hip:1"
    assert _hip_backend.resident_backend(model, torch) == torch.device("cuda:1")
    assert _hip_backend.resident_backend(model, torch) == torch.device("cuda:1")
    assert calls == ["runtime"]  # no per-call runtime/device query
    extension.has_prepared_graph = False
    with pytest.raises(NotImplementedError, match="has_prepared_graph"):
        _hip_backend.resident_backend(model, torch, "has_prepared_graph")
    monkeypatch.setattr(torch.version, "hip", "7.16.0")
    with pytest.raises(RuntimeError, match="incompatible"):
        _hip_backend.resident_backend(model, torch)


def test_non_rocm_and_late_initialization_fail_before_native(backend, monkeypatch):
    model = SimpleNamespace(device="hip:0")
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="ROCm PyTorch"):
        _hip_backend.resident_backend(model, torch)
    monkeypatch.setattr(torch.version, "hip", "6.3")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="before constructing"):
        _hip_backend.resident_backend(model, torch)


def test_rocm_tensor_cannot_enter_nvidia_helper(monkeypatch):
    from turbomace.model import TurboMACE
    monkeypatch.setattr(torch.version, "hip", "6.3")
    model = TurboMACE.__new__(TurboMACE)
    model.is_cuda, model.is_hip = True, False
    class Trap:
        def __getattr__(self, name):
            pytest.fail(f"ROCm entered NVIDIA helper {name}")
    model.engine = Trap()
    with pytest.raises(RuntimeError, match="NVIDIA backend"):
        model.compute_torch(*(torch.zeros(1) for _ in range(6)), 1)


@pytest.mark.parametrize("value", [True, torch.tensor(1)])
def test_counts_are_host_integers(value):
    with pytest.raises(TypeError, match="host integer"):
        resident.integer(value, "n_systems")


def test_version_and_count_bounds():
    assert resident.integer(np.int64(4), "n_systems") == 4
    assert resident.integer(1 << 40, "version", nonnegative=False) == 1 << 40
    for value in (-1, 1 << 31):
        with pytest.raises(ValueError):
            resident.integer(value, "n_systems")
    with pytest.raises(ValueError, match="int64"):
        resident.integer(1 << 64, "version", nonnegative=False)


def test_tensor_view_and_overlap_contracts():
    storage = torch.zeros(100, dtype=torch.float64)
    view = storage[10:20]
    resident.tensor(torch, view, "input", torch.device("cpu"), torch.float64, (10,))
    with pytest.raises(ValueError, match="overlap"):
        resident.no_alias([view], [storage[19:21]])
    resident.no_alias([view], [storage[20:22]])
    with pytest.raises(ValueError, match="contiguous"):
        resident.tensor(torch, storage[::10], "feature", torch.device("cpu"), torch.float64)
    with pytest.raises(ValueError, match="overlap"):
        resident.no_alias([], [storage[10:12], storage[11:13]])


@pytest.mark.parametrize("graph_only", [False, True])
def test_torch_embedding_matches_canonical_rows(graph_only):
    from turbomace.embedding import graph_embedding, joint_embedding
    spec = {"features": [
        {"name": "kind", "type": "categorical", "per": "graph", "table": "table", "offset": 1},
        {"name": "x", "type": "continuous", "per": "graph" if graph_only else "node",
         "w1": "w1", "w2": "w2", "act": {"fn": "silu", "cst": 0.7}}],
        "proj": "proj", "proj_act": {"fn": "tanh", "cst": 1.2}}
    program = SimpleNamespace(meta={"embedding": spec}, tensors={
        "table": np.arange(6, dtype=np.float64).reshape(3, 2),
        "w1": np.array([[2.0, -1.0]]), "w2": np.array([[0.5], [0.3]]),
        "proj": np.array([[0.3, 0.2], [-0.4, 0.1], [0.5, -0.2]])})
    model = SimpleNamespace(program=program, _hx_id=3, _hx_per_system=graph_only)
    system = torch.tensor([1, 0, 1], dtype=torch.int32)
    features = {"kind": torch.tensor([-1.0, 1.0]),
                "x": torch.tensor([0.2, -0.5] if graph_only else [0.2, -0.5, 0.8], dtype=torch.float64)}
    got, per_system, _ = resident._embedding(model, torch, system, 2, features, torch.device("cpu"))
    host = {name: value.numpy() for name, value in features.items()}
    expected = graph_embedding(program, 2, host) if graph_only else joint_embedding(program, system.numpy(), 2, host)
    np.testing.assert_allclose(got.numpy(), expected, rtol=2e-15, atol=2e-15)
    assert per_system == graph_only


def test_host_and_resident_entry_share_single_instance_gate():
    from turbomace.model import TurboMACE

    model = SimpleNamespace(is_hip=True)
    entered, release = threading.Event(), threading.Event()
    @_hip_backend.serialized
    def host_call(model):
        entered.set()
        assert release.wait(5)
    worker = threading.Thread(target=host_call, args=(model,))
    worker.start()
    assert entered.wait(5)
    try:
        # The public host entry must acquire the same gate before reading its inputs.
        with pytest.raises(RuntimeError, match="concurrent"):
            TurboMACE.compute(model, [])
        with pytest.raises(RuntimeError, match="concurrent"):
            with resident.exclusive(model):
                pytest.fail("resident call entered while host call owns model")
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    # Internal compute -> compute_graph -> compute_torch nesting remains legal.
    with resident.exclusive(model), resident.exclusive(model):
        pass


def test_embedding_failure_records_feature_ownership_before_consumption(monkeypatch):
    recorded, events = [], []
    class FakeCuda(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")
        def record_stream(self, stream):
            recorded.append(self.data_ptr())
    def fake(value):
        return torch.Tensor._make_subclass(FakeCuda, value, False)
    class Engine:
        def wait_stream(self, stream):
            events.append("wait")
        def record_stream(self, stream):
            events.append("failed-submission-completion")
        def compute_ptr(self, *args):
            pytest.fail("failed embedding must not submit inference")
    model = SimpleNamespace(device="hip:0", engine=Engine(), _prepared=None)
    monkeypatch.setattr(_hip_backend, "resident_backend", lambda *a: torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=123))
    x = fake(torch.zeros((2, 3), dtype=torch.float64))
    indices = fake(torch.zeros(2, dtype=torch.int32))
    shifts = fake(torch.zeros((2, 3), dtype=torch.float64))
    features = {"first": fake(torch.ones(2, dtype=torch.float64)),
                "second": fake(torch.ones(2, dtype=torch.float64))}
    output = (fake(torch.empty(1, dtype=torch.float64)), fake(torch.empty((2, 3), dtype=torch.float64)),
              fake(torch.empty((1, 3, 3), dtype=torch.float64)), fake(torch.empty(2, dtype=torch.float64)))
    def embedding(*args):
        # First feature has queued a consumer on B; second feature then fails validation.
        assert features["first"].data_ptr() in recorded and x.data_ptr() in recorded
        raise ValueError("second feature invalid")
    monkeypatch.setattr(resident, "_embedding", embedding)
    with pytest.raises(ValueError, match="second feature"):
        resident.compute(model, x, indices, indices, indices, indices, shifts, 1, 5,
                         True, True, features, True, False, None, output)
    assert events == ["wait", "failed-submission-completion"]
    # A strided feature must fail before consuming anything; numel-based spans
    # would otherwise miss aliases with the distant last element.
    features["first"] = fake(torch.ones(201, dtype=torch.float64)[::100])
    with pytest.raises(ValueError, match="contiguous"):
        resident.compute(model, x, indices, indices, indices, indices, shifts, 1, 5,
                         True, True, features, True, False, None, output)


@pytest.fixture
def resident_standin(monkeypatch):
    """CPU-backed tensor metadata stand-in: never calls a native HIP method."""
    class DeviceTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")
        def record_stream(self, stream):
            pass
    def device(value):
        return torch.Tensor._make_subclass(DeviceTensor, value, False)
    class Engine:
        calls = None
        fail_prepare = False
        def wait_stream(self, stream):
            pass
        def record_stream(self, stream):
            pass
        def compute_ptr(self, *args):
            self.calls = args
        def prepare_graph(self, *args):
            if self.fail_prepare:
                raise RuntimeError("injected prepare failure")
            self.calls = args
        def check_geometry(self):
            self.checked = True
    model = SimpleNamespace(device="hip:0", engine=Engine(), _prepared=None,
                            _flush_notices=lambda: None, _hx_id=None)
    monkeypatch.setattr(_hip_backend, "resident_backend", lambda *a: torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: SimpleNamespace(cuda_stream=123))
    monkeypatch.setattr(resident, "_embedding", lambda *a: (None, False, []))
    original_empty = torch.empty
    def empty(*args, **kwargs):
        kwargs["device"] = "cpu"
        return device(original_empty(*args, **kwargs))
    monkeypatch.setattr(torch, "empty", empty)
    return model, device


@pytest.mark.parametrize("node,slots", [(False, 3), (True, 4)])
def test_resident_reusable_outputs_and_native_argument_order(resident_standin, node, slots):
    model, device = resident_standin
    x = device(torch.zeros((2, 3), dtype=torch.float64))
    indices = device(torch.zeros(2, dtype=torch.int32))
    shifts = device(torch.zeros((2, 3), dtype=torch.float64))
    output = [device(torch.zeros(1, dtype=torch.float64)), device(torch.zeros((2, 3), dtype=torch.float64)),
              device(torch.zeros((1, 3, 3), dtype=torch.float64))]
    if slots == 4:
        output.append(device(torch.zeros(2, dtype=torch.float64)))
    result = resident.compute(model, x, indices, indices, indices, indices, shifts, 1, 7,
                              True, True, None, node, True, None, tuple(output))
    assert result["energy"] is output[0] and result["forces"] is output[1]
    assert result["dE_dstrain"] is output[2]
    assert model.engine.calls[:3] == (2, 2, 1)
    assert model.engine.calls[3] == x.data_ptr() and model.engine.calls[-2:] == (123, 0)
    assert model.engine.checked
    if node:
        assert result["node_energy"].shape == (2,)
        if slots == 4:
            assert result["node_energy"] is output[3]
    else:
        assert "node_energy" not in result


def test_prepared_counts_cells_and_failed_replacement(resident_standin):
    model, device = resident_standin
    indices = device(torch.zeros(2, dtype=torch.int32))
    image = device(torch.zeros((2, 3), dtype=torch.int32))
    resident.prepare_graph(model, indices, indices, indices, indices, image, 1, 1 << 40)
    assert model._prepared == (1 << 40, 2, 2, 1)
    x = device(torch.zeros((2, 3), dtype=torch.float64))
    cells = device(torch.eye(3, dtype=torch.float64)[None].contiguous())
    resident.compute(model, x, indices, indices, None, None, None, 1, 1 << 40,
                     True, True, None, False, False, cells, None)
    assert model.engine.calls[6:9] == (0, 0, 0) and model.engine.calls[-1] == cells.data_ptr()
    with pytest.raises(ValueError, match="version or atom/system"):
        resident.compute(model, x, indices, indices, None, None, None, 2, 1 << 40,
                         True, True, None, False, False, cells, None)
    model.engine.fail_prepare = True
    with pytest.raises(RuntimeError, match="prepare failure"):
        resident.prepare_graph(model, indices, indices, indices, indices, image, 1, 8)
    assert model._prepared is None


@pytest.mark.parametrize("entry", ["compute", "prepare"])
def test_corrected_resident_rejects_before_runtime_or_state_changes(monkeypatch, entry):
    from turbomace.model import TurboMACE
    class DeviceTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")
    positions = torch.Tensor._make_subclass(DeviceTensor, torch.zeros((2, 3)), False)
    def forbidden(*args, **kwargs):
        pytest.fail("corrected resident request reached runtime/device work")
    monkeypatch.setattr(_hip_backend, "resident_backend", forbidden)
    monkeypatch.setattr(torch.cuda, "current_stream", forbidden)
    monkeypatch.setattr(torch, "empty", forbidden)
    model = TurboMACE.__new__(TurboMACE)
    model.is_hip, model.is_cuda = True, False
    model.dispersion = object()
    model._prepared = (17, 2, 2, 1)
    model.engine = SimpleNamespace(wait_stream=forbidden, compute_ptr=forbidden, prepare_graph=forbidden)
    with pytest.raises(NotImplementedError, match="resident dispersion"):
        if entry == "compute":
            model.compute_torch(positions, None, None, None, None, None, 1)
        else:
            model.prepare_graph(None, None, None, None, None, 1, 17)
    assert model._prepared == (17, 2, 2, 1)


def test_reject_alias_of_dispersion_charge_before_output_writes(resident_standin):
    model, device = resident_standin
    model.dispersion = object()
    model._hip_dispersion = True
    x = device(torch.zeros((2, 3), dtype=torch.float64))
    indices = device(torch.zeros(2, dtype=torch.int32))
    charge = device(torch.ones(1, dtype=torch.float64))
    with pytest.raises(ValueError, match="overlap"):
        resident.compute(model, x, indices, indices, indices, indices, x, 1, 2, False, False, None, False, False,
                         None, (charge, None, None), total_charges=charge)
    assert model.engine.calls is None


def test_resident_polar_system_inputs_and_readback(resident_standin):
    from turbomace.model import TurboMACE

    model, device = resident_standin
    model.is_hip = model.is_polar = model._rho_dipoles = True
    model.is_cuda = False
    model._rho_id, model._spin_id, model._spin_width = 7, 6, 8
    model._polar_outputs_torch = TurboMACE._polar_outputs_torch.__get__(model)
    inputs, reads = [], []
    model.engine.set_system_inputs = lambda *args: inputs.append(args)
    model.engine.node_output_ptr = lambda val, dst, stream, cols: reads.append((val, stream, tuple(cols)))
    model.engine.system_sums_ptr = lambda src, width, dst, stream: reads.append(("sum", stream, width))
    x = device(torch.zeros((2, 3), dtype=torch.float64))
    indices = device(torch.zeros(2, dtype=torch.int32))
    shifts = device(torch.zeros((2, 3), dtype=torch.float64))
    args = (model, x, indices, indices, indices, indices, shifts, 1, 7, True, True, None, False, True, None, None)
    cell = np.diag([4., 4., 10.])
    with pytest.raises(ValueError, match="periodic flags"):
        resident.compute(*args)
    assert not inputs and model.engine.calls is None
    with pytest.raises(ValueError, match="finite"):
        resident.compute(*args, host_cells=cell, pbc=[True, True, False], total_charges=[np.nan])
    assert not inputs and model.engine.calls is None
    field = device(torch.tensor([.1, -.2, .3], dtype=torch.float64))
    with pytest.raises(ValueError, match="resident system input must be a contiguous"):
        resident.compute(*args, host_cells=cell, pbc=[True, True, False],
                         external_fields=device(torch.zeros(6, dtype=torch.float64)[::2]))
    # Reject a scalar energy output inside the field buffer before the
    # system input setter can replace engine state.
    storage = device(torch.zeros(3, dtype=torch.float64))
    out = (storage[1:2], device(torch.zeros_like(x)), device(torch.zeros((1, 3, 3), dtype=torch.float64)))
    with pytest.raises(ValueError, match="must not overlap"):
        resident.compute(*args[:-1], out, host_cells=cell, pbc=[True, True, False], external_fields=storage)
    assert not inputs and model.engine.calls is None
    result = resident.compute(*args, host_cells=cell, pbc=[True, True, False],
                              total_charges=[1.], total_spins=[2.], external_fields=field)
    assert inputs[0][0] == 1
    for actual, expected in zip(inputs[0][1:], (cell.ravel(), [1., 1., 0.], [1.], [2.], [.1, -.2, .3])):
        np.testing.assert_equal(actual, expected)
    assert reads == [(7, 123, (0,)), (7, 123, (3, 1, 2)), ("sum", 123, 3), (6, 123, tuple(range(8)))]
    for key, shape in (("charges", (2,)), ("dipole", (1, 3)), ("dipoles", (2, 3)), ("spins", (2,)),
                       ("spin_charge_density", (2, 2, 4))):
        assert result[key].shape == shape and result[key].device == x.device
