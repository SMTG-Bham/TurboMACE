"""Reject malformed public inputs before they reach native pointer calls."""

import numpy as np
import pytest
import torch

from turbomace import load
from turbomace.model import TurboMACE
from turbomace.program import Program


class _NoNativeCalls:
    def compute(self, *args):
        raise AssertionError("invalid inputs reached the native CPU engine")

    def compute_ptr(self, *args):
        raise AssertionError("invalid inputs reached the native CUDA engine")


@pytest.fixture
def model():
    # Avoid dereferencing malformed buffers even if a validation regresses.
    tm = TurboMACE.__new__(TurboMACE)
    tm.device, tm.is_cuda, tm._hx_id = "cpu", False, None
    tm.engine = _NoNativeCalls()
    return tm


@pytest.fixture
def inputs():
    return dict(positions=torch.zeros((2, 3), dtype=torch.float64),
                species=torch.zeros(2, dtype=torch.int32),
                system=torch.zeros(2, dtype=torch.int32),
                sender=torch.tensor([0, 1], dtype=torch.int32),
                receiver=torch.tensor([1, 0], dtype=torch.int32),
                shifts=torch.zeros((2, 3), dtype=torch.float64), n_systems=1)


@pytest.mark.parametrize("name", ["positions", "species", "system", "sender", "receiver", "shifts"])
def test_tensor_dtype_checked_before_native_call(model, inputs, name):
    inputs[name] = inputs[name].to(torch.float32 if name in ("positions", "shifts") else torch.int64)
    with pytest.raises(TypeError, match=f"{name} must have dtype"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize("name", ["positions", "species", "system", "sender", "receiver", "shifts"])
def test_tensor_device_checked_before_native_call(model, inputs, name):
    inputs[name] = inputs[name].to("meta")
    with pytest.raises(ValueError, match=f"{name} must be on cpu"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize("name", ["positions", "species", "system", "sender", "receiver", "shifts"])
def test_tensor_contiguity_checked_before_native_call(model, inputs, name):
    value = inputs[name]
    inputs[name] = torch.empty((4, *value.shape[1:]), dtype=value.dtype)[::2]
    with pytest.raises(ValueError, match=f"{name} must be a contiguous"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize(("name", "shape"), [
    ("positions", (6,)), ("positions", (2, 2)), ("species", (1,)), ("system", (2, 1)),
    ("sender", (1, 2)), ("receiver", (1,)), ("shifts", (2, 2)),
])
def test_tensor_shape_checked_before_native_call(model, inputs, name, shape):
    inputs[name] = torch.zeros(shape, dtype=inputs[name].dtype)
    with pytest.raises(ValueError, match=f"{name} must have shape"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize("count", [-1, 0, 2**31, True])
def test_invalid_system_count(model, inputs, count):
    inputs["n_systems"] = count
    with pytest.raises(ValueError, match="n_systems"):
        model.compute_torch(**inputs)


def test_fractional_system_count_is_not_truncated(model, inputs):
    inputs["n_systems"] = 1.5
    with pytest.raises(TypeError, match="n_systems must be an integer"):
        model.compute_torch(**inputs)


def test_system_count_does_not_read_device_tensor_data(model, inputs):
    inputs["n_systems"] = torch.empty((), dtype=torch.int64, device="meta")
    with pytest.raises(TypeError, match="n_systems must be a host integer"):
        model.compute_torch(**inputs)


def test_lazy_negative_view_is_not_read_as_unnegated_storage(model, inputs):
    inputs["positions"] = torch._neg_view(torch.ones((2, 3), dtype=torch.float64))
    assert inputs["positions"].is_contiguous()
    with pytest.raises(ValueError, match="positions must resolve negative/conjugate"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize("device", ["cuda", "cuda:00", "cuda:1"])
def test_cuda_device_is_pinned_to_native_engine_index(monkeypatch, device):
    from turbomace import model as model_module

    monkeypatch.setattr(model_module._core, "has_cuda", True)
    monkeypatch.setattr(model_module._core, "CudaEngine", object, raising=False)
    seen = []

    def lower(program, engine_cls, **kwargs):
        seen.append(engine_cls.keywords["device"])
        return _NoNativeCalls(), {}

    monkeypatch.setattr(model_module, "lower", lower)
    tm = load(Program({"r_max": 4.5, "atomic_numbers": [1]}, [], {}), device=device)
    expected = 1 if device == "cuda:1" else 0
    assert tm.device == f"cuda:{expected}"
    assert seen == [expected]


def test_numpy_input_requires_explicit_tensor_conversion(model, inputs):
    inputs["positions"] = np.zeros((2, 3))
    with pytest.raises(TypeError, match="positions must be a torch.Tensor"):
        model.compute_torch(**inputs)


def test_cuda_model_rejects_host_pointers_without_device_access(model, inputs):
    model.device, model.is_cuda = "cuda:0", True
    with pytest.raises(ValueError, match="positions must be on cuda:0"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize(("options", "message"), [
    ({"device": "mps"}, "device must be"),
    ({"device": "cuda:-1"}, "device must be"),
    ({"device": "cuda:0:1"}, "device must be"),
    ({"radial": "splnie"}, "radial must be"),
    ({"precision": "fp16"}, "precision must be"),
    ({"precision": "fp32", "device": "cpu"}, "CPU backend supports only"),
])
def test_invalid_backend_options_are_not_silently_ignored(options, message):
    with pytest.raises(ValueError, match=message):
        load(Program({}, [], {}), **options)
