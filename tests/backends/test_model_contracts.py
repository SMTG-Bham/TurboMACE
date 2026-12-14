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


@pytest.mark.parametrize("name", ["positions", "sender"])
def test_tensor_dtype_checked_before_native_call(model, inputs, name):
    inputs[name] = inputs[name].to(torch.float32 if name in ("positions", "shifts") else torch.int64)
    with pytest.raises(TypeError, match=f"{name} must have dtype"):
        model.compute_torch(**inputs)


def test_tensor_device_checked_before_native_call(model, inputs):
    inputs["shifts"] = inputs["shifts"].to("meta")
    with pytest.raises(ValueError, match="shifts must be on cpu"):
        model.compute_torch(**inputs)


def test_tensor_contiguity_checked_before_native_call(model, inputs):
    inputs["species"] = torch.empty(4, dtype=torch.int32)[::2]
    with pytest.raises(ValueError, match="species must be a contiguous"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize(("name", "shape"), [("positions", (2, 2)), ("receiver", (1,))])
def test_tensor_shape_checked_before_native_call(model, inputs, name, shape):
    inputs[name] = torch.zeros(shape, dtype=inputs[name].dtype)
    with pytest.raises(ValueError, match=f"{name} must have shape"):
        model.compute_torch(**inputs)


@pytest.mark.parametrize("count", [0, True])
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


def test_sender_must_be_one_dimensional(model, inputs):
    inputs["sender"] = torch.zeros((2, 1), dtype=torch.int32)
    with pytest.raises(ValueError, match=r"sender must have shape \(E,\)"):
        model.compute_torch(**inputs)


def test_atom_virial_checks_its_inputs_first(model, inputs):
    with pytest.raises(ValueError, match="atom_virial cannot be combined with out="):
        model.compute_torch(**inputs, atom_virial=True, out=(torch.empty(1), None, None))
    inputs["positions"] = np.zeros((2, 3))
    with pytest.raises(TypeError, match="positions must be a torch.Tensor"):
        model.compute_torch(**inputs, atom_virial=True)


def test_out_buffers_are_for_cuda_models_only(model, inputs):
    model._head_id = None
    out = (torch.empty(1, dtype=torch.float64), torch.empty((2, 3), dtype=torch.float64), None)
    with pytest.raises(ValueError, match="out must be CUDA float64 contiguous tensors"):
        model.compute_torch(**inputs, virial=False, out=out)


@pytest.mark.parametrize("value", [-1, 1.5, True, "2"])
def test_num_threads_must_be_a_count(model, value):
    model.is_hip = model.is_metal = False
    with pytest.raises(ValueError, match=r"num_threads must be 0 \(OMP_NUM_THREADS\) or a positive integer"):
        model.num_threads = value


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
    ({"precision": "mixed"}, "runs on CUDA only"),
    ({"precision": "mixed", "device": "metal"}, "runs on CUDA only"),
])
def test_invalid_backend_options_are_not_silently_ignored(options, message):
    with pytest.raises(ValueError, match=message):
        load(Program({}, [], {}), **options)


@pytest.fixture
def species_model(monkeypatch):
    from types import SimpleNamespace
    from turbomace import model as model_module

    present = []
    engine = SimpleNamespace(set_present_elements=present.append)
    monkeypatch.setattr(model_module, "lower", lambda *args, **kwargs: (engine, {}))
    program = Program({"atomic_numbers": [1, 8, 118], "r_max": 4.5}, [], {})
    return load(program), present


@pytest.mark.parametrize("number", [-1, 2**64 - 1])
def test_atomic_numbers_cannot_wrap_around_species_table(species_model, number):
    tm, present = species_model
    with pytest.raises(IndexError, match="atomic numbers must lie"):
        tm.species_of([number])
    with pytest.raises(IndexError, match="atomic numbers must lie"):
        load(tm.program, elements=[number])
    assert not present


@pytest.mark.parametrize("number", [True, 8.0, "8"])
def test_atomic_numbers_require_integers(species_model, number):
    tm, present = species_model
    with pytest.raises(TypeError, match="atomic numbers must be integers"):
        tm.species_of([number])
    with pytest.raises(TypeError, match="atomic numbers must be integers"):
        load(tm.program, elements=[number])
    assert not present


def test_elements_rejects_unsupported_species_before_native_call(species_model):
    tm, present = species_model
    with pytest.raises(ValueError, match="elements \\[6\\] are not supported"):
        load(tm.program, elements=[6])
    assert not present


def test_elements_mapping_and_empty_selection(species_model):
    tm, present = species_model
    np.testing.assert_array_equal(tm.species_of([[118, 8], [1, 8]]), [[2, 1], [0, 1]])
    load(tm.program, elements=[118, 8])
    load(tm.program, elements=[])
    assert present == [[2, 1], []]
    empty = tm.species_of([])
    assert empty.shape == (0,) and empty.dtype == np.int32
