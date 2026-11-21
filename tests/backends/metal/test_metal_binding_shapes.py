"""The Metal host-array compute() binding rejects incompatible buffers with the shared validation messages
(engine_binding.hpp), its own int32 edge limit, and no requirement that requested derivatives have outputs."""

import numpy as np
import pytest

from turbomace import _core, load
from turbomace.export.mace_export import export_model

pytestmark = [pytest.mark.metal,
              pytest.mark.skipif(not _core.has_metal or not _core.metal_devices(), reason="needs a Metal device")]


@pytest.fixture(scope="module")
def model():
    from support.helpers import make_model

    return load(export_model(make_model(hidden="4x0e+4x1o", max_ell=1)), device="metal", precision="fp32")


@pytest.fixture
def inputs():
    return dict(
        positions=np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0]]),
        species=np.zeros(2, dtype=np.int32), system=np.zeros(2, dtype=np.int32),
        sender=np.array([0, 1], dtype=np.int32), receiver=np.array([1, 0], dtype=np.int32),
        shifts=np.zeros((2, 3)), n_systems=1, nl_version=-1,
        need_forces=True, need_virial=True, energy=np.empty(1),
        forces=np.empty((2, 3)), virial=np.empty((1, 3, 3)), node_energy=np.empty(2),
    )


@pytest.mark.parametrize("name,shape", [
    ("positions", (2, 2)), ("species", (1,)), ("system", (2, 1)), ("sender", ()), ("receiver", (1,)),
    ("shifts", (2, 3, 1)), ("energy", (0,)), ("forces", (6,)), ("virial", (1, 3, 2)), ("node_energy", (2, 1)),
])
def test_metal_binding_rejects_wrong_shape(model, inputs, name, shape):
    inputs[name] = np.zeros(shape, dtype=inputs[name].dtype)
    with pytest.raises(ValueError, match=rf"^{name} must have shape"):
        model.engine.compute(**inputs)


@pytest.mark.parametrize("n_systems,message", [
    (0, "n_systems must be positive for nonempty positions"),
    (2**31, "n_systems must be a nonnegative int32-sized integer"),
    (-1, "n_systems must be a nonnegative int32-sized integer"),
])
def test_metal_binding_rejects_invalid_system_count(model, inputs, n_systems, message):
    inputs["n_systems"] = n_systems
    with pytest.raises(ValueError, match=f"^{message}$"):
        model.engine.compute(**inputs)


@pytest.mark.parametrize("name", ["forces", "virial", "node_energy"])
def test_metal_binding_rejects_converted_outputs(model, inputs, name):
    inputs[name] = inputs[name].astype(np.float32)
    with pytest.raises(ValueError, match=rf"^{name} must be a C-contiguous float64 array"):
        model.engine.compute(**inputs)


def test_metal_binding_needs_no_outputs_for_requested_derivatives(model, inputs):
    model.engine.compute(**inputs)
    expected = inputs["energy"].copy()
    inputs.update(forces=None, virial=None, node_energy=None)
    model.engine.compute(**inputs)
    np.testing.assert_allclose(inputs["energy"], expected)
