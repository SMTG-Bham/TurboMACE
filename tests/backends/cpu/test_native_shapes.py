"""The CPU ndarray binding rejects incompatible buffers before native pointer reads."""

import numpy as np
import pytest

from support.helpers import make_model
from turbomace import Graph, load
from turbomace.export.mace_export import export_model


@pytest.fixture(scope="module")
def model():
    return load(export_model(make_model(hidden="4x0e+4x1o", max_ell=1)), radial="exact")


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
    ("positions", (6,)), ("positions", (2, 2)), ("positions", (2, 3, 1)),
    ("species", (1,)), ("species", (2, 1)),
    ("system", (1,)), ("system", (2, 1)),
    ("sender", (2, 1)), ("sender", ()),
    ("receiver", (1,)), ("receiver", (2, 1)),
    ("shifts", (6,)), ("shifts", (1, 3)), ("shifts", (2, 3, 1)),
    ("energy", (0,)), ("energy", (1, 1)),
    ("forces", (1, 3)), ("forces", (6,)),
    ("virial", (3, 3)), ("virial", (1, 3, 2)),
    ("node_energy", (1,)), ("node_energy", (2, 1)),
])
def test_cpu_binding_rejects_wrong_shape(model, inputs, name, shape):
    inputs[name] = np.zeros(shape, dtype=inputs[name].dtype)
    with pytest.raises(ValueError, match=rf"{name} must have shape"):
        model.engine.compute(**inputs)


@pytest.mark.parametrize("n_systems", [-1, 0, 2**31])
def test_cpu_binding_rejects_invalid_system_count(model, inputs, n_systems):
    inputs["n_systems"] = n_systems
    with pytest.raises(ValueError, match="n_systems"):
        model.engine.compute(**inputs)


@pytest.mark.parametrize("name", ["forces", "virial", "node_energy"])
def test_cpu_binding_checks_provided_outputs_even_if_derivatives_disabled(model, inputs, name):
    inputs["need_forces"] = inputs["need_virial"] = False
    inputs[name] = np.empty(0)
    with pytest.raises(ValueError, match=rf"{name} must have shape"):
        model.engine.compute(**inputs)


def test_cpu_binding_accepts_outputs_and_optional_null_buffers(model, inputs):
    model.engine.compute(**inputs)
    expected = inputs["energy"].copy()
    for name in ("energy", "forces", "virial", "node_energy"):
        assert np.isfinite(inputs[name]).all()
    np.testing.assert_allclose(inputs["node_energy"].sum(), expected[0])
    inputs.update(forces=None, virial=None, node_energy=None)
    model.engine.compute(**inputs)
    np.testing.assert_array_equal(inputs["energy"], expected)


def test_compute_graph_rejects_short_input_before_native_read(model, inputs):
    graph = Graph(**{name: inputs[name] for name in
                     ("positions", "species", "system", "sender", "receiver", "shifts",
                      "n_systems")})
    graph.receiver = np.array([1], dtype=np.int32)
    with pytest.raises(ValueError, match="receiver must have shape"):
        model.compute_graph(graph)


@pytest.mark.parametrize("name", ["forces", "virial", "node_energy"])
def test_cpu_binding_rejects_output_arrays_it_would_have_to_copy(model, inputs, name):
    """Outputs are written in place: a converted copy would receive the results silently."""
    shape = inputs[name].shape
    good = inputs[name]
    bad = {
        "float32": np.zeros(shape, dtype=np.float32),
        "non-contiguous": np.zeros(shape[:-1] + (2 * shape[-1],))[..., ::2],
    }
    for label, array in bad.items():
        assert array.shape == shape
        inputs[name] = array
        with pytest.raises(ValueError, match=rf"{name} must be a C-contiguous float64"):
            model.engine.compute(**inputs)
        assert not array.any(), label  # nothing was written anywhere
    readonly = np.zeros(shape)
    readonly.flags.writeable = False
    inputs[name] = readonly
    with pytest.raises(ValueError, match=rf"{name} must be writable"):
        model.engine.compute(**inputs)
    inputs[name] = good
    model.engine.compute(**inputs)  # the caller's own array is accepted and filled in place
    assert np.isfinite(good).all() and good.any()


def test_cpu_binding_rejects_an_energy_array_it_would_have_to_copy(model, inputs):
    inputs["energy"] = np.zeros(1, dtype=np.float32)
    with pytest.raises(TypeError):
        model.engine.compute(**inputs)
    assert inputs["energy"][0] == 0.0

