"""Real multi-device HIP inference: routing, lifetime and ordered results."""

from importlib import import_module

import numpy as np
import pytest

pytestmark = pytest.mark.hip


@pytest.fixture(scope="module")
def two_hip_devices():
    try:
        backend = import_module("turbomace._hip")
    except ModuleNotFoundError as error:
        if error.name == "turbomace._hip":
            pytest.skip("requires the optional HIP extension")
        raise
    if backend.device_count() < 2:
        pytest.skip("requires two AMD GPUs")


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("radial", ["exact", "spline"])
@pytest.mark.parametrize("variant", ["residual", "embedding"])
def test_multi_gpu_host_inference(two_hip_devices, variant_cases, monkeypatch,
                                  precision, radial, variant):
    from support.helpers import FEATURES, sample_structures
    from turbomace import MultiGPU, load

    program, _ = variant_cases(variant)[0]
    models = [load(program, device=f"hip:{index}", precision=precision, radial=radial)
              for index in range(2)]
    multi = MultiGPU(models)
    structures = list(sample_structures())
    if variant == "embedding":
        for index, atoms in enumerate(structures):
            atoms.info.update({key: values[index] for key, values in FEATURES.items()})
    structures = [structures[index].copy() for index in (2, 0, 1, 2, 1)]
    tolerance = 1e-10 if precision == "fp64" else 2e-6
    for options in (dict(forces=True, stress=True, node_energy=True),
                    dict(forces=False, stress=False, node_energy=False)):
        # Dispatch before either engine has prepared its tables: warming device
        # zero for the reference hid a LibSci concurrent cold-table crash (#246).
        actual = multi.compute(structures, max_atoms=7, **options)
        expected = models[0].compute(structures, max_atoms=7, **options)
        repeat = multi.compute(structures, max_atoms=7, **options)
        assert actual.keys() == expected.keys() == repeat.keys()
        for key in expected:
            assert np.isfinite(actual[key]).all()
            np.testing.assert_allclose(actual[key], expected[key], rtol=tolerance, atol=tolerance)
            np.testing.assert_array_equal(actual[key], repeat[key])
        # One occupied shard, no occupied shards, and single-structure dispatch.
        for items in ([structures[0]], [], structures[0]):
            ref = models[0].compute(items, **options)
            out = multi.compute(items, **options)
            for key in ref:
                np.testing.assert_array_equal(out[key], ref[key])

    original = models[1].compute
    def failure(*args, **kwargs):
        raise RuntimeError("injected second-device failure")
    monkeypatch.setattr(models[1], "compute", failure)
    with pytest.raises(RuntimeError, match="injected second-device failure"):
        multi.compute(structures)
    monkeypatch.setattr(models[1], "compute", original)
    # Joining all futures before surfacing failure permits immediate safe reuse.
    recovered = multi.compute(structures)
    expected = models[0].compute(structures)
    for key in expected:
        np.testing.assert_allclose(recovered[key], expected[key], rtol=tolerance, atol=tolerance)
