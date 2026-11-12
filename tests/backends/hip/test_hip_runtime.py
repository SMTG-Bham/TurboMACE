"""Real HIP extension discovery. These checks do not qualify model inference."""

from importlib import import_module

import pytest


@pytest.fixture(scope="module")
def hip_module():
    try:
        return import_module("turbomace._hip")
    except ModuleNotFoundError as error:
        if error.name == "turbomace._hip":
            pytest.skip("the optional HIP development extension was not built")
        raise


def test_hip_build_metadata(hip_module):
    info = hip_module.build_info()
    assert info["backend"] == "hip"
    assert info["has_inference"] and hip_module.has_inference
    assert callable(hip_module.HipEngine) and callable(hip_module.HipEngineF32)
    assert issubclass(hip_module.OutOfMemoryError, RuntimeError)
    assert callable(hip_module.mem_get_info)
    assert info["fp32_feature_bytes"] == 4
    assert info["fp64_feature_bytes"] == 8
    assert info["compiled_hip_version"] > 0
    assert info["architectures"]


@pytest.mark.hip
def test_hip_device_discovery(hip_module):
    count = hip_module.device_count()
    if count == 0:
        pytest.skip("no AMD HIP device is available")
    assert hip_module.runtime_version() > 0
    for index in range(count):
        device = hip_module.device_info(index)
        assert device["index"] == index
        assert device["name"] and device["architecture"].startswith("gfx")
        assert device["total_memory"] > 0
        assert device["wave_size"] in (32, 64)
        free, total = hip_module.mem_get_info(index)
        assert 0 <= free <= total and total > 0
    with pytest.raises((IndexError, ValueError)):
        hip_module.device_info(count)
    for invalid in (-1, count):
        with pytest.raises((IndexError, ValueError)):
            hip_module.mem_get_info(invalid)
