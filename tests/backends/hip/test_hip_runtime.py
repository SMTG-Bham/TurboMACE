"""Real HIP extension discovery. These checks do not qualify model inference."""

from importlib import import_module

import pytest


@pytest.fixture(scope="module")
def hip_module():
    from turbomace._hip_backend import _import_torch_first

    _import_torch_first()  # as load_backend does; importing _hip first would leave PyTorch no GPU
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
    assert callable(hip_module.mem_get_info) and callable(hip_module.check_device)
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
    hip_module.check_device(0)  # discovery alone does not guarantee a compatible kernel image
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


def test_backend_before_torch_shares_one_hip_runtime(hip_module):
    """Loading the backend and using the device before PyTorch initializes must leave PyTorch a GPU."""
    torch = pytest.importorskip("torch")
    if not getattr(torch.version, "hip", None):
        pytest.skip("needs a ROCm PyTorch")
    if hip_module.device_count() == 0:
        pytest.skip("an AMD HIP device is required")
    from support.process_helpers import run_python

    result = run_python(r'''
from turbomace._hip_backend import load_backend
count = load_backend().device_count()
import torch
torch.cuda.init()
runtimes = {line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line}
assert count > 0 and torch.cuda.device_count() > 0, (count, torch.cuda.device_count())
assert len(runtimes) == 1, runtimes
print("devices", count, torch.cuda.device_count())
''')
    assert "devices" in result.stdout
