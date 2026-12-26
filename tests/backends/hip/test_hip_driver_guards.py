"""Probe ROCm selection without handing emulated pointers to a device kernel."""
from types import SimpleNamespace

import pytest
import torch


class DeviceView(torch.Tensor):
    """Keep ordinary CPU storage but report the CUDA-like flags of ROCm tensors."""

    @property
    def is_cuda(self):
        return True


def test_capture_padding_and_native_com_are_off(monkeypatch):
    from turbomace import _core, _graphed
    from turbomace.md import driver

    def forbidden(*args, **kwargs):
        pytest.fail("ROCm selected a CUDA driver helper")

    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(_graphed, "_ENABLED", True)
    monkeypatch.setattr(_graphed, "_PAD", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", forbidden)
    monkeypatch.setattr(torch.cuda, "current_stream", forbidden)
    monkeypatch.setattr(_core, "md_com", forbidden, raising=False)
    x = torch.ones(3).as_subclass(DeviceView)
    assert _graphed.graphed(lambda value: value)(x) is x
    assert not _graphed.padding_on(x)
    monkeypatch.delenv("TM_HIP_MD_FUSED", raising=False)
    batch = object.__new__(driver._Batch)
    batch.md_backend = driver.md_backend(torch.device("cuda", 0))
    assert batch.md_backend is None
    batch.com_mask, batch.pos, batch.real = None, x, torch.float64
    monkeypatch.setattr(driver._Batch, "segments", SimpleNamespace(offsets=x, perm=None))
    monkeypatch.setattr(driver.MDState, "remove_com_velocity", lambda self: "tensor")
    assert batch.remove_com_velocity() == "tensor"


def test_cv_rotation_uses_host_on_rocm(monkeypatch):
    from turbomace import _core
    from turbomace.cv import RMSD, _quaternion_rotation

    monkeypatch.setattr(torch.version, "hip", "6.3", raising=False)
    monkeypatch.setattr(torch.cuda, "device", lambda *a: pytest.fail("unexpected CUDA kernel"))
    cells = torch.eye(3, dtype=torch.float64).unsqueeze(0).as_subclass(DeviceView)
    cv = RMSD([0, 1, 2], [[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    kernel = cv.prepare(cells)[-1]
    assert kernel is _core._cv_rotation
    output = _quaternion_rotation(cells, kernel)
    torch.testing.assert_close(output, cells)
