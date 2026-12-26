"""Run the HIP domain protocol with CPU pointers, real Gloo and native CPU halo arithmetic."""

import ctypes
from types import SimpleNamespace

import numpy as np


def host_runtime(monkeypatch):
    import torch
    from turbomace.domain_decomposition import _hip

    monkeypatch.setattr(_hip, "tensor_device", lambda model: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=73))


def _view(ptr, rows, dtype):
    return np.ctypeslib.as_array((dtype * rows).from_address(ptr)) if rows else np.empty(0, dtype=dtype)


class HostHalo:
    def __init__(self, cpu):
        self.cpu = cpu
        self.halo_width = cpu.engine.halo_width
        self.reject = self.installed = False
        self.owned = (-1, -1)
        self.calls = []

    def set_owned_rows(self, owned, total):
        self.owned = (owned, total)

    def set_halo(self, so, si, ro, ri, a, b, cap, callback, stream):
        assert stream == 73 and not self.installed
        if self.reject:
            raise ValueError("injected halo failure")
        owned, total = self.owned
        send = _view(si, so[-1], ctypes.c_int32)
        recv = _view(ri, ro[-1], ctypes.c_int32)
        assert np.all((send >= 0) & (send < owned))
        np.testing.assert_array_equal(recv, np.arange(owned, total))
        dtype = ctypes.c_float if self.cpu.precision == "fp32" else ctypes.c_double
        left, right = _view(a, cap, dtype), _view(b, cap, dtype)
        cols = cap // max(so[-1], ro[-1], 1)

        def exchange(kind, width, src, dest):
            self.calls.append((kind, width))
            assert 0 < width <= cols and max(src.size, dest.size) <= cap
            left[:src.size] = src.reshape(-1)
            callback(kind, width)
            dest[:] = right[:dest.size].reshape(dest.shape)

        self.cpu.engine.set_halo(so, send, ro, recv, cols, exchange)
        self.installed = True

    def clear_halo(self):
        self.cpu.engine.clear_halo()
        self.installed = False


class HostModel:
    """Translate HIP's prepare-before-install order into the CPU engine's install-before-prepare order."""

    is_hip = True
    is_cuda = False

    def __init__(self, path, rank, precision="fp64"):
        from turbomace import load

        self.cpu = load(path, device="cpu", precision=precision)
        self.device = f"hip:{rank}"
        self.engine = HostHalo(self.cpu)
        self._prepared = self.pending = None
        self.reject = False

    def __getattr__(self, name):
        return getattr(self.cpu, name)

    def prepare_graph(self, sp, sys, send, recv, shifts, systems, version):
        import torch

        if self.reject:
            raise ValueError("injected graph failure")
        self.pending = (sp, sys, send, recv, shifts.to(torch.int32), systems, version)
        self._prepared = (version, len(sp), len(send), systems)

    def compute_torch(self, *args, **kw):
        if self.pending is not None:
            self.cpu.prepare_graph(*self.pending)
            self.pending = None
        return self.cpu.compute_torch(*args, **kw)

    def compute(self, *args, **kwargs):
        assert not self.engine.installed
        self._prepared = None
        return self.cpu.compute(*args, **kwargs)
