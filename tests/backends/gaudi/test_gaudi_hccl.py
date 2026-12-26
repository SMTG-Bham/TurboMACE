"""HCCL bridge and ID handshake without a Synapse installation or any hardware (#433)."""
import ctypes
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from support.process_helpers import ROOT
from turbomace.gaudi.hccl import _HcclHalo
from turbomace.gaudi.runtime import GaudiError


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if compiler is None:
        pytest.skip("C++ compiler needed for the HCCL bridge")
    lib = tmp_path_factory.mktemp("hccl") / "hccl.so"
    build = subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                            "-I" + str(ROOT / "tests/native/hccl_stub"), str(ROOT / "cpp/src/gaudi/hccl.cpp"),
                            "-o", str(lib)], capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stderr
    return ctypes.CDLL(str(lib))


@pytest.fixture
def comm(monkeypatch):
    def broadcast(raw, src, group):
        assert src == 8 and group == "subgroup"
        assert raw.dtype == torch.uint8 and raw.numel() >= 61
        assert raw[:4].view(torch.int32).item() == 512

    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
    return SimpleNamespace(size=2, rank=0, nccl=False, _global=lambda r: r + 8,
                           group="subgroup", allreduce=lambda x, op: x)


def test_ordered_exchange_and_lifetime(library, comm):
    syncs = []
    rt = SimpleNamespace(L=library, _closed=False, sync=lambda: syncs.append(1))
    transport = _HcclHalo(rt, comm)
    try:
        assert library.tmg_live_count() == 1
        # Two differently sized sends to one peer, an empty segment and one self-copy.
        peers = [1, 1, 0, 1]
        for counts in ([0, 2, 2, 9, 12], [0, 0, 0, 0, 0], [0, 3, 3, 5, 6]):
            transport.configure(peers, peers, counts, counts)
            for backward in (False, True):
                for width in (64, 128):
                    x = np.arange(counts[-1] * width, dtype=np.float32)
                    y = np.full_like(x, np.nan)
                    transport.exchange(backward, width, x.ctypes.data, y.ctypes.data)
                    np.testing.assert_array_equal(y, x)
        assert transport.calls == 12
        assert not syncs  # ordered on the compute stream
    finally:
        transport.close()
    transport.close()
    assert library.tmg_live_count() == 0 and syncs == [1]
    with pytest.raises(GaudiError, match="closed"):
        transport.exchange(False, 1, 0, 0)


def test_failed_group_is_balanced_and_next_exchange_works(library, comm):
    rt = SimpleNamespace(L=library, _closed=False, sync=lambda: None)
    transport = _HcclHalo(rt, comm)
    x, y = np.arange(32, dtype=np.float32), np.zeros(32, dtype=np.float32)
    try:
        with pytest.raises(ValueError, match="offsets"):
            transport.configure([1], [1], [0, 2, 1], [0, 2])
        transport.configure([0], [0], [0, 2], [0, 1])
        with pytest.raises(GaudiError, match="self-copy"):
            transport.exchange(False, 16, x.ctypes.data, y.ctypes.data)
        transport.configure([1], [1], [0, 2], [0, 1])
        with pytest.raises(GaudiError, match="status 7"):
            transport.exchange(False, 16, x.ctypes.data, y.ctypes.data)
        transport.configure([1], [1], [0, 2], [0, 2])
        transport.exchange(False, 16, x.ctypes.data, y.ctypes.data)
        np.testing.assert_array_equal(x, y)
    finally:
        transport.close()


def test_missing_or_incompatible_sdk_fails_before_rank_initialisation(library, comm):
    with pytest.raises(GaudiError, match="TURBOMACE_GAUDI_HCCL=ON"):
        _HcclHalo(SimpleNamespace(L=object()), comm)
    comm.allreduce = lambda x, op: torch.tensor([x[0].item(), 0])  # partner missing its HCCL build
    with pytest.raises(GaudiError, match="matching"):
        _HcclHalo(SimpleNamespace(L=library), comm)
    assert library.tmg_live_count() == 0
    comm.nccl = True
    with pytest.raises(ValueError, match="gloo"):
        _HcclHalo(SimpleNamespace(L=library), comm)
