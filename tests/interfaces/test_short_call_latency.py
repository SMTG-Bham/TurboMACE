"""Host dispatch for short mixed-precision CUDA submissions."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from turbomace import _auto_skin as auto, _core
from turbomace.model import TurboMACE
from turbomace.neighbors import _SkinRecord


@pytest.mark.parametrize("portable", [False, True], ids=["sm100", "sm80-wide"])
@pytest.mark.parametrize("change", ["numbers", "positions", "pbc"])
def test_short_mixed_submission(monkeypatch, portable, change):
    a = Atoms("Si64", cell=[11.] * 3, pbc=True)
    ref = _SkinRecord(version=1, pos=a.positions.copy(), cell=a.cell.array.copy(),
                      numbers=a.numbers.copy(), pbc=a.pbc.copy(), i=np.arange(128))
    nl = SimpleNamespace(_ref=ref, skin=.8 if portable else .04, reusable=lambda _: False)
    io = SimpleNamespace(_in_host=object(), _out_host=object())
    ptr = SimpleNamespace(data_ptr=lambda: 0)
    rec = dict(key=(len(a), True), index=0, in_host=io._in_host, out_host=io._out_host,
               h_pos=np.empty_like(a.positions), h_cell=np.empty_like(a.cell.array),
               d_pos=0, d_cell=0, d_out=0, outs=(0, 0, 0), in_ptr=0, out_ptr=0, in_bytes=0, out_bytes=0)
    calls = []
    m = SimpleNamespace(precision="mixed", _auto_skin_supported=(not portable, False),
                        _sm80_mixed_skin=portable, _auto_hits=30 if portable else 0,
                        _auto_volume=a.get_volume(), _auto_nl=nl, _skin_rec=rec, _cuda_io=io,
                        _prepared=(1, len(a), ref.n_edges(), 1), _topo_dev=(1, ptr, ptr), _cuda_index=lambda: 0,
                        engine=SimpleNamespace(compute_io=lambda *args: calls.append("stage")))

    def submit(engine, pos, limit, stream, static):
        if not _core._skin_fixed_motion(pos, ref["pos"], limit):
            return False
        calls.append((pos[-1, 1], stream, static))
        return True

    monkeypatch.setenv("TM_SM80_AUTO_SKIN", "1")
    monkeypatch.setenv("TM_CG_LEAN", "1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_core, "_bind_fixed_io", lambda *args: submit, raising=False)
    monkeypatch.setattr(auto, "_raw_stream", lambda *args: 0)
    monkeypatch.setattr(auto, "_result", lambda *args: True)
    monkeypatch.setattr(auto, "_build_width", lambda *args: None)
    # A miss must reach the fresh-list path even on hosts without a CUDA extension.
    # The real integer-image submission is covered by test_cuda_auto_compute.
    monkeypatch.setattr(auto, "_fresh_small", lambda *args: calls.append("fresh"))
    monkeypatch.setattr(auto, "_recentre", lambda *args: calls.append("bounds"))

    assert auto.evaluate(m, a, True, True)
    if portable:
        assert auto.evaluate(m, a, True, True)
        assert calls == ["bounds", "stage", "bounds", "stage"]  # updates through hit 32
    else:
        assert calls == ["stage"]
    monkeypatch.setenv("TM_STATIC_IO", "0")
    monkeypatch.setattr(auto, "_raw_stream", lambda *args: 7)
    a.positions[-1, 1] += .001
    assert auto.evaluate(m, a, True, False)
    assert calls[-1] == (.001, 7, False)
    if change == "numbers":
        a.numbers[-1] = 8
    elif change == "positions":
        a.positions[-1, 1] += .5
    else:
        a.pbc[-1] = False
    previous = len(calls)
    assert auto.evaluate(m, a, True, True) is None
    assert calls[previous:] == ["fresh"]
    assert m._auto_nl is None


def test_capability_follows_engine_index(monkeypatch):
    calls = []

    def capability(index):
        calls.append(index)
        return (10, 0) if index == 1 else (8, 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    model = SimpleNamespace(_cuda_index=lambda: 1)
    assert TurboMACE._sm100_repeated(model)
    assert TurboMACE._sm100_repeated(model)
    model._cuda_index = lambda: 0
    assert not TurboMACE._sm100_repeated(model)
    assert calls == [1, 0]
