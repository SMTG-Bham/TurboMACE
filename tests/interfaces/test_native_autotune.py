"""Selection, accuracy gates and cache replay without a GPU."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from turbomace import _cuda_tune as tune


def test_native_selection():
    base = np.full((3, 64), 100.)
    samples = {"auto": base, "basis": base * .979, "compact": base * .95}
    assert tune._short_winner(samples) == "compact"
    # A few slow calls erase the mean improvement even with a fast p95.
    samples["compact"][0, 0] = 1000
    assert tune._short_winner(samples) == "basis"
    # A fast mean cannot conceal slower tail timings.
    samples["basis"][:, ::8] = 101
    samples["basis"][:, 1::8] = 80
    assert tune._short_winner(samples) == "auto"
    # One unusually quick block cannot determine selection.
    samples["basis"] = base.copy()
    samples["basis"][0] = 60
    assert tune._short_winner(samples) == "auto"


@pytest.mark.parametrize("key,limit", [("energy", 128e-6), ("forces", 1e-5), ("stress", 1e-7)])
def test_native_gate(key, limit):
    ref = dict(energy=np.array(0.), forces=np.zeros((128, 3)), stress=np.zeros((3, 3)))
    for val, ok in ((limit, True), (np.nextafter(limit, np.inf), False), (np.nan, False)):
        ans = dict(ref, **{key: ref[key] + val})
        assert tune._short_matches(ans, ref, 128) is ok
    assert not tune._short_matches(dict(ref, **{key: np.zeros(1)}), ref, 128)


def test_native_calibration(monkeypatch, tmp_path):
    from ase.build import bulk
    from turbomace import model as module

    class Engine:
        tf32 = False
        mixed = True
        mode = 0
        reject = False
        edges = 6000
        auto_tile = True
        conv_ghbuf = 0
        tile_rows = 0

        def _set_forward_schedule(self, mode):
            self.mode = mode

        def _forward_schedule_info(self):
            return dict(mode=self.mode, applied=self.mode, atoms=128, edges=self.edges, sm=80, multiprocessors=108)

    engine = Engine()
    clock = 0

    def step(frame, **kw):
        nonlocal clock
        clock += {0: 200000, 6: 180000, 7: 160000}[engine.mode]
        force = frame.positions.copy()
        if engine.mode == 7 and engine.reject:
            force[0, 0] += 1e-4
        return dict(energy=0., forces=force, stress=np.zeros((3, 3)))

    m = SimpleNamespace(is_cuda=True, precision="mixed", radial="spline", device="cuda", dispersion=None,
                        takes_system_inputs=False, program=object(), engine=engine, compute=step,
                        spline_tol=1e-7, spline_mem_budget=0, _auto_nl=SimpleNamespace(skin=.2, _auto=False, backend="cuda"))
    a = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 4)
    original = a.positions.copy()
    monkeypatch.setattr(tune.time, "perf_counter_ns", lambda: clock)
    monkeypatch.setattr(tune, "_fingerprint", lambda p: b"model")
    monkeypatch.setattr(module, "load", lambda *args, **kwargs: SimpleNamespace(compute=step))

    def run(refresh=False):
        result = tune.tune_native(m, a, cache_dir=tmp_path, refresh=refresh)
        assert engine.mode == tune._SHORT_MODES[result["schedule"]]
        np.testing.assert_array_equal(a.positions, original)
        return result["schedule"], result["cached"]

    assert run() == ("compact", False)
    assert run() == ("compact", True)
    engine.reject = True
    assert run() == ("basis", False)
    engine.edges = 8200
    assert run() == ("basis", False)
    engine.mixed = False
    m.precision = "fp32"
    assert run() == ("basis", False)
    assert run() == ("basis", True)
    assert run(True) == ("basis", False)
    for path in tmp_path.glob("*.json"):
        path.write_text(json.dumps(dict(key=path.stem, schedule=[])))
    assert run() == ("basis", False)
    monkeypatch.setattr(module, "load", lambda *args, **kwargs: pytest.fail("oracle failure"))
    with pytest.raises(pytest.fail.Exception, match="oracle failure"):
        run()
    assert engine.mode == 0


@pytest.mark.parametrize("precision,n,extra", [
    ("mixed", 288, False), ("fp32", 255, False), ("fp32", 256, True), ("fp32", 300, True),
])
def test_short_forward_reuse(precision, n, extra):
    modes = tune._short_modes(precision, n)
    assert modes == ({"auto": 0, "basis": 6, "compact": 7, "reuse": 3} if extra else tune._SHORT_MODES)
    assert "reuse" not in tune._SHORT_MODES
    if extra:
        base = np.full((3, 64), 100.)
        assert tune._short_winner({"auto": base, "reuse": base * .97}) == "reuse"
        assert tune._short_winner({"auto": base, "reuse": base * .99}) == "auto"


@pytest.mark.parametrize("fail", [False, True])
def test_autotune_preserves_caller_device(monkeypatch, fail):
    from contextlib import contextmanager

    import torch
    from turbomace.model import TurboMACE

    device = 1

    @contextmanager
    def select(index):
        nonlocal device
        old, device = device, index
        try:
            yield
        finally:
            device = old

    def run(model, *args, **kwargs):
        nonlocal device
        device = model._cuda_index()
        if fail:
            raise RuntimeError("calibration failed")
        return "result"

    monkeypatch.setattr(torch.cuda, "device", select)
    monkeypatch.setattr(tune, "tune_native", run)
    m = SimpleNamespace(is_cuda=True, _cuda_index=lambda: 0)
    if fail:
        with pytest.raises(RuntimeError, match="calibration failed"):
            TurboMACE.autotune(m, None)
    else:
        assert TurboMACE.autotune(m, None) == "result"
    assert device == 1
