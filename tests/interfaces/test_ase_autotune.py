"""CPU-only checks for CUDA calibration decisions and cache entries."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from turbomace import _cuda_tune as tune
from turbomace.ase import TurboMACECalculator


@pytest.mark.parametrize("screen,confirmation,repeat,expected", [
    (0.95, 0.95, None, "pair"), (0.99, None, None, "auto"),
    (0.94, 0.971, 1.01, "auto"), (1.01, None, None, "auto"),
    (0.979, 0.984, 0.978, "pair"), (0.985, 0.975, 0.98, "pair"),
    (0.986, None, None, "auto"), (0.975, 0.991, None, "auto"),
    (0.981, 0.981, None, "auto"), (0.985, 0.99, None, "auto"),
    (0.98, 0.988, 0.98, "pair"), (0.985, 0.98, 0.98, "pair"),
    (0.978, 0.988, 0.989, "auto"), (0.977, 0.976, 0.992, "auto"),
])
def test_confirmation(monkeypatch, screen, confirmation, repeat, expected):
    # Only two modes compiled. Each comparison uses fresh measurements.
    samples = [1., screen]
    if confirmation is not None:
        samples.extend([confirmation, 1.])
    if repeat is not None:
        samples.extend([1., repeat])
    monkeypatch.setattr(tune, "_time", lambda step, best=None: (samples.pop(0), 32))
    attempts = []

    def activate(name):
        attempts.append(name)
        return name in ("auto", "pair")

    name, times, checks, completed, pruned = tune._search(activate, None)
    assert completed == {"auto": 32, "pair": 32}
    assert not pruned and not samples
    assert name == attempts[-1] == expected
    assert times == {"auto": 1., "pair": screen}
    assert checks == [{"auto": 1., "pair": t} for t in (confirmation, repeat) if t is not None]


def test_confirmation_rejects_unavailable_kernel(monkeypatch):
    samples = iter([1., 0.975, 0.98, 1., 1.])
    monkeypatch.setattr(tune, "_time", lambda step, best=None: (next(samples), 32))
    attempts = []

    def activate(name):
        attempts.append(name)
        return name == "auto" or (name == "pair" and attempts.count("pair") <= 2)

    name, _, checks, completed, pruned = tune._search(activate, None)
    assert completed == {"auto": 32, "pair": 32}
    assert not pruned
    assert name == attempts[-1] == "auto"
    assert checks == [{"pair": 0.98, "auto": 1.}]


@pytest.mark.parametrize("times,best,calls,expected", [
    ([96] * 16, 100., 16, 96.),
    ([104] * 16, 100., 16, 104.),
    ([97] * 16 + [99] * 16, 100., 32, 98.),
    ([103] * 17, 100., 17, None),
    ([102] * 16 + [96] * 16, 100., 32, 99.),
    ([1] * 32, 1., 32, 1.),
    ([2] * 32, None, 32, 2.),
    ([99] * 15 + [101] * 17, 100., 32, 101.),
])
def test_bounded_median(monkeypatch, times, best, calls, expected):
    # Simulate one begin and end timestamp per synchronous calculation.
    clock = iter(t for ms in times for t in (0, ms * 1_000_000))
    monkeypatch.setattr(tune.time, "perf_counter_ns", lambda: next(clock))
    seen = []
    assert tune._time(lambda: seen.append(1), best) == (expected, calls)
    assert len(seen) == calls


def test_screen_tracks_the_fastest_complete_sample(monkeypatch):
    results = iter([(1., 32), (.9, 16), (None, 17), (.89, 32), (1., 32)])
    cutoffs = []

    def measure(step, best=None):
        cutoffs.append(best)
        return next(results)

    monkeypatch.setattr(tune, "_time", measure)
    name, times, checks, completed, pruned = tune._search(lambda k: k in ("auto", "reuse", "four"), None)
    assert name == "reuse"
    assert times == {"auto": 1., "reuse": .9}
    assert completed == {"auto": 32, "reuse": 16}
    assert pruned == {"four": 17}
    assert checks == [{"reuse": .89, "auto": 1.}]
    assert cutoffs == [None, 1., .9, None, None]


def test_cache(tmp_path):
    path = tmp_path / "key.json"
    assert tune._read(path) is None
    for value in (b"{", b"[]", b'{"key":"key","schedule":0}', b'{"key":"key","schedule":"other"}'):
        path.write_bytes(value)
        assert tune._read(path) is None
    for schedule in ("pair", "auto"):
        tune._write(path, schedule)
        assert tune._read(path) == schedule
    other = tmp_path / "other.json"
    path.rename(other)
    assert tune._read(other) is None
    with pytest.warns(UserWarning, match="Could not save"):
        tune._write(other / "key.json", "pair")


def test_cache_key(monkeypatch):
    tensor = np.array([1.0])
    program = SimpleNamespace(meta={"cutoff": 6}, ops=[], tensors={"w": tensor})
    engine = SimpleNamespace(tile_rows=0, auto_tile=True, conv_ghbuf=0)
    model = SimpleNamespace(program=program, engine=engine, spline_tol=1e-7, spline_mem_budget=512)
    neighbors = SimpleNamespace(_auto=True, skin=0.5, backend="cuda")
    monkeypatch.setattr(tune._core, "__file__", __file__)

    def key(numbers=(14, 14), **kwargs):
        info = dict(sm=86, driver=13000, edges=1024, atoms=2, mode=0, applied=0)
        info.update(kwargs)
        return tune._key(model, neighbors, numbers, info, tune._fingerprint(program))

    initial = key()
    assert key(edges=1025, mode=1, applied=1) == initial
    for changed in (key(edges=1100), key(sm=89), key(driver=12000), key((14, 8))):
        assert changed != initial
    tensor[0] = 2.
    assert key() != initial
    tensor[0] = 1.
    monkeypatch.setenv("TM_FWD_CPT", "3")
    assert key() != initial


def test_binary_digest(monkeypatch, tmp_path):
    binary = tmp_path / "extension.so"
    binary.write_bytes(b"old")
    monkeypatch.setattr(tune._core, "__file__", str(binary))
    program = SimpleNamespace(meta={}, ops=[], tensors={})
    first = tune._fingerprint(program)
    hits = tune._binary_digest.cache_info().hits
    assert tune._fingerprint(program) == first
    assert tune._binary_digest.cache_info().hits == hits + 1
    # A different binary can have the same path, size and mtime.
    replacement = tmp_path / "new.so"
    replacement.write_bytes(b"new")
    st = binary.stat()
    os.utime(replacement, ns=(st.st_atime_ns, st.st_mtime_ns))
    replacement.replace(binary)
    second = tune._fingerprint(program)
    assert second != first
    binary.write_bytes(b"other")
    assert tune._fingerprint(program) != second


def test_accuracy_guard():
    ref = dict(energy=np.array(1.), forces=np.zeros((2, 3)), stress=np.zeros(6))
    assert tune._matches({**ref, "energy": 1.000015}, ref, 2)
    for key, value in (("energy", 1.00003), ("forces", np.ones((2, 3)) * 2e-5),
                       ("stress", np.ones(6) * 2e-6), ("energy", np.nan), ("stress", np.zeros(1))):
        assert not tune._matches({**ref, key: value}, ref, 2)


def test_reject_cpu():
    calc = SimpleNamespace(model=SimpleNamespace(is_cuda=False))
    with pytest.raises(ValueError, match="CUDA fp32"):
        TurboMACECalculator.autotune(calc, None)
