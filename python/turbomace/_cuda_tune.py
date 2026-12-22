"""Opt-in calibration of CUDA convolution on one workload."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import warnings
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from . import _core
from ._warn import TurboMACEWarning

# CudaEngineImpl::ForwardSchedule, in order. Only names go on disk.
_MODES = ("auto", "linear", "slab", "reuse", "pair", "four")
_SHORT_MODES = {"auto": 0, "basis": 6, "compact": 7}
_VERSION = 3
_CALLS = 32


@lru_cache(maxsize=2)
def _binary_digest(path, stamp):
    # The extension can be much larger than the entire model. Keep just
    # its digest in this process. File identity and metadata guard reuse.
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.digest()


def _add(h, value):
    h.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
    h.update(b"\0")


def _fingerprint(program):
    path = _core.__file__
    st = os.stat(path)
    stamp = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    h = hashlib.sha256(_binary_digest(path, stamp))
    _add(h, [program.meta, [op.to_json() for op in program.ops]])
    for name, a in sorted(program.tensors.items()):
        _add(h, [name, a.dtype.str, a.shape])
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.digest()


def _key(model, neighbors, numbers, info, fingerprint):
    """Group nearby graph densities without pinning a decision to exact coordinates."""
    h = hashlib.sha256(fingerprint)
    hardware = {k: v for k, v in info.items() if k not in ("edges", "mode", "applied")}
    edges = info["edges"]
    width = 1 << max(0, edges.bit_length() - 6)
    species, counts = np.unique(numbers, return_counts=True)
    _add(h, [_VERSION, hardware, edges // width * width, species.tolist(), counts.tolist(),
             neighbors.skin, neighbors._auto, neighbors.backend, model.spline_tol, model.spline_mem_budget,
             model.engine.auto_tile, model.engine.tile_rows, model.engine.conv_ghbuf])
    _add(h, {k: v for k, v in os.environ.items() if k.startswith("TM_")})
    return h.hexdigest()


def _read(path, modes=_MODES):
    try:
        with path.open("rb") as f:
            data = json.loads(f.read(512))
        if (isinstance(data, dict) and data.get("key") == path.stem
                and isinstance(data.get("schedule"), str) and data["schedule"] in modes):
            return data["schedule"]
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _write(path, schedule):
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
            tmp = Path(f.name)
            json.dump({"key": path.stem, "schedule": schedule}, f)
        tmp.replace(path)
    except OSError as exc:
        warnings.warn(f"Could not save CUDA schedule: {exc}", TurboMACEWarning, stacklevel=3)
    finally:
        if tmp is not None:
            with suppress(OSError):
                tmp.unlink()


def _matches(result, reference, n):
    # Require finite, absolute agreement in ASE units. The relaxation in
    # total energy scales with N, never with the magnitude of the energy.
    for key, limit in (("energy", n * 1e-5), ("forces", 1e-5), ("stress", 1e-6)):
        if key == "stress" and key not in reference:
            continue
        x = np.asarray(result[key])
        if x.shape != reference[key].shape or not np.all(np.abs(x - reference[key]) <= limit):
            return False
    return True


def _time(step, best=None):
    # calculate() has already copied the outputs to the host on return.
    samples = []
    slower = 0
    for _ in range(_CALLS):
        start = time.perf_counter_ns()
        step()
        samples.append(time.perf_counter_ns() - start)
        # A short screen is a heuristic. Close races reuse all samples,
        # and the default and confirmation rounds always run in full.
        if best is not None and len(samples) == _CALLS // 2:
            ms = median(samples) / 1e6
            if ms < 0.97 * best or ms > 1.03 * best:
                return ms, len(samples)
        # With 17 of 32 samples above the leader, both central order
        # statistics must exceed it even if every remaining call is free.
        if best is not None and samples[-1] / 1e6 > best:
            slower += 1
            if slower > _CALLS // 2 and len(samples) < _CALLS:
                return None, len(samples)
    return median(samples) / 1e6, len(samples)


def _search(activate, step):
    # Screen once. Confirm the leader in reverse order so a warm GPU
    # alone cannot explain a win. Only close races need a third pair.
    timings = {}
    completed = {}
    pruned = {}
    checks = []
    for name in _MODES:
        if activate(name):
            ms, calls = _time(step, min(timings.values(), default=None))
            if ms is None:
                pruned[name] = calls
            else:
                timings[name] = ms
                completed[name] = calls
        elif name == "auto":
            return name, timings, checks, completed, pruned

    def measure(first, second):
        pair = {}
        for name in (first, second):
            if not activate(name):
                return False
            pair[name], _ = _time(step)
        checks.append(pair)
        return True

    winner = min(timings, key=timings.get)
    if winner != "auto" and timings[winner] <= 0.985 * timings["auto"] and measure(winner, "auto"):
        screen = timings[winner] / timings["auto"]
        confirm = checks[0][winner] / checks[0]["auto"]
        if screen <= 0.98 and confirm <= 0.97:
            if activate(winner):
                return winner, timings, checks, completed, pruned
        # The median of three cannot reach the required saving if
        # neither completed comparison reached it.
        elif confirm <= 0.99 and min(screen, confirm) <= 0.98 and measure("auto", winner):
            repeat = checks[1][winner] / checks[1]["auto"]
            if repeat <= 0.99 and median((screen, confirm, repeat)) <= 0.98 and activate(winner):
                return winner, timings, checks, completed, pruned
    activate("auto")
    return "auto", timings, checks, completed, pruned


def autotune(calculator, atoms, *, cache_dir, refresh):
    from .ase import TurboMACECalculator
    from .neighbors import ASE_INNER_DELAY

    start = time.perf_counter()
    model = calculator.model
    if (not model.is_cuda or model.precision != "fp32" or model.radial != "spline"
            or model.dispersion is not None or model.takes_system_inputs or model.engine.tf32
            or model.engine.mixed):
        raise ValueError("autotune requires a CUDA fp32 spline model without TF32, dispersion or system inputs")
    if not len(atoms):
        raise ValueError("autotune requires a nonempty structure")
    engine = model.engine
    neighbors = calculator.neighbors
    probe = TurboMACECalculator(model, skin="auto" if neighbors._auto else neighbors.skin,
                                neighbor_backend=neighbors.backend)
    sample = atoms.copy()

    def step():
        probe.calculate(sample, properties=["energy", "forces", "stress"])

    # Both lists share one model. Rehash its mutable tensors on each
    # explicit calibration, even on a cache hit.
    fingerprint = None

    def calibrate():
        nonlocal fingerprint
        info = engine._forward_schedule_info()
        if not info["edges"] or info["atoms"] != len(sample):
            return dict(schedule="auto", cached=False, timings_ms={}, confirmation_ms=[],
                        screen_calls={}, pruned_calls={})
        reference = {k: np.array(v, copy=True) for k, v in probe.results.items()
                     if k in ("energy", "forces", "stress")}
        if not all(np.isfinite(x).all() for x in reference.values()):
            raise ValueError("nonfinite CUDA results before tuning")

        def activate(name):
            mode = _MODES.index(name)
            engine._set_forward_schedule(mode)
            for _ in range(6):
                step()
            return (engine._forward_schedule_info()["applied"] == mode
                    and _matches(probe.results, reference, len(sample)))

        if fingerprint is None:
            fingerprint = _fingerprint(model.program)
        key = _key(model, probe.neighbors, sample.numbers, info, fingerprint)
        path = Path(cache_dir) / (key + ".json")
        cached = None if refresh else _read(path)
        if cached == "auto" or (cached and activate(cached)):
            return dict(schedule=cached, cached=True, timings_ms={}, confirmation_ms=[],
                        screen_calls={}, pruned_calls={})
        engine._set_forward_schedule(0)
        for _ in range(24):
            step()
        name, timings, checks, completed, pruned = _search(activate, step)
        _write(path, name)
        return dict(schedule=name, cached=False, timings_ms=timings, confirmation_ms=checks,
                    screen_calls=completed, pruned_calls=pruned)

    if cache_dir is None:
        root = os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
        cache_dir = Path(root) / "turbomace" / "forward"
    engine._set_forward_schedule(0)
    try:
        step()
        # Motion can end even the earliest trial before the short list
        # gets used. Always measure the original list on its own first.
        ref = probe.neighbors._ref
        pending = ref is not None and isinstance(ref.get("inner"), int)
        if pending:
            ref["inner"] = None
        report = calibrate()
        if pending:
            engine._set_forward_schedule(0)
            # Advance only this private probe. The production calculator
            # keeps its own neighbour lists, delay and motion checks.
            delay = ref.get("inner_delay", ASE_INNER_DELAY)
            # Calibrating with the trial disabled can mark the outer list
            # as a fixed-cell hit. Let the probe reach _ase_inner again.
            ref.pop("contained", None)
            ref["inner"] = delay
            step()
            if isinstance(ref["inner"], dict):
                report["inner"] = calibrate()
                report["inner"]["first_call"] = delay + 1
                report["cached"] &= report["inner"]["cached"]
                ref["inner"] = None
                step()
            engine._set_forward_schedule(_MODES.index(report["schedule"]), retain=True)
            step()
        report["seconds"] = time.perf_counter() - start
        return report
    except BaseException:
        engine._set_forward_schedule(0)
        raise


def _short_matches(result, reference, n):
    for key, limit in (("energy", n * 1e-6), ("forces", 1e-5), ("stress", 1e-7)):
        x = np.asarray(result[key])
        if x.shape != reference[key].shape or not np.all(np.abs(x - reference[key]) <= limit):
            return False
    return True


def _short_winner(samples):
    # Keep outliers. Require both aggregate improvements and a repeatable
    # improvement in two of three paired blocks, including the tail.
    def scores(rows):
        x = np.asarray(rows)
        return np.array([x.mean(), np.percentile(x, 95),
                         *np.mean(x, axis=1), *np.percentile(x, 95, axis=1)])

    base = scores(samples["auto"])
    best, cost = "auto", base[0]
    for name, rows in samples.items():
        if name == "auto" or len(rows) != 3:
            continue
        score = scores(rows)
        passed = score <= 0.98 * base
        if (passed[:2].all() and np.count_nonzero(passed[2:5] & passed[5:]) >= 2
                and score[0] < cost):
            best, cost = name, score[0]
    return best


def _short_modes(precision, n):
    # On the larger A100 fp32 graphs the forward pass can benefit from
    # reusing spline rows. Keep the extra compilation out of smaller calls.
    if precision == "fp32" and n >= 256:
        return {**_SHORT_MODES, "reuse": _MODES.index("reuse")}
    return _SHORT_MODES


def _short_key(model, neighbors, numbers, info, modes):
    h = hashlib.sha256(_fingerprint(model.program))
    _add(h, ["native-short-v1", model.precision, modes])
    return _key(model, neighbors, numbers, info, h.digest())


def tune_native(model, atoms, *, cache_dir, refresh):
    from .model import load

    start = time.perf_counter()
    if (not model.is_cuda or model.precision not in ("fp32", "mixed") or model.radial != "spline"
            or model.dispersion is not None or model.takes_system_inputs or model.engine.tf32
            or model.engine.mixed != (model.precision == "mixed")):
        raise ValueError("autotune requires a CUDA fp32 or mixed spline model without TF32, dispersion or system inputs")
    if not 128 <= len(atoms) <= 300 or not np.all(atoms.pbc):
        raise ValueError("short-cell autotune requires one periodic structure of 128 to 300 atoms")
    if cache_dir is None:
        root = os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache"
        cache_dir = Path(root) / "turbomace" / "short"
    engine = model.engine
    sample = atoms.copy()
    displaced = sample.copy()
    displaced.positions[::2, 0] += 0.001
    frames = (sample, displaced)
    samples = {}

    def report(name, cached):
        return dict(schedule=name, cached=cached, samples_us=samples, seconds=time.perf_counter() - start)

    def step(frame):
        return model.compute(frame, forces=True, stress=True)

    def snapshot(ans):
        return {k: np.array(ans[k], copy=True) for k in ("energy", "forces", "stress")}

    engine._set_forward_schedule(0)
    try:
        # Settle any automatic list transition before keying the cache.
        for i in range(48):
            step(frames[i % 2])
        info = engine._forward_schedule_info()
        nl = getattr(model, "_auto_nl", None)
        if (nl is None or info["atoms"] != len(sample) or not info["edges"]
                or (info.get("sm"), info.get("multiprocessors")) not in ((80, 108), (100, 148))
                or (info["sm"] == 100 and model.precision != "mixed")):
            return report("auto", False)
        default = [snapshot(step(frame)) for frame in frames]
        oracle = load(model.program, device=model.device, precision="fp64", radial="exact")
        exact = [snapshot(oracle.compute(frame, forces=True, stress=True, skin=0.)) for frame in frames]
        del oracle
        n = len(sample)
        if not all(_short_matches(x, y, n) for x, y in zip(default, exact)):
            raise ValueError("automatic schedule failed the exact fp64 check")
        modes = _short_modes(model.precision, n)
        path = Path(cache_dir) / (_short_key(model, nl, sample.numbers, info, modes) + ".json")

        def active(mode):
            now = engine._forward_schedule_info()
            return (now["applied"] == mode and now["atoms"] == n and now["edges"] == info["edges"]
                    and model._auto_nl is nl)

        def activate(name):
            mode = modes[name]
            engine._set_forward_schedule(mode)
            for i in range(8):
                step(frames[i % 2])
            for frame, baseline, ref in zip(frames, default, exact):
                x = step(frame)
                if not (_short_matches(x, baseline, n) and _short_matches(x, ref, n)):
                    return False
            return active(mode)

        cached = None if refresh else _read(path, modes)
        if cached and activate(cached):
            return report(cached, True)
        candidates = list(modes)
        for i in range(3):
            for name in candidates[i:] + candidates[:i]:
                if i and name not in samples:
                    continue
                if activate(name):
                    times = []
                    for j in range(64):
                        frame = frames[j % 2]
                        begin = time.perf_counter_ns()
                        step(frame)  # host results are ready on return
                        times.append((time.perf_counter_ns() - begin) / 1000)
                    if active(modes[name]):
                        samples.setdefault(name, []).append(times)
                        continue
                if name == "auto":
                    raise ValueError("unstable automatic list during short-cell tuning")
                samples.pop(name, None)
        choice = _short_winner(samples)
        if not activate(choice):
            engine._set_forward_schedule(0)
            return report("auto", False)
        _write(path, choice)
        return report(choice, False)
    except BaseException:
        engine._set_forward_schedule(0)
        raise
