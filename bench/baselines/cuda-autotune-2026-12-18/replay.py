"""Replay identical 300 K initial-condition trajectories on two CUDA ASE calculators."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from ase import Atoms, units
from ase.build import bulk
from ase.md.verlet import VelocityVerlet

import turbomace as tm
from turbomace import _core, _cuda_tune
from turbomace.ase import TurboMACECalculator


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def structure(label, repeat):
    if label == "si":
        atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    elif label == "sto":
        atoms = Atoms("SrTiO3", scaled_positions=[
            [0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]
        ], cell=[3.905] * 3, pbc=True)
    else:
        raise ValueError(label)
    atoms *= repeat
    atoms.rattle(.03, seed=0)
    return atoms


def generate(model, atoms, steps):
    """Velocity Verlet, NVE, 1 fs. Use a separate calculator to generate frames."""
    a = atoms.copy()
    a.calc = TurboMACECalculator(model)
    rng = np.random.default_rng(325)
    masses = a.get_masses()[:, None]
    p = rng.normal(size=a.positions.shape) * np.sqrt(masses * units.kB * 300.)
    p -= masses * p.sum(axis=0) / masses.sum()
    a.set_momenta(p)
    a.set_momenta(p * np.sqrt(300. / a.get_temperature()))
    frames = []
    with VelocityVerlet(a, timestep=units.fs) as dyn:
        for _ in dyn.irun(steps - 1):
            frames.append(a.get_positions())
    frames = np.asarray(frames)
    assert len(frames) == steps and np.isfinite(frames).all()
    return frames, a.get_temperature()


def evaluate(model, atoms, frames, collect=False):
    c = TurboMACECalculator(model)
    a = atoms.copy()
    keys = ["energy", "forces", "stress"]
    results = []
    schedules = Counter()
    builds = 0
    old = None
    start = perf_counter()
    for positions in frames:
        a.positions[:] = positions
        c.calculate(a, properties=keys)
        if collect:
            results.append([np.array(c.results[k], copy=True) for k in keys])
            mode = model.engine._forward_schedule_info()["applied"]
            schedules[_cuda_tune._MODES[mode]] += 1
            if c.neighbors._ref is not old:
                builds += 1
                old = c.neighbors._ref
    elapsed = perf_counter() - start  # Host results are synchronous.
    if collect:
        return results, schedules, builds
    return 1e3 * elapsed / len(frames)


def replay(path, label, repeat, steps):
    a = structure(label, repeat)
    base, tuned = [tm.load(str(path), device="cuda", precision="fp32") for _ in range(2)]
    frames, temperature = generate(base, a, steps)
    evaluate(tuned, a, frames[:16])
    with TemporaryDirectory() as tmp:
        c = TurboMACECalculator(tuned)
        report = c.autotune(a, cache_dir=tmp, refresh=True)
        hit = c.autotune(a, cache_dir=tmp)
        assert hit["cached"] and report["schedule"] == hit["schedule"]
        assert report.get("inner", {}).get("schedule") == hit.get("inner", {}).get("schedule")

    ref, defaults, rebuilds = evaluate(base, a, frames, True)
    trial, modes, builds = evaluate(tuned, a, frames, True)
    assert defaults["auto"] == steps and builds == rebuilds
    errors = np.zeros(3)
    for x, y in zip(trial, ref):
        errors = np.maximum(errors, [np.max(np.abs(u - v)) for u, v in zip(x, y)])
    errors[0] /= len(a)
    assert np.all(errors <= [1e-5, 1e-5, 1e-6]), errors
    del ref, trial

    timings = {"default": [], "tuned": []}
    for i in range(4):
        order = [("default", base), ("tuned", tuned)]
        for name, model in order[::1 if i % 2 == 0 else -1]:
            timings[name].append(evaluate(model, a, frames))
    t0, t1 = (median(v) for v in timings.values())
    return dict(system=label, repeat=repeat, atoms=len(a), steps=steps, model=digest(path),
                trajectory=hashlib.sha256(frames.tobytes()).hexdigest(), final_temperature_K=temperature,
                outer_lists=builds, applied=modes, calibration=report, hit_s=hit["seconds"],
                maximum_errors=errors.tolist(), ms=timings, default_ms=t0, tuned_ms=t1,
                change_pct=100 * (t1 / t0 - 1),
                break_even_steps=int(np.ceil(report["seconds"] * 1000 / (t0 - t1)))
                if t1 < t0 and modes["auto"] != steps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpa", type=Path, required=True)
    parser.add_argument("--omat", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["si4", "sto5"])
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 32:
        parser.error("at least 32 frames are required")
    report = dict(revision=args.revision, gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, extension=digest(_core.__file__),
                  tuner=digest(_cuda_tune.__file__), harness=digest(__file__), cases=[])
    for key in args.cases:
        label = key.rstrip("0123456789")
        repeat = int(key[len(label):])
        row = replay(args.mpa if label == "si" else args.omat, label, repeat, args.steps)
        report["cases"].append(row)
        print(key, row["applied"], row["outer_lists"], round(row["change_pct"], 2),
              row["break_even_steps"], flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
