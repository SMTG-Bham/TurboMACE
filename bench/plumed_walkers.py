"""PLUMED's per-step cost across walkers and beads, against the device restraint (#851).

Bias-only timings of what ``pimd`` does per batch step with a host bias: form the centroids (on the state's
device, copied to the host), evaluate every walker's PLUMED context and commit (PLUMED's ``update``), with the
batch's force and strain returned on the device. Each walker is one isolated water molecule (3 atoms) with ``P``
beads, all beads at the molecule's geometry. The variants:

* ``device``: :class:`turbomace.pimd.DistanceRestraint` on the O-H distance (the matching restraint that stays on
  the device, the control);
* ``managed``: :class:`turbomace.pimd.PlumedBias` with the same restraint (DISTANCE + RESTRAINT), no output;
* ``passthrough``: the same input with ``policy="passthrough"`` (PLUMED parses it; TurboMACE checks the files only;
  skipped where ``PlumedBias`` has no ``policy``);
* ``plumed-cpp``: the same restraint through the optional native context (opt-in).
* ``print`` and ``sparse``: ``managed`` plus a PRINT of the distance and the bias every step or every 100 steps.
* ``metad``: ``managed`` plus a direct well-tempered METAD on the distance (PACE=10, with the HILLS it deposits
  over the measured steps).

Before timing, a fresh context checks each walker's own moving centroid, forces, strain derivatives and
output records against an independent formula. ``--check-only`` runs just these checks. Timings use a
separate context and the static geometry. Library initialization may already be warm.

Setup (``bias.setup``) is timed separately. The model is not run: the numbers are the bias's own cost per step,
which a whole run adds to the model's. PLUMED runs on one thread (``PLUMED_NUM_THREADS=1``).

    python -m bench.plumed_walkers --walkers 1 8 32 64 --beads 1 8 32 --device cpu cuda \\
        --output bench/results/plumed-walkers.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

VARIANTS = ("device", "managed", "passthrough", "print", "sparse", "metad")
WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])  # O, H, H (A)
AT, KAPPA, DT, T = 0.96, 20.0, 0.5, 300.0


def _input(d, variant):
    text = "UNITS LENGTH=A ENERGY=eV TIME=fs\nd: DISTANCE ATOMS=1,2 NOPBC\n" \
           f"r: RESTRAINT ARG=d AT={AT} KAPPA={KAPPA}\n"
    if variant in ("print", "sparse"):
        stride = 1 if variant == "print" else 100
        text += f"PRINT ARG=d,r.bias STRIDE={stride} FILE={d}/COLVAR\n"
    if variant == "metad":
        text += f"m: METAD ARG=d SIGMA=0.02 HEIGHT=0.005 PACE=10 BIASFACTOR=8 TEMP={T} FILE={d}/HILLS\n"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "plumed.dat"
    p.write_text(text)
    return p


def _state(walkers, beads, device):
    import torch

    from turbomace.pimd.state import RingPolymerState

    W = walkers
    return RingPolymerState.build([WATER] * W, [np.array([8, 1, 1])] * W, [np.array([15.999, 1.008, 1.008])] * W,
                                  np.zeros((W, 3, 3)), [False] * W, np.arange(W), np.full(W, T), beads,
                                  torch.device(device))


def _bias(variant, walkers, root):
    from turbomace.pimd import DistanceRestraint, PlumedBias

    if variant == "device":
        return DistanceRestraint(0, 1, AT, KAPPA)
    inputs = [_input(root / f"w{w}", variant) for w in range(walkers)]
    if variant == "plumed-cpp":
        return PlumedBias(inputs, backend="native")
    return PlumedBias(inputs, policy="passthrough") if variant == "passthrough" else PlumedBias(inputs)


def _check_reference(outputs, state, walkers):
    """Before the first hill all variants have the same closed-form restraint."""
    import torch

    reference = _bias("device", walkers, None)
    reference.setup(state, DT)
    try:
        errors = {}
        for field, value, expected in zip(("energy_eV", "force_eV_A", "strain_eV"), outputs,
                                          reference.evaluate(0, state)):
            torch.testing.assert_close(value, expected, atol=1e-10, rtol=1e-10)
            errors[field] = float((value - expected).abs().max())
        return errors
    finally:
        reference.close()


def _path_reference(distances, direction, hills):
    """Closed-form restraint plus previously deposited stretched Gaussians."""
    delta = distances - AT
    energy = .5 * KAPPA * delta**2
    derivative = KAPPA * delta
    for center in hills:
        sigma, height, tail = .02, .005, np.exp(-6.25)
        x = distances - center
        half = .5 * (x / sigma)**2
        amplitude = np.where(half < 6.25, height / (1. - tail), 0.)
        energy += amplitude * (np.exp(-half) - tail)
        derivative -= amplitude * np.exp(-half) * x / sigma**2
    pair = derivative[:, None] * direction
    forces = np.zeros((len(delta) * 3, 3))
    forces[::3], forces[1::3] = pair, -pair
    strain = pair[:, :, None] * (distances[:, None] * direction)[:, None, :]
    return energy, forces, strain


def _check_files(root, variant, path, hills):
    """Read each walker's own records after close, including the step-zero PRINT."""
    for w in range(path.shape[1]):
        directory = root / f"w{w}"
        if variant == "metad":
            rows = np.loadtxt(directory / "HILLS", ndmin=2)
            np.testing.assert_array_equal(rows[:, 0], np.array([10, 20]) * DT)
            # WT-METAD writes the free-energy height. The two centres are
            # beyond each other's cutoff, so the second hill is untempered.
            expected = [[center[w], .02, .005 * 8 / 7, 8.] for center in hills]
            np.testing.assert_allclose(rows[:, 1:], expected, atol=1.e-12, rtol=0., equal_nan=False)
        elif variant in ("print", "sparse"):
            rows = np.loadtxt(directory / "COLVAR", ndmin=2)
            steps = np.arange(0, len(path), 1 if variant == "print" else 100)
            np.testing.assert_array_equal(rows[:, 0], steps * DT)
            d = path[steps, w]
            # The default PRINT format has six digits after the decimal point.
            expected = np.column_stack([d, .5 * KAPPA * (d - AT)**2])
            np.testing.assert_allclose(rows[:, 1:], expected, atol=5.01e-7, rtol=0., equal_nan=False)


def check_path(variant, walkers, beads, device):
    """Check independent, distinguishable walker paths in an untimed context."""
    import torch

    steps = 102 if variant == "sparse" else 22
    angle = np.arange(steps)[:, None] * (np.pi / 10)
    path = AT + .05 * np.cos(angle) + .014 * np.sin(angle) + .04 * ((np.arange(walkers) + .5) / walkers - .5)
    direction = np.array([2., -1., 2.]) / 3
    offsets = .012 * ((np.arange(beads) + .5) / beads - .5)
    state = _state(walkers, beads, device)
    peaks = dict(energy_eV=0., force_eV_A=0., strain_eV=0.)
    hills = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bias = _bias(variant, walkers, root)
        bias.setup(state, DT)
        try:
            for step, distances in enumerate(path):
                # Vary the beads while preserving the prescribed centroid.
                vec = (distances[None, :] + offsets[:, None])[:, :, None] * direction
                state.q[:, 1::3] = state.q[:, ::3] + torch.as_tensor(vec, device=state.device)
                actual = bias.evaluate(step, state)
                bias.commit(step)
                expected = _path_reference(distances, direction, hills)
                for field, value, target in zip(peaks, actual, expected, strict=True):
                    values = value.detach().cpu().numpy()
                    np.testing.assert_allclose(values, target, atol=1.e-10, rtol=1.e-10,
                                               equal_nan=False, err_msg=f"{variant} {field} at step {step}")
                    peaks[field] = max(peaks[field], float(np.max(np.abs(values - target))))
                if variant == "metad" and step in (10, 20):
                    hills.append(distances)
            if variant != "device":
                bias.describe()
        finally:
            bias.close()
        _check_files(root, variant, path, hills)
    return dict(steps=steps, hills_per_walker=len(hills), max_abs=peaks,
                plumed=getattr(bias, "versions", None))


def measure(variant, walkers, beads, device, steps, warmup, repeats):
    import torch

    from bench.suite import _peak_rss_bytes

    if min(walkers, beads, steps, repeats) <= 0 or warmup < 0:
        raise ValueError("positive walkers, beads, steps and repeats and nonnegative warmup required")
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = {"variant": variant, "walkers": walkers, "beads": beads, "device": device}
    per_step, setups, walls = [], [], []
    for r in range(repeats):
        with tempfile.TemporaryDirectory() as tmp:
            state = _state(walkers, beads, device)
            bias = _bias(variant, walkers, Path(tmp))
            sync()
            t0 = time.perf_counter()
            bias.setup(state, DT)
            sync()
            setups.append(time.perf_counter() - t0)
            try:
                times = []
                for n in range(warmup + steps):
                    sync()
                    t0 = time.perf_counter()
                    outputs = bias.evaluate(n, state)
                    bias.commit(n)
                    probe = float(outputs[1].sum())
                    sync()
                    elapsed = time.perf_counter() - t0
                    if not n:
                        out["step_zero_max_abs"] = _check_reference(outputs, state, walkers)
                    if not np.isfinite(probe) or getattr(bias, "bad", ()) or getattr(bias, "bad_strain", ()):
                        raise RuntimeError(f"nonfinite bias in {variant} at step {n}")
                    if n >= warmup:
                        times.append(elapsed)
                per_step.append(statistics.median(times))
                walls.append(sum(times))
                if variant != "device" and not r:
                    bias.describe()  # version probe outside the timings
            finally:
                if not r and getattr(bias, "versions", None):
                    out["plumed"] = bias.versions
                bias.close()
    out.update(atoms=3 * walkers, steps=steps, warmup=warmup, repeats=repeats,
               timed_step_sum_s=walls, walker_steps_per_s=walkers * steps / statistics.median(walls),
               process_peak_rss_bytes=_peak_rss_bytes(),
               peak_torch_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
               step_us=1e6 * statistics.median(per_step), step_us_range=[1e6 * min(per_step), 1e6 * max(per_step)],
               per_walker_us=1e6 * statistics.median(per_step) / walkers, setup_ms=1e3 * statistics.median(setups))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--walkers", type=int, nargs="+", default=[1, 8, 32, 64])
    p.add_argument("--beads", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--device", nargs="+", default=["cpu"], choices=["cpu", "cuda"])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=(*VARIANTS, "plumed-cpp"))
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=1, help="PLUMED_NUM_THREADS")
    p.add_argument("--check-only", action="store_true", help="verify fixed paths and files without timing")
    p.add_argument("--output")
    a = p.parse_args(argv)
    if min(*a.walkers, *a.beads, a.threads, a.repeats, a.steps) <= 0 or a.warmup < 0:
        p.error("positive counts and nonnegative warmup required")
    os.environ["PLUMED_NUM_THREADS"] = str(a.threads)
    import torch

    from turbomace.pimd import PlumedBias

    meta = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor() or
            platform.machine(), "threads": torch.get_num_threads(), "plumed_threads": a.threads,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    rows = []
    for device in a.device:
        for beads in a.beads:
            for walkers in a.walkers:
                for variant in a.variants:
                    if variant == "passthrough" and "policy" not in inspect.signature(PlumedBias).parameters:
                        continue  # PlumedBias without passthrough inputs (before #850)
                    check = check_path(variant, walkers, beads, device)
                    if a.check_only:
                        rows.append(dict(device=device, walkers=walkers, beads=beads, variant=variant, fixed_path=check))
                        print(f"{device} P={beads} W={walkers} {variant} fixed path passed", flush=True)
                        continue
                    r = measure(variant, walkers, beads, device, a.steps, a.warmup, a.repeats)
                    r["fixed_path"] = check
                    rows.append(r)
                    print(f"{device:4s} P={beads:3d} W={walkers:3d} {variant:11s} {r['step_us']:9.1f} us/step "
                          f"({r['per_walker_us']:6.1f} per walker, range {r['step_us_range'][0]:.1f}-"
                          f"{r['step_us_range'][1]:.1f})  setup {r['setup_ms']:7.2f} ms", flush=True)
    if a.output:
        import turbomace._core as core
        from bench.suite import _runtime_metadata

        meta["runtime"] = {d: _runtime_metadata(torch, core, d) for d in a.device}
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
