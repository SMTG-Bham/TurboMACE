"""Screen a periodic harmonic expansion for CUDA inference. Never used by the engine."""

import argparse
import json
import time

import numpy as np

from bench.compare_native import _reference_atoms
from bench.suite import _peak_rss_bytes


def harmonic_response(unit, repeat, full, step):
    """Differentiate one cell and apply its translated responses by periodic convolution."""
    import torch

    dims = (0, 1, 2)
    shape = (repeat,) * 3 + (3 * len(unit),)
    x = (unit * repeat).positions
    base = full(x)
    columns, strain = [], []
    for i in range(shape[-1]):
        dx = np.zeros_like(x)
        dx.flat[i] = step
        plus, minus = full(x + dx), full(x - dx)
        columns.append((plus["forces"] - minus["forces"]) / (2 * step))
        strain.append((plus["dE_dstrain"] - minus["dE_dstrain"]) / (2 * step))

    def upload(array):
        return torch.as_tensor(array, dtype=torch.float64, device="cuda")

    jac = upload(np.stack(columns, axis=-1)).reshape(*shape, shape[-1])
    modes = torch.fft.rfftn(jac, dim=dims)
    # Enforce reciprocity so the returned forces differentiate the quadratic energy.
    modes = ((modes + modes.mH) * .5).contiguous()
    f0, w0 = upload(base["forces"]), upload(base["dE_dstrain"])
    dw = upload(np.array(strain)).flatten(1)
    e0 = upload(base["energy"])
    reference = upload(x)

    def predict(positions):
        delta = upload(positions) - reference
        shifts = delta.view(shape)
        u = torch.fft.rfftn(shifts, dim=dims)
        df = torch.fft.irfftn((modes @ u.unsqueeze(-1)).squeeze(-1), s=shape[:3], dim=dims).reshape_as(f0)
        energy = e0 - ((f0 + .5 * df) * delta).sum()
        stress_derivative = w0 + (shifts.sum(dims) @ dw).view_as(w0)
        return dict(energy=energy.cpu().numpy(), forces=(f0 + df).cpu().numpy(),
                    dE_dstrain=stress_derivative.cpu().numpy())

    return predict


def run(tm, case, step):
    import torch
    from ase.build import bulk

    from turbomace.neighbors import build_graph

    moving = _reference_atoms(case)
    if case.startswith("si"):
        unit = bulk("Si", "diamond", a=5.43, cubic=True)
    else:
        unit = moving[:5]
        unit.set_cell(np.eye(3) * 4.)
        unit.set_scaled_positions([[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    repeat = round((len(moving) / len(unit)) ** (1 / 3))
    atoms = unit * repeat
    x = atoms.positions
    jitter = np.random.default_rng(0).uniform(-.003, .003, (8, *x.shape))
    # A single enlarged graph covers the perturbed inputs and the finite differences.
    margin = 2 * (np.linalg.norm(moving.positions - x, axis=1).max() + .006 + step)
    graph, *_ = build_graph([atoms], tm.r_max + margin, tm.species_of)
    dg = tm.device_graph(graph, repeated=False)

    def full(y):
        dg.positions = y
        return tm.compute_graph(dg)

    full(x)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    predict = harmonic_response(unit, repeat, full, step)
    predict(x)
    setup_ms = 1e3 * (time.perf_counter() - t0)
    errors = {}
    for name, frames in [("tiny", x + jitter / 1000), ("small", x + jitter / 10),
                         ("jitter", x + jitter), ("moving", moving.positions + jitter)]:
        worst = {}
        for y in frames:
            ref, approx = full(y), predict(y)
            for key, scale in (("energy", len(x)), ("forces", 1), ("dE_dstrain", atoms.get_volume())):
                err = np.abs(ref[key] - approx[key]).max() / scale
                if not np.isfinite(err):
                    raise ValueError(key)
                worst[key] = max(float(err), worst.get(key, 0.))
        errors[name] = worst
    times = {}
    frames = moving.positions + jitter
    for name, fn in [("full", full), ("harmonic", predict), ("harmonic", predict), ("full", full)]:
        for i in range(30):
            fn(frames[i % len(frames)])
        raw = []
        for i in range(40):
            start = time.perf_counter_ns()
            fn(frames[i % len(frames)])
            raw.append((time.perf_counter_ns() - start) / 1000)
        times.setdefault(name, []).append(float(np.median(raw)))
    print(json.dumps(dict(case=case, step=step, setup_ms=setup_ms, errors=errors, block_us=times,
                          rss=_peak_rss_bytes(), peak_torch=torch.cuda.max_memory_allocated())))


if __name__ == "__main__":
    import turbomace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--step", type=float, default=1e-4)
    args = parser.parse_args()
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be finite and positive")
    model = turbomace.load(args.model, device="cuda", precision="fp64")
    for fixture in ("si4096", "si32768", "bto20480"):
        run(model, fixture, args.step)
