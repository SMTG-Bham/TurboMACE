"""Measure automatic recognition, changing cells and equivalent-site relaxation on CUDA."""
import argparse
import json
import os
import time

import numpy as np
from ase import Atoms
from ase.build import bulk

from bench.suite import _peak_rss_bytes


def crystal(system):
    if system == "bto":
        return Atoms("BaTiO3", cell=np.eye(3) * 3.905, pbc=True,
                     scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    return bulk("Si", "diamond", cubic=True, a=5.43)


def run(tm, system, repeat, case):
    import torch
    from turbomace import _crystal

    rng = np.random.default_rng(42)
    unit = crystal(system)
    ref = unit * repeat
    frames = []
    if case == "moving":
        ref.rattle(.03, seed=0)
    for i in range(10):
        a = ref.copy()
        if case == "strain":
            f = np.eye(3) + rng.uniform(-.006, .006, (3, 3))
            a.set_cell(ref.cell.array @ f, scale_atoms=True)
        elif case == "direct":
            f = np.eye(3) + rng.uniform(-.006, .006, (3, 3))
            a.set_cell(ref.cell.array @ f)
            a.positions[:] = ref.positions @ f
        elif case == "moving":
            a.positions[:] += rng.uniform(-.003, .003, a.positions.shape)
        elif case == "basis":
            basis = unit.copy()
            basis.positions[:] += rng.uniform(-.03, .03, basis.positions.shape)
            a = basis * repeat
        frames.append(a)
    os.environ["TM_CRYSTAL_AUTO"] = "0"
    want = [tm.compute(a) for a in frames]
    os.environ["TM_CRYSTAL_AUTO"] = "1"
    tm._crystal_reference = None
    tm.compute(ref)
    activated = []
    errors = np.zeros(3)
    original = _crystal.try_crystal

    def counted(*args):
        out = original(*args)
        activated.append(out is not None)
        return out

    _crystal.try_crystal = counted
    try:
        for a, check in zip(frames, want):
            out = tm.compute(a)
            errors = np.maximum(errors, [abs(out["energy"] - check["energy"]) / len(a),
                                          np.abs(out["forces"] - check["forces"]).max(),
                                          np.abs(out["stress"] - check["stress"]).max()])
    finally:
        _crystal.try_crystal = original
    if np.max(errors) > (1.e-10 if tm.precision == "fp64" else 2.e-5) or not np.isfinite(errors).all():
        raise ValueError((case, errors))
    if case == "moving":
        assert not any(activated)
    blocks = {"0": [], "1": []}
    torch.cuda.reset_peak_memory_stats()
    for flag in ("0", "1", "1", "0"):
        os.environ["TM_CRYSTAL_AUTO"] = flag
        for i in range(30):
            tm.compute(frames[i % len(frames)])
        raw = []
        for i in range(40):
            start = time.perf_counter_ns()
            tm.compute(frames[i % len(frames)])
            raw.append((time.perf_counter_ns() - start) / 1000)
        blocks[flag].append(float(np.median(raw)))
    print(json.dumps(dict(case=case, atoms=len(ref), active=sum(activated), errors=errors.tolist(),
                          blocks=blocks, rss=_peak_rss_bytes(), peak_torch=torch.cuda.max_memory_allocated())))


def relax(tm, system, repeat):
    # Optimise only independent basis coordinates. Average the force on
    # equivalent atoms to get the gradient of energy per cell.
    unit = crystal(system)
    unit.rattle(.03, seed=0)
    n = len(unit)
    frame = unit * repeat
    offset = (np.indices((repeat,) * 3).reshape(3, -1).T @ unit.cell.array)[:, None, :]

    def trajectory(on):
        os.environ["TM_CRYSTAL_AUTO"] = "0" if on == "0" else "1"
        x = unit.positions.copy()
        trace = []
        start = time.perf_counter()
        inv = np.eye(3 * n) * .025
        if on == "cell":
            # The optimiser knows the symmetry constraint, so operate on
            # just the independent sites. Include preparation in the time.
            small = tm.prepare_local_updates(unit, np.arange(n), max_displacement=.35)
        for _ in range(120):
            if on == "cell":
                out = small(x)
                force = out["forces"]
                energy = out["energy"][0] / n
            else:
                frame.positions[:] = (offset + x).reshape(-1, 3)
                out = tm.compute(frame)
                force = out["forces"].reshape(-1, n, 3).mean(axis=0)
                energy = out["energy"] / (repeat**3 * n)
            fmax = float(np.linalg.norm(force, axis=1).max())
            trace.append([energy, fmax])
            if fmax < 1.e-4:
                break
            grad = -force.ravel()
            if len(trace) > 1:
                y = grad - previous
                curvature = y @ step
                if curvature > 1.e-12:
                    update = np.eye(len(grad)) - np.outer(step, y) / curvature
                    inv = update @ inv @ update.T + np.outer(step, step) / curvature
                else:
                    inv = np.eye(len(grad)) * .025
            previous = grad
            step = -inv @ grad
            step /= max(1., np.max(np.abs(step)) / .025)
            x += step.reshape(-1, 3)
        else:
            raise RuntimeError(("failed to converge", trace[-1]))
        return np.array(trace), x, 1e3 * (time.perf_counter() - start)

    for on in ("0", "1"):
        os.environ["TM_CRYSTAL_AUTO"] = on
        tm.compute(frame)
    all_steps = [trajectory(which) for which in ("0", "1", "cell", "cell", "1", "0")]
    full, compact, cell = all_steps[:3]
    os.environ["TM_CRYSTAL_AUTO"] = "0"
    fmax = []
    for trace, positions, _ in all_steps:
        frame.positions[:] = (offset + positions).reshape(-1, 3)
        final = tm.compute(frame)
        fmax.append(float(np.linalg.norm(final["forces"], axis=1).max()))
        assert fmax[-1] < 1.e-4
        assert abs(trace[-1, 0] - final["energy"] / len(frame)) < 1.e-10
        np.testing.assert_allclose(positions, full[1], rtol=0., atol=1.e-8)
    print(json.dumps(dict(case="relax", atoms=n*repeat**3, final_diff=float(np.max(abs(full[1]-compact[1]))),
                          initial=full[0][0].tolist(), full=full[0][-1].tolist(), compact=compact[0][-1].tolist(),
                          cell_diff=float(np.max(abs(full[1]-cell[1]))), checked_max=max(fmax),
                          steps=[len(step[0]) for step in all_steps],
                          times_ms=[step[2] for step in all_steps])))


if __name__ == "__main__":
    import turbomace
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--precision", default="fp64")
    parser.add_argument("--cases", nargs="+", default=["strain", "direct", "moving"])
    args = parser.parse_args()
    model = turbomace.load(args.model, device="cuda", precision=args.precision)
    for system, size in [("si", 8), ("si", 16), ("bto", 16)]:
        for case in args.cases:
            if case == "relax":
                relax(model, system, size)
            else:
                run(model, system, size, case)
