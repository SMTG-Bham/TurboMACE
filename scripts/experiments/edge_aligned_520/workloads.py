"""Standalone feasibility checks for shared uploads, an exact force split and electrostatics."""
import argparse
import json
import math
import resource
import time

import numpy as np
import torch
from ase import units
from ase.build import bulk
from ase.calculators.emt import EMT

import turbomace as tm
from turbomace.neighbors import build_graph


def report(**kw):
    print(json.dumps(kw, allow_nan=False), flush=True)


def measure(label, size, nsteps, fn, modes=(0, 1)):
    # Each arm includes its host work, device transfers and output synchronization.
    for mode in (*modes, *reversed(modes)):
        for i in range(32 // nsteps + 1):
            fn(mode, i)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(max(4, 40 // nsteps)):
            start = time.perf_counter_ns()
            fn(mode, i)
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns() - start) * .001)
        us = float(np.median(times))
        free, total = torch.cuda.mem_get_info()
        report(test=label, mode=mode, n=size, steps=nsteps, samples_us=times, wall_us=us,
               atom_steps_s=size * nsteps * 1e6 / us, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               torch_peak_bytes=torch.cuda.max_memory_allocated(), device_used_bytes=total - free)


def silicon(n):
    return bulk("Si", "diamond", a=5.43, cubic=True) * n


def committee(models, n):
    a, b = models
    atoms = silicon(n)
    atoms.rattle(.02, seed=520)
    np.testing.assert_array_equal(a.species_of(atoms.numbers), b.species_of(atoms.numbers))
    assert a.r_max == b.r_max
    frames = np.random.default_rng(520).uniform(-.003, .003, (40, len(atoms), 3)) + atoms.positions
    graph = build_graph([atoms], a.r_max + .012, a.species_of)[0]
    assert graph.version < 0

    def evaluate(shared, i):
        graph.positions = frames[i]
        first = a.device_graph(graph, repeated=False)
        second = first if shared else b.device_graph(graph, repeated=False)
        x = a.compute_graph(first, forces=True, virial=True)
        y = b.compute_graph(second, forces=True, virial=True)
        result = {}
        for key in ("energy", "forces", "dE_dstrain"):
            vals = np.stack([x[key], y[key]])
            result[key] = vals.mean(0)
            result[key + "_var"] = vals.var(0)
        result["force_dev"] = np.sqrt(result["forces_var"].sum(-1))
        return result

    worst = 0.
    for i in (0, 3, 24):
        ref, out = evaluate(False, i), evaluate(True, i)
        for key in ref:
            np.testing.assert_allclose(ref[key], out[key], atol=1e-9, rtol=1e-10)
            worst = max(worst, float(np.abs(ref[key] - out[key]).max()))
    report(test="E26-accuracy", n=len(atoms), max_delta=worst)
    measure("E26", len(atoms), 1, evaluate)


def calibration(models):
    # Disjoint, exchangeable structures. EMT provides a synthetic force target only.
    rng = np.random.default_rng(520)
    scores, errors, dev = [], [], []
    evaluator = tm.Committee(models)
    for i in range(80):
        atoms = bulk("Al", "fcc", a=4.05, cubic=True) * 2
        atoms.positions += rng.normal(0, rng.uniform(.005, .08), (len(atoms), 3))
        atoms.calc = EMT()
        out = evaluator.compute(atoms, stress=False)
        error = np.linalg.norm(atoms.get_forces() - out["forces"], axis=1).max()
        spread = max(out["force_dev"].max(), 1e-12)
        errors.append(error)
        dev.append(spread)
        scores.append(error / spread)
    q = np.sort(scores[:40])[math.ceil(41 * .9) - 1]
    report(test="E26-EMT", q=q, coverage=float(np.mean(np.asarray(scores[40:]) <= q)),
           n_cal=40, n_test=40, score=scores, max_force_error=errors, max_force_spread=dev)


def trajectory(model):
    # A conservative, translation-invariant nearest-neighbour spring reference.
    # Residual = actual MACE force minus spring force, recomputed at every outer kick.
    a = silicon(4)
    mass = a.get_masses()[:, None]
    rng = np.random.default_rng(520)
    vel = rng.normal(size=a.positions.shape) * np.sqrt(300 * units.kB / mass)
    vel -= vel.mean(0)
    x0 = a.positions + rng.normal(0, .015, size=vel.shape)
    graph = build_graph([a], model.r_max + .8, model.species_of)[0]
    dg = model.device_graph(graph, repeated=False)
    g = build_graph([a], 2.6, model.species_of)[0]
    src, dst = g.sender, g.receiver
    dr = a.positions[dst] - a.positions[src] + np.asarray(g.shifts).reshape(-1, 3)
    axis = dr / np.linalg.norm(dr, axis=1, keepdims=True)
    np.testing.assert_array_equal(np.bincount(dst), np.full(len(a), 4))
    order = np.argsort(dst, kind="stable")
    neighbors = src[order].reshape(-1, 4)
    unit = axis[order].reshape(-1, 4, 3)

    def spring(x):
        u = x - a.positions
        proj = np.einsum("ijk,ijk->ij", u[:, None] - u[neighbors], unit)
        return -9.0 * np.einsum("ij,ijk->ik", proj, unit)

    def spring_energy(x):
        u = x - a.positions
        proj = np.einsum("ijk,ijk->ij", u[:, None] - u[neighbors], unit)
        return 2.25 * np.square(proj).sum()  # Both directions of each bond.

    eps = 1.e-5
    fd = (spring_energy(x0 + eps * vel) - spring_energy(x0 - eps * vel)) / (2 * eps)
    np.testing.assert_allclose(fd, -(spring(x0) * vel).sum(), rtol=1.e-8, atol=1.e-9)

    def full(x):
        assert np.linalg.norm(x - a.positions, axis=1).max() < .39
        dg.positions = x
        out = model.compute_graph(dg, forces=True, virial=False)
        return out["forces"], float(np.asarray(out["energy"]).item())

    initial, e0 = full(x0)
    np.testing.assert_allclose((initial - spring(x0)) + spring(x0), initial, atol=1e-15)
    h = .5 * units.fs

    def run(mode, _, steps=64):
        split = mode in (1, 3)
        x, v = x0.copy(), vel.copy()
        f = initial
        stride = (1, 2, 2, 4, 4)[mode]
        assert steps % stride == 0
        dt = h * stride
        fast = spring(x) if split else None
        energies = [e0 + .5 * (mass * v**2).sum()]
        for _ in range(steps // stride):
            if split:
                v += .5 * dt * (f - fast) / mass
                for _ in range(stride):
                    v += .5 * h * fast / mass
                    x += h * v
                    fast = spring(x)
                    v += .5 * h * fast / mass
                f, e = full(x)
                v += .5 * dt * (f - fast) / mass
            else:
                v += .5 * dt * f / mass
                x += dt * v
                f, e = full(x)
                v += .5 * dt * f / mass
            energies.append(e + .5 * (mass * v**2).sum())
        return x, v, np.subtract(energies, energies[0]) / len(a)

    trajectories = [run(mode, 0, 256) for mode in range(5)]
    ref = trajectories[0]
    report(test="E28-NVE", time_fs=128., max_drift_ev_atom=[float(np.abs(x[2]).max()) for x in trajectories],
           rms_position_angstrom=[float(np.sqrt(np.mean((ref[0] - x[0])**2))) for x in trajectories],
           temperatures_K=[float((mass * x[1]**2).sum() / (units.kB * (3 * len(a) - 3))) for x in trajectories],
           drift=[x[2].tolist() for x in trajectories])
    measure("E28", len(a), 64, run, (0, 1, 2, 3, 4))


def electrostatics():
    from turbomace.electrostatics import COULOMB

    a = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * 2
    a.set_initial_charges(np.where(a.numbers == 11, 1., -1.))
    models = [tm.Electrostatics(method, device="cuda", cutoff=13., alpha=.5, grid=(g,) * 3)
              for method, g in [("ewald", 7), ("pme", 128)]]
    exact = -COULOMB * 1.747564594633 / 2.82
    for m in models:
        result = m.compute(a)
        np.testing.assert_allclose(2 * result["energy"] / len(a), exact, rtol=0, atol=2e-6)
        np.testing.assert_allclose(result["forces"], 0, atol=1e-9)
        np.testing.assert_allclose(result["stress"] * a.get_volume() / len(a),
                                   -np.eye(3) * exact / 6, rtol=0, atol=2e-5)
    a.rattle(.03, seed=520)
    frames = np.random.default_rng(13).uniform(-.002, .002, (40, len(a), 3)) + a.positions

    def run(mode, i):
        a.positions[:] = frames[i]
        return models[mode].compute(a, node_energy=True)

    errors = {}
    for i in range(len(frames)):
        ref, out = run(0, i), run(1, i)
        for key in ref:
            errors[key] = max(errors.get(key, 0.), float(np.abs(ref[key] - out[key]).max()))
    report(test="E29-accuracy", max_delta=errors)
    assert max(errors.values()) < 3e-5
    measure("E29", len(a), 1, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mp0")
    parser.add_argument("mpa0")
    args = parser.parse_args()
    report(binary=tm._core.__file__, torch=torch.__version__, gpu=torch.cuda.get_device_name())
    models = [tm.load(path, device="cuda", precision="fp64", elements=[13, 14]) for path in (args.mp0, args.mpa0)]
    for size in (2, 4, 8):
        committee(models, size)
    calibration(models)
    trajectory(models[1])
    electrostatics()
