"""Recheck the opt-in quartic NVE integrator against full-force velocity Verlet.

Use a CUDA fp64 model and periodic diamond reference accepted by QuarticNVE.
All timed paths start from the same full-force equilibration. The held-out
velocity sample, sampling interval and limits are fixed across replicas.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.build import bulk

from bench.suite import _peak_rss_bytes
from turbomace import load
from turbomace.md import MD, NVE, QuarticNVE
from turbomace.neighbors import build_graph


_LATTICE = {"Si": 5.43, "Ge": 5.658}
_LIMITS = dict(excursion=.1, drift=.01, tv=.05, temperature_fraction=.02,
               rms_fraction=.05, peak_displacement=1.)


def _force_evaluator(model, reference):
    host, *_ = build_graph([reference], model.r_max + 2., model.species_of)
    graph = model.device_graph(host, repeated=False)

    def evaluate(x):
        # No atom can traverse half the skin, even between sampled frames.
        if not np.linalg.norm(x - reference.positions, axis=1).max() < 1.:
            raise ValueError("fixed-list displacement bound exceeded")
        graph.positions = x
        return model.compute_graph(graph, forces=True, virial=False)

    return evaluate


def _initial(model, reference, temperature, seed):
    # Equilibrate from the undistorted lattice, starting with twice the
    # target kinetic energy. Both trajectory and fit seeds remain separate.
    evaluate = _force_evaluator(model, reference)
    atoms = reference.copy()
    x = atoms.positions
    mass = atoms.get_masses()[:, None]
    v = np.random.default_rng(seed).normal(size=x.shape)
    v -= v.mean(0)
    v *= np.sqrt(2 * temperature * units.kB * 3 * (len(x) - 1) / np.sum(mass * v**2))
    f = evaluate(x)["forces"]
    for _ in range(512):
        v += (units.fs / 2) * f / mass
        x += units.fs * v
        f = evaluate(x)["forces"]
        v += (units.fs / 2) * f / mass
    atoms.set_velocities(v)
    return atoms


class _Samples:
    """Use a common 8 fs sampling period for all time step choices."""

    def __init__(self, reference, dt):
        self.reference = reference.positions
        self.stride = int(8 / dt)
        if self.stride * dt != 8:
            raise ValueError("time step must divide the observation interval")
        self.indices = np.random.default_rng(71).choice(len(reference), 128, replace=False)
        self.mass = reference.get_masses()[:, None]
        self.velocities = []
        self.temperatures = []
        self.squared = []
        self.peak = 0.

    def observe(self, step, positions, velocities):
        self.peak = max(self.peak, np.linalg.norm(positions - self.reference, axis=1).max())
        if step % self.stride == 0:
            self.velocities.append(velocities[self.indices].copy())
            self.temperatures.append((self.mass * velocities**2).sum() / units.kB / (3 * (len(positions) - 1)))
            self.squared.append(np.mean((positions - self.reference)**2))

    def diagnostics(self, total, dt, duration):
        if len(self.velocities) != duration // 8 + 1 or len(total) != int(duration / dt) + 1:
            raise ValueError("incomplete trajectory")
        y = np.stack(self.velocities)
        trace = (y - y.mean(axis=0)) * np.hanning(len(y))[:, None, None]
        spectrum = np.square(np.abs(np.fft.rfft(trace, axis=0))).mean(axis=(1, 2))
        energy = np.asarray(total) * 1000 / len(self.reference)
        if not 0 < spectrum.sum() < np.inf or not np.isfinite(energy).all():
            raise ValueError("invalid spectrum or total energy")
        times = np.arange(len(energy)) * dt * .001
        return dict(peak_displacement=float(self.peak),
                    excursion=float(np.max(np.abs(energy - energy[0]))),
                    drift=float(np.polyfit(times, energy, 1)[0]),
                    temp=float(np.mean(self.temperatures)),
                    rms=float(np.sqrt(np.mean(self.squared)))), spectrum / spectrum.sum()


def _verlet(model, reference, initial, dt, duration, observe):
    evaluate = _force_evaluator(model, reference)
    x, v = initial.get_positions(), initial.get_velocities()
    mass = initial.get_masses()[:, None]
    result = evaluate(x)
    total = []
    for step in range(int(duration / dt) + 1):
        if step:
            v += .5 * dt * units.fs * result["forces"] / mass
            x += dt * units.fs * v
            result = evaluate(x)
            v += .5 * dt * units.fs * result["forces"] / mass
        total.append(result["energy"].item() + .5 * (mass * v**2).sum())
        observe(step, x, v)
    return total


def _compare(row, ref, spectrum, baseline):
    row.update(tv=float(np.abs(spectrum - baseline).sum() / 2),
               temperature_fraction=abs(row["temp"] / ref["temp"] - 1),
               rms_fraction=abs(row["rms"] / ref["rms"] - 1))
    row["failed"] = [key for key, limit in _LIMITS.items() if not abs(row[key]) < limit]


def compare(model, args):
    reference = bulk(args.element, "diamond", a=_LATTICE[args.element], cubic=True) * 8
    initial = _initial(model, reference, args.temperature, args.seed)
    duration = args.ps * 1000
    ref_dt = 1.
    rows, spectra = {}, {}
    intervals = dict(reference=ref_dt, verlet=2 * ref_dt, quartic=None)
    for name in (list(intervals) if args.seed % 2 else list(intervals)[::-1]):
        dt = intervals[name]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        if name == "quartic":
            method = QuarticNVE(model, reference)
            dt = method.outer_fs
            sample = _Samples(reference, dt)
            inner_fs = method.inner_fs
            result = method.run(initial.copy(), steps=int(duration / dt), observe=sample.observe)
            if result.failed or result.steps != int(duration / dt):
                raise ValueError("incomplete quartic trajectory")
            total = result.log["conserved"]
            del method
        else:
            sample = _Samples(reference, dt)
            total = _verlet(model, reference, initial, dt, duration, sample.observe)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        row, spectra[name] = sample.diagnostics(total, dt, duration)
        row.update(seconds=elapsed, dt=dt, atom_fs_s=duration * len(reference) / elapsed,
                   peak_alloc=torch.cuda.max_memory_allocated(), rss=_peak_rss_bytes())
        if name == "quartic":
            row["inner_fs"] = inner_fs
            final = result.atoms
            check = model.compute(final, skin=0)
            row["final_energy_error"] = abs(float(check["energy"]) - final.get_potential_energy()) / len(final)
            row["final_force_error"] = float(np.max(np.abs(check["forces"] - final.get_forces())))
            row["final_stress_error"] = float(np.max(np.abs(check["stress"] - final.get_stress(voigt=False))))
            if not max(row["final_energy_error"], row["final_force_error"], row["final_stress_error"]) < 1e-10:
                raise ValueError("final output differs from a fresh evaluation")
        rows[name] = row
        print(f"{name} took {elapsed:.3f} s", flush=True)
    for name, row in rows.items():
        _compare(row, rows["reference"], spectra[name], spectra["reference"])
    # The standard driver has its own neighbour policy and log frequency.
    # Time it separately. Its position-only trajectories cannot verify a
    # velocity spectrum. Use the passing full-force time step for this arm.
    dt = ref_dt if rows["verlet"]["failed"] else 2 * ref_dt
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    steps = int(duration / dt)
    native = MD(model, ensemble=NVE(), timestep=dt, seed=args.seed, fix_com=False).run(
        initial.copy(), steps=steps, temperature=args.temperature)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if native.failed or native.steps != steps:
        raise ValueError("incomplete native trajectory")
    energy = native.log["conserved"] * 1000 / len(reference)
    rows["native"] = dict(dt=dt, seconds=elapsed, atom_fs_s=duration * len(reference) / elapsed,
                          sampled_excursion=float(np.max(np.abs(energy - energy[0]))),
                          peak_alloc=torch.cuda.max_memory_allocated(), rss=_peak_rss_bytes())
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--element", choices=tuple(_LATTICE), required=True)
    p.add_argument("--temperature", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ps", type=int, default=48)
    args = p.parse_args()
    if args.temperature <= 0 or args.ps < 1 or args.seed < 0:
        p.error("temperature and ps must be positive and seed non-negative")
    model = load(str(args.model), device="cuda", precision="fp64")
    rows = compare(model, args)
    print(json.dumps(dict(results=rows, job=os.getenv("SLURM_JOB_ID"),
                          element=args.element, repeat=8, temperature=args.temperature,
                          seed=args.seed, ps=args.ps, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest()),
                     allow_nan=False))
    if rows["quartic"]["failed"] or rows["reference"]["failed"]:
        raise SystemExit("reference or quartic trajectory failed the NVE checks")


if __name__ == "__main__":
    main()
