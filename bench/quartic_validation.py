"""Recheck the opt-in quartic NVE integrator against full-force velocity Verlet.

Use a CUDA fp64 model and periodic diamond reference accepted by QuarticNVE.
All timed paths start from the same full-force equilibration. The held-out
velocity sample, sampling interval and limits are fixed across replicas.
Use --cpu-response to compare two independent force derivatives with
the harmonic approximation at a specified cell size before GPU work.
Use --experimental for a CUDA trial on other sizes or local models.
These trials do not extend the public integrator's qualification.
"""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase import units
from ase.build import bulk

from bench.polar_precision import _radial_path
from bench.suite import _array_hash, _file_hash, _peak_rss_bytes, _runtime_metadata, _source_metadata
from turbomace import _core, load
from turbomace.md import MD, NVE, QuarticNVE
from turbomace.md.quartic import _MPA0, _fingerprint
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


def _response(model, reference, repeat, seed):
    """Check the FFT harmonic part against independent off-origin and extended displacements on CPU."""
    from turbomace.md import _quartic as fit

    x = reference.get_positions()
    if x.shape != (8 * repeat**3, 3):
        raise ValueError("reference does not match the diamond repeat")
    full = fit.force_evaluator(model, reference)
    harmonic = fit.harmonic(x, full, repeat, on_host=True)
    rng = np.random.default_rng(seed)
    local = np.zeros_like(x)
    local[-1] = rng.normal(size=3)
    collective = rng.normal(size=x.shape)
    collective -= collective.mean(0)

    def check(u):
        u /= np.linalg.norm(u, axis=1).max()
        h = 1.e-4
        plus = full(x + h * u)["forces"].copy()
        fd = (plus - full(x - h * u)["forces"]) / (2 * h)
        response = (harmonic(torch.from_numpy(u)) - harmonic.zero).numpy()
        norm = np.linalg.norm(fd)
        if not 0 < norm < np.inf or not np.isfinite(response).all():
            raise ValueError("invalid reference or FFT response")
        error = response - fd
        return dict(relative_l2=float(np.linalg.norm(error) / norm),
                    max_abs_eV_A2=float(np.abs(error).max()))

    checks = dict(last_site=check(local), collective=check(collective))
    # This finite-amplitude residual includes physical anharmonicity. Only the two derivatives test the FFT.
    probe = rng.normal(0., .035, x.shape)
    diff = full(x + probe)["forces"] - harmonic(torch.from_numpy(probe)).numpy()
    if not np.isfinite(diff).all():
        raise ValueError("non-finite force residual")
    limit = 1.e-5
    return dict(checks=checks, relative_l2_limit=limit, displacement_A=1.e-4,
                failed=[key for key, row in checks.items() if not row["relative_l2"] < limit],
                probe_std_A=.035, harmonic_residual_rms_eV_A=float(np.sqrt(np.mean(diff**2))),
                peak_displacement_A=full.peak, peak_rss_bytes=_peak_rss_bytes())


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


def _check_trial(model):
    """Bound the benchmark to local two-layer potentials with the tested diamond shell cutoffs."""
    meta = model.program.meta
    if (not model.is_cuda or model.precision != "fp64" or model.r_max not in (5., 6.)
            or model.radial != "spline" or model.spline_tol != 1.e-7 or model.dispersion is not None
            or model.takes_system_inputs or meta.get("embedding") or len(meta.get("heads") or []) > 1
            or meta.get("model_class") != "ScaleShiftMACE" or meta.get("num_interactions") != 2):
        raise ValueError("experimental runs need a single-head, local two-layer ScaleShiftMACE model on CUDA "
                         "in fp64 with a 5 or 6 Å cutoff and default splines")


class _Trial(QuarticNVE):
    """Use the public path's fit, propagation and safety checks on a benchmark-generated ideal crystal."""

    def __init__(self, model, element, repeat):
        _check_trial(model)
        unit = bulk(element, "diamond", a=_LATTICE[element], cubic=True)
        self._prepare(model, unit, unit * repeat, repeat)


def compare(model, args):
    if args.experimental:
        _check_trial(model)
    elif _fingerprint(model.program) != _MPA0:
        raise ValueError("the model differs from the qualified MPA-0 export; use --experimental for a separate trial")
    reference = bulk(args.element, "diamond", a=_LATTICE[args.element], cubic=True) * args.repeat
    initial = _initial(model, reference, args.temperature, args.seed)
    if not _radial_path(model, "spline")["passed"]:
        raise ValueError("could not verify spline evaluation at the end of equilibration")
    initial_sha = _array_hash(dict(numbers=initial.numbers, cell=initial.cell.array, positions=initial.positions,
                                   velocities=initial.get_velocities(), masses=initial.get_masses()))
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
            method = _Trial(model, args.element, args.repeat) if args.experimental else QuarticNVE(model, reference)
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
            if not all(row[f"final_{key}_error"] < 1e-10 for key in ("energy", "force", "stress")):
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
    for row in rows.values():
        row["initial_sha256"] = initial_sha
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--element", choices=tuple(_LATTICE), required=True)
    p.add_argument("--temperature", type=int, help="initial target in K, required for dynamics")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ps", type=int, help="duration in ps for dynamics (default 48)")
    p.add_argument("--repeat", type=int, default=8, help="cubic ASE repeats along each axis (minimum 3)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cpu-response", action="store_true", help="check only the harmonic force response on CPU")
    mode.add_argument("--experimental", action="store_true", help="test unqualified models and sizes on CUDA")
    p.add_argument("--output", type=Path, help="write the complete JSON report here as well as to stdout")
    args = p.parse_args(argv)
    if args.repeat < 3 or args.seed < 0:
        p.error("need a repeat of at least 3 and a non-negative seed")
    if args.cpu_response:
        if args.temperature is not None or args.ps is not None:
            p.error("temperature and ps do not apply to the CPU response check")
    else:
        args.ps = 48 if args.ps is None else args.ps
        if args.temperature is None or args.temperature <= 0 or args.ps < 1:
            p.error("temperature and ps must be positive")
        if args.repeat != 8 and not args.experimental:
            p.error("qualified QuarticNVE runs require --repeat 8")

    device = "cpu" if args.cpu_response else "cuda"
    radial = "exact" if args.cpu_response else "spline"
    source = _source_metadata()
    source["benchmark_sha256"] = _file_hash(Path(__file__))
    digest = _file_hash(args.model)
    model = load(str(args.model), device=device, precision="fp64", radial=radial)
    report = dict(job=os.getenv("SLURM_JOB_ID"), element=args.element, repeat=args.repeat,
                  atoms=8 * args.repeat**3, temperature=args.temperature, seed=args.seed, ps=args.ps,
                  model_sha256=digest, program_fingerprint=_fingerprint(model.program),
                  source=source, runtime=_runtime_metadata(torch, _core, device),
                  device=device, precision=model.precision, radial=model.radial)
    if args.cpu_response:
        unit = bulk(args.element, "diamond", a=_LATTICE[args.element], cubic=True)
        rows = _response(model, unit * args.repeat, args.repeat, args.seed)
        report.update(mode="cpu-response", results=rows)
        failed = rows["failed"]
    else:
        report.update(mode="experimental" if args.experimental else "qualified",
                      limits=_LIMITS, fit_repeat=4, fit_seed=10017, spectrum_seed=71)
        try:
            rows = compare(model, args)
        except (ValueError, FloatingPointError) as error:
            # Keep failed safety checks in the allocation record even when the trajectory stops early.
            if args.output:
                report.update(passed=False, error=str(error))
                args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
            raise
        report["results"] = rows
        failed = rows["quartic"]["failed"] or rows["reference"]["failed"]
    report["radial_check"] = _radial_path(model, radial)
    report["passed"] = not failed and report["radial_check"]["passed"]
    data = json.dumps(report, allow_nan=False)
    if args.output:
        args.output.write_text(data + "\n")
    print(data)
    if not report["radial_check"]["passed"]:
        raise SystemExit(f"could not verify {radial} radial evaluation")
    if failed:
        message = "force response failed" if args.cpu_response else "reference or quartic trajectory failed the NVE checks"
        raise SystemExit(message)


if __name__ == "__main__":
    main()
