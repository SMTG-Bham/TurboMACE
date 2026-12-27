#!/usr/bin/env python3
"""Check frozen PIMD bead forces and optionally run the shared sampler on CPU or ROCm."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
import time

import qualify_foundation as qualification


def check_paths(results, structures, settings):
    """Validate the requested walkers and frames independently of another run."""
    import numpy as np

    if len(results) != len(structures):
        raise AssertionError("incomplete PIMD walkers")
    steps = settings["steps"]
    frames = np.arange(0, steps + 1, settings["trajectory_interval"])
    logs = np.arange(0, steps + 1, settings["log_interval"])
    for result, at, identity in zip(results, structures, settings["structure_ids"], strict=True):
        if result.structure_id != identity or result.failed or result.stopped or result.steps != steps:
            raise AssertionError("changed walker identity or incomplete PIMD run")
        np.testing.assert_array_equal(result.trajectory_steps, frames)
        np.testing.assert_array_equal(result.log["step"], logs)
        n, b, f = len(at), settings["beads"], len(frames)
        shapes = dict(energy=(), beads=(b, n, 3), bead_momenta=(b, n, 3), trajectory=(f, b, n, 3),
                      centroid_forces=(f, n, 3), centroid_momenta=(f, n, 3), kinetic_cv_atoms=(f, n), rgyr=(f, n))
        for key, shape in shapes.items():
            a = getattr(result, key)
            if np.shape(a) != shape or not np.isfinite(a).all():
                raise AssertionError(f"invalid {key} shape or nonfinite values for walker {identity}")
        if not np.isfinite(result.log["potential"]).all():
            raise AssertionError("nonfinite potential")
        np.testing.assert_array_equal(result.trajectory[-1], result.beads, err_msg="final bead order")
        np.testing.assert_equal(result.energy, result.log["potential"][-1])


def measurement(maxima, name, actual, expected, limit):
    import numpy as np

    if np.shape(actual) != np.shape(expected):
        raise AssertionError(f"wrong shape for {name}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError(f"nonfinite {name}")
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    delta = np.abs(a - b)
    index = tuple(map(int, np.unravel_index(delta.argmax(), delta.shape)))
    error = float(delta[index])
    if not np.isfinite(error):
        raise AssertionError(f"nonfinite {name} discrepancy")
    maxima[name] = max(maxima.get(name, 0.), error)
    return dict(name=name, index=index, actual=float(a[index]), expected=float(b[index]),
                absolute=error, limit=float(limit), passed=bool(error <= limit))


def reference_frames(cpu):
    """Trajectory frames in bead-major, walker-minor order, matching the shared driver."""
    import numpy as np
    from ase.build import molecule
    from turbomace.pimd import pimd

    structures = [molecule("H2O"), molecule("H2O2")]
    structures[1].set_cell([[5, 0, 0], [.2, 5, 0], [.1, .2, 5]])
    structures[1].center()
    structures[1].pbc = True
    settings = dict(beads=4, steps=4, timestep=.1, temperature=300., seed=269, init="free",
                    structure_ids=[11, 23], log_interval=2, trajectory_interval=2, beads_in_trajectory=True)
    results = pimd(structures, cpu, **settings)
    with tempfile.TemporaryDirectory() as directory:
        half = dict(settings, steps=2)
        partial = pimd(structures, cpu, **half, checkpoint_dir=directory)
        check_paths(partial, structures, half)
        resumed, stats = pimd(structures, cpu, **settings, checkpoint_dir=directory, return_stats=True)
    check_paths(results, structures, settings)
    check_paths(resumed, structures, settings)
    if stats.restarted_from != 2:
        raise RuntimeError("CPU reference did not complete the checkpoint comparison")
    for direct, continued in zip(results, resumed, strict=True):
        for name in ("structure_id", "trajectory_steps", "trajectory", "beads", "bead_momenta",
                     "centroid_forces", "centroid_momenta", "kinetic_cv_atoms", "rgyr", "log"):
            np.testing.assert_array_equal(getattr(continued, name), getattr(direct, name), err_msg=name)
    frames = {}
    for walker, result in enumerate(results):
        for frame, step in enumerate(result.trajectory_steps):
            for bead, positions in enumerate(result.trajectory[frame]):
                at = structures[walker].copy()
                at.positions = positions
                frames[int(step), bead, walker] = at
    frames = dict(sorted(frames.items()))
    single = {key: cpu.compute(at, stress=False) for key, at in frames.items()}
    observables = {}
    for walker, result in enumerate(results):
        for frame, step in enumerate(result.trajectory_steps):
            row, = result.log[result.log["step"] == step]
            observables[int(step), walker] = (row["potential"], result.centroid_forces[frame],
                                               result.kinetic_cv_atoms[frame])
    for key, values in single.items():
        for name, shape in (("energy", ()), ("forces", (len(frames[key]), 3))):
            if np.shape(values[name]) != shape or not np.isfinite(values[name]).all():
                raise RuntimeError(f"invalid CPU reference {name} for {key}")
    return frames, single, observables, settings, structures, results


def measure_batch(model, frames, reference, observables, settings, *, split, precision):
    import numpy as np
    from turbomace import units

    keys = list(frames)
    atoms = list(frames.values())
    limits = qualification.LIMITS[precision, "exact"]
    maxima, rows = {}, []

    def check(key, name, actual, expected, limit):
        step, bead, walker = key
        row = measurement(maxima, name, actual, expected, limit)
        rows.append(dict(row, step=step, bead=bead, structure_id=settings["structure_ids"][walker]))

    def compute(group, limit):
        result = model.compute(group, stress=False, max_atoms=limit)
        if result["energy"].shape != (len(group),) or result["forces"].shape != (sum(map(len, group)), 3):
            raise AssertionError("invalid output shape for packed bead batch")
        return result

    counts = [len(at) for at in atoms]
    if split and not model.is_hip:
        # CPU compute ignores max_atoms. Exercise actual one-system engine calls.
        parts = [compute([at], None) for at in atoms]
        value = {k: np.concatenate([part[k] for part in parts]) for k in ("energy", "forces")}
    else:
        value = compute(atoms, max(counts) if split else sum(counts))
    block_forces = np.split(value["forces"], np.cumsum(counts)[:-1])
    calculated = {}
    for idx, (key, n) in enumerate(zip(keys, counts)):
        energy, forces = value["energy"][idx], block_forces[idx]
        check(key, "energy_eV_per_atom", energy / n, reference[key]["energy"] / n, limits["E"])
        check(key, "forces_eV_per_angstrom", forces, reference[key]["forces"], limits["F"])
        calculated[key] = energy, forces
    for (step, walker), (pot, centroid_force, kinetic) in observables.items():
        key = (step, None, walker)  # per-walker estimator
        path = [(step, i, walker) for i in range(settings["beads"])]
        q = np.array([frames[key].positions for key in path])
        energy = np.array([calculated[key][0] for key in path])
        forces = np.array([calculated[key][1] for key in path])
        delta = q - q.mean(0)
        k = 1.5 * units.kB * settings["temperature"] - .5 * (delta * forces).sum(-1).mean(0)
        n = q.shape[1]
        check(key, "mean_potential_eV_per_atom", energy.mean() / n, pot / n, limits["E"])
        check(key, "centroid_force_eV_per_angstrom", forces.mean(0), centroid_force, limits["F"])
        # Propagate the per-component force tolerance through the centroid virial.
        k_limit = .5 * np.abs(delta).sum(-1).mean(0).max() * limits["F"] + 1e-14
        check(key, "centroid_virial_eV", k, kinetic, k_limit)
    return maxima, value, rows


def qualify_mode(model, frames, reference, observables, settings, precision, repeats, *, record=None):
    import numpy as np

    atoms = list(frames.values())
    total_atoms = sum(map(len, atoms))
    full, first, packed = measure_batch(model, frames, reference, observables, settings,
                                        split=False, precision=precision)
    first = {k: first[k].copy() for k in ("energy", "forces")}
    reverse, _, split = measure_batch(model, dict(reversed(frames.items())), reference, observables, settings,
                                      split=True, precision=precision)
    if record is not None:
        record.update(full_batch=packed, reversed_chunked=split)
    required = 2 * len(frames) + 3 * len(observables)
    if not packed or len(packed) != required or len(split) != required:
        raise AssertionError("incomplete PIMD bead comparisons")
    failures = [row for row in packed + split if not row["passed"]]
    if failures:
        raise AssertionError(f"{len(failures)} failed bead comparisons, first {failures[0]}")
    # Public compute returns host arrays, so wall time includes completed inference and transfer.
    seconds = 0.
    for _ in range(repeats):
        start = time.perf_counter()
        actual = model.compute(atoms, stress=False, max_atoms=total_atoms)
        seconds += time.perf_counter() - start
        for field in ("energy", "forces"):
            if not np.array_equal(first[field], actual[field]):
                raise AssertionError(f"repeated {field} changed on identical input")
    return dict(full_batch_max_errors=full, reversed_chunked_max_errors=reverse,
                identical_repeats=repeats, wall_seconds=seconds,
                bead_atom_force_evaluations_per_second=repeats * total_atoms / seconds)


def check_sampler(actual, reference, precision):
    """Cross-check every walker and saved bead on the short seeded trajectory."""
    import numpy as np

    limits = qualification.LIMITS[precision, "exact"]
    # Additional short-trajectory bounds in Angstrom and ASE momentum units.
    state_limit = 1e-8 if precision == "fp64" else 1e-5
    maxima = {}

    def check(name, value, expected, atol):
        row = measurement(maxima, name, value, expected, atol)
        if not row["passed"]:
            raise AssertionError(f"walker {a.structure_id} failed {name} {row}")

    if not reference or len(actual) != len(reference):
        raise AssertionError("incomplete PIMD walkers")
    for a, b in zip(actual, reference, strict=True):
        if a.structure_id != b.structure_id or a.failed or a.stopped or a.steps != b.steps:
            raise AssertionError("changed walker identity or incomplete PIMD run")
        np.testing.assert_array_equal(a.trajectory_steps, b.trajectory_steps)
        np.testing.assert_array_equal(a.log["step"], b.log["step"])
        n = b.beads.shape[1]
        check("final_energy_eV_per_atom", a.energy / n, b.energy / n, limits["E"])
        check("centroid_momenta_ase", a.centroid_momenta, b.centroid_momenta, state_limit)
        check("rgyr_angstrom", a.rgyr, b.rgyr, state_limit)
        check("potential_eV_per_atom", a.log["potential"] / n, b.log["potential"] / n, limits["E"])
        check("trajectory_angstrom", a.trajectory, b.trajectory, state_limit)
        check("final_beads_angstrom", a.beads, b.beads, state_limit)
        check("final_momenta_ase", a.bead_momenta, b.bead_momenta, state_limit)
        check("centroid_force_eV_per_angstrom", a.centroid_forces, b.centroid_forces, limits["F"])
        check("kinetic_cv_atoms_eV", a.kinetic_cv_atoms, b.kinetic_cv_atoms, limits["E"])
    return maxima


def resident_mode(model, structures, reference, settings, precision, repeats):
    """Time complete sampler calls separately from parity, checkpoint and split checks."""
    from dataclasses import asdict
    import resource
    import statistics
    import torch
    from turbomace.pimd import pimd

    def run(**options):
        return pimd(structures, model, return_stats=True, **{**settings, **options})

    def sync():
        if model.is_hip:
            torch.cuda.synchronize(device)

    if model.is_hip:
        device = torch.device("cuda", int(model.device.split(":")[1]))
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    full, warmup = run()
    if warmup.force_batches != 1:
        raise AssertionError("the full batch did not fit")
    errors = dict(full=check_sampler(full, reference, precision))
    split, split_stats = run(max_atoms=1)
    if split_stats.force_batches != len(structures) * settings["beads"]:
        raise AssertionError("expected one microbatch per bead and walker")
    errors["microbatches"] = check_sampler(split, reference, precision)
    with tempfile.TemporaryDirectory() as path:
        partial, _ = run(steps=2, checkpoint_dir=path)
        check_paths(partial, structures, dict(settings, steps=2))
        resumed, stats = run(checkpoint_dir=path)
    if stats.restarted_from != 2:
        raise AssertionError("expected a restart from step two")
    errors["checkpoint"] = check_sampler(resumed, reference, precision)
    elapsed, counters, timed_errors = [], [], []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        actual, stats = run()
        sync()
        elapsed.append(time.perf_counter() - start)
        if stats.force_batches != 1:
            raise AssertionError("a timed full batch split")
        counters.append(asdict(stats))
        # A repeat can be close to a marginal warmup but outside the CPU limit.
        timed_errors.append(check_sampler(actual, reference, precision))
        check_sampler(actual, full, precision)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory = dict(process_peak_rss_bytes=int(peak if sys.platform == "darwin" else peak * 1024))
    if model.is_hip:
        memory.update(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    steps = settings["beads"] * sum(map(len, structures)) * settings["steps"]
    return dict(max_absolute_errors=errors, timed_max_absolute_errors=timed_errors,
                wall_seconds=elapsed, warmup=asdict(warmup),
                microbatches=asdict(split_stats), counters=counters, memory=memory,
                bead_atom_steps_per_second=steps / statistics.median(elapsed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="local .tmace program supporting H and O")
    parser.add_argument("--device", required=True, help="hip, hip:<index>, or cpu for local controls")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resident", action="store_true", help="also test the shared sampler and restart")
    parser.add_argument("--check-precisions", action="store_true",
                        help="with --device cpu, also check fp64 and fp32 against the reference before booking a GPU")
    args = parser.parse_args(argv)
    if args.check_precisions and args.device != "cpu":
        parser.error("--check-precisions is only for --device cpu")
    if args.resident and args.device != "cpu":
        os.environ["TM_HIP_PIMD"] = "1"
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("--output must name a new directory")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    path = args.output / "qualification.json"
    report = dict(schema_version=1, started=datetime.now(timezone.utc).isoformat(),
                  scope="Host-batched evaluation of frozen CPU PIMD frames",
                  native_hip_pimd_qualified=False, modes=[], status="running")
    try:
        from turbomace import Program, load

        cpu_only = args.device == "cpu"
        if cpu_only:
            hip = index = None
            report["scope"] = "CPU PIMD reference and checkpoint continuation"
            if args.check_precisions:
                report["scope"] += " with CPU fp64/fp32 controls"
        else:
            hip, index = qualification.preflight(args.device, needs_mace=False)
            hip.check_device(index)
        report.update(qualification.provenance(hip, index))
        report["model"] = dict(path=str(args.model.resolve()), sha256=qualification.sha256(args.model))
        program = Program.load(str(args.model))
        cpu = load(program, device="cpu", precision="fp64", radial="exact", elements=[1, 8])
        frames, reference, observables, settings, structures, expected = reference_frames(cpu)
        if args.resident:
            report["scope"] += " plus the shared four-bead sampler"
            if cpu_only and not args.check_precisions:
                report["cpu_sampler"] = resident_mode(cpu, structures, expected, settings, "fp64", args.repeats)
        report["pimd"] = settings
        report["cpu_checkpoint"] = dict(split_step=2, final_step=4, identical=True)
        report["frames"] = [dict(qualification.geometry_record(f"step-{step}-bead-{bead}-walker-{walker}", at),
                                 step=step, bead=bead, structure_id=settings["structure_ids"][walker])
                            for (step, bead, walker), at in frames.items()]
        modes = report["modes"]
        if args.check_precisions:
            modes = report["cpu_controls"] = []
        for precision in (("fp64", "fp32") if not cpu_only or args.check_precisions else ()):
            device = "cpu" if cpu_only else f"hip:{index}"
            mode = dict(precision=precision, radial="exact", device=device, status="running")
            modes.append(mode)
            qualification.write_report(path, report)
            model = None
            try:
                if not cpu_only:
                    hip.reset_peak_memory_stats(index)
                model = load(program, device=args.device, precision=precision, radial="exact", elements=[1, 8])
                if (model.device, model.precision, model.radial) != (device, precision, "exact"):
                    raise RuntimeError("wrong device, precision or radial mode")
                if not cpu_only:
                    engine = hip.HipEngine if precision == "fp64" else hip.HipEngineF32
                    if not model.is_hip or type(model.engine) is not engine:
                        raise RuntimeError("qualification requires the requested native HIP engine")
                mode.update(qualify_mode(model, frames, reference, observables, settings, precision,
                                         args.repeats, record=mode))
                if not cpu_only:
                    mode["native_device_memory"] = hip.memory_stats(index)
                if args.resident:
                    if not cpu_only:
                        hip.reset_peak_memory_stats(index)
                    mode["resident"] = resident_mode(model, structures, expected, settings, precision, args.repeats)
                    if not cpu_only:
                        mode["resident"]["memory"]["hip_owned"] = hip.memory_stats(index)
                mode["status"] = "passed"
            except Exception as error:
                mode.update(status="failed", error=f"{type(error).__name__}: {error}")
            finally:
                del model
        if qualification.sha256(args.model) != report["model"]["sha256"]:
            raise RuntimeError("model file changed during PIMD checks")
        report["status"] = "passed" if all(mode["status"] == "passed" for mode in modes) else "failed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    report["finished"] = datetime.now(timezone.utc).isoformat()
    qualification.write_report(path, report)
    print(f"{report['status'].upper()}: {path}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
