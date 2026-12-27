#!/usr/bin/env python3
"""Check frozen PIMD bead forces and optionally run the resident ROCm sampler."""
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


def check_error(maxima, name, actual, expected, limit):
    import numpy as np

    if np.shape(actual) != np.shape(expected):
        raise AssertionError(f"wrong shape for {name}")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError(f"nonfinite {name}")
    np.testing.assert_allclose(actual, expected, atol=limit, rtol=0, err_msg=name)
    error = np.max(np.abs(np.asarray(actual) - expected))
    maxima[name] = max(maxima.get(name, 0.), float(error))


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


def check_batch(model, frames, reference, observables, settings, *, max_atoms, precision):
    import numpy as np
    from turbomace import units

    keys = list(frames)
    atoms = list(frames.values())
    limits = qualification.LIMITS[precision, "exact"]
    maxima = {}

    def check(name, actual, expected, limit):
        check_error(maxima, name, actual, expected, limit)

    value = model.compute(atoms, stress=False, max_atoms=max_atoms)
    counts = [len(at) for at in atoms]
    if value["energy"].shape != (len(keys),) or value["forces"].shape != (sum(counts), 3):
        raise AssertionError("invalid output shape for packed bead batch")
    block_forces = np.split(value["forces"], np.cumsum(counts)[:-1])
    calculated = {}
    for idx, (key, n) in enumerate(zip(keys, counts)):
        energy, forces = value["energy"][idx], block_forces[idx]
        check("energy_eV_per_atom", energy / n, reference[key]["energy"] / n, limits["E"])
        check("forces_eV_per_angstrom", forces, reference[key]["forces"], limits["F"])
        calculated[key] = energy, forces
    for (step, walker), (pot, centroid_force, kinetic) in observables.items():
        path = [(step, bead, walker) for bead in range(settings["beads"])]
        q = np.array([frames[key].positions for key in path])
        energy = np.array([calculated[key][0] for key in path])
        forces = np.array([calculated[key][1] for key in path])
        delta = q - q.mean(0)
        k = 1.5 * units.kB * settings["temperature"] - .5 * (delta * forces).sum(-1).mean(0)
        n = q.shape[1]
        check("mean_potential_eV_per_atom", energy.mean() / n, pot / n, limits["E"])
        check("centroid_force_eV_per_angstrom", forces.mean(0), centroid_force, limits["F"])
        # Propagate the per-component force tolerance through the centroid virial.
        k_limit = .5 * np.abs(delta).sum(-1).mean(0).max() * limits["F"] + 1e-14
        check("centroid_virial_eV", k, kinetic, k_limit)
    return maxima, value


def qualify_mode(model, frames, reference, observables, settings, precision, repeats):
    import numpy as np

    atoms = list(frames.values())
    total_atoms = sum(map(len, atoms))
    full, first = check_batch(model, frames, reference, observables, settings, max_atoms=total_atoms,
                              precision=precision)
    reverse, _ = check_batch(model, dict(reversed(frames.items())), reference, observables, settings,
                             max_atoms=max(map(len, atoms)), precision=precision)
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
        check_error(maxima, name, value, expected, atol)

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
    parser.add_argument("--device", required=True, help="hip, hip:<index>, or cpu to qualify only the reference")
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resident", action="store_true", help="also test the shared sampler and restart")
    args = parser.parse_args(argv)
    if args.resident:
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
        from turbomace import load

        cpu_only = args.device == "cpu"
        if cpu_only:
            report["scope"] = "CPU PIMD reference and checkpoint continuation"
        else:
            hip, index = qualification.preflight(args.device)
            report.update(qualification.provenance(hip, index))
        report["model"] = dict(path=str(args.model.resolve()), sha256=qualification.sha256(args.model))
        cpu = load(args.model, device="cpu", precision="fp64", radial="exact", elements=[1, 8])
        frames, reference, observables, settings, structures, expected = reference_frames(cpu)
        if args.resident:
            report["scope"] += " plus the shared four-bead sampler"
            if cpu_only:
                report["cpu_sampler"] = resident_mode(cpu, structures, expected, settings, "fp64", args.repeats)
        report["pimd"] = settings
        report["cpu_checkpoint"] = dict(split_step=2, final_step=4, identical=True)
        report["frames"] = [qualification.geometry_record(f"step-{step}-bead-{bead}-walker-{walker}", at)
                            for (step, bead, walker), at in frames.items()]
        for precision in (() if cpu_only else ("fp64", "fp32")):
            mode = dict(precision=precision, radial="exact", status="running")
            report["modes"].append(mode)
            qualification.write_report(path, report)
            model = None
            try:
                hip.reset_peak_memory_stats(index)
                model = load(args.model, device=args.device, precision=precision, radial="exact", elements=[1, 8])
                engine = hip.HipEngine if precision == "fp64" else hip.HipEngineF32
                if not model.is_hip or type(model.engine) is not engine:
                    raise RuntimeError("qualification requires the requested native HIP engine")
                mode.update(qualify_mode(model, frames, reference, observables, settings, precision, args.repeats))
                mode["native_device_memory"] = hip.memory_stats(index)
                if args.resident:
                    hip.reset_peak_memory_stats(index)
                    mode["resident"] = resident_mode(model, structures, expected, settings, precision, args.repeats)
                    mode["resident"]["memory"]["hip_owned"] = hip.memory_stats(index)
                mode["status"] = "passed"
            except Exception as error:
                mode.update(status="failed", error=f"{type(error).__name__}: {error}")
            finally:
                del model
        report["status"] = "passed" if all(mode["status"] == "passed" for mode in report["modes"]) else "failed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    report["finished"] = datetime.now(timezone.utc).isoformat()
    qualification.write_report(path, report)
    print(f"{report['status'].upper()}: {path}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
