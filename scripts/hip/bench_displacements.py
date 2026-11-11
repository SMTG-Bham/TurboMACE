#!/usr/bin/env python3
"""Measure HIP finite-displacement workflows with serial and batched submissions.

Each case runs in a fresh process, requires real HIP inference, and validates
against CPU after timing. This compares two batching settings of the same build;
it is not a before/after engine regression gate or trained-model qualification.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback


def rss_peak():
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def workflow(kind, model, max_batch, max_atoms):
    from ase import Atoms
    from ase.build import molecule
    from ase.constraints import FixAtoms
    from turbomace.phonons import Phonons
    from turbomace.vibrations import Vibrations

    if kind == "vibrations":
        atoms = molecule("H2O")
        atoms.set_constraint(FixAtoms(indices=[0]))
        return Vibrations(model, nfree=2, max_batch=max_batch, max_atoms=max_atoms), atoms
    atoms = Atoms("C2", positions=[[0, 0, 0], [1.8, 1.8, 1.8]], cell=[3.6] * 3, pbc=True)
    return Phonons(model, supercell=(2, 2, 2), max_batch=max_batch, max_atoms=max_atoms), atoms


def sample_record(stats, wall):
    """Count submitted atom-geometries, including retries, separately from jobs."""
    record = asdict(stats)
    if (stats.cached or stats.failed or stats.batches <= 0 or stats.evaluations <= 0
            or stats.batches != len(stats.batch_atoms) or stats.batches != len(stats.batch_sizes)
            or sum(stats.batch_sizes) != stats.evaluations):
        raise RuntimeError("benchmark requires successful fresh force submissions with consistent counters")
    if not all(math.isfinite(value) and value > 0 for value in (wall, stats.wall)):
        raise RuntimeError("invalid workflow or force-submission wall time")
    atoms = sum(stats.batch_atoms)
    record.update(workflow_wall_seconds=wall, force_wall_seconds=stats.wall,
                  submitted_atom_geometries=atoms, atom_steps_per_second=atoms / stats.wall,
                  geometries_per_second=stats.evaluations / stats.wall,
                  workflow_atom_steps_per_second=atoms / wall)
    return record


def summarize(samples):
    force_wall = sum(row["force_wall_seconds"] for row in samples)
    workflow_wall = sum(row["workflow_wall_seconds"] for row in samples)
    atoms = sum(row["submitted_atom_geometries"] for row in samples)
    return dict(samples=len(samples), force_calls=sum(row["batches"] for row in samples),
                geometries=sum(row["evaluations"] for row in samples), submitted_atom_geometries=atoms,
                force_wall_seconds=force_wall, workflow_wall_seconds=workflow_wall,
                atom_steps_per_second=atoms / force_wall,
                geometries_per_second=sum(row["evaluations"] for row in samples) / force_wall,
                workflow_atom_steps_per_second=atoms / workflow_wall,
                median_force_wall_per_workflow_seconds=statistics.median(row["force_wall_seconds"] for row in samples),
                median_workflow_wall_seconds=statistics.median(row["workflow_wall_seconds"] for row in samples))


def result_arrays(kind, result):
    import numpy as np

    if result.failed:
        raise RuntimeError(f"{kind} failed: {result.error}")
    values = dict(energy=np.asarray(result.energy), matrix=result.to_ase().get_hessian_2d()
                  if kind == "vibrations" else result.get_force_constants())
    if kind == "phonons":
        qpoints = [[0, 0, 0], [.17, .29, .08], [.31, -.19, .23]]
        band = result.band_structure(qpoints)
        dos = result.get_dos(kpts=(2, 2, 2))
        energies = dos.get_energies()
        values.update(band_squared=np.sign(band) * band**2, dos_squared=np.sign(energies) * energies**2,
                      dos_weights=dos.get_weights())
    if any(not np.isfinite(value).all() for value in values.values()):
        raise RuntimeError(f"nonfinite {kind} results")
    return values


def compare_results(actual, expected, precision):
    """Unchanged HIP/CUDA displacement-test tolerances; no timing-dependent gate."""
    import numpy as np

    if set(actual) != set(expected) or not {"energy", "matrix"} <= set(actual):
        raise RuntimeError("comparison requires identical quantity keys including energy and matrix")
    tolerance = 2e-7 if precision == "fp64" else 5e-4
    energy_tolerance = 1e-9 if precision == "fp64" else 2e-5
    eigenvalue_tolerance = 1e-10 if precision == "fp64" else 1e-6
    limits = dict(energy=(energy_tolerance, energy_tolerance), matrix=(tolerance, tolerance),
                  band_squared=(eigenvalue_tolerance, tolerance), dos_squared=(eigenvalue_tolerance, tolerance),
                  dos_weights=(0., 0.))
    results = {}
    for key in actual:
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise RuntimeError(f"invalid comparison shape or nonfinite values: {key}")
        absolute, relative = limits[key]
        results[key] = dict(max_abs_error=float(np.max(np.abs(a-b))), atol=absolute, rtol=relative,
                            passed=bool(np.all(np.abs(a-b) <= absolute + relative*np.abs(b))))
    return dict(passed=all(value["passed"] for value in results.values()), quantities=results)


def run_worker(job, record):
    import numpy as np
    import torch
    from qualify_foundation import geometry_record, preflight, provenance, record_radial_status, sha256
    from turbomace import load

    if job["warmups"] < 3 or job["min_force_calls"] < 30 or job["samples"] < 3:
        raise ValueError("requires >=3 warmup workflows, >=30 measured force calls and >=3 samples")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(job["threads"])
    hip, index = preflight(job["device"])
    record.update(provenance(hip, index))
    if sha256(job["program"]) != job["program_sha256"]:
        raise RuntimeError("exported program SHA256 changed")
    record["program_sha256"] = job["program_sha256"]
    hip.reset_peak_memory_stats(index)
    load_start = time.perf_counter()
    model = load(job["program"], device=job["device"], precision=job["precision"], radial=job["radial"])
    record["model_load_seconds"] = time.perf_counter() - load_start
    expected_type = hip.HipEngineF32 if job["precision"] == "fp32" else hip.HipEngine
    if not model.is_hip or type(model.engine) is not expected_type:
        raise RuntimeError("benchmark requires the native HIP engine at the selected precision")
    config, atoms = workflow(job["workflow"], model, job["max_batch"], job["max_atoms"])
    record["geometry"] = geometry_record(job["workflow"], atoms)
    record["geometry"]["constraints"] = [constraint.todict() for constraint in atoms.constraints]
    # Constraint dictionaries may contain numpy indices; normalize them for JSON.
    record["geometry"]["constraints"] = json.loads(json.dumps(record["geometry"]["constraints"],
                                                              default=lambda value: value.tolist()))
    record["warmups"], record["samples"] = [], []
    result = None
    for _ in range(job["warmups"]):
        start = time.perf_counter()
        result, stats = config.run(atoms, return_stats=True)
        wall = time.perf_counter() - start
        if result.failed:
            raise RuntimeError(result.error)
        record["warmups"].append(sample_record(stats, wall))
    record_radial_status(model, record)
    record["memory_after_warmup"] = hip.memory_stats(index)
    # Reset to current live bytes, retaining persistent buffers in the warm peak.
    hip.reset_peak_memory_stats(index)
    calls = 0
    while len(record["samples"]) < job["samples"] or calls < job["min_force_calls"]:
        start = time.perf_counter()
        result, stats = config.run(atoms, return_stats=True)
        wall = time.perf_counter() - start
        if result.failed:
            raise RuntimeError(result.error)
        sample = sample_record(stats, wall)
        record["samples"].append(sample)
        calls += stats.batches
    record["summary"] = summarize(record["samples"])
    record["memory"] = dict(owned_device_peak=hip.memory_stats(index), engine=model.engine.memory_report(),
                           process_peak_rss_before_validation_bytes=rss_peak(),
                           rss_scope="Fresh worker lifetime: imports, load, warmup, timed force calls and workflow assembly; "
                                     "excludes subsequent CPU reference and result comparisons. Not a per-stage RSS delta.",
                           owned_scope="Native HIP owned allocations on this device; warm peak includes persistent "
                                       "buffers. Runtime, hipBLAS and external allocator exclusions are in owned_device_peak.")
    owned = record["memory"]["owned_device_peak"]
    if (type(owned.get("peak_bytes")) is not int or owned["peak_bytes"] <= 0
            or not owned.get("scope") or not owned.get("exclusions")
            or record["memory"]["process_peak_rss_before_validation_bytes"] <= 0):
        raise RuntimeError("native owned-device peak or worker RSS is missing/incomplete")
    if job["max_batch"] > 1 and max(size for row in record["samples"] for size in row["batch_sizes"]) <= 1:
        raise RuntimeError("batched case never submitted multiple geometries")
    record_radial_status(model, record)
    actual = result_arrays(job["workflow"], result)
    np.savez(job["result_arrays"], **actual)
    # Reference execution, eigenspectra/DOS checks and serialization are outside timing.
    cpu = load(job["program"], device="cpu", precision=job["precision"], radial=job["radial"])
    reference_config, reference_atoms = workflow(job["workflow"], cpu, job["max_batch"], job["max_atoms"])
    reference, reference_stats = reference_config.run(reference_atoms, return_stats=True)
    if reference_stats.failed or reference_stats.cached:
        raise RuntimeError("CPU reference did not execute fresh successful displacements")
    record["accuracy"] = compare_results(actual, result_arrays(job["workflow"], reference), job["precision"])
    record["memory"]["process_peak_rss_including_validation_bytes"] = rss_peak()
    record["status"] = "passed" if record["accuracy"]["passed"] else "failed"


def worker(job_path):
    from qualify_foundation import write_report

    job = json.loads(job_path.read_text())
    record = dict(job, status="running", started=datetime.now(timezone.utc).isoformat())
    try:
        run_worker(job, record)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    record["finished"] = datetime.now(timezone.utc).isoformat()
    write_report(Path(job["report"]), record)
    print(f"{job['name']}: {record['status']}", flush=True)
    return 0 if record["status"] == "passed" else 1


def run_matrix(args, record, report_path):
    import numpy as np
    import torch
    from qualify_foundation import preflight, provenance, sha256, write_report
    from turbomace._testing import make_model
    from turbomace.export import export_model

    hip, index = preflight(args.device)
    record.update(provenance(hip, index))
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    parameters = dict(seed=args.seed, num_interactions=1, hidden="16x0e")
    program = export_model(make_model(**parameters))
    program_path = args.output / "one-layer.tmace"
    program.save(str(program_path))
    record["model"] = dict(parameters=parameters, program_sha256=sha256(program_path), meta=program.meta)
    record["cases"], record["comparisons"] = [], []
    for workflow_name in ("vibrations", "phonons"):
        for precision in ("fp64", "fp32"):
            for radial in ("exact", "spline"):
                pair = []
                for batch in (1, args.batch_size):
                    name = f"{workflow_name}-{precision}-{radial}-batch{batch}"
                    job = dict(name=name, workflow=workflow_name, precision=precision, radial=radial,
                               max_batch=batch, max_atoms=args.max_atoms, warmups=args.warmups, samples=args.samples,
                               min_force_calls=30, threads=args.threads, device=args.device,
                               program=str(program_path), program_sha256=record["model"]["program_sha256"],
                               result_arrays=str(args.output / (name + ".npz")), report=str(args.output / (name + ".json")))
                    job_path = args.output / (name + ".job.json")
                    write_report(job_path, job)
                    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(job_path)]
                    print(f"Running {name} in a fresh worker", flush=True)
                    log_path = args.output / (name + ".log")
                    with log_path.open("w", encoding="utf-8") as log:
                        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                    if Path(job["report"]).is_file():
                        outcome = json.loads(Path(job["report"]).read_text())
                    else:
                        outcome = dict(status="failed", error="worker produced no report")
                    case = dict(name=name, report=job["report"], log=str(log_path), exit_code=completed.returncode,
                                status=outcome["status"], summary=outcome.get("summary"), memory=outcome.get("memory"),
                                accuracy=outcome.get("accuracy"), error=outcome.get("error"))
                    record["cases"].append(case)
                    pair.append((job, outcome))
                    write_report(report_path, record)
                if all(outcome["status"] == "passed" for _, outcome in pair):
                    serial, batch = pair[0][1]["summary"], pair[1][1]["summary"]
                    with np.load(pair[0][0]["result_arrays"]) as a, np.load(pair[1][0]["result_arrays"]) as b:
                        accuracy = compare_results(dict(b), dict(a), precision)
                    record["comparisons"].append(dict(workflow=workflow_name, precision=precision, radial=radial,
                        force_throughput_speedup=batch["atom_steps_per_second"] / serial["atom_steps_per_second"],
                        workflow_throughput_speedup=batch["workflow_atom_steps_per_second"] / serial["workflow_atom_steps_per_second"],
                        numerical_batch_invariance=accuracy))
    record["status"] = "passed" if (all(case["status"] == "passed" and case["exit_code"] == 0 for case in record["cases"])
        and len(record["comparisons"]) == 8 and all(row["numerical_batch_invariance"]["passed"] for row in record["comparisons"])) else "failed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="hip:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-atoms", type=int, default=128)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker is not None:
        return worker(args.worker)
    if args.output is None:
        parser.error("--output is required")
    if args.batch_size < 2 or args.max_atoms < 32 or args.samples < 3 or args.warmups < 3 or args.threads < 1:
        parser.error("require batch-size>=2, max-atoms>=32, samples>=3, warmups>=3 and threads>=1")
    if os.environ.get("TM_PROFILE", "") not in ("", "0"):
        parser.error("unset TM_PROFILE for timings; profile separately")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("--output must be a new or empty directory")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from qualify_foundation import write_report

    record = dict(schema_version=1, status="running", started=datetime.now(timezone.utc).isoformat(),
                  scope="Serial versus batched public HIP finite-displacement workflows on the same candidate. "
                        "Not an engine before/after 3% regression gate; no prior public HIP workflow is presumed.",
                  timing="DisplacementStats.wall measures synchronous native compute submissions, including neighbors, "
                         "transfers and any retries. Full workflow wall additionally includes geometry generation, "
                         "bounded force storage and ASE assembly. No persistent checkpoint cache is used or forced.",
                  throughput="Atom-steps count submitted atom-geometries, including any retry submissions; raw "
                             "batch sizes and atom counts are retained. These are not MD integration steps.",
                  accuracy_source="tests/backends/hip/test_hip_displacements.py: existing CPU parity gates",
                  options={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    report_path = args.output / "displacements.json"
    write_report(report_path, record)
    try:
        run_matrix(args, record, report_path)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    record["finished"] = datetime.now(timezone.utc).isoformat()
    write_report(report_path, record)
    print(f"{record['status'].upper()}: {report_path}", flush=True)
    return 0 if record["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
