#!/usr/bin/env python3
"""Qualify a trusted local MACE checkpoint on HIP against the float64 MACE oracle.

Checkpoint loading executes Python pickle data: supply only a checkpoint you trust,
with an independently verified SHA256. No model is downloaded and no check skips.
Run from the repository's Python environment inside an AMD GPU allocation.
Use --cpu-control for a separate host comparison that cannot qualify HIP.
Use --cpu-reference to reuse a trusted control's program and numerical oracles.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
# Absolute trained-model gates, never scaled by the checkpoint's atomic offsets.
# docs/accuracy.md; tests/qualification/test_q1_parity.py;
# tests/parity/test_parity_mace_torch.py::REAL_TOL.
LIMITS = {
    ("fp64", "exact"): dict(E=1e-10, F=1e-9, S=1e-10, NE=5e-9),
    ("fp64", "spline"): dict(E=5e-10, F=1e-6, S=1e-8, NE=5e-9),
    ("fp32", "exact"): dict(E=5e-7, F=1e-5, S=5e-8, NE=1e-5),
    ("fp32", "spline"): dict(E=5e-7, F=1e-5, S=5e-8, NE=1e-5),
}
UNITS = dict(E="eV/atom", F="eV/Angstrom", S="eV/Angstrom^3", NE="eV")
DEFAULT_TOL = 1e-7
# The generated HIP backend builds cubic tables on the host. Adding a
# table to one engine does not make it valid evidence for the other.
TABLES = {"HIP": ("cubic",), "CPU": ("cubic", "bspline", "xtable")}
FD_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checkpoint_record(path, expected):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("checkpoint must be a local regular file")
    actual = sha256(path)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected) or actual != expected.lower():
        raise ValueError(f"checkpoint SHA256 mismatch: expected {expected}, got {actual}")
    return dict(path=str(path), sha256=actual, bytes=path.stat().st_size)


def preflight(device, *, needs_mace=True):
    match = re.fullmatch(r"hip(?::([0-9]+))?", device)
    if not match:
        raise ValueError("qualification requires device hip or hip:<index>")
    from turbomace._hip_backend import load_backend

    hip = load_backend()  # share ROCm PyTorch's runtime before the native device query
    index = int(match[1] or 0)
    if index >= hip.device_count():
        raise RuntimeError(f"AMD GPU {index} is unavailable; run inside a GPU allocation")
    modules = ("torch", "ase")
    if needs_mace:
        modules += ("mace.modules", "mace.data", "mace.tools", "e3nn")
    for module in modules:
        importlib.import_module(module)
    return hip, index


def provenance(hip, index):
    from turbomace import _isa

    files = {}
    for directory in ("cpp", "python/turbomace", "build_tools", "scripts/hip"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and (path.suffix in {".py", ".cpp", ".hpp", ".h", ".cu", ".cuh", ".hip", ".cmake"}
                                   or path.name == "CMakeLists.txt"):
                files[path.relative_to(ROOT).as_posix()] = sha256(path)
    for name in ("CMakeLists.txt", "pyproject.toml"):
        files[name] = sha256(ROOT / name)
    git = {}
    for key, command in (("head", ["rev-parse", "HEAD"]), ("status", ["status", "--short"])):
        result = subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True)
        git[key] = result.stdout.strip() if result.returncode == 0 else {"unavailable": result.stderr.strip()}
    extensions = {}
    for name, module in list(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if name.startswith("turbomace.") and filename and Path(filename).suffix in {".so", ".pyd", ".dylib"}:
            extensions[name] = dict(path=filename, sha256=sha256(filename))
    environment = {
        "cpu_isa": _isa.name, "cpu_compile_features": getattr(_isa.cpu, "cpu_compile_features", None),
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "packages": sorted((dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions()
                           if dist.metadata["Name"]),
        "variables": {k: v for k, v in sorted(os.environ.items()) if k.startswith("TM_") or k in {
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"}},
    }
    if hip is None:
        environment["device"] = "cpu"
    else:
        environment.update(hip_build=hip.build_info(), hip_runtime=hip.runtime_version(), device=hip.device_info(index))
    return dict(source={"sha256": json_hash(files), "files": files}, git=git, extensions=extensions,
                environment=environment, environment_sha256=json_hash(environment))


def structures(profile, supported):
    """Seeded trained-test geometries plus a short triclinic cell and isolated atom."""
    import numpy as np
    from ase import Atoms
    from ase.build import molecule

    if profile == "auto":
        profile = "materials" if {8, 22, 38} <= set(supported) else "organic"
    if profile == "materials":
        unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0],
                                                  [.5, 0, .5], [0, .5, .5]], cell=np.eye(3) * 3.905, pbc=True)
        large = unit * (3, 3, 3)
        large.rattle(.05, seed=3)
        large.set_cell(large.cell * (1 + .01 * np.random.default_rng(3).normal(size=(3, 3))), scale_atoms=True)
        u = .305
        rutile = Atoms("Ti2O4", scaled_positions=[[0, 0, 0], [.5, .5, .5], [u, u, 0], [1-u, 1-u, 0],
                      [.5+u, .5-u, .5], [.5-u, .5+u, .5]], cell=[4.594, 4.594, 2.959], pbc=True) * (2, 2, 3)
        rutile.rattle(.06, seed=4)
        cluster = unit * (2, 2, 2)
        cluster.pbc = False
        cluster.center(vacuum=6)
        cluster.rattle(.05, seed=5)
        small = unit.copy()
        small.rattle(.03, seed=6)
        cases = [("strained_SrTiO3_135", large), ("rutile_72", rutile), ("cluster_40", cluster)]
    else:
        rng = np.random.default_rng(0)
        length = (64 * 18.015 / .6022) ** (1 / 3)
        angle = np.deg2rad(104.52)
        water = np.array([[0, 0, 0], [.9572, 0, 0], [.9572*np.cos(angle), .9572*np.sin(angle), 0]])
        positions = []
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                    positions.extend((water-water.mean(0)) @ rotation.T + (np.array([i, j, k])+.5)*length/4)
        box = Atoms("OH2" * 64, positions=positions, cell=np.eye(3)*length, pbc=True)
        box.rattle(.03, seed=0)
        organic = Atoms()
        rng = np.random.default_rng(1)
        names = ("CH3CONH2", "CH3SH", "CH3SCH3", "CH3OH", "H2O", "HCOOH", "CH3Cl", "PH3",
                 "CH3CH2OH", "CF4", "H2CO", "NH3")
        for i, name in enumerate(names):
            mol = molecule(name)
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            mol.positions = (mol.positions-mol.positions.mean(0)) @ rotation.T + 5*np.array([i % 3, i//3 % 2, i//6])+2.5
            organic += mol
        organic.cell = np.diag([15., 10., 10.])
        organic.pbc = True
        cluster = organic.copy()
        cluster.pbc = False
        cluster.center(vacuum=6)
        organic.rattle(.02, seed=1)
        cluster.rattle(.02, seed=1)
        small = Atoms("OH2", positions=water, cell=np.eye(3)*3.2, pbc=True)
        small.rattle(.01, seed=6)
        cases = [("water_192", box), ("periodic_organics", organic), ("organic_cluster", cluster)]
    small.set_cell(small.cell.array @ np.array([[1, .03, .02], [.01, 1, .04], [.02, .01, 1]]), scale_atoms=True)
    cases += [("short_triclinic", small), ("isolated_oxygen", Atoms("O", cell=np.eye(3)*20, pbc=False))]
    elements = sorted({int(z) for _, atoms in cases for z in atoms.numbers})
    if not set(elements) <= set(supported):
        raise ValueError(f"{profile} geometries require unsupported elements {sorted(set(elements)-set(supported))}")
    return profile, cases, elements


def geometry_record(name, atoms):
    geometry = dict(numbers=atoms.numbers.tolist(), positions=atoms.positions.tolist(),
                    cell=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist())
    return dict(name=name, n_atoms=len(atoms), sha256=json_hash(geometry), geometry=geometry)


def oracle(model, atoms, head):
    # Only the public MACE data and model forward APIs; no MACE implementation code.
    from mace import data
    from mace.tools import torch_geometric, utils

    config = data.config_from_atoms(atoms)
    config.head = head
    graph = data.AtomicData.from_config(config, z_table=utils.AtomicNumberTable([int(z) for z in model.atomic_numbers]),
                                       cutoff=float(model.r_max), heads=list(getattr(model, "heads", None) or ["Default"]))
    batch = torch_geometric.batch.Batch.from_data_list([graph])
    out = model(batch.to_dict(), compute_force=True, compute_stress=bool(atoms.pbc.all()), training=False)
    return {key: out[key].detach().cpu().numpy().copy() for key in ("energy", "forces", "node_energy", "stress")
            if key != "stress" or atoms.pbc.all()}


def absolute_errors(reference, actual, n_atoms, periodic, backend="HIP"):
    import numpy as np

    # The oracle takes a one-structure batch. TurboMACE takes a single Atoms.
    quantities = {"E": ("energy", (), n_atoms), "F": ("forces", (n_atoms, 3), 1),
                  "NE": ("node_energy", (n_atoms,), 1)}
    if periodic:
        quantities["S"] = ("stress", (3, 3), 1)
    result = {}
    for quantity, (key, shape, scale) in quantities.items():
        oracle_shape = (1,) + shape if key in ("energy", "stress") else shape
        expected = np.asarray(reference[key], dtype=np.float64)
        observed = np.asarray(actual[key], dtype=np.float64)
        if expected.shape != oracle_shape:
            raise ValueError(f"oracle {key} shape {expected.shape}, expected {oracle_shape}")
        if observed.shape != shape:
            raise ValueError(f"{backend} {key} shape {observed.shape}, expected {shape}")
        if not np.isfinite(expected).all() or not np.isfinite(observed).all():
            raise ValueError(f"non-finite {key} in oracle or {backend} result")
        result[quantity] = float(np.abs(expected.reshape(shape) - observed).max()/scale)
    return result


def equal_outputs(before, after, periodic):
    import numpy as np

    keys = ["energy", "forces", "node_energy"] + (["stress"] if periodic else [])
    return {key: bool(np.array_equal(before[key], after[key])) for key in keys}


def record_radial_status(tm, mode):
    # Preparation is lazy: inspect notices after compute, never just after load.
    mode["notices"] = list(tm.notices)
    error = float(tm.spline_error)
    if not math.isfinite(error) or error < 0:
        raise ValueError("invalid stored spline error")
    mode["spline_error"] = error
    if mode["radial"] == "spline" and any("falling back to the exact radial MLP" in notice for notice in tm.notices):
        raise RuntimeError("spline qualification cannot pass with exact-radial fallback")


def repeated_prediction(tm, atoms, periodic, mode):
    """Check a single structure or a batch, including a cold workspace."""
    import numpy as np

    def compute():
        values = tm.compute(atoms, forces=True, stress=periodic, node_energy=True)
        check_radial_path(tm, mode)
        return values

    values = compute()
    first = {key: np.asarray(value).copy() for key, value in values.items()}
    methods = mode.get("radial_methods", {})

    def repeat():
        again = compute()
        if methods.keys() != mode.get("radial_methods", {}).keys():
            raise RuntimeError(f"radial methods changed on repeat from {methods} to {mode['radial_methods']}")
        return equal_outputs(first, again, periodic)

    repeats = [repeat() for _ in range(2)]
    tm.engine.release_workspace()
    released = repeat()
    return first, repeats, released


def isolated_elements(tm, cases, references, mode, backend):
    """One nonperiodic system per element. Compare each alone and in one batch."""
    import numpy as np

    batch, repeats, released = repeated_prediction(tm, [a for _, a in cases], False, mode)
    n = len(cases)
    for key, shape in (("energy", (n,)), ("node_energy", (n,)), ("forces", (n, 3))):
        if batch[key].shape != shape:
            raise ValueError(f"isolated batch {key} shape {batch[key].shape}, expected {shape}")
    rows = []
    for i, (z, atoms) in enumerate(cases):
        single, again, cold = repeated_prediction(tm, atoms, False, mode)
        together = dict(energy=batch["energy"][i], forces=batch["forces"][i:i+1],
                        node_energy=batch["node_energy"][i:i+1])
        errors = {label: absolute_errors(references[z], value, 1, False, backend)
                  for label, value in (("single", single), ("batch", together))}
        passed = (all(v <= mode["limits"][k] for row in errors.values() for k, v in row.items())
                  and all(all(r.values()) for r in [*again, cold]))
        rows.append(dict(atomic_number=z, oracle_energy=float(references[z]["energy"][0]),
                         single_energy=float(single["energy"]), batch_energy=float(together["energy"]),
                         errors=errors, identical_repeats=again, identical_after_release=cold, passed=passed))
    passed = bool(rows) and all(row["passed"] for row in rows) and all(all(r.values()) for r in [*repeats, released])
    return dict(cases=rows, identical_repeats=repeats, identical_after_release=released, passed=passed)


def settings(extra_tols):
    """Keep all four standard modes, including the default spline, for every run."""
    for precision in ("fp64", "fp32"):
        for radial in ("exact", "spline"):
            yield precision, radial, DEFAULT_TOL
    for tol in extra_tols:
        yield "fp64", "spline", tol


def check_engine(tm, hip, precision):
    if hip is None:
        from turbomace import _isa

        expected = _isa.cpu.EngineF32 if precision == "fp32" else _isa.cpu.Engine
        if tm.device != "cpu" or type(tm.engine) is not expected:
            raise RuntimeError("control requires the native CPU engine at the requested precision")
    else:
        expected = hip.HipEngineF32 if precision == "fp32" else hip.HipEngine
        if not tm.is_hip or type(tm.engine) is not expected:
            raise RuntimeError("qualification requires the native HIP engine at the requested precision")


def check_radial_path(tm, mode):
    """A small prediction error cannot certify that the requested table was used."""
    report = tm.engine.memory_report()
    methods = {k: v for k, v in report.items() if k.startswith("radial ")}
    size = report.get("spline_tables")
    outputs = [tm.value_ids[op.output] for op in tm.program.ops if op.op == "radial"]
    mode.update(radial_methods=methods, spline_bytes=size, radial_output_ids=sorted(outputs),
                radial_checks=mode.get("radial_checks", 0) + 1)
    record_radial_status(tm, mode)
    spline = mode["radial"] == "spline"
    required = mode.get("required_table")
    backend = "HIP" if tm.is_hip else "CPU"
    allowed = TABLES[backend] if spline else ("exact",)
    pending = {str(slot) for slot in outputs}
    valid = bool(outputs) and len(outputs) == len(pending) and type(size) is int
    for label, value in methods.items():
        fields = label.split()
        if (len(fields) != 3 or fields[1] not in pending or fields[2] not in allowed
                or (required is not None and fields[2] != required)
                or type(value) is not int or (value <= 0 if spline else value != 0)):
            valid = False
            break
        pending.remove(fields[1])
    if not valid or pending or sum(methods.values()) != size:
        raise RuntimeError(f"{backend} requires {required or mode['radial']} on every radial operation "
                           f"{sorted(outputs)} from {allowed}, "
                           f"got {methods} ({size} table bytes)")
    # This sample is diagnostic. Absolute oracle, repeatability and derivative gates are unchanged.
    if spline:
        mode["stored_error_within_tol"] = mode["spline_error"] <= mode["spline_tol"]


def derivatives(tm, atoms, precision, radial):
    import numpy as np

    result = tm.compute(atoms, forces=True, stress=True)
    indices = sorted({0, len(atoms)-1})
    forces, stress = {}, {}

    def energy(at):
        value = float(tm.compute(at, forces=False, stress=False)["energy"])
        if not np.isfinite(value):
            raise ValueError("non-finite finite-difference energy")
        return value

    for step in FD_STEPS:
        force = np.empty((len(indices), 3))
        for row, atom in enumerate(indices):
            for axis in range(3):
                plus, minus = atoms.copy(), atoms.copy()
                plus.positions[atom, axis] += step
                minus.positions[atom, axis] -= step
                force[row, axis] = -(energy(plus)-energy(minus))/(2*step)
        forces[str(step)] = float(np.max(np.abs(force-result["forces"][indices])))
        finite_stress = np.zeros((3, 3))
        for a in range(3):
            for b in range(a, 3):
                values = []
                for sign in (1, -1):
                    strain = np.eye(3)
                    strain[a, b] += sign*step/(1 if a == b else 2)
                    strain[b, a] = strain[a, b]
                    at = atoms.copy()
                    at.set_cell(atoms.cell.array @ strain, scale_atoms=True)
                    values.append(energy(at))
                finite_stress[a, b] = finite_stress[b, a] = (values[0]-values[1])/(2*step*atoms.get_volume())
        stress[str(step)] = float(np.max(np.abs(finite_stress-result["stress"])))
    hard_gate = precision == "fp64"
    limits = dict(F=1e-6 if radial == "exact" else 1e-4, S=1e-6 if radial == "exact" else 1e-5)
    best = dict(F=min(forces.values()), S=min(stress.values()))
    if not all(np.isfinite(value) for value in (*forces.values(), *stress.values())):
        raise ValueError("non-finite finite-difference error")
    return dict(force_errors=forces, stress_errors=stress, atom_indices=indices, best=best,
                force_step_unit="Angstrom", stress_step_unit="dimensionless strain",
                hard_gate=hard_gate, limits=limits if hard_gate else None,
                passed=all(best[key] <= limits[key] for key in limits) if hard_gate else None,
                note="Best over the recorded step sweep. fp32 energy differences are diagnostic only; "
                     "fp32 oracle force/stress gates remain mandatory. No measured residual is added to a tolerance.")


def write_report(path, report):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def array_manifest(arrays):
    """Bind each array's digest to its key, shape and dtype, independently of ZIP metadata."""
    import numpy as np

    manifest = {}
    for key, array in arrays.items():
        if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError(f"invalid array {key}")
        manifest[key] = dict(shape=list(array.shape), dtype=array.dtype.str,
                             sha256=hashlib.sha256(array.tobytes(order="C")).hexdigest())
    return manifest


def save_arrays(directory, stem, values):
    import numpy as np

    arrays = {key: np.asarray(value) for key, value in values.items()}
    manifest = array_manifest(arrays)
    path = directory / f"{stem}.npz"
    np.savez(path, **arrays)
    return dict(file=path.name, file_sha256=sha256(path), arrays=manifest, sha256=json_hash(manifest))


def load_arrays(directory, record):
    """Read a local diagnostic archive only after matching it to the recorded digest."""
    import numpy as np

    name = record["file"]
    path = directory / name
    if Path(name).name != name or path.suffix != ".npz" or path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a local array archive, got {name!r}")
    if sha256(path) != record["file_sha256"]:
        raise ValueError(f"archive SHA256 mismatch for {name}")
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != sorted(record["arrays"]):
            raise ValueError(f"array names differ in {name}")
        arrays = dict(data)
    manifest = array_manifest(arrays)
    if manifest != record["arrays"] or json_hash(manifest) != record["sha256"]:
        raise ValueError(f"array manifest mismatch for {name}")
    return arrays


def graph_cases(cases, values):
    """Split a raw native result, in the same units and layout as a single Atoms call."""

    n = sum(len(atoms) for _, atoms in cases)
    for key, shape in (("energy", (len(cases),)), ("forces", (n, 3)), ("node_energy", (n,)),
                       ("dE_dstrain", (len(cases), 3, 3))):
        if values[key].shape != shape:
            raise ValueError(f"graph {key} shape {values[key].shape}, expected {shape}")
    start = 0
    for i, (name, atoms) in enumerate(cases):
        end = start + len(atoms)
        actual = dict(energy=values["energy"][i], forces=values["forces"][start:end],
                      node_energy=values["node_energy"][start:end])
        if atoms.pbc.all():
            actual["stress"] = values["dE_dstrain"][i] / atoms.get_volume()
        yield name, atoms, actual
        start = end


def fixed_graph_controls(tm, cases, references, directory, stem, backend):
    """Use identical host graphs on CPU and HIP. Rebuild metadata on every call."""
    from dataclasses import replace
    import numpy as np
    from turbomace.neighbors import build_graph

    groups = [[case] for case in cases] + [cases[:3]]
    rows = []
    for i, group in enumerate(groups):
        base, _, _ = build_graph([a for _, a in group], tm.r_max, tm.species_of)
        order = np.random.default_rng(202).permutation(len(base.sender))
        shuffled = replace(base, sender=base.sender[order], receiver=base.receiver[order],
                           shifts=base.shifts[order], version=-1)
        for kind, graph in (("native", base), ("permuted", shuffled)):
            label = f"{stem}-group-{i}-{kind}"
            inputs = {key: getattr(graph, key) for key in ("positions", "species", "system", "sender", "receiver", "shifts")}
            row = dict(order=kind, group=[name for name, _ in group], n_edges=len(graph.sender),
                       graph=save_arrays(directory, label + "-graph", inputs), cases=[])
            first = {k: np.array(v, copy=True) for k, v in tm.compute_graph(graph, node_energy=True).items()}
            row["outputs"] = save_arrays(directory, label, first)
            for name, atoms, actual in graph_cases(group, first):
                errors = absolute_errors(references[name], actual, len(atoms), bool(atoms.pbc.all()), backend)
                row["cases"].append(dict(name=name, errors=errors))
            repeat = tm.compute_graph(graph, node_energy=True)
            row["identical_repeat"] = {k: bool(np.array_equal(v, repeat[k])) for k, v in first.items()}
            if not all(row["identical_repeat"].values()):
                row["repeat"] = save_arrays(directory, label + "-repeat", repeat)
            rows.append(row)
    return rows


def float_control_row(name, atoms, reference, values, directory, stem):
    if set(values) != set(reference) or any(value.shape != reference[k].shape or value.dtype.kind != "f"
                                            for k, value in values.items()):
        raise ValueError(f"invalid fp32 diagnostic layout for {name}")
    actual = {k: v[0] if k in ("energy", "stress") else v for k, v in values.items()}
    errors = absolute_errors(reference, actual, len(atoms), bool(atoms.pbc.all()), "MACE fp32")
    return dict(name=name, errors=errors, outputs=save_arrays(directory, f"{stem}-{name}", values))


def float_oracle_control(model, cases, head, references, directory, stem):
    """Compare the public MACE fp32 forward API with the unchanged fp64 acceptance oracle."""
    from copy import deepcopy
    import torch

    rows = []
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        diagnostic = deepcopy(model).float().eval()
        for name, atoms in cases:
            values = oracle(diagnostic, atoms, head)
            rows.append(float_control_row(name, atoms, references[name], values, directory, stem))
    finally:
        torch.set_default_dtype(dtype)
    return rows


def reference_report(path, expected, checkpoint_sha256):
    """Bind this run to one independently trusted, completed CPU control."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected.lower():
        raise ValueError("CPU reference SHA256 mismatch")
    source = json.loads(data)
    if (source.get("schema_version") != 1 or source.get("backend") != "CPU"
            or source.get("purpose") != "cpu_control" or source.get("device") != "cpu"
            or source.get("diagnostics") is not True or "cpu_reference" in source
            or source.get("status") not in ("passed", "failed") or not source.get("finished")
            or "error" in source or source.get("units") != UNITS):
        raise ValueError("expected a completed, direct --cpu-control --diagnostics report")
    if (not re.fullmatch(r"[0-9a-fA-F]{64}", checkpoint_sha256)
            or source["checkpoint"]["sha256"] != checkpoint_sha256.lower()):
        raise ValueError("CPU reference checkpoint SHA256 mismatch")
    coverage = source["coverage"]
    heads = coverage["heads"]
    if not heads or heads != [p["head"] for p in source["programs"]] or len(set(heads)) != len(heads):
        raise ValueError("CPU reference has missing or ambiguous heads")
    if any("diagnostic_error" in p or not p.get("mace_fp32") or not p.get("oracle") for p in source["programs"]):
        raise ValueError("incomplete CPU oracle diagnostics")
    return source


def reference_cases(cases, rows):
    """Use the exact saved coordinates even across small BLAS differences in QR."""
    import numpy as np
    from ase import Atoms

    result = []
    for (name, expected), row in zip(cases, rows, strict=True):
        if set(row["geometry"]) != {"numbers", "positions", "cell", "pbc"}:
            raise ValueError(f"unexpected CPU geometry fields for {name}")
        atoms = Atoms(**row["geometry"])
        if (geometry_record(name, atoms) != row or not np.array_equal(atoms.numbers, expected.numbers)
                or not np.array_equal(atoms.pbc, expected.pbc)
                or not np.allclose(atoms.cell.array, expected.cell.array, atol=1e-12, rtol=0.)
                or not np.allclose(atoms.positions, expected.positions, atol=1e-12, rtol=0.)):
            raise ValueError(f"CPU reference geometry mismatch for {name}")
        result.append((name, atoms))
    return result


def reference_oracle(directory, record, n, periodic, *, count=None):
    """Check each float64 reference layout before starting the native evaluations."""
    import numpy as np

    expected = {"energy": (1,), "node_energy": (n,), "forces": (n, 3)}
    if periodic:
        expected["stress"] = (1, 3, 3)
    if count is not None:
        expected = {k: (count,) + shape for k, shape in expected.items()}
    arrays = load_arrays(directory, record)
    if (set(arrays) != set(expected)
            or any(a.dtype != np.float64 or a.shape != expected[k] for k, a in arrays.items())):
        raise ValueError("expected complete float64 oracle arrays with the original shapes")
    return arrays


def reference_head(directory, record, dest, coverage, cases, isolated):
    """Keep a local copy of the verified export alongside the new device results."""
    import shutil
    from turbomace import Program

    source = directory / dest.name
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"expected a local CPU reference program {dest.name}")
    shutil.copyfile(source, dest)
    if sha256(dest) != record["sha256"]:
        raise ValueError(f"CPU reference program SHA256 mismatch for {dest.name}")
    program = Program.load(str(dest))
    meta = program.meta
    if (meta != record["meta"] or meta["head"] != record["head"] or meta["heads"] != coverage["heads"]
            or meta["atomic_numbers"] != coverage["model_elements"]):
        raise ValueError(f"CPU reference program metadata mismatch for {dest.name}")
    if set(record["oracle"]) != {name for name, _ in cases}:
        raise ValueError("CPU reference oracle cases differ from the qualification suite")
    references = {name: reference_oracle(directory, record["oracle"][name], len(a), bool(a.pbc.all()))
                  for name, a in cases}
    isolated_ref = {}
    if isolated:
        if "isolated_oracle" not in record:
            raise ValueError("repeat the CPU control to save the isolated oracle arrays")
        arrays = reference_oracle(directory, record["isolated_oracle"], 1, False, count=len(isolated))
        isolated_ref = {z: {k: value[i] for k, value in arrays.items()} for i, (z, _) in enumerate(isolated)}
    return program, references, isolated_ref


def reference_float_control(directory, rows, cases, references, output, stem):
    """Recompute the fp32 MACE diagnostics from the saved forward outputs."""
    result = []
    for (name, atoms), row in zip(cases, rows, strict=True):
        values = load_arrays(directory, row["outputs"])
        observed = float_control_row(name, atoms, references[name], values, output, stem)
        if row["name"] != name or row["errors"] != observed["errors"]:
            raise ValueError(f"CPU reference fp32 diagnostic mismatch for {name}")
        result.append(observed)
    return result


def record_checkpoint(args, report):
    report["checkpoint"] = checkpoint_record(args.checkpoint, args.checkpoint_sha256)
    sidecar = args.provenance or Path(str(args.checkpoint)+".provenance.json")
    if sidecar.is_file():
        report["checkpoint"]["provenance"] = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        report["checkpoint"]["provenance_sha256"] = sha256(sidecar)
        declared = report["checkpoint"]["provenance"].get("sha256")
        if declared is not None and declared != report["checkpoint"]["sha256"]:
            raise ValueError("provenance sidecar SHA256 does not match the checkpoint")


def run(args, report, report_path):
    source = None
    if args.cpu_reference:
        source = reference_report(args.cpu_reference, args.cpu_reference_sha256, args.checkpoint_sha256)
        report["checkpoint"] = source["checkpoint"]
        report["cpu_reference"] = dict(path=str(args.cpu_reference), sha256=args.cpu_reference_sha256.lower(),
                                       status=source["status"], source_sha256=source["source"]["sha256"],
                                       environment_sha256=source["environment_sha256"])
    else:
        record_checkpoint(args, report)
    if args.cpu_control:
        hip, device_index = None, None
    elif source is not None:
        hip, device_index = preflight(args.device, needs_mace=False)
    else:
        hip, device_index = preflight(args.device)
    report.update(provenance(hip, device_index))
    write_report(report_path, report)
    from turbomace import load

    if source is None:
        import ase
        import mace
        import torch
        from turbomace.export import export_model

        # A host may have more than one distribution of a package on its
        # search path. Record which versions actually supplied the oracle.
        report["oracle_runtime"] = dict(mace=getattr(mace, "__version__", None),
                                        torch=str(torch.__version__), ase=ase.__version__)
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
        model = torch.load(args.checkpoint, map_location="cpu", weights_only=False).double().eval()
        heads = list(getattr(model, "heads", None) or ["Default"])
        if not heads or len(set(heads)) != len(heads):
            raise ValueError("checkpoint has an empty or ambiguous head list")
        supported = [int(z) for z in model.atomic_numbers]
    else:
        if "oracle_runtime" in source:
            report["oracle_runtime"] = source["oracle_runtime"]
        heads = source["coverage"]["heads"]
        supported = source["coverage"]["model_elements"]
    profile, cases, elements = structures(args.profile, supported)
    if source is not None:
        cases = reference_cases(cases, source["coverage"]["geometries"])
    report["coverage"] = dict(profile=profile, heads=heads, precisions=["fp64", "fp32"], radials=["exact", "spline"],
                              elements=elements, model_elements=supported, untested_elements=sorted(set(supported)-set(elements)),
                              geometries=[geometry_record(name, atoms) for name, atoms in cases],
                              scope="Selected checkpoint and representative geometries only; not every model or element.")
    isolated = []
    if args.isolated_elements:
        from ase import Atoms

        if not supported or len(set(supported)) != len(supported):
            raise ValueError("expected distinct model elements")
        isolated = [(z, Atoms(numbers=[z])) for z in supported]
        coverage = report["coverage"]
        coverage.update(isolated_elements=supported, isolated_only_elements=coverage["untested_elements"],
                        untested_elements=[], scope="All elements in isolation for exact radial only. "
                        "Interacting and spline cases use the selected geometries and elements.")
    if source is not None:
        # The prose in scope can change without changing a single input.
        saved_coverage = {k: v for k, v in source["coverage"].items() if k != "scope"}
        if saved_coverage != {k: v for k, v in report["coverage"].items() if k != "scope"}:
            raise ValueError("CPU reference coverage mismatch, check --profile and --isolated-elements")
    report["programs"], report["modes"] = [], []
    failures = []
    for head_index, head in enumerate(heads):
        stem = f"head-{head_index}"
        program_path = args.output / f"{stem}.tmace"
        if source is None:
            print(f"Exporting head {head!r} and evaluating the CPU float64 MACE oracle", flush=True)
            program = export_model(model, head=head)
            program.save(str(program_path))
            references = {name: oracle(model, atoms, head) for name, atoms in cases}
            isolated_ref = {z: oracle(model, atoms, head) for z, atoms in isolated}
        else:
            print(f"Verifying CPU inputs for head {head!r}", flush=True)
            saved = source["programs"][head_index]
            program, references, isolated_ref = reference_head(
                args.cpu_reference.parent, saved, program_path, report["coverage"], cases, isolated)
        report["programs"].append(dict(head=head, path=str(program_path), sha256=sha256(program_path), meta=program.meta))
        if args.diagnostics:
            report["programs"][-1]["oracle"] = {
                name: save_arrays(args.output, f"{stem}-oracle-{name}", value) for name, value in references.items()
            }
            if source is not None:
                report["programs"][-1]["mace_fp32"] = reference_float_control(
                    args.cpu_reference.parent, saved["mace_fp32"], cases, references, args.output, f"{stem}-mace-fp32")
            if args.isolated_elements:
                import numpy as np

                # One archive per head, ordered as coverage.isolated_elements.
                # Keep the oracle's single-structure dimension on each slice.
                stacked = {k: np.stack([isolated_ref[z][k] for z, _ in isolated])
                           for k in ("energy", "node_energy", "forces")}
                report["programs"][-1]["isolated_oracle"] = save_arrays(args.output, f"{stem}-isolated", stacked)
            write_report(report_path, report)
        for mode_index, (precision, radial, tol) in enumerate(settings(args.extra_spline_tol)):
            label = f"{head}/{precision}/{radial}"
            if radial == "spline":
                label += f"/{tol}"
            mode = dict(head=head, precision=precision, radial=radial, limits=LIMITS[precision, radial],
                        spline_tol=tol, required_table=args.require_table if radial == "spline" else None,
                        cases=[], status="running")
            report["modes"].append(mode)
            write_report(report_path, report)
            print(f"Checking {label}", flush=True)
            tm = None
            before = len(failures)
            try:
                tm = load(program, device=args.device, precision=precision, radial=radial, elements=elements,
                          spline_tol=tol, spline_mem_budget=args.spline_mem_budget_mib * 1024**2
                          if args.spline_mem_budget_mib else None)
                check_engine(tm, hip, precision)
                for name, atoms in cases:
                    periodic = bool(atoms.pbc.all())
                    first, repeats, released = repeated_prediction(tm, atoms, periodic, mode)
                    errors = absolute_errors(references[name], first, len(atoms), periodic, report["backend"])
                    passed = all(value <= mode["limits"][key] for key, value in errors.items())
                    passed = passed and all(all(row.values()) for row in [*repeats, released])
                    mode["cases"].append(dict(name=name, errors=errors, stress_applicable=periodic,
                                             identical_repeats=repeats, identical_after_release=released, passed=passed))
                    if args.diagnostics:
                        mode["cases"][-1]["outputs"] = save_arrays(args.output, f"{stem}-mode-{mode_index}-{name}", first)
                    if not passed:
                        failures.append(f"{label}/{name}")
                    write_report(report_path, report)
                mode["derivatives"] = derivatives(tm, dict(cases)["short_triclinic"], precision, radial)
                mode["derivatives"]["geometry"] = "short_triclinic"
                if args.diagnostics and precision == "fp32" and radial == "exact":
                    mode["fixed_graphs"] = fixed_graph_controls(
                        tm, cases, references, args.output, f"{stem}-fp32-exact", report["backend"])
                    if any(not all(row["identical_repeat"].values()) for row in mode["fixed_graphs"]):
                        failures.append(f"{label}/graph-repeat")
                if args.isolated_elements and radial == "exact":
                    mode["isolated_elements"] = isolated_elements(tm, isolated, isolated_ref, mode, report["backend"])
                    if not mode["isolated_elements"]["passed"]:
                        failures.append(f"{label}/isolated-elements")
                check_radial_path(tm, mode)
                mode["memory_report"] = tm.engine.memory_report()
                if hip is not None:
                    mode["memory_stats"] = hip.memory_stats(device_index)
                if mode["derivatives"]["passed"] is False:
                    failures.append(f"{label}/derivatives")
                mode["status"] = "passed" if len(failures) == before else "failed"
            except Exception as error:
                mode.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
                failures.append(f"{label}/exception")
            finally:
                del tm
                gc.collect()
                write_report(report_path, report)
        if args.diagnostics and source is None:
            try:
                report["programs"][-1]["mace_fp32"] = float_oracle_control(
                    model, cases, head, references, args.output, f"{stem}-mace-fp32")
            except Exception as error:
                report["programs"][-1]["diagnostic_error"] = f"{type(error).__name__}: {error}"
                failures.append(f"{head}/mace-fp32/exception")
            write_report(report_path, report)
    report["failures"] = failures
    report["status"] = "failed" if failures else "passed"
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="explicitly trusted local pickle checkpoint")
    source.add_argument("--cpu-reference", type=Path, help="reuse a direct --cpu-control --diagnostics JSON and its files")
    parser.add_argument("--cpu-reference-sha256", help="independently verified SHA256 of --cpu-reference")
    parser.add_argument("--checkpoint-sha256", required=True, help="independently verified checkpoint SHA256")
    parser.add_argument("--provenance", type=Path, help="optional download/license provenance JSON (default: checkpoint.provenance.json)")
    parser.add_argument("--output", required=True, type=Path, help="new report directory; existing reports are not overwritten")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--device", default="hip:0")
    device.add_argument("--cpu-control", action="store_true", help="write cpu-control.json for a native CPU comparison")
    parser.add_argument("--extra-spline-tol", action="append", type=float, default=[], metavar="TOL",
                        help="also evaluate a tighter fp64 spline setting, repeat for several tolerances")
    parser.add_argument("--require-table", choices=sorted({m for tables in TABLES.values() for m in tables}),
                        help="require this method on every spline operation (HIP supports only cubic)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="retain arrays, compare MACE fp32 and repeat individual, batched and shuffled fp32 exact graphs")
    parser.add_argument("--isolated-elements", action="store_true",
                        help="also require all isolated elements to pass exact fp64 and fp32 alone and as a batch")
    parser.add_argument("--profile", choices=("auto", "materials", "organic"), default="auto")
    parser.add_argument("--spline-mem-budget-mib", type=int)
    args = parser.parse_args(argv)
    if args.spline_mem_budget_mib is not None and args.spline_mem_budget_mib <= 0:
        parser.error("--spline-mem-budget-mib must be positive")
    if any(not 0 < tol < DEFAULT_TOL for tol in args.extra_spline_tol):
        parser.error(f"each --extra-spline-tol must be positive and below {DEFAULT_TOL}")
    if len(set(args.extra_spline_tol)) != len(args.extra_spline_tol):
        parser.error("duplicate --extra-spline-tol")
    if args.cpu_control:
        args.device = "cpu"
    backend = "CPU" if args.cpu_control else "HIP"
    if args.require_table is not None and args.require_table not in TABLES[backend]:
        parser.error(f"--require-table {args.require_table} is unavailable on {backend}, "
                     f"choose from {', '.join(TABLES[backend])}")
    if args.cpu_reference is not None:
        if not args.cpu_reference_sha256 or args.provenance is not None:
            parser.error("--cpu-reference requires --cpu-reference-sha256 and takes provenance from the report")
        args.cpu_reference = args.cpu_reference.resolve()
    else:
        if args.cpu_reference_sha256 is not None:
            parser.error("--cpu-reference-sha256 requires --cpu-reference")
        args.checkpoint = args.checkpoint.resolve()
    args.output = args.output.resolve()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"output already exists: {args.output}; choose a new --output directory")
    report_path = args.output / ("cpu-control.json" if args.cpu_control else "qualification.json")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    command = [sys.executable, sys.argv[0], *(sys.argv[1:] if argv is None else argv)]
    report = dict(schema_version=1, status="running", started=datetime.now(timezone.utc).isoformat(),
                  command=command, units=UNITS,
                  diagnostics=args.diagnostics, backend=backend, device=args.device,
                  purpose="cpu_control" if args.cpu_control else "hip_qualification",
                  gate_sources=["docs/accuracy.md", "tests/parity/test_parity_mace_torch.py::REAL_TOL",
                                "tests/qualification/test_q1_parity.py", "tests/qualification/test_q2_consistency.py"],
                  performance_acceptance="Not measured by this numerical qualification; separate controlled 3% gate required.")
    write_report(report_path, report)
    try:
        status = run(args, report, report_path)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        status = 1
    report["finished"] = datetime.now(timezone.utc).isoformat()
    write_report(report_path, report)
    print(f"{report['backend']} {report['status'].upper()}: {report_path}", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
