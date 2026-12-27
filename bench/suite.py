"""Isolated, reproducible CPU/CUDA/Metal/HIP benchmark runner (see bench/README.md).

The controller deliberately imports only the standard library. Each case gets a
fresh interpreter with its thread environment set before NumPy, Torch or the
extension are imported. No checkpoints are downloaded automatically.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

if __package__:
    from . import cuda_spline_policy, cuda_spline_tables, hip_idle, hip_reductions
else:  # fresh worker invoked by absolute filename
    import cuda_spline_policy
    import cuda_spline_tables
    import hip_idle
    import hip_reductions

ROOT = Path(__file__).resolve().parents[1]
# The checkout whose engine is measured: git revision and build provenance are read there. It differs from ROOT only
# when bench/cpu_gate.py runs this harness against another build (TM_BENCH_ENGINE_ROOT), so both reports share a runner.
ENGINE_ROOT = Path(os.environ.get("TM_BENCH_ENGINE_ROOT") or ROOT)
SCHEMA_VERSION = 1
DEFAULTS = {
    "device": "cpu", "threads": 1, "warmup": 3, "samples": 7, "iterations": 3,
    "radial": "spline", "precision": "fp64", "outputs": "efs", "batch": 1,
    "scope": "graph", "cache": True, "spline_tol": 1e-7,
    "neighbor_backend": "native",
    "model": {"kind": "synthetic", "variant": "residual", "seed": 0},
    "structure": {"kind": "bulk", "repeat": 1, "seed": 1},
}
VARIANTS = {
    "residual": {},
    "density": {"block": "RealAgnosticDensityResidualInteractionBlock",
                "first_block": "RealAgnosticDensityInteractionBlock"},
    "agnesi_zbl": {"distance_transform": "Agnesi", "pair_repulsion": True},
    "density_zbl": {"block": "RealAgnosticDensityResidualInteractionBlock",
                    "first_block": "RealAgnosticDensityInteractionBlock",
                    "distance_transform": "Agnesi", "pair_repulsion": True},
    "att": {"block": "RealAgnosticAttResidualInteractionBlock",
            "first_block": "RealAgnosticAttResidualInteractionBlock"},
    "scalar": {"hidden": "16x0e"},
    "wide": {"hidden": "32x0e+32x1o"},
    "very_wide": {"hidden": "128x0e+128x1o"},
    "three_layers": {"num_interactions": 3},
}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
TRACKED_ENV = THREAD_VARIABLES + ("OMP_PROC_BIND", "OMP_PLACES", "TM_JIT", "TM_GRAPH", "TM_ISA", "TM_PLAN",
                                 "TM_PROFILE", "TM_DEBUG", "CUDA_VISIBLE_DEVICES", "TM_FASTMATH",
                                 "TM_FUSE", "TM_GPU_FORCES", "TM_RECV_J", "TM_GAUDI_RCACHE", "TM_GAUDI_KCACHE",
                                 "TM_GAUDI_CARD", "HABANA_VISIBLE_MODULES", "SLURM_JOB_GPUS",
                                 "TURBOMACE_CUDA", "TURBOMACE_NATIVE", "TURBOMACE_OPENMP",
                                 "TURBOMACE_HIP", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                                 "HSA_OVERRIDE_GFX_VERSION")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def case_id(case):
    """Content-address a fully resolved case; labels remain readable."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", case.get("name", "case")).strip("-") or "case"
    return f"{slug}-{_digest(case)[:12]}"


def _merge(a, b):
    out = dict(a)
    for key, value in b.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def load_config(path, model_override=None):
    """Load, resolve defaults and reject ambiguous or invalid benchmark inputs."""
    path = Path(path).resolve()
    with path.open() as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("config schema_version must be 1")
    if not isinstance(config.get("cases"), list) or not config["cases"]:
        raise ValueError("config requires a nonempty cases list")
    if not isinstance(config.get("defaults", {}), dict):
        raise ValueError("defaults must be a JSON object")
    defaults = _merge(DEFAULTS, config.get("defaults", {}))
    cases, names = [], set()
    for raw in config["cases"]:
        if not isinstance(raw, dict):
            raise ValueError("each case must be a JSON object")
        case = _merge(defaults, raw)
        name = case.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("each case needs a unique nonempty name")
        names.add(name)
        unknown = set(case) - (set(DEFAULTS) | {"name", "tolerances", "validate"})
        if unknown:
            raise ValueError(f"{name}: unknown fields: {sorted(unknown)}")
        # Optional, absent from most cases so that existing case IDs do not change: "repeat" skips the accuracy oracle
        # (finite outputs and a bitwise repeat only), for sizes at which the oracle cannot run.
        if case.get("validate", "oracle") not in {"oracle", "repeat"}:
            raise ValueError(f"{name}: validate must be oracle or repeat")
        for key in ("threads", "samples", "iterations", "batch"):
            if type(case[key]) is not int or case[key] < 1:
                raise ValueError(f"{name}: {key} must be a positive integer")
        if type(case["warmup"]) is not int or case["warmup"] < 1:
            raise ValueError(f"{name}: warmup must be a positive integer")
        choices = {"scope": {"graph", "resident", "mps", "e2e", "ase", "torchsim", "neighbors"},
                   "radial": {"spline", "exact"}, "precision": {"fp64", "fp32"},
                   "outputs": {"e", "ef", "efs"}, "neighbor_backend": {"native", "vesin"}}
        for key, allowed in choices.items():
            if case[key] not in allowed:
                raise ValueError(f"{name}: invalid {key}: {case[key]}")
        if not isinstance(case["device"], str) or not re.fullmatch(r"cpu|metal|(?:cuda|hip|hpu)(?::[0-9]+)?", case["device"]):
            raise ValueError(f"{name}: device must be cpu, metal, cuda[:index], hip[:index] or hpu[:index]")
        if case["scope"] == "resident" and not case["device"].startswith(("hip", "cuda")):
            raise ValueError(f"{name}: resident requires HIP or CUDA")
        if type(case["cache"]) is not bool:
            raise ValueError(f"{name}: cache must be boolean")
        if not isinstance(case["spline_tol"], (int, float)) or not math.isfinite(case["spline_tol"]) or case["spline_tol"] <= 0:
            raise ValueError(f"{name}: spline_tol must be finite and positive")
        structure = case["structure"]
        if not isinstance(structure, dict):
            raise ValueError(f"{name}: structure must be a JSON object")
        alloy = structure.get("kind") == "spline_alloy"
        if not alloy and structure.get("kind") not in {"bulk", "triclinic", "molecule", "perovskite", "mgo"}:
            raise ValueError(f"{name}: unknown structure kind")
        fields = {"kind", "repeat", "seed"}
        if alloy:
            fields.add("elements")
            count = structure.get("elements")
            if type(count) is not int or count not in cuda_spline_tables.SETS:
                raise ValueError(f"{name}: spline_alloy needs 2, 8, 12 or 30 elements")
            if structure.get("repeat") != 1:
                raise ValueError(f"{name}: spline_alloy has a fixed size of 1536 atoms")
        if set(structure) - fields:
            raise ValueError(f"{name}: unknown structure fields")
        if type(structure.get("repeat")) is not int or structure["repeat"] < 1:
            raise ValueError(f"{name}: structure.repeat must be a positive integer")
        if type(structure.get("seed")) is not int or structure["seed"] < 0:
            raise ValueError(f"{name}: structure.seed must be nonnegative")
        if model_override:
            model_path = Path(model_override).resolve()
            case["model"] = {"kind": "program" if model_path.suffix == ".tmace" else "checkpoint", "path": str(model_path)}
        model = case["model"]
        if not isinstance(model, dict):
            raise ValueError(f"{name}: model must be a JSON object")
        if model.get("kind") == "synthetic":
            if model.get("variant") not in VARIANTS:
                raise ValueError(f"{name}: unknown synthetic model variant")
            if type(model.get("seed")) is not int or model["seed"] < 0:
                raise ValueError(f"{name}: model.seed must be nonnegative")
            if set(model) - {"kind", "variant", "seed"}:
                raise ValueError(f"{name}: unknown synthetic model fields")
        elif model.get("kind") in {"checkpoint", "program"}:
            if not isinstance(model.get("path"), str):
                raise ValueError(f"{name}: model.path is required")
            candidate = Path(model["path"]).expanduser()
            model = {"kind": model["kind"], "path": str((path.parent / candidate).resolve())}
            if not Path(model["path"]).is_file():
                raise ValueError(f"{name}: model does not exist: {model['path']}")
            case["model"] = model
        else:
            raise ValueError(f"{name}: model kind must be synthetic, checkpoint or program")
        if "tolerances" in case:
            if not isinstance(case["tolerances"], dict):
                raise ValueError(f"{name}: tolerances must be a JSON object")
            for key, value in case["tolerances"].items():
                if key not in {"energy_per_atom", "forces", "stress"} or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{name}: invalid tolerance {key}")
        cases.append(case)
    return {"schema_version": SCHEMA_VERSION, "name": config.get("name", path.stem), "cases": cases}


def timing_stats(samples_seconds, atoms, systems):
    """Summarize independent sample means; retain every observed sample."""
    values = [float(v) for v in samples_seconds]
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("timing samples must be nonempty, finite and positive")
    if atoms <= 0 or systems <= 0:
        raise ValueError("atom and system counts must be positive")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * 0.95
    low, high = math.floor(rank), math.ceil(rank)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
    median = statistics.median(values)
    return {"samples_seconds": values, "median_seconds": median, "min_seconds": min(values),
            "p95_seconds": p95, "mad_seconds": statistics.median(abs(v - median) for v in values),
            "atoms_per_second": atoms / median, "systems_per_second": systems / median}


def _command(args):
    try:
        result = subprocess.run(args, cwd=ENGINE_ROOT, capture_output=True, text=True, timeout=10)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _source_metadata():
    dirty = _command(["git", "status", "--porcelain", "--untracked-files=normal"])
    return {"commit": _command(["git", "rev-parse", "HEAD"]),
            "dirty": bool(dirty), "status": dirty,
            "runner_sha256": _file_hash(Path(__file__)),
            "config_environment": {k: os.environ.get(k) for k in TRACKED_ENV}}


def _build_provenance(extension_sha):
    manifest_path = ENGINE_ROOT / "build" / "provenance" / f"{extension_sha}.json"
    try:
        manifest = json.loads(manifest_path.read_text())
        settings = manifest.get("settings", {})
        if (manifest.get("schema_version") == 1 and manifest.get("extension_sha256") == extension_sha
                and isinstance(settings, dict) and {"cache", "compiler_versions", "blas_libraries"} <= settings.keys()):
            return {"status": "recorded", "settings": settings}
    except (OSError, ValueError):
        pass
    return {"status": "unrecorded"}


def _runtime_metadata(torch, core, device, hip_backend=None):
    packages = {}
    for name in ("numpy", "torch", "mace-torch", "e3nn", "ase", "vesin", "safetensors", "torch-sim-atomistic", "turbomace"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cpu_model = platform.processor()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    metadata = {"python": platform.python_version(), "platform": platform.platform(),
                "machine": platform.machine(), "cpu_model": cpu_model, "cpu_count": os.cpu_count(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                "packages": packages, "engine_threads": core.num_threads(),
                "torch_threads": torch.get_num_threads(), "cuda_build": bool(core.has_cuda),
                "metal_build": bool(getattr(core, "has_metal", False)),
                "torch_cuda": torch.version.cuda,
                "environment": {k: os.environ.get(k) for k in TRACKED_ENV}}
    if device == "cpu":
        from turbomace import _isa

        metadata["cpu_isa"] = _isa.name
        metadata["cpu_extension_sha256"] = _file_hash(_isa.cpu.__file__)
    if device.startswith("cuda"):
        metadata["cuda_static_io"] = os.environ.get("TM_STATIC_IO")
        prop = torch.cuda.get_device_properties(device)
        metadata["gpu"] = {"name": prop.name, "total_memory_bytes": prop.total_memory,
                           "compute_capability": [prop.major, prop.minor],
                           "multiprocessors": prop.multi_processor_count,
                           "driver": _command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])}
    if device.startswith("hpu"):
        from turbomace.gaudi.runtime import runtime

        rt = runtime(int(device.split(":")[1]) if ":" in device else None)
        try:
            driver = Path("/sys/module/habanalabs/version").read_text().strip()
        except OSError:
            driver = None
        metadata["gpu"] = {"name": "Gaudi2", "backend": "gaudi", "module_id": rt.module, "card_index": rt.card,
                           "driver": driver, "tpc_clang": _command(["tpc-clang", "--version"]),
                           "node": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if device == "metal":
        names = core.metal_devices()
        metadata["gpu"] = {"name": names[0] if names else None, "backend": "metal", "devices": names,
                           "unified_memory": True}
    if device.startswith("hip"):
        if hip_backend is None:
            from turbomace._hip_backend import load_backend
            hip_backend = load_backend()
        index = int(device.split(":")[1]) if ":" in device else 0
        metadata["gpu"] = {"backend": "hip", **hip_backend.device_info(index)}
        metadata["torch_hip"] = getattr(torch.version, "hip", None)
        metadata["hip_build_info"] = hip_backend.build_info()
        metadata["hip_runtime_version"] = hip_backend.runtime_version()
        metadata["hip_sender"] = {"sender": os.environ.get("TM_HIP_SENDER") or "block",
                                  "chunk_rows": int(os.environ.get("TM_BENCH_HIP_CHUNK_ROWS", "0"))}
        metadata["hip_switches"] = {key: os.environ[key] for key in (
            "TM_HIP_EXPERIMENTAL_GRAPH", "TM_HIP_TORCHSIM", "TM_HIP_POLAR", "TM_HIP_SIMULATION", "TM_HIP_MD_GRAPH",
            "TM_HIP_MD_FUSED", "TM_HIP_LINEAR_ROWS", "TM_BENCH_HIP_LINEAR", "TM_HIP_RTC_ADD", "TM_HIP_RTC_CACHE",
            "TM_REX_CHUNK", "TM_REX_DIRECT", "TM_REX_VIEW",
            "TM_HIP_RTC_SYMCON", "TM_HIP_SYMCON_NODES", "TM_SYMCON_DFS", "TM_BENCH_HIP_SYMCON",
            "TM_SYMCON_JIT_MAX", "TM_SYMCON_JIT_PART", "TM_BENCH_HIP_CONV",
            "TM_HIP_RTC_CONV_FWD", "TM_HIP_RTC_CONV_RECV", "TM_HIP_CONV_GHBUF",
            "TM_HIP_CONV_OUTPUTS", "TM_HIP_CONV_TERMS", "TM_HIP_CONV_GHBUF_BYTES",
            "TM_HIP_CONV_LOC", "TM_HIP_CONV_LOC_BYTES", "TM_HIP_CONV_REVERSE",
            "TM_HIP_RTC_LIBRARY", "TM_BENCH_HIP_REPLAY", "TM_HIP_DEVICE_GRAPH_EDGES",
            "TM_HIP_DEVICE_GRAPH_CHECK", "TM_GRAPH_SCRATCH", "TM_SORTED_OFFSETS",
            hip_idle.MARKER, *hip_reductions.TRACKED) if key in os.environ}
        metadata["hip_extension_sha256"] = _file_hash(hip_backend.__file__)
        metadata["hip_build_provenance"] = _build_provenance(metadata["hip_extension_sha256"])
    extension_sha = _file_hash(core.__file__)
    metadata["extension_sha256"] = extension_sha
    metadata["build_provenance"] = _build_provenance(extension_sha)
    return metadata


def _array_hash(arrays):
    h = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(json.dumps(value.shape).encode())
        h.update(value.tobytes(order="C"))
    return h.hexdigest()


def _program_hash(program):
    return _digest({"meta": program.meta, "ops": [op.to_json() for op in program.ops],
                    "arrays": _array_hash(program.tensors)})


def _model(case):
    """Construct fixtures using the public mace-torch model API only."""
    import torch
    from turbomace.export.mace_export import export_model
    from turbomace.program import Program

    spec = case["model"]
    if spec["kind"] == "program":
        program = Program.load(spec["path"])
        return program, None, {"file_sha256": _file_hash(spec["path"])}
    if spec["kind"] == "checkpoint":
        # A checkpoint is executable pickle: this option is for trusted local files.
        model = torch.load(spec["path"], map_location="cpu", weights_only=False)
        model = model.double().eval()
        source = {"file_sha256": _file_hash(spec["path"])}
    else:
        from turbomace._testing import make_model

        model = make_model(**VARIANTS[spec["variant"]], seed=spec["seed"])
        source = {"synthetic_factory_version": 1, "spec": spec}
    return export_model(model), model, source


def perovskite(repeat, seed=0, rattle=0.02):
    """Cubic SrTiO3 (a = 3.905 A) repeated ``repeat`` (n or (nx, ny, nz)) times, rattled by ``rattle`` A with ``seed``.

    The one perovskite builder of the bench tools (bench.structures, the perovskite structure of the suite, the
    capacity probe). It lives here because the suite's worker runs this file as a script.
    """
    import numpy as np
    from ase import Atoms

    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * 3.905, pbc=True)
    at = unit * ((repeat,) * 3 if np.ndim(repeat) == 0 else tuple(repeat))
    at.rattle(rattle, seed=seed)
    return at


def _structures(case, atomic_numbers):
    import numpy as np
    from ase import Atoms

    spec = case["structure"]
    if spec["kind"] == "bulk":
        from turbomace._testing import bulk_structures

        return bulk_structures(8 * spec["repeat"] ** 3, case["batch"], atomic_numbers, seed=spec["seed"])
    if spec["kind"] == "spline_alloy":
        numbers = cuda_spline_tables.SETS[spec["elements"]]
        if not set(numbers) <= set(atomic_numbers):
            raise UnsupportedCase("spline_alloy needs a model covering the entire element set (pass --model)")
        return [cuda_spline_tables.cell(numbers, seed=spec["seed"] + system) for system in range(case["batch"])]
    if spec["kind"] == "mgo":
        from ase.build import bulk

        if not {8, 12} <= set(atomic_numbers):
            raise UnsupportedCase("the MgO structure needs a model with Mg and O (pass --model)")
        cell = bulk("MgO", "rocksalt", a=4.21, cubic=True)
        frames = [cell.repeat(spec["repeat"]) for _ in range(case["batch"])]
        for system, atoms in enumerate(frames):
            atoms.rattle(0.01, seed=spec["seed"] + system)
        return frames
    if spec["kind"] == "perovskite":
        # The workload of the CPU roadmap's baseline table: cubic SrTiO3 (a = 3.905 A) repeat^3 cells, 5 repeat^3 atoms,
        # rattled by 0.02 A. It needs a checkpoint that covers Sr, Ti and O (use --model); synthetic models do not.
        if not {38, 22, 8} <= set(int(z) for z in atomic_numbers):
            raise UnsupportedCase("the perovskite structure needs a model with Sr, Ti and O (pass --model)")
        return [perovskite(spec["repeat"], seed=spec["seed"] + system) for system in range(case["batch"])]
    atoms = []
    for system in range(case["batch"]):
        seed = spec["seed"] + system
        rng = np.random.default_rng(seed)
        if spec["kind"] == "triclinic":
            at = Atoms("CC", positions=[[0, 0, 0], [1.1, 0.3, 0.2]],
                       cell=[[2.6, 0.1, 0.0], [0.3, 2.4, 0.1], [0.0, 0.2, 2.7]], pbc=True)
            at = at.repeat((spec["repeat"],) * 3)
            at.rattle(0.02, seed=seed)
        else:
            at = Atoms("CCCC", positions=[[0, 0, 0], [1.0, 0.1, 0], [-0.3, 1, 0.1], [20, 0, 0]],
                       cell=np.eye(3) * 40, pbc=False)
            at = at.repeat((spec["repeat"], 1, 1))
            at.rattle(0.01, seed=seed)
        # Trained checkpoints often support many elements. Use at most three,
        # preferring the synthetic H/C/O set when it is supported.
        elements = [z for z in (1, 6, 8) if z in atomic_numbers]
        elements = elements or list(atomic_numbers[:3])
        at.set_atomic_numbers(rng.choice(elements, size=len(at)))
        atoms.append(at)
    return atoms


def _check_result(name, array, shape):
    import numpy as np

    if array is None:
        raise ValueError(f"missing {name}, expected shape {shape}")
    value = np.asarray(array)
    if value.shape != shape or value.dtype.kind != "f":
        raise ValueError(f"{name} needs a floating-point array of shape {shape}, got "
                         f"{value.shape} with dtype {value.dtype}")


def _check_outputs(result, atoms, outputs, source):
    """Check every requested row before broadcasting, selecting periodic rows or comparing repeats."""
    _check_result(f"{source} energy", result.get("energy"), (len(atoms),))
    if outputs != "e":
        _check_result(f"{source} forces", result.get("forces"), (sum(map(len, atoms)), 3))
    if outputs == "efs":
        _check_result(f"{source} stress", result.get("stress"), (len(atoms), 3, 3))


def _result_arrays(result, cells, pbcs):
    import numpy as np

    # Snapshot host outputs too. An engine may reuse them on the next call.
    out = {}
    for key, value in result.items():
        if hasattr(value, "detach"):
            out[key] = value.detach().to("cpu", copy=True).numpy()
        else:
            out[key] = np.array(value, copy=True)
    if "dE_dstrain" in out:
        # Retain raw derivatives for repeat checks, including nonperiodic systems.
        virial = out["dE_dstrain"]
        _check_result("dE_dstrain", virial, (len(cells), 3, 3))
        stress = np.zeros_like(virial)
        for i, (cell, pbc) in enumerate(zip(cells, pbcs)):
            volume = abs(np.linalg.det(cell))
            if np.all(pbc) and volume > 1e-10:
                stress[i] = virial[i] / volume
        out["stress"] = stress
    return out


def _accuracy_limits(case):
    if case["precision"] == "fp32":
        tolerances = {"energy_per_atom": 2e-5, "forces": 2e-4, "stress": 2e-5}
    elif case["radial"] == "exact":
        tolerances = {"energy_per_atom": 1e-10, "forces": 1e-9, "stress": 1e-10}
    else:
        tolerances = {"energy_per_atom": 1e-6, "forces": 1e-5, "stress": 1e-6}
    tolerances.update(case.get("tolerances", {}))
    return tolerances


def _accuracy(actual, expected, atoms, case, oracle):
    import numpy as np

    _check_outputs(actual, atoms, case["outputs"], "actual")
    _check_outputs(expected, atoms, case["outputs"], "expected")
    tolerances = _accuracy_limits(case)
    counts = np.asarray([len(at) for at in atoms])
    errors = {"energy_per_atom": float(np.max(np.abs(actual["energy"] - expected["energy"]) / counts))}
    if case["outputs"] != "e":
        errors["forces"] = float(np.max(np.abs(actual["forces"] - expected["forces"])))
    if case["outputs"] == "efs":
        periodic = [i for i, at in enumerate(atoms) if at.pbc.all()]
        errors["stress"] = float(np.max(np.abs(actual["stress"][periodic] - expected["stress"][periodic]))) if periodic else 0.0
    passed = all(math.isfinite(value) and value <= tolerances[key] for key, value in errors.items())
    errors = {key: value if math.isfinite(value) else None for key, value in errors.items()}
    return {"passed": passed, "oracle": oracle, "max_absolute_error": errors,
            "absolute_tolerances": tolerances,
            "units": {"energy_per_atom": "eV/atom", "forces": "eV/angstrom", "stress": "eV/angstrom^3"}}


def _bitwise_equal(actual, repeated):
    """Compare all returned fields, including dtype and signed zeros."""
    import numpy as np

    if "energy" not in actual or actual.keys() != repeated.keys():
        return False
    for key, a in actual.items():
        b = repeated[key]
        if a.dtype != b.dtype or a.shape != b.shape:
            return False
        if not np.array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)):
            return False
    return True


def _repeat_validation(actual, repeated):
    """Large cases and later CPU rounds use repeatability as their only check."""
    import numpy as np

    equal = _bitwise_equal(actual, repeated)
    finite = all(bool(np.isfinite(value).all()) for value in actual.values())
    return {"passed": finite and equal, "repeat_bitwise_equal": equal,
            "oracle": "none (validate=repeat): finite outputs and a bitwise repeat only"}


def _validated(row):
    accuracy = row.get("accuracy")
    if not isinstance(accuracy, dict) or accuracy.get("passed") is not True:
        return False
    case = row.get("case", {})
    if case.get("validate") == "repeat" and case.get("scope") != "neighbors":
        return accuracy.get("repeat_bitwise_equal") is True
    return True


class UnsupportedCase(Exception):
    """Requested backend or optional integration is unavailable."""


def _peak_rss_bytes():
    """This process's peak resident set size in bytes (``ru_maxrss`` is in KiB on Linux, bytes on macOS), or None
    without the ``resource`` module. The one RSS rule of the bench tools: callers convert to their own units."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except ImportError:
        return None


@lru_cache(maxsize=1)
def _mac_footprint_reader():
    """Resolve the macOS ABI once so interval sampling doesn't construct a ctypes class per tick."""
    import ctypes

    fields = ["user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
              "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time",
              "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins",
              "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten", "cpu_time_qos_default",
              "cpu_time_qos_maintenance", "cpu_time_qos_background", "cpu_time_qos_utility", "cpu_time_qos_legacy",
              "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive", "billed_system_time",
              "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint"]

    class RusageInfoV4(ctypes.Structure):  # <sys/resource.h> rusage_info_v4, padded for the fields after ours
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in fields] + [
            ("tail", ctypes.c_uint64 * 64)]

    try:
        read = ctypes.CDLL("/usr/lib/libSystem.B.dylib").proc_pid_rusage
    except OSError:
        return None

    def footprint(peak):
        info = RusageInfoV4()
        if read(os.getpid(), 4, ctypes.byref(info)) != 0:
            return None
        return int(info.lifetime_max_phys_footprint if peak else info.phys_footprint)

    return footprint


def _footprint_bytes(*, peak=False):
    """Current or lifetime peak macOS physical footprint, including Metal buffers missed by ru_maxrss."""
    read = _mac_footprint_reader() if sys.platform == "darwin" else None
    return read(peak) if read else None


def _peak_footprint_bytes():
    return _footprint_bytes(peak=True)


FOREIGN_CORES_LIMIT = 0.5  # CPU time of other processes (in cores) above which the host is busy


def _cpu_busy_seconds():
    """Busy CPU time of the whole node since boot, from /proc/stat (None where it does not exist)."""
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu "):
                fields = [float(v) for v in line.split()[1:]]
                # user nice system idle iowait irq softirq steal: everything but idle and iowait is busy
                if len(fields) >= 8:
                    return (sum(fields[:3]) + sum(fields[5:8])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _environment_warnings(threads, affinity_cpus, node_cpus, environment, foreign_cores):
    """Reasons a CPU timing is not controlled: pinning unset, oversubscription, other work on the node."""
    warnings = []
    if threads > 1:
        if (environment.get("OMP_PROC_BIND") or "false").lower() == "false":
            warnings.append("OMP_PROC_BIND is unset or false: threads may migrate between cores")
        if not environment.get("OMP_PLACES"):
            warnings.append("OMP_PLACES is unset")
    if affinity_cpus is not None and threads > affinity_cpus:
        warnings.append(f"{threads} threads on {affinity_cpus} allowed CPUs: oversubscribed")
    if affinity_cpus is not None and node_cpus and affinity_cpus >= node_cpus and threads * 2 <= node_cpus:
        warnings.append("not restricted to part of the node: pin one socket (numactl --cpunodebind=0 --membind=0)")
    for when, cores in foreign_cores.items():
        if cores is not None and cores > FOREIGN_CORES_LIMIT:
            warnings.append(f"node busy {when}: other processes used {cores:.1f} cores")
    return warnings


def _allowed_cpus():
    """CPUs this process may use: the union over its threads. The calling thread alone is wrong once OpenMP has bound
    it to its first place (OMP_PROC_BIND, OMP_PLACES), when it reports a single core."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = set(os.sched_getaffinity(0))
    try:
        for tid in os.listdir("/proc/self/task"):
            allowed |= set(os.sched_getaffinity(int(tid)))
    except (OSError, ValueError):
        pass
    return len(allowed)


class _EnvironmentWatch:
    """Check host pinning and other CPU activity for Linux CPU, CUDA and HIP runs.

    These observations cannot determine whether another process is using the GPU.

    The node's busy CPU time (/proc/stat) minus this process's own CPU time, over a 0.5 s window before the timed
    calls and over the timed calls themselves, gives the cores used by other processes. The 1-minute load average is
    recorded too but does not decide: it still holds the previous case's threads when a gate runs cases back to back.
    """

    def __init__(self, case):
        self.case = case
        device = case["device"]
        self.active = sys.platform.startswith("linux") and (device == "cpu" or device.startswith(("hip", "cuda")))
        if not self.active:
            return
        self.foreign = {"before the timed calls": self._window(0.5)}
        self._start = self._snapshot()

    @staticmethod
    def _snapshot():
        return time.perf_counter(), _cpu_busy_seconds(), time.process_time()

    def _window(self, seconds):
        start = self._snapshot()
        time.sleep(seconds)
        return self._foreign(start, self._snapshot())

    @staticmethod
    def _foreign(start, end):
        wall = end[0] - start[0]
        if start[1] is None or end[1] is None or wall <= 0:
            return None
        return max(0.0, ((end[1] - start[1]) - (end[2] - start[2])) / wall)

    def finish(self):
        if not self.active:
            return None
        self.foreign["during the timed calls"] = self._foreign(self._start, self._snapshot())
        affinity = _allowed_cpus()
        environment = {k: os.environ.get(k) for k in ("OMP_PROC_BIND", "OMP_PLACES")}
        warnings = _environment_warnings(self.case["threads"], affinity, os.cpu_count(), environment, self.foreign)
        try:
            load = list(os.getloadavg())
        except (OSError, AttributeError):
            load = None
        checked = affinity is not None and all(cores is not None for cores in self.foreign.values())
        return {"checked": checked, "controlled": checked and not warnings, "warnings": warnings,
                "scope": "host CPU affinity and node CPU load",
                "threads": self.case["threads"],
                "affinity_cpus": affinity, "node_cpus": os.cpu_count(), "load_average": load,
                "foreign_cores": {k: None if v is None else round(v, 3) for k, v in self.foreign.items()},
                **environment, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}


def profile_table(record, wall_ns, calls):
    """Per-call means of an engine time record (``Engine.profile()``) over ``calls`` profiled run() calls.

    ``coverage`` is the recorded stages and ops over the wall time of run() measured here; the rest of a call is
    Python, binding and output allocation outside the engine (``outside_engine_ms``).
    """
    per = 1.0 / calls
    stages = {name: ms * per for name, ms in record["stages"].items()}
    ops = [{"index": op["index"], "name": op["name"], "forward_ms": op["forward_ms"] * per,
            "backward_ms": op["backward_ms"] * per} for op in record["ops"]]
    parts = [{"op": p["op"], "part": p["part"], "ms": p["ms"] * per} for p in record["parts"]]
    fwd, bwd = sum(op["forward_ms"] for op in ops), sum(op["backward_ms"] for op in ops)
    recorded = sum(stages.values()) + fwd + bwd
    wall = sum(wall_ns) * 1e-6 * per
    engine = record["total_ms"] * per
    return {"calls": calls, "engine_calls": record["calls"], "wall_ms": wall, "engine_ms": engine,
            "recorded_ms": recorded, "coverage": recorded / wall if wall > 0 else None,
            "outside_engine_ms": wall - engine, "op_forward_ms": fwd, "op_backward_ms": bwd,
            "stages_ms": stages, "ops": ops, "parts": parts}


def _profile_pass(model, run, sync, calls):
    """Extra calls with the CPU engine's time record on, after the timed samples (which stay unprofiled)."""
    engine = getattr(model, "engine", None)
    if calls <= 0 or not hasattr(engine, "set_profiling"):
        return None
    engine.reset_profile()
    engine.set_profiling(True)
    wall_ns = []
    try:
        for _ in range(calls):
            sync()
            start = time.perf_counter_ns()
            run()
            sync()
            wall_ns.append(time.perf_counter_ns() - start)
        record = engine.profile()
    finally:
        engine.set_profiling(False)
        engine.reset_profile()
    return profile_table(record, wall_ns, calls) if record["calls"] else None


def _resident_call(torch, model, graph, device, force, stress):
    """Prepare equal device-resident inputs and reusable output buffers on ROCm and CUDA."""
    import numpy as np

    tensors = [torch.as_tensor(np.ascontiguousarray(value), device=device, dtype=dtype)
               for value, dtype in ((graph.positions, torch.float64), (graph.species, torch.int32),
                                    (graph.system, torch.int32), (graph.sender, torch.int32),
                                    (graph.receiver, torch.int32), (graph.shifts, torch.float64))]
    systems = graph.n_systems
    outputs = (torch.empty((systems,), device=device, dtype=torch.float64),
               torch.empty((len(graph.positions), 3), device=device, dtype=torch.float64) if force else None,
               torch.empty((systems, 3, 3), device=device, dtype=torch.float64) if stress else None)

    def run():
        return model.compute_torch(*tensors, systems, version=graph.version, forces=force, virial=stress,
                                   out=outputs, check_geometry=False)

    return run


HIP_REVERSE_MODES = ("separate", "reverse")
HIP_CONV_MODES = ("generic", "forward", "receiver", "both", "unsplit", "buffered", "locations", *HIP_REVERSE_MODES)


def _conv_switches(mode, precision):
    if mode not in HIP_CONV_MODES or precision not in ("fp32", "fp64"):
        raise ValueError("unknown HIP convolution schedule")
    terms = "2048" if mode == "unsplit" else "128" if precision == "fp32" else "56"
    return {
        "TM_BENCH_HIP_CONV": mode,
        "TM_HIP_CONV_REVERSE": "1" if mode == "reverse" else "0",
        "TM_HIP_RTC_CONV_FWD": "0" if mode in ("generic", "receiver") else "1",
        "TM_HIP_RTC_CONV_RECV": "0" if mode in ("generic", "forward") else "1",
        "TM_HIP_CONV_GHBUF": "1" if mode == "buffered" else "0",
        "TM_HIP_CONV_LOC": "1" if mode == "locations" else "0",
        "TM_HIP_CONV_OUTPUTS": "64" if mode == "unsplit" else "16",
        "TM_HIP_CONV_TERMS": "32" if mode in HIP_REVERSE_MODES else terms,
    }


def _conv_delta(mode, before, after, calls, precision):
    """Verify actual launches in the timed window, including the sender used after each receiver."""
    switches = _conv_switches(mode, precision)
    ops = after.get("hip_conv_ops")
    if type(ops) is not int or ops < 1 or type(calls) is not int or calls < 1:
        raise ValueError("missing HIP convolution calls")
    keys = ("hip_conv_fwd_generic", "hip_conv_recv_generic", "rtc_conv_fwd_launches",
            "rtc_conv_recv_launches", "rtc_conv_buffer_launches", "hip_gh_gathers", "hip_gh_refusals",
            "hip_loc_fills", "hip_loc_hits", "hip_loc_refusals", "rtc_conv_reverse_launches",
            "hip_reverse_checks", "hip_reverse_sorts", "hip_reverse_rejected", "hip_reverse_passes")
    delta = {}
    for key in keys:
        a, b = before.get(key), after.get(key)
        if type(a) is not int or type(b) is not int or not 0 <= a <= b:
            raise ValueError(f"invalid HIP convolution counter {key}")
        delta[key] = b - a
    parts = {}
    for stage, switch in (("fwd", "TM_HIP_RTC_CONV_FWD"), ("recv", "TM_HIP_RTC_CONV_RECV"),
                          ("buffer", "TM_HIP_CONV_GHBUF"), ("reverse", "TM_HIP_CONV_REVERSE")):
        active = switches[switch] == "1"
        count = after.get(f"hip_conv_{stage}_parts")
        launched = delta[f"rtc_conv_{stage}_launches"]
        required = ops if stage in ("fwd", "recv") else 1
        if (after.get(f"rtc_conv_{stage}_fallbacks") != 0 or type(count) is not int
                or (active and count < required) or (not active and count)
                or (mode == "unsplit" and active and count != ops)):
            raise ValueError(f"unavailable HIP convolution parts for {stage}")
        parts[stage] = count
        if stage in ("fwd", "recv"):
            generic = delta[f"hip_conv_{stage}_generic"]
            if (active and generic) or (not active and generic < calls * ops):
                raise ValueError(f"unexpected generic HIP convolution count for {stage}")
        if stage == "recv" and mode == "buffered":
            # Layers whose input requires no derivative keep their ordinary receiver.
            launched += delta["rtc_conv_buffer_launches"]
        if stage == "recv" and mode == "reverse":
            # Both schedules use the same 32-term parts. Count each exactly once.
            launched += delta["rtc_conv_reverse_launches"]
        if launched < calls * count or (launched > calls * count and (not active or mode in HIP_REVERSE_MODES)):
            raise ValueError(f"unexpected generated HIP convolution count for {stage}")
    edge_bytes = after.get("conv_gh_edge")
    gathers = delta["hip_gh_gathers"]
    if (type(edge_bytes) is not int or delta["hip_gh_refusals"]
            or (mode == "buffered" and (gathers < calls or edge_bytes <= 0))
            or (mode != "buffered" and (gathers or edge_bytes))):
        raise ValueError("unexpected HIP convolution gradient buffering")
    locations = mode == "locations"
    held, budget, edges = (after.get(k) for k in ("conv_spline_loc", "hip_loc_budget", "n_edges"))
    if (any(type(v) is not int for v in (held, budget, edges)) or delta["hip_loc_refusals"]
            or delta["hip_loc_fills"] != (calls if locations else 0)
            or delta["hip_loc_hits"] != ((2 * ops - 1) * calls if locations else 0)
            or (locations and (not 0 < held <= budget or held != edges * (12 if precision == "fp32" else 20)))
            or (not locations and (held or budget != -1))):
        raise ValueError("unexpected HIP convolution spline locations")
    reverse = mode == "reverse"
    host_bytes = after.get("hip_reverse_host_bytes")
    reverse_ops = after.get("hip_reverse_ops")
    if (type(host_bytes) is not int or type(reverse_ops) is not int
            or delta["hip_reverse_checks"] != (calls if reverse else 0)
            or delta["hip_reverse_sorts"] or delta["hip_reverse_rejected"]
            or delta["hip_reverse_passes"] != calls * reverse_ops
            or (reverse and not (0 < reverse_ops <= min(ops, parts["reverse"])
                                  and 0 < edges * 8 <= host_bytes <= 8 << 20))
            or (not reverse and (host_bytes or reverse_ops))):
        raise ValueError("unexpected HIP reverse edge validation or dispatch")
    return {"mode": mode, "calls": calls, "ops": ops, "counts": delta, "parts": parts,
            "edge_bytes": edge_bytes, "location_bytes": held, "reverse_host_bytes": host_bytes,
            "reverse_ops": reverse_ops, "before": {key: before[key] for key in keys}}


def _valid_hip_conv(row):
    try:
        case = row["case"]
        switches = row["provenance"]["runtime"]["hip_switches"]
        mode = switches["TM_BENCH_HIP_CONV"]
        memory = row["memory"]
        saved = memory["hip_timed_conv"]
        binary = row["provenance"]["runtime"]["hip_extension_sha256"]
        return (isinstance(binary, str) and bool(binary) and case["device"].startswith("hip")
                and row["accuracy"]["repeat_bitwise_equal"] is True
                and switches["TM_HIP_EXPERIMENTAL_GRAPH"] == "0"
                and all(switches[k] == v for k, v in _conv_switches(mode, case["precision"]).items())
                and (mode != "locations" or case["radial"] == "spline")
                and (mode not in HIP_REVERSE_MODES or (case["scope"] == "graph" and case["radial"] == "spline"
                                                        and case["cache"] is True))
                and saved == _conv_delta(mode, saved["before"], memory["hip_engine_memory_report"],
                                         case["samples"] * case["iterations"], case["precision"]))
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


HIP_SYMCON = {
    name: {"TM_BENCH_HIP_SYMCON": name, "TM_SYMCON_DFS": "0" if name == "block" else "1",
           "TM_HIP_RTC_SYMCON": "1" if name in ("rtc", "pair") else "0",
           "TM_HIP_SYMCON_NODES": "2" if name == "pair" else "1"}
    for name in ("block", "walk", "rtc", "pair")
}


def _symcon_delta(mode, before, after, calls):
    """Exclude earlier calls. A single fallback or an inactive switch invalidates the run."""
    counters = {"block": "hip_symcon_block", "walk": "hip_symcon_walk", "rtc": "rtc_symcon_launches"}
    expected = "rtc" if mode == "pair" else mode
    nodes = {"pair": 2, "rtc": 1}.get(mode, 0)
    if (mode not in HIP_SYMCON or calls < 1 or after.get("rtc_symcon_nodes") != nodes
            or after.get("rtc_symcon_fallbacks") != 0):
        raise ValueError("HIP symmetric contraction schedule unavailable or fell back")
    delta = {}
    for name, key in counters.items():
        a, b = before.get(key), after.get(key)
        if (type(a) is not int or type(b) is not int or a < 0
                or (b - a < calls if name == expected else b != a)):
            raise ValueError(f"unexpected HIP symmetric contraction count for {name}")
        delta[name] = b - a
    return {"mode": mode, "calls": calls, "counts": delta,
            "before": {key: before[key] for key in counters.values()}}


def _valid_hip_symcon(row):
    try:
        case = row["case"]
        switches = row["provenance"]["runtime"]["hip_switches"]
        mode = switches["TM_BENCH_HIP_SYMCON"]
        memory = row["memory"]
        saved = memory["hip_timed_symcon"]
        return (case["device"].startswith("hip") and row["accuracy"]["repeat_bitwise_equal"] is True
                and switches["TM_HIP_EXPERIMENTAL_GRAPH"] == "0"
                and all(switches[k] == v for k, v in HIP_SYMCON[mode].items())
                and saved == _symcon_delta(mode, saved["before"], memory["hip_engine_memory_report"],
                                           case["samples"] * case["iterations"]))
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def _linear_delta(rows, before, after, calls, backward):
    """Check the engine actually used the selected linear path inside the measured window."""
    if (type(rows) is not int or not 0 <= rows <= 256 or calls <= 0
            or after.get("hip_linear_requested") != rows or after.get("hip_linear_rows") != rows):
        raise ValueError("HIP linear policy unavailable or different from the requested row limit")
    delta = {}
    keys = ("hip_linear_forward", "hip_linear_backward", "hip_linear_products", "hip_linear_fallbacks")
    for key in keys:
        a, b = before.get(key), after.get(key)
        if type(a) is not int or type(b) is not int or a < 0 or b < a:
            raise ValueError(f"invalid HIP linear counter {key}")
        delta[key] = b - a
    fwd, bwd, products, _ = delta.values()
    if (rows and (fwd < calls or (backward and bwd < calls) or products < fwd + bwd)
            or not rows and any(delta.values())):
        raise ValueError("HIP linear dispatch does not cover the timed calls")
    return {"rows": rows, "calls": calls, "counts": delta, "before": {k: before[k] for k in keys}}


def _valid_hip_linear(row, baseline):
    try:
        case = row["case"]
        switches = row["provenance"]["runtime"]["hip_switches"]
        rows = int(switches["TM_HIP_LINEAR_ROWS"])
        memory = row["memory"]
        saved = memory["hip_timed_linear"]
        return (case["device"].startswith("hip") and row["accuracy"]["repeat_bitwise_equal"] is True
                and switches["TM_HIP_EXPERIMENTAL_GRAPH"] == "0" and switches["TM_BENCH_HIP_LINEAR"] == "1"
                and (rows == 0) == baseline and str(rows) == switches["TM_HIP_LINEAR_ROWS"]
                and saved == _linear_delta(rows, saved["before"], memory["hip_engine_memory_report"],
                                           case["samples"] * case["iterations"], case["outputs"] != "e"))
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def _hip_radial_layout(report):
    """Identify the profiled graph and interpolation path, without using its allocations for peaks."""
    return {k: v for k, v in report.items()
            if k.startswith("radial ") or k in ("n_nodes", "n_edges", "tile_rows_active")}


def _hip_linear_shapes(before, after):
    """Decode the event worker's row-major GEMM and bias calls, excluding its warmup."""
    prefix = "hip_linear_shape/"
    if "hip_linear_dropped" not in after:  # benchmark older extensions as well
        return None
    if after["hip_linear_dropped"] != before.get("hip_linear_dropped", 0):
        raise ValueError("too many distinct HIP linear shapes for a complete event profile")
    shapes = []
    for key in sorted(before.keys() | after.keys()):
        if not key.startswith(prefix):
            continue
        count = after.get(key, 0) - before.get(key, 0)
        if count < 0:
            raise ValueError("HIP linear profile counters reset during measurement")
        if not count:
            continue
        op, element, ta, tb, m, n, k, lda, ldb, ldc, add = map(int, key[len(prefix):].split("/"))
        row = dict(kind="bias" if op else "gemm", element=bool(element), calls=count, m=m, n=n, ldc=ldc)
        if not op:
            row.update(k=k, lda=lda, ldb=ldb, transpose_a=bool(ta), transpose_b=bool(tb), accumulate=bool(add))
        shapes.append(row)
    return shapes


def _worker(case, *, hip_events=0):
    import numpy as np
    import torch
    import turbomace
    import turbomace._core as core
    from turbomace.neighbors import build_graph

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(case["threads"])
    torch.set_num_interop_threads(1)
    device = case["device"]
    cuda = device.startswith("cuda")
    metal = device == "metal"
    hpu = device.startswith("hpu")
    if hpu:
        from turbomace.gaudi import runtime as gaudi_rt

        if not os.path.exists(os.path.join(gaudi_rt.lib_dir(), "libtm_gaudi_rt.so")):
            raise UnsupportedCase("the Gaudi runtime is not built (bench/gaudi/build.sh)")
        if not (os.environ.get("SLURM_JOB_GPUS") or os.environ.get("HABANA_VISIBLE_MODULES")):
            raise UnsupportedCase("no Gaudi card assigned")
        if case["precision"] != "fp32" or case["radial"] != "spline":
            raise UnsupportedCase("the Gaudi backend computes fp32 with spline radials")
        if case["scope"] in ("neighbors", "mps", "torchsim"):
            raise UnsupportedCase(f"scope {case['scope']} is not supported on hpu")
    hip = device.startswith("hip")
    resident = case["scope"] == "resident"
    hip_torch = hip and case["scope"] in ("resident", "torchsim")
    if resident and not (hip or cuda):
        raise UnsupportedCase("resident requires HIP or CUDA")
    conv = os.environ.get("TM_BENCH_HIP_CONV")
    if conv is not None and (not hip or os.environ.get("TM_HIP_EXPERIMENTAL_GRAPH") != "0"
                             or any(os.environ.get(k) != v for k, v in _conv_switches(conv, case["precision"]).items())):
        raise ValueError("invalid HIP convolution benchmark switches")
    linear = None
    if "TM_BENCH_HIP_LINEAR" in os.environ:
        linear = int(os.environ.get("TM_HIP_LINEAR_ROWS", "-1"))
        if (not hip or os.environ.get("TM_HIP_EXPERIMENTAL_GRAPH") != "0" or not 0 <= linear <= 256
                or os.environ["TM_BENCH_HIP_LINEAR"] != "1"):
            raise ValueError("invalid HIP linear benchmark switches")
    symcon = os.environ.get("TM_BENCH_HIP_SYMCON")
    if symcon is not None and (not hip or symcon not in HIP_SYMCON or os.environ.get("TM_HIP_EXPERIMENTAL_GRAPH") != "0"
                               or any(os.environ.get(k) != v for k, v in HIP_SYMCON[symcon].items())):
        raise ValueError("invalid HIP symmetric contraction benchmark switches")
    replay = os.environ.get("TM_BENCH_HIP_REPLAY")
    if replay is not None and (replay not in ("staged", "direct") or not hip or not resident
                               or not case["cache"] or hip_events or os.environ.get("TM_GRAPH") == "0"
                               or os.environ.get("TM_HIP_EXPERIMENTAL_GRAPH") != "1"):
        raise ValueError("HIP replay requires cached resident input and enabled experimental graphs without profiling")
    reductions = hip_reductions.check(case, os.environ) if hip_reductions.MARKER in os.environ else None
    hip_backend = None
    hip_index = int(device.split(":")[1]) if hip and ":" in device else 0
    if hip:
        if case["scope"] not in {"graph", "resident", "e2e", "ase", "torchsim"}:
            raise UnsupportedCase("HIP benchmarks support graph, resident, torchsim, e2e and ASE scopes only")
        if hip_torch and (not getattr(torch.version, "hip", None) or not torch.cuda.is_available()):
            raise UnsupportedCase("HIP tensor benchmarks require ROCm PyTorch and a usable GPU")
        if case["scope"] == "torchsim" and os.environ.get("TM_HIP_TORCHSIM") != "1":
            raise UnsupportedCase("HIP torchsim benchmarks require TM_HIP_TORCHSIM=1")
        from turbomace._hip_backend import load_backend
        try:
            hip_backend = load_backend()
        except NotImplementedError as exc:
            raise UnsupportedCase(str(exc)) from exc
        except RuntimeError as exc:
            if isinstance(exc.__cause__, ModuleNotFoundError) and exc.__cause__.name == "turbomace._hip":
                raise UnsupportedCase(str(exc)) from exc
            raise
        if hip_backend.device_count() <= hip_index:
            raise UnsupportedCase(f"HIP device {hip_index} is unavailable")
    if cuda and (not core.has_cuda or getattr(torch.version, "hip", None) or not torch.cuda.is_available()):
        raise UnsupportedCase("CUDA build and usable CUDA device are required")
    if metal and (not getattr(core, "has_metal", False) or not core.metal_devices()):
        raise UnsupportedCase("Metal build and a Metal device are required")
    if metal and case["radial"] != "spline":
        raise UnsupportedCase("The benchmark suite requires spline radial evaluation on Metal")
    if metal and case["precision"] != "fp32":
        raise UnsupportedCase("Metal computes in fp32 (Apple GPUs have no float64)")
    if case["scope"] == "neighbors" and (cuda or metal):
        raise UnsupportedCase("native/vesin neighbor-list benchmarks run on CPU")
    if case["scope"] == "mps" and (not metal or not torch.backends.mps.is_available()):
        raise UnsupportedCase("scope mps needs a Metal model and torch MPS")
    if case["scope"] == "ase" and case["outputs"] == "e":
        raise UnsupportedCase("ASE calculator always computes forces; use ef or efs")
    if hip_events:
        if hip_events < 0 or not hip or os.environ.get("TM_PROFILE") != "1":
            raise ValueError("HIP event collection requires a HIP device and TM_PROFILE=1")
    elif "TM_PROFILE" in os.environ:
        raise ValueError("TM_PROFILE changes synchronization/timing; unset it for benchmark runs")
    torch_device = f"cuda:{hip_index}" if hip_torch else device
    if cuda or hip_torch:
        torch.cuda.set_device("cuda:0" if torch_device == "cuda" else torch_device)
        sync = lambda: torch.cuda.synchronize(torch_device)  # noqa: E731
    elif case["scope"] in ("mps", "torchsim") and metal:
        sync = torch.mps.synchronize
    else:
        sync = lambda: None  # noqa: E731
    setup_start = time.perf_counter()
    program, mace_model, model_source = _model(case)
    if program.meta.get("embedding"):
        raise UnsupportedCase("checkpoint requires graph features; feature fixtures are not yet supported")
    atoms = _structures(case, program.meta["atomic_numbers"])
    model = turbomace.load(program, device=device, radial=case["radial"],
                          precision=case["precision"], spline_tol=case["spline_tol"])
    if hip:
        if replay:
            model.engine.static_io = replay == "direct"
        chunk_rows = int(os.environ.get("TM_BENCH_HIP_CHUNK_ROWS", "0"))
        if chunk_rows:
            model.engine.sender_chunk_rows = chunk_rows
    graph, cells, pbcs = build_graph(atoms, model.r_max, model.species_of,
                                    backend=case["neighbor_backend"])
    graph.version = 1 if case["cache"] else -1
    fixture_arrays = {}
    for i, at in enumerate(atoms):
        fixture_arrays.update({f"{i}.positions": at.positions, f"{i}.numbers": at.numbers,
                               f"{i}.cell": at.cell.array, f"{i}.pbc": at.pbc})
    provenance = {"fixture_sha256": _array_hash(fixture_arrays), "program_sha256": _program_hash(program),
                  "model_source": model_source, "runtime": _runtime_metadata(torch, core, device, hip_backend)}
    force, stress = case["outputs"] != "e", case["outputs"] == "efs"
    scope = case["scope"]
    scope_description = ""
    if resident:
        run = _resident_call(torch, model, graph, torch_device, force, stress)
        scope_description = ("resident device tensors, reusable outputs and synchronized samples. "
                             "Excludes initial transfers, output allocation and neighbor construction. "
                             "Graph metadata " + ("cached" if case["cache"] else "rebuilt per call"))
    elif scope == "mps":
        tensors = [torch.as_tensor(np.ascontiguousarray(value)).to(device="mps", dtype=dtype)
                   for value, dtype in ((graph.positions, torch.float32), (graph.species, torch.int32),
                                        (graph.system, torch.int32), (graph.sender, torch.int32),
                                        (graph.receiver, torch.int32), (graph.shifts, torch.float32))]
        run = lambda: model.compute_torch(*tensors, graph.n_systems, version=graph.version, forces=force, virial=stress)
        scope_description = ("resident float32 MPS tensors used in place by the Metal engine; output allocation and "
                             "the torch.mps.synchronize before each call included; graph construction excluded")
        scope_description += "; graph metadata " + ("cached" if case["cache"] else "rebuilt per call")
    elif scope == "graph":
        if cuda:
            tensors = [torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)
                       for value, dtype in ((graph.positions, torch.float64), (graph.species, torch.int32),
                                            (graph.system, torch.int32), (graph.sender, torch.int32),
                                            (graph.receiver, torch.int32), (graph.shifts, torch.float64))]
            run = lambda: model.compute_torch(*tensors, graph.n_systems, version=graph.version, forces=force, virial=stress)
            scope_description = "resident CUDA tensors; output allocation included; graph construction and host transfers excluded"
        else:
            run = lambda: model.compute_graph(graph, forces=force, virial=stress)
            scope_description = "prebuilt NumPy graph; output allocation included; neighbor construction excluded"
            if hip:
                scope_description += "; HIP host/device transfers and device completion included"
        scope_description += "; graph metadata " + ("cached" if case["cache"] else "rebuilt per call")
    elif scope == "e2e":
        if case["neighbor_backend"] != "native":
            raise UnsupportedCase("compute(atoms) uses the native neighbor backend")
        run = lambda: model.compute(atoms, forces=force, stress=stress)
        scope_description = "compute(atoms): neighbor construction, engine and host transfers included"
    elif scope == "ase":
        from turbomace.ase import TurboMACECalculator
        from ase.stress import voigt_6_to_full_3x3_stress
        calculators = [TurboMACECalculator(model) for _ in atoms]
        properties = ["energy", "forces"] + (["stress"] if stress else [])

        def run():
            energies, forces, stresses = [], [], []
            for at, calc in zip(atoms, calculators):
                calc.reset()
                calc.calculate(at, properties=properties)
                energies.append(calc.results["energy"])
                forces.append(calc.results["forces"])
                if stress:
                    stresses.append(voigt_6_to_full_3x3_stress(calc.results["stress"]) if at.pbc.all() else np.zeros((3, 3)))
            out = {"energy": np.asarray(energies), "forces": np.concatenate(forces)}
            if stress:
                out["stress"] = np.asarray(stresses)
            return out
        scope_description = "ASE calculate with explicit properties and reset every call; batch is sequential systems"
    elif scope == "torchsim":
        try:
            import torch_sim as ts
            from turbomace.torchsim import TorchSimModel
        except ImportError as exc:
            raise UnsupportedCase("torch-sim-atomistic optional dependency unavailable") from exc
        if metal:
            state = ts.io.atoms_to_state(atoms, device=torch.device("mps"), dtype=torch.float32)
            adapter = TorchSimModel(model, device=torch.device("mps"), dtype=torch.float32, compute_forces=force,
                                    compute_stress=stress, skin=0.5 if case["cache"] else 0.0)
        else:
            state = ts.io.atoms_to_state(atoms, device=torch.device(torch_device), dtype=torch.float64)
            adapter = TorchSimModel(model, compute_forces=force, compute_stress=stress,
                                    skin=0.5 if case["cache"] else 0.0)
        run = lambda: adapter(state)
        scope_description = "torch-sim fixed-state forward; " + ("Verlet skin reused" if case["cache"] else "neighbors rebuilt every call") + "; excludes MD integration"
    else:
        run = lambda: build_graph(atoms, model.r_max, model.species_of, backend=case["neighbor_backend"])[0]
        scope_description = "neighbor construction and batched graph packing only; no model inference"
    sync()
    setup_seconds = time.perf_counter() - setup_start
    if hip_events:
        # Fresh process with event profiling. Emit no timing samples or peaks.
        for _ in range(1 + case["warmup"]):
            run()
        before = model.engine.memory_report()
        for i in range(hip_events):
            print(f"TM_HIP_EVENT_BEGIN {i}", file=sys.stderr, flush=True)
            run()
            print(f"TM_HIP_EVENT_END {i}", file=sys.stderr, flush=True)
        after = model.engine.memory_report()
        if reductions:
            hip_reductions.timed(reductions, before, after, hip_events, replay, sum(map(len, atoms)), len(atoms))
        if linear is not None:
            _linear_delta(linear, before, after, hip_events, force)
        if conv:
            _conv_delta(conv, before, after, hip_events, case["precision"])
        if symcon:
            _symcon_delta(symcon, before, after, hip_events)
        return {"status": "success", "provenance": provenance,
                "hip_radial_layout": _hip_radial_layout(after),
                "hip_linear_shapes": _hip_linear_shapes(before, after)}
    # Cold execution includes engine allocation, spline generation and CUDA JIT.
    sync()
    start = time.perf_counter_ns()
    first = run()
    sync()
    first_call_seconds = (time.perf_counter_ns() - start) * 1e-9
    for _ in range(case["warmup"]):
        run()
    sync()
    memory = {}
    if cuda or hip_torch:
        torch.cuda.reset_peak_memory_stats(torch_device)
        free, total = torch.cuda.mem_get_info(torch_device)
        platform_key = "hip" if hip else "cuda"
        memory[platform_key + "_device_used_before_timing_bytes"] = total - free
        memory["torch_memory_note" if hip else "cuda_memory_note"] = (
            "Device-wide snapshots include other processes and native allocations. "
            "Torch peaks exclude native engine workspace and cover timed samples only.")
    track_builder = (hip and scope in ("graph", "resident") and not case["cache"]
                     and "TM_HIP_DEVICE_GRAPH_EDGES" in os.environ)
    if replay or track_builder or symcon or conv or reductions or linear is not None:
        pre_timing = model.engine.memory_report()
    watch = _EnvironmentWatch(case)
    samples, sample_ns = [], []
    for _ in range(case["samples"]):
        sync()
        start = time.perf_counter_ns()
        for _ in range(case["iterations"]):
            run()
        sync()
        elapsed = time.perf_counter_ns() - start
        sample_ns.append(elapsed)
        samples.append(elapsed * 1e-9 / case["iterations"])
    environment_check = watch.finish()
    if cuda or hip_torch:
        free, total = torch.cuda.mem_get_info(torch_device)
        memory.update({platform_key + "_device_used_after_timing_bytes": total - free,
                       "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(torch_device),
                       "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(torch_device)})
    if resident or hip_torch:
        model.engine.check_geometry()
    if cuda and case["structure"]["kind"] == "spline_alloy":
        provenance["runtime"]["cuda_spline"] = cuda_spline_policy.provenance(
            model, torch.cuda.get_device_properties(torch_device))
        memory["cuda_radial"] = cuda_spline_policy.tables(model)
    if hpu:
        rep = model.memory_report()
        memory.update({"gaudi_named_buffers_bytes": rep["total"], "gaudi_buffers_by_owner": rep["by_owner"],
                       "gaudi_memory_note": "named device buffers only; recipe workspaces and kernel binaries excluded"})
    if hip:
        memory["hip_engine_memory_report"] = model.engine.memory_report()
        _check_hip_sender(provenance["runtime"], memory["hip_engine_memory_report"],
                          sum(map(len, atoms)) if scope in ("graph", "resident") and force else None)
        if reductions:
            memory["hip_timed_reductions"] = hip_reductions.timed(
                reductions, pre_timing, memory["hip_engine_memory_report"], case["samples"] * case["iterations"],
                replay, sum(map(len, atoms)), len(atoms))
        if linear is not None:
            memory["hip_timed_linear"] = _linear_delta(
                linear, pre_timing, memory["hip_engine_memory_report"], case["samples"] * case["iterations"], force)
        if conv:
            memory["hip_timed_conv"] = _conv_delta(
                conv, pre_timing, memory["hip_engine_memory_report"],
                case["samples"] * case["iterations"], case["precision"])
        if symcon:
            memory["hip_timed_symcon"] = _symcon_delta(
                symcon, pre_timing, memory["hip_engine_memory_report"], case["samples"] * case["iterations"])
        if replay:
            memory["hip_timed_replay"] = _replay_delta(
                pre_timing, memory["hip_engine_memory_report"], replay, case["samples"] * case["iterations"])
        if track_builder:
            memory["hip_timed_graph_builds"] = _builder_delta(
                pre_timing, memory["hip_engine_memory_report"], len(graph.sender),
                int(os.environ["TM_HIP_DEVICE_GRAPH_EDGES"]), case["samples"] * case["iterations"])
        memory["hip_owned_device"] = hip_backend.memory_stats(hip_index)
        memory["hip_memory_note"] = ("owned DeviceBuffer allocations in this isolated worker on the selected device; "
                                     "peak includes setup, cold call and timing, before the accuracy oracle; "
                                     "excludes hipBLAS workspace, runtime/driver, pinned host and external allocations")
    memory["process_peak_rss_before_validation_bytes"] = _peak_rss_bytes()
    profile = _profile_pass(model, run, sync, int(os.environ.get("TM_BENCH_PROFILE_CALLS", "3")))
    # Validation happens after timings so the oracle cannot inflate warmed caches,
    # allocator state or the timed GPU memory snapshots.
    if scope == "neighbors":
        other = "vesin" if case["neighbor_backend"] == "native" else "native"
        expected_graph = build_graph(atoms, model.r_max, model.species_of, backend=other)[0]
        def edges(g):
            return sorted(zip(g.sender.tolist(), g.receiver.tolist(), map(tuple, np.round(g.shifts, 10))))
        accuracy = {"passed": edges(first) == edges(expected_graph), "oracle": other,
                    "edge_count": len(first.sender)}
    elif case.get("validate") == "repeat" or os.environ.get("TM_BENCH_VALIDATE") == "repeat":
        # No oracle (the gate's later rounds, and sizes at which the oracle cannot run): finite outputs, bitwise repeat
        actual = _result_arrays(run(), cells, pbcs)
        repeated = _result_arrays(run(), cells, pbcs)
        _check_outputs(actual, atoms, case["outputs"], "actual")
        _check_outputs(repeated, atoms, case["outputs"], "repeat")
        accuracy = _repeat_validation(actual, repeated)
    else:
        actual = _result_arrays(run(), cells, pbcs)
        if mace_model is not None:
            # Public mace data/model API, matching the independent test oracle.
            from mace import data as mdata
            from mace.tools import torch_geometric, utils
            z_table = utils.AtomicNumberTable([int(z) for z in mace_model.atomic_numbers])
            heads = list(getattr(mace_model, "heads", ["Default"]))
            configs = []
            for at in atoms:
                cfg = mdata.config_from_atoms(at)
                cfg.head = heads[0]
                configs.append(mdata.AtomicData.from_config(cfg, z_table=z_table,
                                                            cutoff=float(mace_model.r_max), heads=heads))
            batch = torch_geometric.batch.Batch.from_data_list(configs)
            ref = mace_model(batch.to_dict(), compute_force=force, compute_stress=stress, training=False)
            expected = _result_arrays({k: ref[k] for k in ("energy", "forces", "stress") if ref.get(k) is not None}, cells, pbcs)
            oracle = "mace-torch fp64 public model API (independent graph; validation only)"
        else:
            cpu = turbomace.load(program, device="cpu", radial="exact")
            expected = cpu.compute(atoms, forces=force, stress=stress)
            oracle = "TurboMACE CPU exact radial (backend/radial parity, not independent model validation)"
        accuracy = _accuracy(actual, expected, atoms, case, oracle)
        repeated = _result_arrays(run(), cells, pbcs)
        _check_outputs(repeated, atoms, case["outputs"], "repeat")
        if not all(np.isfinite(value).all() for value in repeated.values()):
            raise ValueError("non-finite repeated benchmark output")
        accuracy["repeat_bitwise_equal"] = _bitwise_equal(actual, repeated)
    memory["process_peak_rss_bytes"] = _peak_rss_bytes()
    memory["rss_scope"] = "isolated worker lifetime including imports and setup; before_validation excludes the accuracy oracle; final peak includes it"
    timing = timing_stats(samples, sum(map(len, atoms)), len(atoms))
    timing.update({"sample_elapsed_ns": sample_ns, "iterations_per_sample": case["iterations"],
                   "warmup_calls": case["warmup"], "first_call_seconds": first_call_seconds,
                   "setup_seconds": setup_seconds, "scope_description": scope_description,
                   "clock": "perf_counter_ns; CUDA synchronized before/after each sample" if cuda else
                            "perf_counter_ns; HIP synchronized before/after each sample" if hip_torch else
                            "perf_counter_ns; each Metal call waits for its command buffer" if metal else
                            "perf_counter_ns; each HIP host call waits for device completion" if hip else "perf_counter_ns"})
    return {"status": "success" if accuracy["passed"] else "error",
            "error": None if accuracy["passed"] else "accuracy or repeat validation failed",
            "atoms": sum(map(len, atoms)), "systems": len(atoms), "edges_at_cutoff": len(graph.sender),
            "timing": timing, "accuracy": accuracy, "memory": memory, "provenance": provenance,
            "spline_error": model.spline_error, "environment_check": environment_check, "profile": profile}


def _check_hip_sender(runtime, report, n):
    """Refuse an unrecognised switch or a candidate silently running the block baseline."""
    sender = runtime["hip_sender"]
    width = runtime["gpu"]["wave_size"] if sender["sender"] == "wave" else 0
    if sender["sender"] not in ("block", "wave") or report.get("hip_sender_width", 0) != width:
        raise ValueError("HIP sender width does not match the requested policy")
    rows = sender["chunk_rows"]
    if n and rows and rows < n:
        if report.get("sender_chunks") != (n + rows - 1) // rows or not report.get("sender_chunk_bytes"):
            raise ValueError("HIP sender chunks did not run")


def _builder_delta(before, after, edges, threshold, calls):
    device = 0 < threshold <= edges
    counts = {}
    for side in ("host", "device"):
        name = "hip_" + side + "_graph_builds"
        a, b = before.get(name), after.get(name)
        if type(a) is not int or type(b) is not int or a < 0 or b - a != (calls if (side == "device") == device else 0):
            raise ValueError(f"unexpected HIP graph build count for {side}")
        counts[side] = b - a
    return counts


def _valid_hip_builder(row, device):
    case = row["case"]
    switches = row["provenance"]["runtime"].get("hip_switches")
    if (not case["device"].startswith("hip") or case.get("scope") not in ("graph", "resident")
            or case.get("cache") is not False or type(case.get("samples")) is not int
            or type(case.get("iterations")) is not int or min(case["samples"], case["iterations"]) < 1
            or not isinstance(switches, dict) or switches.get("TM_HIP_DEVICE_GRAPH_CHECK", "0") != "0"
            or switches.get("TM_HIP_DEVICE_GRAPH_EDGES") != ("1" if device else "0")
            or row["accuracy"].get("repeat_bitwise_equal") is not True):
        return False
    counts = row["memory"].get("hip_timed_graph_builds")
    calls = case["samples"] * case["iterations"]
    return (isinstance(counts, dict) and all(type(v) is int for v in counts.values())
            and counts == {"host": 0 if device else calls, "device": calls if device else 0})


def _replay_delta(before, after, policy, calls):
    """Bracket only the timed samples. A capture, fallback or eager run loses the comparison."""
    delta = {}
    for key in ("replays", "direct_replays", "staging_bytes", "staging_bytes_avoided"):
        name = "experimental_graph_" + key
        a, b = before.get(name), after.get(name)
        if type(a) is not int or type(b) is not int or not 0 <= a <= b:
            raise ValueError(f"invalid HIP graph counter {name}")
        delta[key] = b - a
    if not _replayed(delta, policy, calls):
        raise ValueError(f"expected {calls} {policy} HIP replays, got {delta}")
    return delta


def _replayed(delta, policy, calls):
    if (policy not in ("staged", "direct") or type(calls) is not int or calls < 1 or not isinstance(delta, dict)
            or any(type(delta.get(key)) is not int for key in
                   ("replays", "direct_replays", "staging_bytes", "staging_bytes_avoided"))):
        return False
    direct = policy == "direct"
    return (delta["replays"] == calls and delta["direct_replays"] == (calls if direct else 0)
            and (delta["staging_bytes_avoided"] > 0 and delta["staging_bytes"] == 0 if direct else
                 delta["staging_bytes"] > 0 and delta["staging_bytes_avoided"] == 0))


def _valid_hip_replay(row, policy):
    case = row["case"]
    runtime = row["provenance"]["runtime"]
    switches = runtime.get("hip_switches")
    memory = row.get("memory", {})
    return (case["device"].startswith("hip") and case.get("scope") == "resident" and case.get("cache") is True
            and type(case.get("samples")) is int and type(case.get("iterations")) is int
            and min(case["samples"], case["iterations"]) > 0 and isinstance(switches, dict)
            and switches.get("TM_HIP_EXPERIMENTAL_GRAPH") == "1" and switches.get("TM_BENCH_HIP_REPLAY") == policy
            and _replayed(memory.get("hip_timed_replay"), policy, case["samples"] * case["iterations"])
            and row["accuracy"].get("repeat_bitwise_equal") is True)


def _valid_hip_sender(row):
    policy = row["provenance"]["runtime"].get("hip_sender")
    return (isinstance(policy, dict) and set(policy) == {"sender", "chunk_rows"}
            and policy["sender"] in ("block", "wave") and type(policy["chunk_rows"]) is int
            and policy["chunk_rows"] >= 0 and row["accuracy"].get("repeat_bitwise_equal") is True)


def _comparable_provenance(row, compare_hip_sender=False, compare_hip_replay=False, compare_hip_builder=False,
                           compare_hip_symcon=False, compare_hip_conv=False, compare_hip_linear=False, compare_hip_reductions=False,
                           compare_cuda_quintic=False):
    provenance = dict(row.get("provenance", {}))
    runtime = dict(provenance.get("runtime", {}))
    # Extension code is expected to change when measuring an optimization.
    if compare_cuda_quintic:
        policy = runtime["cuda_spline"]
        switches = {k: v for k, v in policy["switches"].items() if k != "TM_CUDA_QUINTIC"}
        runtime["cuda_spline"] = {**policy, "switches": switches}
    else:
        runtime.pop("extension_sha256", None)
    runtime.pop("cpu_extension_sha256", None)
    if isinstance(row.get("hip_idle_samples"), dict):
        runtime["hip_pci_bus_id"] = row["hip_idle_samples"].get("pci_bus_id")
    if compare_hip_sender and row.get("case", {}).get("device", "").startswith("hip"):
        # A sender-only comparison holds even the HIP extension binary fixed.
        runtime.pop("hip_sender", None)
    elif compare_hip_reductions:
        switches = runtime["hip_switches"]
        varying = hip_reductions.MODES[switches[hip_reductions.MARKER]]
        runtime["hip_switches"] = {k: v for k, v in switches.items() if k != hip_reductions.MARKER and k not in varying}
    elif compare_hip_linear:
        runtime["hip_switches"] = {k: v for k, v in runtime["hip_switches"].items() if k != "TM_HIP_LINEAR_ROWS"}
    elif compare_hip_conv:
        varying = _conv_switches("generic", "fp64")
        runtime["hip_switches"] = {k: v for k, v in runtime["hip_switches"].items() if k not in varying}
    elif compare_hip_symcon:
        runtime["hip_switches"] = {k: v for k, v in runtime["hip_switches"].items() if k not in HIP_SYMCON["walk"]}
    elif compare_hip_replay or compare_hip_builder:
        switch = "TM_BENCH_HIP_REPLAY" if compare_hip_replay else "TM_HIP_DEVICE_GRAPH_EDGES"
        runtime["hip_switches"] = {k: v for k, v in runtime["hip_switches"].items() if k != switch}
    else:
        runtime.pop("hip_extension_sha256", None)
    # Which cores a job was given differs from job to job on a shared node; the count is what matters.
    if isinstance(runtime.get("cpu_affinity"), list):
        runtime["cpu_affinity"] = len(runtime["cpu_affinity"])
    # The kernel's patch level moves when a node is patched (the OS family and C library stay compared).
    platform_name = runtime.get("platform")
    if isinstance(platform_name, str) and "-with-" in platform_name:
        runtime["platform"] = platform_name.split("-", 1)[0] + "-with-" + platform_name.rsplit("-with-", 1)[1]
    # A different build of the same engine has its own CMakeLists hash when the build files changed; the compiler
    # flags (cache), compiler versions and BLAS libraries stay compared.
    for field in ("build_provenance", "hip_build_provenance"):
        build = runtime.get(field)
        if isinstance(build, dict) and isinstance(build.get("settings"), dict):
            settings = {k: v for k, v in build["settings"].items() if k not in ("cmake_project_sha256", "build_packages")}
            runtime[field] = {**build, "settings": settings}
    provenance["runtime"] = runtime
    return provenance


def _provenance_problem(row):
    provenance = row.get("provenance")
    if not isinstance(provenance, dict):
        return "benchmark provenance missing"
    for key in ("fixture_sha256", "program_sha256"):
        if not isinstance(provenance.get(key), str) or not provenance[key]:
            return f"benchmark provenance missing {key}"
    if not isinstance(provenance.get("model_source"), dict) or not provenance["model_source"]:
        return "benchmark model source provenance missing"
    runtime = provenance.get("runtime")
    required = {"python", "platform", "machine", "cpu_model", "cpu_count", "packages",
                "engine_threads", "torch_threads", "cuda_build", "environment",
                "build_provenance"}
    if not isinstance(runtime, dict) or not required <= runtime.keys():
        return "benchmark runtime provenance incomplete"
    if row.get("case", {}).get("device") == "cpu" and runtime.get("cpu_isa") not in {"base", "v3", "v4"}:
        return "benchmark CPU instruction-set provenance missing"
    if not isinstance(runtime["packages"], dict) or not runtime["packages"] or not isinstance(runtime["environment"], dict):
        return "benchmark package/environment provenance incomplete"
    build = runtime["build_provenance"]
    if not isinstance(build, dict) or build.get("status") != "recorded" or not build.get("settings"):
        return "build provenance unrecorded; rebuild with build_tools/build.sh or record the exact build with build_tools/record_build.py"
    device = row.get("case", {}).get("device", "")
    if device.startswith(("cuda", "metal", "hip")) and not runtime.get("gpu"):
        return "benchmark GPU provenance missing"
    if device.startswith("hip"):
        switches = runtime.get("hip_switches") or {}
        if not isinstance(switches, dict):
            return "invalid HIP switch provenance"
        if hip_idle.MARKER in switches or "hip_idle_samples" in row:
            samples = row.get("hip_idle_samples")
            if switches.get(hip_idle.MARKER) != "1" or not hip_idle.valid(samples, device):
                return "HIP idle sample evidence incomplete or busy"
            if "hip_event_profile" in row:
                profile = row["hip_event_profile"]
                evidence = profile.get("hip_idle_samples") if isinstance(profile, dict) else None
                if not hip_idle.valid(evidence, device) or evidence["pci_bus_id"] != samples["pci_bus_id"]:
                    return "HIP profile idle samples missing or mismatched"
        build, info, gpu = (runtime.get(key) for key in ("hip_build_provenance", "hip_build_info", "gpu"))
        settings = build.get("settings") if isinstance(build, dict) else None
        if (not all(isinstance(value, dict) for value in (build, settings, info, gpu))
                or not all(isinstance(settings.get(key), dict) for key in ("cache", "compiler_versions", "hip_libraries"))):
            return "HIP build/compiler/runtime/device provenance incomplete; record the exact HIP build"
        if (build.get("status") != "recorded" or not settings["compiler_versions"].get("CMAKE_HIP_COMPILER")
                or not settings["cache"].get("CMAKE_HIP_ARCHITECTURES") or not settings["hip_libraries"]
                or not info.get("compiled_hip_version") or not info.get("architectures")
                or not runtime.get("hip_runtime_version") or not gpu.get("architecture")
                or not isinstance(runtime.get("hip_extension_sha256"), str) or not runtime["hip_extension_sha256"]):
            return "HIP build/compiler/runtime/device provenance incomplete; record the exact HIP build"
        memory = row.get("memory")
        owned = memory.get("hip_owned_device") if isinstance(memory, dict) else None
        if not isinstance(owned, dict):
            return "HIP owned-device allocation peak or host RSS peak missing/incomplete"
        current, peak = owned.get("current_bytes"), owned.get("peak_bytes")
        rss = memory.get("process_peak_rss_before_validation_bytes")
        if (type(current) is not int or type(peak) is not int or not 0 <= current <= peak or peak <= 0
                or not owned.get("scope") or type(rss) is not int or rss <= 0):
            return "HIP owned-device allocation peak or host RSS peak missing/incomplete"
    return None


def _completion_problem(report, rows):
    if report.get("status") != "pass" or not report.get("finished_utc"):
        return "report is incomplete or the benchmark run failed"
    expected = report.get("expected_case_ids")
    if (not isinstance(expected, list) or not expected or any(not isinstance(item, str) for item in expected)
            or len(set(expected)) != len(expected) or set(expected) != set(rows)):
        return "report case manifest missing or incomplete"
    return None


def _positive_times(values):
    return (isinstance(values, list) and bool(values)
            and all(type(v) in (int, float) and 0 < v <= sys.float_info.max for v in values))


def _timing_problem(report, row):
    """Check the raw measurements before applying either timing rule."""
    timing, case = row.get("timing"), row.get("case", {})
    if not isinstance(timing, dict) or not _positive_times([timing.get("median_seconds")]):
        return "invalid median timing"
    samples = timing.get("samples_seconds")
    expected = case.get("samples")
    if not _positive_times(samples) or (expected is not None and len(samples) != expected):
        return "invalid or incomplete timing samples"
    for field, setting in (("warmup_calls", "warmup"), ("iterations_per_sample", "iterations")):
        if field in timing and setting in case and (type(timing[field]) is not int or timing[field] != case[setting]):
            return f"timing disagrees with configured {setting}"
    if "sample_elapsed_ns" in timing:
        elapsed = timing["sample_elapsed_ns"]
        iterations = timing.get("iterations_per_sample")
        if (type(iterations) is not int or iterations < 1
                or not _positive_times(elapsed) or len(elapsed) != len(samples)
                or any(type(ns) is not int or not math.isclose(ns * 1e-9 / iterations, value, rel_tol=1e-12)
                       for ns, value in zip(elapsed, samples))):
            return "timing samples disagree with elapsed nanoseconds or iteration count"
    if "round_medians_seconds" not in timing and "round_samples_seconds" not in timing:
        if statistics.median(samples) != timing["median_seconds"]:
            return "median timing disagrees with samples"
        return None
    medians = timing.get("round_medians_seconds")
    if (not _positive_times(medians) or len(medians) < 3
            or any(r.get("rounds", len(medians)) != len(medians) for r in (row, report))):
        return "invalid or incomplete timing rounds"
    if timing.get("median_seconds") != statistics.median(medians):
        return "median timing disagrees with round medians"
    if "round_samples_seconds" in timing:
        groups = timing["round_samples_seconds"]
        if not isinstance(groups, list) or len(groups) != len(medians):
            return "incomplete round samples"
        for i, (group, median) in enumerate(zip(groups, medians), 1):
            if (not _positive_times(group) or len(group) != len(samples)
                    or statistics.median(group) != median):
                return f"invalid samples or inconsistent timing in round {i}"
        # cpu_gate stores the lower middle round's samples for even round counts.
        if samples != sorted(groups, key=statistics.median)[(len(groups) - 1) // 2]:
            return "representative samples disagree with the selected round"
    return None


def _environment_warnings_of(*rows):
    warnings = []
    for row in rows:
        check = row.get("environment_check") if isinstance(row, dict) else None
        for text in (check or {}).get("warnings", []):
            if text not in warnings:
                warnings.append(text)
    return warnings


def _environment_controlled(row):
    check = row.get("environment_check") or {}
    return bool(check.get("checked") is True and check.get("controlled") is True
                and not check.get("warnings")
                and ("rounds" not in row or row["rounds"] == check.get("rounds_checked")))


def _report_controlled(rows):
    measured = [row for row in rows if row.get("status") == "success"]
    return bool(measured) and all(_environment_controlled(row) for row in measured)


def compare_reports(baseline, candidate, threshold=0.03, require_controlled=False, strict=False, *,
                    compare_hip_sender=False, compare_hip_replay=False, compare_hip_builder=False,
                    compare_hip_symcon=False, compare_hip_conv=False, compare_hip_linear=False, compare_hip_reductions=False,
                    compare_cuda_quintic=False):
    """Fail closed on missing cases, failed accuracy or changed benchmark inputs.

    Noise rule. Reports from bench/cpu_gate.py carry the median of every interleaved round
    (`timing.round_medians_seconds`). For such cases a median slowdown above the threshold is a `regression` only when
    every candidate round is slower than every baseline round (for 3 + 3 rounds that is a one-sided permutation test
    at p = 1/20); with overlapping rounds the case is `inconclusive` and must be rerun with more rounds. A case whose
    rounds spread by more than the threshold is flagged `noisy`: too noisy to gate on a 3% limit. `strict=True`, and
    reports without rounds (a single process per case), use the plain median rule. `require_controlled` makes a case
    without a confirmed controlled environment (including for every interleaved round) incomparable.
    """
    if sum((compare_hip_sender, compare_hip_replay, compare_hip_builder, compare_hip_symcon, compare_hip_conv,
            compare_hip_linear, compare_hip_reductions, compare_cuda_quintic)) > 1:
        raise ValueError("change only one HIP policy or one CUDA policy in a comparison")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    if baseline.get("schema_version") != SCHEMA_VERSION or candidate.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported report schema_version")
    before = {row["case_id"]: row for row in baseline.get("results", [])}
    after = {row["case_id"]: row for row in candidate.get("results", [])}
    if len(before) != len(baseline.get("results", [])) or len(after) != len(candidate.get("results", [])):
        raise ValueError("duplicate case IDs in report")
    comparisons, incomparable, regression, inconclusive = [], False, False, False
    old_runner = baseline.get("metadata", {}).get("runner_sha256")
    new_runner = candidate.get("metadata", {}).get("runner_sha256")
    harness_problem = "benchmark runner provenance missing" if not old_runner or not new_runner else "benchmark runner changed" if old_runner != new_runner else None
    completion_problem = _completion_problem(baseline, before) or _completion_problem(candidate, after)
    for identity in sorted(before.keys() | after.keys()):
        left, right = before.get(identity), after.get(identity)
        row = {"case_id": identity}
        reason = None
        if completion_problem:
            reason = completion_problem
        elif harness_problem:
            reason = harness_problem
        elif left is None or right is None:
            reason = "case missing from baseline or candidate"
        elif left.get("status") != "success" or right.get("status") != "success":
            reason = "case did not succeed in both runs"
        elif not _validated(left) or not _validated(right):
            reason = "accuracy validation missing or failed"
        elif left.get("case") != right.get("case"):
            reason = "case configuration changed"
        elif _provenance_problem(left) or _provenance_problem(right):
            reason = _provenance_problem(left) or _provenance_problem(right)
        elif problem := _timing_problem(baseline, left) or _timing_problem(candidate, right):
            reason = problem
        elif compare_cuda_quintic and (problem := cuda_spline_policy.problem(left, right, _accuracy_limits)):
            reason = problem
        elif compare_hip_sender and (not left.get("case", {}).get("device", "").startswith("hip") or
                                     not all(_valid_hip_sender(item) for item in (left, right))):
            reason = "HIP sender comparison needs recorded policies and bitwise repeats on both sides"
        elif compare_hip_replay and (not _valid_hip_replay(left, "staged") or not _valid_hip_replay(right, "direct")
                                     or left["memory"]["hip_timed_replay"]["staging_bytes"] !=
                                     right["memory"]["hip_timed_replay"]["staging_bytes_avoided"]):
            reason = "HIP replay comparison needs matched staged and direct replays and bitwise repeats"
        elif compare_hip_reductions and not hip_reductions.comparable(left, right, _valid_hip_replay):
            reason = "HIP reduction comparison needs verified launches for two modes of the same family and bitwise repeats"
        elif compare_hip_linear and (not _valid_hip_linear(left, True) or not _valid_hip_linear(right, False)):
            reason = "HIP linear comparison needs strict hipBLAS then grouped products and bitwise repeats"
        elif compare_hip_conv and not all(_valid_hip_conv(item) for item in (left, right)):
            reason = "HIP convolution comparison needs verified schedules and bitwise repeats"
        elif compare_hip_conv and (
                any(item["memory"]["hip_timed_conv"]["mode"] in HIP_REVERSE_MODES for item in (left, right))
                and tuple(item["memory"]["hip_timed_conv"]["mode"] for item in (left, right)) != HIP_REVERSE_MODES):
            reason = "HIP reverse comparison needs separate then reverse with matching partitions"
        elif compare_hip_symcon and not all(_valid_hip_symcon(item) for item in (left, right)):
            reason = "HIP symmetric contraction comparison needs verified schedules and bitwise repeats"
        elif compare_hip_builder and (not _valid_hip_builder(left, False) or not _valid_hip_builder(right, True)):
            reason = "HIP graph comparison needs uncached host and device builds and bitwise repeats"
        elif not left.get("provenance") or (
                _comparable_provenance(left, compare_hip_sender, compare_hip_replay, compare_hip_builder,
                                       compare_hip_symcon, compare_hip_conv, compare_hip_linear, compare_hip_reductions,
                                       compare_cuda_quintic) !=
                _comparable_provenance(right, compare_hip_sender, compare_hip_replay, compare_hip_builder,
                                       compare_hip_symcon, compare_hip_conv, compare_hip_linear, compare_hip_reductions,
                                       compare_cuda_quintic)):
            reason = "model, fixture, dependencies, hardware or build/runtime settings changed"
        elif require_controlled and not all(_environment_controlled(item) for item in (left, right)):
            warnings = _environment_warnings_of(left, right)
            reason = ("run environment not controlled: " + "; ".join(warnings) if warnings
                      else "controlled run environment was not verified for both cases")
        if reason:
            row.update(status="incomparable", reason=reason)
            incomparable = True
        else:
            if compare_cuda_quintic:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_radial"] = item["memory"]["cuda_radial"]
                    row[key + "_first_seconds"] = item["timing"]["first_call_seconds"]
                    row[key + "_peak_rss_bytes"] = item["memory"]["process_peak_rss_before_validation_bytes"]
                    row[key + "_device_used_bytes"] = item["memory"]["cuda_device_used_after_timing_bytes"]
            if compare_hip_reductions:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
                    row[key + "_reductions"] = item["memory"]["hip_timed_reductions"]
            if compare_hip_linear:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
                    row[key + "_linear"] = item["memory"]["hip_timed_linear"]
            if compare_hip_conv:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
                    row[key + "_conv"] = item["memory"]["hip_timed_conv"]
            if compare_hip_symcon:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
                    row[key + "_symcon"] = item["memory"]["hip_timed_symcon"]
            if compare_hip_builder:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
                    row[key + "_builds"] = item["memory"]["hip_timed_graph_builds"]
            if compare_hip_replay:
                row["timed_staging_bytes_avoided"] = right["memory"]["hip_timed_replay"]["staging_bytes_avoided"]
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
            if compare_hip_sender:
                for key, item in (("baseline", left), ("candidate", right)):
                    row[key + "_sender"] = item["provenance"]["runtime"]["hip_sender"]
                    row[key + "_peak_bytes"] = item["memory"]["hip_owned_device"]["peak_bytes"]
                    row[key + "_sender_list_bytes"] = item["memory"].get("hip_engine_memory_report", {}).get(
                        "sender_chunk_bytes", 0)
            old, new = left["timing"]["median_seconds"], right["timing"]["median_seconds"]
            change = new / old - 1
            limit = old * (1 + threshold)
            failed = new > limit and not math.isclose(new, limit, rel_tol=1e-12, abs_tol=0)
            verdict = "regression" if failed else "pass"
            old_rounds = left["timing"].get("round_medians_seconds")
            new_rounds = right["timing"].get("round_medians_seconds")
            if old_rounds and new_rounds and not strict:
                spreads = [(max(r) - min(r)) / statistics.median(r) for r in (old_rounds, new_rounds)]
                separated = min(new_rounds) > max(old_rounds)
                row.update(baseline_rounds=len(old_rounds), candidate_rounds=len(new_rounds),
                           baseline_spread_fraction=spreads[0], candidate_spread_fraction=spreads[1],
                           noisy=max(spreads) > threshold)
                if failed and not separated:
                    verdict, failed = "inconclusive", False
                    inconclusive = True
            regression |= failed
            warnings = _environment_warnings_of(left, right)
            if warnings:
                row["environment_warnings"] = warnings
            row.update(status=verdict, baseline_seconds=old,
                       candidate_seconds=new, change_fraction=change,
                       baseline_mad_seconds=left["timing"].get("mad_seconds"),
                       candidate_mad_seconds=right["timing"].get("mad_seconds"))
        comparisons.append(row)
    if not comparisons:
        incomparable = True
    noisy = [row["case_id"] for row in comparisons if row.get("noisy")]
    result = {"schema_version": SCHEMA_VERSION,
              "status": ("incomparable" if incomparable else "fail" if regression else
                         "inconclusive" if inconclusive else "pass"),
              "threshold_fraction": threshold, "comparisons": comparisons,
              "note": "A >3% median slowdown requires investigation/justification; inspect raw samples and rerun noisy cases."}
    if noisy:
        result["noisy_cases"] = noisy
    if any(row.get("environment_warnings") for row in comparisons):
        result["uncontrolled_environment"] = True
    return result


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def worker_env(case):
    """The environment of a fresh worker process for one case: thread counts pinned, hashing seeded."""
    env = os.environ.copy()
    env.update({key: str(case["threads"]) for key in THREAD_VARIABLES})
    env["PYTHONHASHSEED"] = "0"
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    return env


def run_worker(case, env, timeout, *, python=None, prefix=(), cwd=ROOT, tail=4000, hip_events=0):
    """Run one case in a fresh ``bench/suite.py _worker`` process (the protocol of run_suite and bench/cpu_gate.py).

    The case goes in as a JSON file and the worker writes its result row as JSON. Returns that row with
    ``worker_returncode`` and the last ``tail`` characters of stdout and stderr, or a row of status ``error`` (no
    result, or a nonzero exit with a claimed success) or ``timeout``.
    """
    with tempfile.TemporaryDirectory(prefix="turbomace-bench-") as temp:
        input_path, result_path = Path(temp) / "case.json", Path(temp) / "result.json"
        input_path.write_text(json.dumps(case))
        command = [*prefix, str(python or sys.executable), str(Path(__file__).resolve()), "_worker",
                   str(input_path), str(result_path)]
        if hip_events:
            command.extend(["--hip-events", str(hip_events)])
        row = {}
        try:
            proc = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=timeout)
            if result_path.exists():
                row.update(json.loads(result_path.read_text()))
            else:
                row.update(status="error", error=f"worker exited {proc.returncode} without a result")
            if proc.returncode and row.get("status") == "success":
                row.update(status="error", error=f"worker exited {proc.returncode}")
            row["worker_returncode"] = proc.returncode
            row["stdout_tail"] = proc.stdout[-tail:]
            row["stderr_tail"] = proc.stderr[-tail:]
        except subprocess.TimeoutExpired:
            row.update(status="timeout", error=f"worker exceeded {timeout:g} seconds")
        return row


def run_suite(config, output, timeout=300, require_all=False, require_controlled=False, profile_calls=3, *,
              case_runner=None):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    report = {"schema_version": SCHEMA_VERSION, "name": config["name"],
              "config_sha256": _digest(config), "metadata": _source_metadata(), "results": [],
              "expected_case_ids": [case_id(case) for case in config["cases"]],
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _write_json(output, report)
    for case in config["cases"]:
        env = worker_env(case)
        env["TM_BENCH_PROFILE_CALLS"] = str(profile_calls)
        row = {"case_id": case_id(case), "case": case}
        row.update((case_runner or run_worker)(case, env, timeout))
        report["results"].append(row)
        _write_json(output, report)
        detail = row.get("timing", {}).get("median_seconds")
        print(f"{case['name']}: {row['status']}" + (f" {detail * 1000:.3f} ms" if detail else f" {row.get('error', '')}"), flush=True)
    statuses = [row["status"] for row in report["results"]]
    failed = any(status in {"error", "timeout"} for status in statuses) or (require_all and "skipped" in statuses)
    # A run containing no measured cases cannot establish a baseline.
    failed |= "success" not in statuses
    report["controlled"] = _report_controlled(report["results"])
    failed |= require_controlled and not report["controlled"]
    report["status"] = "fail" if failed else "pass"
    report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(output, report)
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "list"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", default=str(ROOT / "bench/configs/smoke.json"))
        sub.add_argument("--model", help="override all cases with a trusted local .model checkpoint or .tmace program; never downloads")
        if command == "run":
            sub.add_argument("--output", required=True)
            sub.add_argument("--timeout", type=float, default=300, help="seconds per isolated case")
            sub.add_argument("--require-all", action="store_true", help="fail on unsupported/skipped cases too")
            sub.add_argument("--require-controlled", action="store_true",
                             help="require observation of controlled pinning and node load for every measured case")
            sub.add_argument("--profile-calls", type=int, default=3,
                             help="CPU engine calls with the per-op time record on, after the timed samples (0: none)")
    if __package__:
        from . import qtb_water
    else:
        import qtb_water

    qtb_water.add_arguments(commands.add_parser("qtb-water", help="time quantum thermal baths and compare water observables"))
    pair = commands.add_parser("pair", help="match HIP and CUDA reports without applying a regression threshold")
    pair.add_argument("hip")
    pair.add_argument("cuda")
    pair.add_argument("--output", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--threshold", type=float, default=0.03, help="maximum median slowdown fraction (default 0.03)")
    compare.add_argument("--strict", action="store_true", help="plain median rule: ignore the round medians of cpu_gate reports")
    compare.add_argument("--require-controlled", action="store_true",
                         help="require verified control for both measurements of each case")
    compare.add_argument("--compare-cuda-quintic", action="store_true",
                         help="compare cubic-only and automatic tables on the same CUDA alloy fixtures and binary")
    compare.add_argument("--compare-hip-conv", action="store_true",
                         help="compare verified convolution schedules on the same HIP binary")
    compare.add_argument("--compare-hip-reductions", action="store_true",
                         help="compare two verified HIP energy, fold, tail or ZBL schedules in the same binary")
    compare.add_argument("--compare-hip-linear", action="store_true",
                         help="compare strict hipBLAS with the grouped small-row policy in the same binary")
    compare.add_argument("--compare-hip-symcon", action="store_true",
                         help="compare verified symmetric contraction schedules on the same HIP binary")
    compare.add_argument("--compare-hip-builder", action="store_true",
                         help="compare uncached host and hipCUB graph construction with the same HIP binary")
    compare.add_argument("--compare-hip-replay", action="store_true",
                         help="compare staged and direct HIP replay, holding the HIP binary fixed")
    compare.add_argument("--compare-hip-sender", action="store_true",
                         help="allow only the HIP sender schedule to differ, holding the HIP binary fixed")
    compare.add_argument("--output")
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("input")
    worker.add_argument("output")
    worker.add_argument("--hip-events", type=int, default=0)
    args = parser.parse_args(argv)
    if args.command == "_worker":
        try:
            case = json.loads(Path(args.input).read_text())
            if os.environ.get(hip_idle.MARKER) == "1":
                result = hip_idle.bracket(case["device"], lambda: _worker(case, hip_events=args.hip_events))
            else:
                result = _worker(case, hip_events=args.hip_events)
        except UnsupportedCase as exc:
            result = {"status": "skipped", "error": str(exc)}
        except Exception as exc:
            result = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        _write_json(args.output, result)
        return 1 if result["status"] == "error" else 0
    try:
        if args.command == "qtb-water":
            qtb_water.run(args)
            return 0
        if args.command == "pair":
            if __package__:
                from . import device_pair
            else:
                import device_pair
            if Path(args.output).resolve() in (Path(args.hip).resolve(), Path(args.cuda).resolve()):
                raise ValueError("keep both original device reports")
            result = device_pair.pair(json.loads(Path(args.hip).read_text()), json.loads(Path(args.cuda).read_text()))
            _write_json(args.output, result)
            print(f"Matched {len(result['pairs'])} workloads. No cross-device regression threshold applies.")
            return 0
        if args.command == "compare":
            result = compare_reports(json.loads(Path(args.baseline).read_text()),
                                     json.loads(Path(args.candidate).read_text()), args.threshold,
                                     args.require_controlled, args.strict, compare_hip_sender=args.compare_hip_sender,
                                     compare_hip_replay=args.compare_hip_replay,
                                     compare_hip_builder=args.compare_hip_builder,
                                     compare_hip_symcon=args.compare_hip_symcon,
                                     compare_hip_conv=args.compare_hip_conv,
                                     compare_hip_linear=args.compare_hip_linear,
                                     compare_hip_reductions=args.compare_hip_reductions,
                                     compare_cuda_quintic=args.compare_cuda_quintic)
            if args.output:
                _write_json(args.output, result)
            print(json.dumps(result, indent=2))
            return 0 if result["status"] == "pass" else 1
        config = load_config(args.config, args.model)
        if args.command == "list":
            for case in config["cases"]:
                print(f"{case_id(case)}  {case['device']} {case['scope']} {case['radial']} {case['precision']} {case['outputs']}")
            return 0
        return run_suite(config, args.output, args.timeout, args.require_all, args.require_controlled,
                         args.profile_calls)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
