"""Check MACE-POLAR on compressed periodic H/O cells against the fp64 reference executor.

Run from the checkout with an exported model, for example
python -m bench.polar_precision --model polar-L.tmace --output polar-precision.json
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np


# Scaled as in tests/support/polar_cases.check(rel=True), checked against FP32_CONTRACT.
LIMITS = {"energy_per_atom": 2e-5, "forces": 2e-4, "stress": 2e-5}
WEIGHT_MODES = ("fp32", "tensor-int8", "ulp-int8")
# Per-operator evidence, checked against the public radial_spline matrix.
# Gaudi reports buffers per convolution and cannot certify a table format.
TABLES = {
    "cpu": ("cubic", "bspline", "xtable"),
    "cuda": ("cubic", "bspline", "quintic"),
    "hip": ("cubic",),
    "metal": ("cubic", "quintic"),
}


def compressed_cells():
    """Independent perturbations of the reproducer in #1119. Keep the base first."""
    from ase import Atoms

    base = Atoms("HO", positions=[[0, 0, 0], [1.1, 0.3, 0.2]],
                 cell=[[2.6, 0.1, 0], [0.3, 2.4, 0.1], [0, 0.2, 2.7]], pbc=True)
    yield "base", base.copy()
    for sigma in (0.002, 0.02):
        for seed in range(1, 9):
            atoms = base.copy()
            atoms.rattle(sigma, seed=seed)
            yield f"rattle-{sigma}-seed-{seed}", atoms
    for scale in (0.97, 0.99, 0.995, 1.005, 1.01, 1.03, 1.1, 1.2):
        atoms = base.copy()
        atoms.set_cell(base.cell * scale, scale_atoms=True)
        yield f"scale-{scale}", atoms


def nearby_cells():
    """Twelve more displacements around the sensitive frame in the original panel."""
    origin = dict(compressed_cells())["rattle-0.02-seed-2"]
    for sigma in (0.0001, 0.001, 0.01):
        for seed in range(31, 35):
            atoms = origin.copy()
            atoms.rattle(stdev=sigma, seed=seed)
            yield f"nearby-{sigma}-seed-{seed}", atoms


def holdout_cells():
    """A separate set for testing a chosen storage policy on new displacements."""
    origins = dict(compressed_cells())
    for label, sigma in (("base", .01), ("rattle-0.02-seed-2", .001)):
        for seed in range(101, 133):
            atoms = origins[label].copy()
            atoms.rattle(stdev=sigma, seed=seed)
            yield f"{label}-{seed}", atoms


def compare(actual, reference, n):
    """Require one system. A vector or tensor shares a single reference scale."""
    result = {}
    for field, shape in (("energy", (1,)), ("forces", (n, 3)), ("stress", (1, 3, 3))):
        a, b = (np.asarray(r[field], dtype=np.float64) for r in (actual, reference))
        if a.shape != shape or b.shape != shape:
            raise ValueError(f"expected {field} with shape {shape}, got {a.shape} and {b.shape}")
        if not np.isfinite(b).all():
            raise ValueError(f"nonfinite {field} in the reference executor")
        key = "energy_per_atom" if field == "energy" else field
        divisor = n if field == "energy" else 1
        with np.errstate(invalid="ignore", over="ignore"):
            delta = np.abs(a - b) / divisor
        index = np.unravel_index(np.argmax(delta), shape)
        error = float(delta[index])
        scale = max(1.0, float(np.abs(b).max()) / divisor)
        finite = np.isfinite(error)
        result[key] = {
            "index": [int(i) for i in index],
            "absolute_error": error if finite else None,
            "scale": scale,
            "scaled_error": error / scale if finite else None,
            "passed": bool(finite and error <= LIMITS[key] * scale),
        }
    return result


def _radial_path(model, radial, require_table=None):
    """Check each prepared operator. Even one exact fallback invalidates a spline run."""
    notices = list(model.notices)
    if model.device == "hpu":
        # Gaudi only implements spline evaluation. Its per-convolution device
        # buffers cannot be compared to the native per-radial coefficient counts.
        providers, total = {}, None
        matched = model.radial == radial == "spline" and require_table is None
    else:
        memory = model.engine.memory_report()
        providers = {k: v for k, v in memory.items() if k.startswith("radial ")}
        total = memory.get("spline_tables")
        allowed = TABLES.get(model.device.partition(":")[0], ())
        slots = [str(model.value_ids[op.output]) for op in model.program.ops if op.op == "radial"]
        expected = set(slots)
        matched = bool(expected) and len(slots) == len(expected) and type(total) is int
        for name, size in providers.items():
            fields = name.split()
            if len(fields) != 3 or fields[1] not in expected or type(size) is not int:
                matched = False
                break
            expected.remove(fields[1])
            mode = fields[2]
            if radial == "exact":
                matched &= mode == "exact" and size == 0 and require_table is None
            else:
                matched &= mode in allowed and size > 0 and (require_table is None or mode == require_table)
        matched = matched and not expected and sum(providers.values()) == total
    if radial == "spline" and any("falling back to the exact radial MLP" in n for n in notices):
        matched = False
    error = model.spline_error
    return {
        "passed": matched, "device": model.device, "operators": providers,
        "spline_table_bytes": total, "required_table": require_table,
        "spline_tol": model.spline_tol,
        "spline_mem_budget": getattr(model, "spline_mem_budget", None),
        "sampled_spline_error": error if np.isfinite(error) else None, "notices": notices,
    }


def _round_embedding(program, elements):
    """Make a native control with only the chosen input lookup rows stored at fp32 precision."""
    if elements not in ("H", "O", "HO"):
        raise ValueError("expected H, O or HO")
    matches = [op for op in program.ops if op.op == "embed" and op.output == "h0"]
    if len(matches) != 1 or "table" not in matches[0].params:
        raise ValueError("expected a single h0 embedding table")
    name = matches[0].params["table"]
    # Other embeddings in the charge-update layers must remain unchanged.
    if sum(value == name for op in program.ops for value in op.params.values()) != 1:
        raise ValueError("h0 must have a separate embedding table")
    table = program.tensors[name]
    if table.dtype != np.float64:
        raise ValueError("expected an fp64 embedding table")
    numbers = list(program.meta["atomic_numbers"])
    rows = [numbers.index({"H": 1, "O": 8}[element]) for element in elements]
    rounded = table.copy()
    rounded[rows] = table[rows].astype(np.float32)
    shift = float(np.abs(rounded[rows] - table[rows]).max())
    if not np.isfinite(shift):
        raise ValueError("nonfinite rounded embedding")
    info = {"elements": elements, "tensor": name, "rows": rows, "peak_cast_shift": shift}
    return replace(program, tensors={**program.tensors, name: rounded}), info


def _round_weights(program, mode):
    """Emulate reduced weight storage while retaining fp64 arithmetic and the original reference."""
    if mode not in WEIGHT_MODES:
        raise ValueError(f"unknown weight control {mode}")
    tensors = {}
    payload = corrected = converted = 0
    for key, value in program.tensors.items():
        if value.dtype != np.float64:
            tensors[key] = value
            payload += value.nbytes
            continue
        converted += 1
        with np.errstate(over="ignore"):
            high = value.astype(np.float32)
        if not np.isfinite(high).all():
            raise ValueError(f"{key} cannot be represented as finite fp32")
        payload += high.nbytes
        restored = high.astype(np.float64)
        if mode != "fp32":
            residual = value - restored
            peak = np.max(np.abs(residual), initial=0.)
            if peak:
                if mode == "tensor-int8":
                    scale = peak / 127
                    if scale < np.finfo(np.float64).tiny:
                        raise ValueError(f"{key} has an unrepresentable residual scale")
                    payload += 8
                else:
                    # The error of rounding to fp32 is at most half a unit
                    # in the last place. Infer this scale from the stored
                    # exponent, with spacing 2**-149 for subnormals and zero.
                    exponent = np.where(restored == 0, -125, np.frexp(restored)[1])
                    scale = np.ldexp(1., np.maximum(-125, exponent) - 25) / 127
                code = np.rint(residual / scale)
                if np.any(np.abs(code) > 127):
                    raise ValueError(f"{key} has an out-of-range weight residual")
                code = code.astype(np.int8)
                restored += code * scale
                payload += code.nbytes
                corrected += 1
        tensors[key] = restored
    if not converted:
        raise ValueError("expected an export with fp64 tensors")
    return replace(program, tensors=tensors), {
        "mode": mode, "converted": converted, "corrected": corrected,
        "original_tensor_bytes": sum(t.nbytes for t in program.tensors.values()), "payload_bytes": payload,
    }


def _stress_programs(program):
    """Separate the inputs of a single-head POLAR energy without changing any upstream op."""
    end = program.ops[-1]
    n = end.attrs.get("n_scaled")
    by_name = {op.output: op.op for op in program.ops}
    if (end.op != "energy" or end.output != "E" or "n_heads" in end.attrs or
            type(n) is not int or n < 1 or n >= len(end.inputs)):
        raise ValueError("expected a single POLAR energy with scaled local inputs")
    tail = [by_name.get(key) for key in end.inputs[n:]]
    if tail not in (["lr_energy"], ["node_mlp", "lr_energy"]):
        raise ValueError("unexpected unscaled terms in the POLAR energy")
    groups = {"short_range": end.inputs[:n]}
    if len(tail) == 2:
        groups["local_electron"] = end.inputs[n:n + 1]
    groups["electrostatic"] = end.inputs[-1:]
    for name, inputs in groups.items():
        # Atomic offsets and the shift have zero strain derivative. This split
        # only makes sense for stresses, never sum the resulting energies.
        attrs = {**end.attrs, "n_scaled": n if name == "short_range" else 0}
        total = replace(end, inputs=inputs, attrs=attrs)
        yield name, replace(program, ops=[*program.ops[:-1], total])


SPLIT_LIMIT = 1e-8  # fp64 sum vs the full reference, independent of the fp32 acceptance check


def _stress_residuals(fp32, fp64, total, reference):
    """Both sums use the original stress scale, even when large terms cancel."""
    invalid = {"fp32_residual": None, "fp64_residual": None, "passed": False}
    if not fp64 or fp32.keys() != fp64.keys():
        return invalid
    for value in (total, reference, *fp64.values(), *fp32.values()):
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (3, 3) or not np.isfinite(array).all():
            return invalid
    scale = max(1., float(np.abs(reference).max()))

    def residual(parts, whole):
        value = sum(np.asarray(a, dtype=np.float64) for a in parts.values())
        return float(np.abs(value - whole).max() / scale)

    with np.errstate(over="ignore", invalid="ignore"):
        low, high = residual(fp32, total), residual(fp64, reference)
    if not np.isfinite([low, high]).all():
        return invalid
    return {"fp32_residual": low, "fp64_residual": high, "passed": high <= SPLIT_LIMIT}


def _stress_matrix(result):
    stress = np.asarray(result["stress"], dtype=np.float64)
    if stress.shape != (1, 3, 3):
        raise ValueError("expected one stress matrix per component")
    return stress[0].tolist() if np.isfinite(stress).all() else None


def _split_stress(program, cases, frames):
    from turbomace import load

    for name, part in _stress_programs(program):
        for precision in ("fp64", "fp32"):
            model = load(part, device="cpu", precision=precision, radial="exact")
            for label, atoms in cases:
                frames[label][precision][name] = _stress_matrix(model.compute([atoms]))
            del model
    for row in frames.values():
        row.update(_stress_residuals(**row))
    return {"limit": SPLIT_LIMIT, "frames": frames,
            "passed": bool(frames) and all(row["passed"] for row in frames.values())}


def run(program, device, radial, precision="fp32", spline_tol=1e-7, spline_mem_budget=None, *,
        round_embedding=None, round_weights=None, nearby=False, holdout=False, require_table=None,
        split_stress=False):
    from turbomace import load
    from turbomace._hip_backend import canonical_device
    from turbomace.reference.executor import compute_atoms

    if "polar" not in program.meta:
        raise ValueError("expected an exported MACE-POLAR model")
    if split_stress and ((device, precision, radial) != ("cpu", "fp32", "exact")
                         or round_weights is not None or round_embedding is not None):
        raise ValueError("--split-stress requires unmodified CPU fp32 exact evaluation")
    if not np.isfinite(spline_tol) or spline_tol <= 0:
        raise ValueError("spline_tol must be finite and positive")
    if require_table is not None:
        backend = canonical_device(str(device)).partition(":")[0]
        if radial != "spline" or require_table not in TABLES.get(backend, ()):
            raise ValueError(f"--require-table needs --radial spline and a supported table format on {backend}")
    probe = program
    cast = None
    storage = None
    if round_weights is not None:
        if round_embedding is not None:
            raise ValueError("choose either --round-embedding or --round-weights")
        if (device, precision, radial) != ("cpu", "fp64", "exact"):
            raise ValueError("--round-weights requires --device cpu --precision fp64 --radial exact")
        probe, storage = _round_weights(program, round_weights)
    elif round_embedding is not None:
        if (device, precision, radial) != ("cpu", "fp64", "exact"):
            raise ValueError("--round-embedding requires --device cpu --precision fp64 --radial exact")
        probe, cast = _round_embedding(program, round_embedding)
    model = load(probe, device=device, precision=precision, radial=radial,
                 spline_tol=spline_tol, spline_mem_budget=spline_mem_budget)
    rows = {}
    if nearby and holdout:
        raise ValueError("choose either --nearby or --holdout")
    cases = list(holdout_cells() if holdout else compressed_cells())
    if nearby:
        cases.extend(nearby_cells())
    split_frames = {}
    failed_frames = []
    for label, atoms in cases:
        ref = compute_atoms(program, [atoms])
        actual = model.compute([atoms])
        rows[label] = compare(actual, ref, len(atoms))
        if split_stress:
            split_frames[label] = {"fp32": {}, "fp64": {}, "total": _stress_matrix(actual),
                                   "reference": _stress_matrix(ref)}
        # A later preparation can hide a fallback. Retain the first bad report.
        current = _radial_path(model, radial, require_table)
        if not failed_frames:
            path = dict(current, reported_frame=label)
        if not current["passed"]:
            failed_frames.append(label)
    path["failed_frames"] = failed_frames
    failures = {k: sum(not row[k]["passed"] for row in rows.values()) for k in LIMITS}
    report = {"device": device, "precision": precision, "radial": radial, "oracle": "reference-fp64",
              "panel": "holdout" if holdout else "nearby" if nearby else "standard",
              "embedding_cast": cast, "weight_storage": storage, "radial_check": path, "contract": "FP32_CONTRACT",
              "limits": LIMITS, "frames": rows,
              "failures": failures, "passed": path["passed"] and not any(failures.values())}
    if split_stress:
        del model
        report["split_stress"] = _split_stress(program, cases, split_frames)
        report["passed"] = report["passed"] and report["split_stress"]["passed"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="exported MACE-POLAR .tmace file")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "fp64"), default="fp32",
                        help="native precision. Both runs check the same fp32 limits")
    parser.add_argument("--radial", choices=("exact", "spline"), default="exact")
    parser.add_argument("--require-table", choices=sorted({m for tables in TABLES.values() for m in tables}),
                        help="fail if any operator on any frame uses a different spline format, without forcing it")
    control = parser.add_mutually_exclusive_group()
    control.add_argument("--split-stress", action="store_true",
                         help="CPU fp32 exact only. Resolve the strain derivative by energy contribution")
    control.add_argument("--round-embedding", choices=("H", "O", "HO"),
                         help="CPU fp64 exact only. Round these h0 rows to fp32 in a copy and keep the reference intact")
    control.add_argument("--round-weights", choices=WEIGHT_MODES,
                         help="CPU fp64 exact only. Round all fp64 tensors with an optional scaled integer residual")
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--nearby", action="store_true", help="include 12 displacements around rattle-0.02-seed-2")
    frames.add_argument("--holdout", action="store_true", help="evaluate only the 64 separate validation frames")
    parser.add_argument("--spline-tol", type=float, default=1e-7)
    parser.add_argument("--spline-mem-budget", type=int, help="coefficient limit in bytes per radial operator")
    parser.add_argument("--output", type=Path, help="write all frame errors as JSON")
    args = parser.parse_args(argv)
    from turbomace import Program

    from bench.suite import _file_hash

    digest = _file_hash(args.model)
    report = run(Program.load(str(args.model)), args.device, args.radial, args.precision,
                 args.spline_tol, args.spline_mem_budget, round_embedding=args.round_embedding,
                 round_weights=args.round_weights, nearby=args.nearby, holdout=args.holdout,
                 require_table=args.require_table, split_stress=args.split_stress)
    report["model_sha256"] = digest
    if args.device == "cpu":
        from turbomace import _isa

        # A requested TM_ISA can fall back, and local native builds still call
        # the selected module "base". Record the code used by this process.
        report["cpu_isa"] = _isa.name
        report["cpu_compile_features"] = getattr(_isa.cpu, "cpu_compile_features", None)
        report["cpu_extension_sha256"] = _file_hash(_isa.cpu.__file__)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    path = report["radial_check"]
    print(f"{args.precision} {args.radial} vs reference-fp64  limits {report['contract']}")
    if args.split_stress:
        split = report["split_stress"]
        bad = sum(not row["passed"] for row in split["frames"].values())
        print(f"stress components  {bad}/{len(split['frames'])} invalid  fp64 sum limit {split['limit']:.6g}")
    if report["embedding_cast"] is not None:
        print(f"rounded h0 rows for {args.round_embedding} to fp32, "
              f"largest coefficient change {report['embedding_cast']['peak_cast_shift']:.6g}")
    if report["weight_storage"] is not None:
        info = report["weight_storage"]
        print(f"weight control {info['mode']}  {info['payload_bytes']} payload bytes "
              f"from {info['original_tensor_bytes']} original tensor bytes")
    if path["spline_table_bytes"] is not None:
        print(f"spline coefficients {path['spline_table_bytes']} bytes  {path['operators']}")
    if not path["passed"]:
        requested = args.require_table or args.radial
        print(f"FAILED to verify {requested} evaluation for every radial operator at {path['reported_frame']}. "
              "Check the engine notices and rebuild the native extension if the report lacks radial entries.")
    for key in LIMITS:
        frames = report["frames"]
        errors = {name: row[key]["scaled_error"] for name, row in frames.items()}
        worst = max(errors, key=lambda name: np.inf if errors[name] is None else errors[name])
        error = errors[worst]
        value = "nonfinite" if error is None else f"{error:.6g}"
        print(f"{key}  {report['failures'][key]}/{len(frames)} failed  worst scaled error {value} at {worst}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
