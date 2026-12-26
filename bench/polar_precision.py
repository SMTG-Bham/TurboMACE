"""Check MACE-POLAR fp32 on compressed periodic H/O cells against the fp64 reference executor.

Run from the checkout with an exported model, for example
python -m bench.polar_precision --model polar-L.tmace --output polar-precision.json
"""

import argparse
import json
from pathlib import Path

import numpy as np


# Scaled as in tests/support/polar_cases.check(rel=True), checked against FP32_CONTRACT.
LIMITS = {"energy_per_atom": 2e-5, "forces": 2e-4, "stress": 2e-5}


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


def run(program, device, radial):
    from turbomace import load
    from turbomace.reference.executor import compute_atoms

    if "polar" not in program.meta:
        raise ValueError("expected an exported MACE-POLAR model")
    model = load(program, device=device, precision="fp32", radial=radial)
    rows = {}
    for label, atoms in compressed_cells():
        ref = compute_atoms(program, [atoms])
        rows[label] = compare(model.compute([atoms]), ref, len(atoms))
    failures = {k: sum(not row[k]["passed"] for row in rows.values()) for k in LIMITS}
    return {"device": device, "precision": "fp32", "radial": radial, "oracle": "reference-fp64",
            "limits": LIMITS, "frames": rows, "failures": failures, "passed": not any(failures.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="exported MACE-POLAR .tmace file")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--radial", choices=("exact", "spline"), default="exact")
    parser.add_argument("--output", type=Path, help="write all frame errors as JSON")
    args = parser.parse_args(argv)
    from turbomace import Program

    from bench.suite import _file_hash

    digest = _file_hash(args.model)
    report = run(Program.load(str(args.model)), args.device, args.radial)
    report["model_sha256"] = digest
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
