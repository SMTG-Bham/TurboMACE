"""Run GaudiModel on the G0 fixtures and compare every step with the CPU references.

    python bench/gaudi/ef_steps.py [CASE ...] [--radial-path auto|R0|R1] [--steps 4]

CASE defaults to mp0_ops_108 mp0_864 mp0_10976 mp0_97556 (build/gaudi/fixtures, written by
``python -m bench.gaudi_fixtures``). Prints one JSON line per case with worst errors per reference
mode, the radial path chosen per conv and every step time (the first includes recipe compilation).
Returns nonzero for an accuracy failure or a change in any output between identical calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# The G2 limits used in tests/backends/gaudi/test_gaudi.py, in eV/atom, eV/Å and eV/Å³.
LIMITS = np.array([2.e-5, 2.e-4, 2.e-5])


def structure(z):
    """Read one structure. The synthetic residual fixture is a batch for a different program."""
    from ase import Atoms

    n = len(z["numbers"])
    if (not n or z["cells"].shape != (1, 3, 3) or z["pbcs"].shape != (1, 3)
            or z["system"].shape != (n,) or np.any(z["system"] != 0)):
        raise ValueError("expected a nonempty single-system fixture")
    return Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0])


def outputs(result, n, stress=True, ref=None):
    """Validate before subtracting. Never broadcast an incomplete batch or miss a NaN in max()."""
    keys = [("energy", ()), ("forces", (n, 3))]
    if stress:
        keys.append(("stress", (3, 3)))
    values = []
    for key, shape in keys:
        batched = ref is not None and key != "forces"
        if batched:
            shape = (1, *shape)
        if ref:
            key = f"ref/{ref}/{key}"
        value = np.asarray(result.get(key))
        if value.shape != shape or value.dtype not in (np.float32, np.float64) or not np.isfinite(value).all():
            raise ValueError(f"expected finite {key} of shape {shape}")
        values.append(value[0] if batched else value)
    return values


def errors(a, b, n):
    diff = [abs(float(a[0]) - float(b[0])) / n]
    diff.extend(float(np.max(np.abs(x - y))) for x, y in zip(a[1:], b[1:]))
    if not np.isfinite(diff).all():
        raise ValueError("non-finite output difference")
    return diff


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="*", default=["mp0_ops_108", "mp0_864", "mp0_10976", "mp0_97556"])
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "build", "gaudi", "fixtures"))
    ap.add_argument("--radial-path", choices=("auto", "R0", "R1"), default="auto")
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args(argv)
    if args.steps < 1:
        ap.error("--steps must be positive")
    from turbomace.gaudi import GaudiModel

    model = GaudiModel(os.path.join(args.fixtures, "mp0_medium.tmace"), radial_path=args.radial_path)
    failed = False
    for case in args.cases:
        with np.load(os.path.join(args.fixtures, case + ".npz")) as z:
            atoms = structure(z)
            n = len(atoms)
            modes = ["cpu_fp64_spline", "cpu_fp32_spline"]
            if n <= 20000 or any(k.startswith("ref/cpu_fp64_exact/") for k in z.files):
                modes.append("cpu_fp64_exact")
            refs = {ref: outputs(z, n, ref=ref) for ref in modes}
        worst = {ref: np.zeros(3) for ref in refs}
        times, first, identical = [], None, True
        for _ in range(args.steps):
            t = time.perf_counter()
            r = model.compute(atoms)
            times.append(time.perf_counter() - t)
            values = outputs(r, n)
            if first is None:
                first = [x.copy() for x in values]
            else:
                identical &= all(np.array_equal(x, y) for x, y in zip(first, values))
            for ref, cpu in refs.items():
                worst[ref] = np.maximum(worst[ref], errors(values, cpu, n))
        parity = all(np.all(delta < LIMITS) for delta in worst.values())
        failed |= not parity or not identical
        out = {"case": case, "atoms": n, "edges": int(model.g["E"]), "live_edges": int(model.g["E_real"]),
               "radial_path": args.radial_path,
               "r1": [c.r1 for c in model.conv_list], "step_s": times,
               "atom_steps_per_s": round(n / min(times[1:])) if args.steps > 1 else None, "parity": parity,
               "identical": identical if args.steps > 1 else None}
        for ref, (e, f, s) in worst.items():
            out[ref] = {"energy_per_atom": e, "force_max": f, "stress_max": s}
        print(json.dumps(out, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
