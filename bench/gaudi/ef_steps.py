"""Energy, forces and stress steps of turbomace.gaudi.GaudiModel on the G0 fixtures: accuracy against the
CPU references and step times (Gaudi report linked from docs/guide/gaudi.md, "Energy and forces").

    python bench/gaudi/ef_steps.py [CASE ...] [--radial-path auto|R0|R1] [--steps 4]

CASE defaults to mp0_ops_108 mp0_864 mp0_10976 mp0_97556 (build/gaudi/fixtures, written by
``python -m bench.gaudi_fixtures``). Prints one JSON line per case: errors per reference mode, the
radial path chosen per conv and every step time (the first includes recipe compilation).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cases", nargs="*", default=["mp0_ops_108", "mp0_864", "mp0_10976", "mp0_97556"])
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "build", "gaudi", "fixtures"))
    ap.add_argument("--radial-path", default="auto")
    ap.add_argument("--steps", type=int, default=4)
    args = ap.parse_args()
    from ase import Atoms

    from turbomace.gaudi import GaudiModel

    model = GaudiModel(os.path.join(args.fixtures, "mp0_medium.tmace"), radial_path=args.radial_path)
    for case in args.cases:
        z = np.load(os.path.join(args.fixtures, case + ".npz"))
        atoms = Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0])
        times = []
        for _ in range(args.steps):
            t = time.perf_counter()
            r = model.compute(atoms)
            times.append(time.perf_counter() - t)
        n = len(atoms)
        out = {"case": case, "atoms": n, "edges": model.g["E"], "radial_path": args.radial_path,
               "r1": [c.r1 for c in model.conv_list], "step_s": [round(t, 5) for t in times],
               "atom_steps_per_s": round(n / min(times[1:] or times))}
        for ref in ("cpu_fp64_exact", "cpu_fp64_spline", "cpu_fp32_spline"):
            if f"ref/{ref}/energy" in z:
                out[ref] = {"energy_per_atom": abs(r["energy"] - z[f"ref/{ref}/energy"].sum()) / n,
                            "force_max": float(np.abs(r["forces"] - z[f"ref/{ref}/forces"]).max()),
                            "stress_max": float(np.abs(r["stress"] - z[f"ref/{ref}/stress"].reshape(3, 3)).max())}
        print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
