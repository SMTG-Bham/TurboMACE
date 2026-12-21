"""Host timeline of one GaudiModel step, without extra syncs: when each phase starts and returns (#153).

    python bench/gaudi/host_timeline.py CASE [--warmup 3]

CASE is a fixture in ``build/gaudi/fixtures``. Shows where the host spends a step (graph, uploads, launches,
the final sync) and how many launches it issues; the device works asynchronously behind it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PHASES = ("_graph", "_species_values", "_run", "_sender_arrays", "_forces", "_finish")
RUNTIME_PHASES = ("neighbors", "graph_prep_last", "sync")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case")
    ap.add_argument("--fixtures", default=os.path.join(ROOT, "build", "gaudi", "fixtures"))
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args(argv)
    from ase import Atoms

    from turbomace.gaudi import GaudiModel

    z = np.load(os.path.join(args.fixtures, args.case + ".npz"))
    at = Atoms(numbers=z["numbers"], positions=z["positions"], cell=z["cells"][0], pbc=z["pbcs"][0])
    m = GaudiModel(os.path.join(args.fixtures, "mp0_medium.tmace"))
    for _ in range(args.warmup):
        m.compute(at)
    marks = []

    def wrap(obj, name):
        f = getattr(obj, name, None)
        if f is None:
            return

        def g(*a, **k):
            marks.append((name + " start", time.perf_counter()))
            r = f(*a, **k)
            marks.append((name + " end", time.perf_counter()))
            return r

        setattr(obj, name, g)

    for n in MODEL_PHASES:
        wrap(m, n)
    rt = m.rt
    for n in RUNTIME_PHASES:
        wrap(rt, n)
    launches = [0]
    orig = rt.launch

    def counted(*a, **k):
        launches[0] += 1
        return orig(*a, **k)

    rt.launch = counted
    for _ in range(2):  # keep the second step
        marks.clear()
        launches[0] = 0
        t0 = time.perf_counter()
        m.compute(at)
        t1 = time.perf_counter()
    print(f"{args.case}: {len(at)} atoms, step {1e3 * (t1 - t0):.2f} ms, {launches[0]} separate launches")
    for name, t in marks:
        print(f"  {1e3 * (t - t0):8.2f} ms  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
