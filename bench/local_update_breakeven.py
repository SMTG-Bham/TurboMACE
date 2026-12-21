"""Preparation break-even of CUDA local updates for different mobile-site distributions (#1025, from #877).

``model.prepare_local_updates(atoms, mobile)`` evaluates a fixed background once and then recomputes only the region
the mobile sites can affect. This script compares it with a resident full graph built with the same displacement
bound (``r_max + 2 * max_displacement``), for mobile sets of different size and spread on Si 32,768 or BaTiO3 20,480:
one site, adjacent clusters, scattered sites, a line and two separated clusters. For each set it records

* preparation time (local: ``prepare_local_updates``; full: graph build, upload and the first call),
* the median warm call (random displacements of the mobile sites within the bound),
* the break-even number of calls, (local preparation - full preparation) / (full call - local call),
* the region size (sites whose inputs are recomputed) and whether the full-graph fallback was taken,
* the largest energy and force differences against the full graph on the same displaced positions.

    python -m bench.local_update_breakeven $TM_REPEATED_MPA0 --precision fp64 mixed --output local.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import numpy as np

LIMIT = 0.16


def structure(name):
    from ase import Atoms
    from ase.build import bulk

    if name == "si32768":
        at = bulk("Si", "diamond", a=5.43, cubic=True) * (16, 16, 16)
    else:
        unit = Atoms("BaTiO3", cell=np.eye(3) * 4.0, pbc=True,
                     scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
        at = unit * (16, 16, 16)
    at.rattle(0.02, seed=877)
    return at


def mobile_sets(atoms, seed=877):
    """(label, indices) for each distribution."""
    x = atoms.positions
    centre = np.argmin(np.linalg.norm(x - atoms.cell.array.sum(0) / 2, axis=1))
    d = atoms.get_distances(centre, np.arange(len(atoms)), mic=True)
    near = np.argsort(d)
    rng = np.random.default_rng(seed)
    far = atoms.get_distances(centre, np.arange(len(atoms)), mic=True)
    other = int(np.argmax(far))
    d2 = atoms.get_distances(other, np.arange(len(atoms)), mic=True)
    line = np.flatnonzero((np.abs(x[:, 1] - x[centre, 1]) < 0.5) & (np.abs(x[:, 2] - x[centre, 2]) < 0.5))
    line = line[np.argsort(np.abs(x[line, 0] - x[centre, 0]))][:16]
    sets = [("1 site", near[:1])]
    sets += [(f"{k} adjacent", near[:k]) for k in (8, 32, 128)]
    sets += [(f"{k} scattered", rng.choice(len(atoms), size=k, replace=False)) for k in (2, 8, 32)]
    sets += [(f"line of {len(line)}", line), ("2 clusters of 4", np.r_[near[:4], np.argsort(d2)[:4]])]
    return [(label, np.sort(np.asarray(ix, dtype=np.int64))) for label, ix in sets]


def run(path, precision, name, calls):
    import torch

    from turbomace import load
    from turbomace._local_updates import _region
    from turbomace.neighbors import build_graph

    atoms = structure(name)
    model = load(path, device="cuda", precision=precision)
    model.compute(atoms, forces=True, stress=True)  # tables and kernels
    rows = []
    rng = np.random.default_rng(1)
    for label, mobile in mobile_sets(atoms):
        displacements = [rng.uniform(-1, 1, (len(mobile), 3)) * (0.9 * LIMIT / np.sqrt(3)) for _ in range(calls)]
        origin = atoms.positions[mobile]

        # full: a resident graph with the same reach, positions edited in place
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        graph, *_ = build_graph([atoms], model.r_max + 2 * LIMIT + 1.e-9, model.species_of)
        device = model.device_graph(graph, repeated=False)
        device.positions = graph.positions.copy()
        model.compute_graph(device)
        torch.cuda.synchronize()
        prep_full = time.perf_counter() - t0

        def full(dx):
            device.positions[mobile] = origin + dx
            return model.compute_graph(device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        local = model.prepare_local_updates(atoms, mobile, max_displacement=LIMIT)
        torch.cuda.synchronize()
        prep_local = time.perf_counter() - t0

        def timed(fn):
            for dx in displacements[:5]:
                fn(dx)
            out = []
            for dx in displacements:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(dx)
                torch.cuda.synchronize()
                out.append(time.perf_counter() - t0)
            return statistics.median(out)

        t_full = timed(full)
        t_local = timed(lambda dx: local(origin + dx))
        a, b = local(origin + displacements[0]), full(displacements[0])
        # The region prepare_local_updates recomputes per call (the same rule as its own fallback test).
        _, ix, edges = _region(graph, mobile.astype(np.intp), model.r_max, LIMIT)
        partial = bool(len(ix) * 4 < 3 * len(atoms) and edges.any())
        saving = t_full - t_local
        row = {"structure": name, "atoms": len(atoms), "precision": precision, "mobile": label,
               "n_mobile": int(len(mobile)), "region_sites": int(len(ix)), "region_edges": int(edges.sum()),
               "partial": partial,
               "prep_local_ms": 1e3 * prep_local, "prep_full_ms": 1e3 * prep_full,
               "call_local_ms": 1e3 * t_local, "call_full_ms": 1e3 * t_full,
               "speedup": t_full / t_local,
               "break_even_calls": (prep_local - prep_full) / saving if saving > 0 else None,
               "de_per_atom": abs(float(np.asarray(a["energy"]).sum()) - float(np.asarray(b["energy"]).sum())) / len(atoms),
               "df": float(np.max(np.abs(np.asarray(a["forces"]) - np.asarray(b["forces"]))))}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="MPA-0 or MP-0 medium .tmace")
    ap.add_argument("--precision", nargs="+", default=["fp64"], choices=("fp32", "mixed", "fp64"))
    ap.add_argument("--structures", nargs="+", default=["si32768", "bto20480"], choices=("si32768", "bto20480"))
    ap.add_argument("--calls", type=int, default=40)
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    import torch  # noqa: F401  (import order under CUDA)

    rows = []
    for precision in args.precision:
        for name in args.structures:
            rows += run(args.model, precision, name, args.calls)
            if args.output:
                with open(args.output, "w") as f:
                    json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
