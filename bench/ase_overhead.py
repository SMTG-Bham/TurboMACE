"""Per-call overhead on small cells: the ASE calculator against ``TurboMACE.compute`` and the bare engine.

Many short calls on a small structure (geometry optimisation of a molecule, phonon displacements, MC moves) are
limited by everything around the engine, not the engine. For rattled SrTiO3 supercells of a few sizes this times,
per call, with the positions moved before every call (so every path recomputes):

* ``engine``: ``compute_graph`` on a graph built once and kept by ``device_graph`` (the floor: no neighbour list,
  no Python wrapping);
* ``compute``: ``TurboMACE.compute([atoms])`` (neighbour list, batching, result arrays);
* ``ase``: ``atoms.get_forces()`` + ``get_stress()`` through ``TurboMACECalculator`` (default skin, so the list is
  reused while it can be).

    python -m bench.ase_overhead --model omat.tmace --device cpu --sizes 1,2,3 --calls 200 --output ase.json

Use ``--moving`` for the CUDA deforming-cell benchmark. Compare the host graph, resident device graph, prepared
integer images and ASE calculator on identical frames, including the first call and neighbour-list setup.

    python -m bench.ase_overhead --model mpa0.tmace --device cuda --moving --sizes 2,8,20 --calls 40
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time

import numpy as np


def srtio3(cells):
    from ase import Atoms

    unit = Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=np.eye(3) * 3.905, pbc=True)
    atoms = unit * (cells, cells, cells)
    atoms.rattle(0.02, seed=0)
    return atoms


def per_call_ms(fn, atoms, calls, warm=5):
    rng = np.random.default_rng(0)
    base = atoms.positions.copy()
    for _ in range(warm):
        atoms.positions = base + rng.normal(scale=1e-3, size=base.shape)
        fn()
    ts = []
    for _ in range(calls):
        atoms.positions = base + rng.normal(scale=1e-3, size=base.shape)
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    atoms.positions = base
    return 1e3 * statistics.median(ts)


def _save(args, rows, **extra):
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump({"args": vars(args), "host": platform.node(), "rows": rows, **extra}, fh, indent=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a .tmace file that covers Sr, Ti and O")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--precision", default="fp64", choices=("fp32", "fp64"))
    ap.add_argument("--sizes", default="1,2,3", help="SrTiO3 repeats per direction (default 1,2,3: 5, 40, 135 atoms)")
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--moving", action="store_true", help="compare CUDA topology reuse on a deforming cell")
    ap.add_argument("--output")
    args = ap.parse_args(argv)
    if args.moving and (not args.device.startswith("cuda") or args.calls < 2):
        ap.error("--moving requires --device cuda and at least two calls")

    import turbomace
    from turbomace.ase import TurboMACECalculator
    from turbomace.neighbors import build_graph

    tm = turbomace.load(args.model, device=args.device, precision=args.precision)
    rows = []
    sizes = [int(s) for s in args.sizes.split(",")]
    if args.moving:
        import torch
        from bench.moving_graph_777 import moving, validate

        with torch.cuda.device(tm.device):
            validation = validate(tm)
            for cells in sizes:
                rows.extend(moving(tm, cells, args.calls, include_ase=True))
        _save(args, rows, validation=validation)
        return 0

    for cells in sizes:
        atoms = srtio3(cells)
        graph, gcells, gpbc = build_graph([atoms], tm.r_max, tm.species_of)
        dg = tm.device_graph(graph)  # kept on the device with a graph version: each call copies only the positions

        def engine_call():
            dg.positions = atoms.positions
            tm.compute_graph(dg, forces=True, virial=True, cells=gcells, pbc=gpbc)

        engine = per_call_ms(engine_call, atoms, args.calls)
        compute = per_call_ms(lambda: tm.compute([atoms]), atoms, args.calls)
        calc_atoms = atoms.copy()
        calc_atoms.calc = TurboMACECalculator(tm)

        def ase_call():
            calc_atoms.positions = atoms.positions
            calc_atoms.get_forces()
            calc_atoms.get_stress()

        ase = per_call_ms(ase_call, atoms, args.calls)
        row = {"atoms": len(atoms), "engine_ms": round(engine, 4), "compute_ms": round(compute, 4),
               "ase_ms": round(ase, 4), "compute_over_engine_ms": round(compute - engine, 4),
               "ase_over_compute_ms": round(ase - compute, 4)}
        rows.append(row)
        print("ASEBENCH", json.dumps(row), flush=True)
    print(f"{args.device} {args.precision}, median of {args.calls} calls, positions moved before each call")
    print(f"{'atoms':>6s} {'engine ms':>10s} {'compute ms':>11s} {'ase ms':>9s} {'compute-engine':>15s} {'ase-compute':>12s}")
    for r in rows:
        print(f"{r['atoms']:6d} {r['engine_ms']:10.3f} {r['compute_ms']:11.3f} {r['ase_ms']:9.3f} "
              f"{r['compute_over_engine_ms']:15.3f} {r['ase_over_compute_ms']:12.3f}")
    _save(args, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
