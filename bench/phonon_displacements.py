"""Finite-displacement strategies of ``turbomace.phonons.Phonons`` on the same crystals: every displacement, only those
that crystal symmetry does not relate (#1061), and grouped ones.

``python -m bench.phonon_displacements MODEL.tmace [--device cuda] [--structures si mgo] [--supercells 2 4]``

For each crystal and N x N x N supercell, the strategies run in turn ``--repeats`` times after one warm-up, in an order
that reverses every round. Reports the median and shortest wall time of ``Phonons.run`` (planning, forces and ASE's
analysis), the structures evaluated, and the largest difference in force constants and in phonon energies (at 20 wave
vectors away from Gamma) from evaluating every displacement. Writes JSON with --json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

STRATEGIES = {"all": {}, "symmetry": dict(symmetry=True), "coloring": dict(coloring=True),
              "both": dict(symmetry=True, coloring=True)}


def structures():
    """Ideal crystals of the five types that #1061 counts, near the lattice constants of the MACE-MP models."""
    from ase import Atoms
    from ase.build import bulk
    from ase.spacegroup import crystal

    rutile = crystal(["Ti", "O"], [(0, 0, 0), (0.305, 0.305, 0)], spacegroup=136, cellpar=[4.65, 4.65, 2.97, 90, 90, 90])
    return {
        "si": bulk("Si", "diamond", a=5.46),
        "mgo": bulk("MgO", "rocksalt", a=4.25),
        "srtio3": Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                        cell=[3.94] * 3, pbc=True),
        "rutile": Atoms(rutile.numbers, positions=rutile.positions, cell=rutile.cell, pbc=True),
        "zno": bulk("ZnO", "wurtzite", a=3.28, c=5.28, u=0.379),
    }


def compare(model, name, atoms, supercell, strategies, args):
    """One row per strategy; the first is the reference of the errors."""
    from turbomace.phonons import Phonons

    options = dict(supercell=(supercell,) * 3, delta=args.delta, max_batch=args.max_batch)
    Phonons(model, symmetry=True, **options).run(atoms)  # allocator, tables and threads
    seconds, last = {s: [] for s in strategies}, {}
    for r in range(args.repeats):
        for s in strategies if r % 2 == 0 else strategies[::-1]:
            started = time.perf_counter()
            last[s] = Phonons(model, **options, **STRATEGIES[s]).run(atoms, return_stats=True)
            seconds[s].append(time.perf_counter() - started)
    q = np.random.default_rng(0).uniform(.1, .5, (20, 3))
    reference = last[strategies[0]][0]
    rows = []
    for s in strategies:
        result, stats = last[s]
        rows.append(dict(
            structure=name, atoms=len(atoms), supercell=supercell, strategy=s,
            seconds=statistics.median(seconds[s]), seconds_min=min(seconds[s]), evaluations=stats.evaluations,
            colored_columns=stats.colored_columns, color_groups=stats.color_groups, rebuilt=stats.rebuilt,
            force_constant_error=float(np.abs(result.get_force_constants() - reference.get_force_constants()).max()),
            energy_error_mev=float(1e3 * np.abs(result.band_structure(q) - reference.band_structure(q)).max())))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("fp32", "fp64"), default="fp64")
    p.add_argument("--structures", nargs="+", choices=list(structures()), default=list(structures()))
    p.add_argument("--structure", help="an ASE-readable crystal, instead of the built-in ones")
    p.add_argument("--supercells", type=int, nargs="+", default=[2, 4], help="N of each N x N x N supercell")
    p.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=["all", "symmetry"])
    p.add_argument("--delta", type=float, default=.01, help="displacement in Angstrom")
    p.add_argument("--max-batch", type=int, help="displaced structures per compute call")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--json")
    args = p.parse_args(argv)
    if args.repeats < 1 or min(args.supercells) < 1:
        p.error("repeats and supercells must be positive")
    from turbomace import load

    model = load(args.model, device=args.device, precision=args.precision)
    if args.structure:
        from ase.io import read

        crystals = {args.structure: read(args.structure)}
    else:
        crystals = {name: structures()[name] for name in args.structures}
    rows = []
    for name, atoms in crystals.items():
        for n in args.supercells:
            for row in compare(model, name, atoms, n, args.strategies, args):
                rows.append(row)
                print(f"{name:8s} {n}x{n}x{n} {row['atoms'] * n**3:5d} atoms  {row['strategy']:9s} "
                      f"{row['evaluations']:4d} structures  {row['seconds']:8.3f} s (min {row['seconds_min']:.3f})  "
                      f"dC {row['force_constant_error']:.1e} eV/A^2  dE {row['energy_error_mev']:.1e} meV", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(model=args.model, device=args.device, precision=args.precision, delta=args.delta,
                           repeats=args.repeats, rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
