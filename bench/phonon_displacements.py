"""Finite-displacement strategies of ``turbomace.phonons.Phonons`` on the same crystals: every displacement, only those
that crystal symmetry does not relate (#1061), grouped ones, and grouped ones with truncated supports (#1060).

``python -m bench.phonon_displacements MODEL.tmace [--device cuda] [--structures si mgo] [--supercells 2 4]``
``python -m bench.phonon_displacements MODEL.tmace --structure LARGE_CELL.extxyz --supercells 1 --strategies all hops2``

For each crystal and N x N x N supercell, the strategies run in turn ``--repeats`` times after one warm-up, in an order
that reverses every round. Reports the median and shortest wall time of ``Phonons.run`` (planning, forces and ASE's
analysis), the structures evaluated and, against the first strategy, the largest differences in force constants and in
phonon energies (at random wave vectors away from Gamma) and the change in the harmonic heat capacity. ``coloring``
and ``hops`` group only the atoms of one large input cell. The peak memory of the process (``peak_rss_mib``) belongs to
a strategy when it runs alone. Writes JSON with --json.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time

import numpy as np

STRATEGIES = {"all": {}, "symmetry": dict(symmetry=True), "coloring": dict(coloring=True),
              "both": dict(symmetry=True, coloring=True), "hops3": dict(coloring=True, coloring_hops=3),
              "hops2": dict(coloring=True, coloring_hops=2)}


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


def heat_capacity(energies, temperature=300.):
    """Harmonic heat capacity per mode in k_B, over the real modes above 0.05 meV (``energies`` in eV)."""
    from ase.units import kB

    x = energies[energies > 5e-5] / (kB * temperature)
    return float(np.sum((x / (2 * np.sinh(x / 2)))**2)) / energies.size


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
    for s, (result, _) in last.items():
        if result.failed:
            raise RuntimeError(f"{name}, {s}: {result.error}")
    q = np.random.default_rng(0).uniform(.1, .5, (args.qpoints, 3))
    energies = {s: last[s][0].band_structure(q) for s in strategies}
    reference, exact = last[strategies[0]][0], energies[strategies[0]]
    rows = []
    for s in strategies:
        result, stats = last[s]
        rows.append(dict(
            structure=name, atoms=len(atoms), supercell=supercell, strategy=s,
            seconds=statistics.median(seconds[s]), seconds_min=min(seconds[s]), evaluations=stats.evaluations,
            colored_columns=stats.colored_columns, color_groups=stats.color_groups, rebuilt=stats.rebuilt,
            force_constant_error=float(np.abs(result.get_force_constants() - reference.get_force_constants()).max()),
            energy_error_mev=float(1e3 * np.abs(energies[s] - exact).max()), estimated_error=result.coloring_error,
            heat_capacity_error=heat_capacity(energies[s]) / heat_capacity(exact) - 1))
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
    p.add_argument("--qpoints", type=int, default=20, help="wave vectors of the energy differences")
    p.add_argument("--json")
    args = p.parse_args(argv)
    if min(args.repeats, args.qpoints, *args.supercells) < 1:
        p.error("repeats, qpoints and supercells must be positive")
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
                      f"dC {row['force_constant_error']:.1e} eV/A^2  dE {row['energy_error_mev']:.1e} meV  "
                      f"Cv(300 K) {100 * row['heat_capacity_error']:+.2f}%", flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(f"peak memory of this process: {peak / (1 << 20):.0f} MiB")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(model=args.model, device=args.device, precision=args.precision, delta=args.delta,
                           repeats=args.repeats, rows=rows, peak_rss_mib=peak / (1 << 20)), f, indent=1)


if __name__ == "__main__":
    main()
