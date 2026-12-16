"""Phonons at selected q-points in the smallest supercells against one diagonal supercell (#782).

Silicon (diamond, 5.43 A, primitive cell) with a ``.tmace`` model on the CPU. Every plan displaces each atom of one
primitive cell by +-``--delta`` along x, y and z in each of its supercells; forces are batched up to ``--max-atoms``
atoms per call. Times include building the cells, the force calls and the Fourier transform. The reference is
:class:`turbomace.phonons.CommensuratePhonons` with ``plan="diagonal"``: the same displacements in one diagonal cell
commensurate with every requested point (the cell :class:`turbomace.phonons.Phonons` would need).

Cases:

* ``grid-N``: the nonzero points of the 5 x 5 x 5 grid in N/4 groups of the four nonzero multiples of a point
  (#782's table: 4, 16, 48 and 124 points), without and with symmetry;
* ``path``: the commensurate points with denominator ``--path-denominator`` on the fcc path Gamma-X-W-K-Gamma-L
  (a band structure at those points only);
* ``mesh``: every point of the ``--mesh`` grid (energies on that mesh, as a DOS would sample it).

The rows report the cells, atoms evaluated, the median wall time over ``--repeats`` alternating pairs after one
warm-up pair, and the largest energy difference from the diagonal plan.

    python -m bench.phonon_commensurate MODEL.tmace --threads 6 --output bench/results/phonon-commensurate.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from itertools import product

import numpy as np


def grid_groups(count):
    """``count`` points of the 5^3 grid: the nonzero multiples of count/4 points, in lexicographic order."""
    seen, out = set(), []
    for v in product(range(5), repeat=3):
        if not any(v) or v in seen:
            continue
        orbit = [tuple((k * x) % 5 for x in v) for k in range(1, 5)]
        seen.update(orbit)
        out += [np.array(o) / 5 for o in orbit]
        if len(out) >= count:
            break
    return out[:count]


def path_points(atoms, denominator):
    """Commensurate points with the given denominator on the fcc path G-X-W-K-G-L (scaled coordinates)."""
    special = atoms.cell.bandpath("GXWKGL", npoints=0).special_points
    labels = "GXWKGL"
    out = []
    for a, b in zip(labels, labels[1:]):
        qa, qb = np.array(special[a]), np.array(special[b])
        for k in range(48 + 1):
            q = qa + (qb - qa) * k / 48
            if np.allclose(q * denominator, np.rint(q * denominator), atol=1e-9):
                key = tuple(np.round(q * denominator).astype(int))
                if all(key != tuple(np.round(p * denominator).astype(int)) for p in out):
                    out.append(np.rint(q * denominator) / denominator)
    return out


def timed(calc, atoms, qs):
    t0 = time.perf_counter()
    res = calc.run(atoms, qs)
    return time.perf_counter() - t0, res


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--delta", type=float, default=1e-3)
    parser.add_argument("--max-atoms", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--path-denominator", type=int, default=4)
    parser.add_argument("--mesh", type=int, default=4)
    parser.add_argument("--output")
    args = parser.parse_args(argv)

    import turbomace
    from ase.build import bulk
    from turbomace.phonons import CommensuratePhonons

    model = turbomace.load(args.model, device="cpu", precision="fp64", spline_tol=1e-8, num_threads=args.threads)
    si = bulk("Si", "diamond", a=5.43)
    cases = [(f"grid-{n}", grid_groups(n)) for n in (4, 16, 48, 124)]
    cases.append((f"path-{args.path_denominator}", path_points(si, args.path_denominator)))
    cases.append((f"mesh-{args.mesh}", [np.array(v) / args.mesh for v in product(range(args.mesh), repeat=3)]))
    rows = []
    for name, qs in cases:
        plans = {"diagonal": CommensuratePhonons(model, delta=args.delta, plan="diagonal", symmetry=False,
                                                 max_atoms=args.max_atoms),
                 "smallest": CommensuratePhonons(model, delta=args.delta, plan="nondiagonal", symmetry=False,
                                                 max_atoms=args.max_atoms),
                 "smallest+symmetry": CommensuratePhonons(model, delta=args.delta, plan="nondiagonal",
                                                          max_atoms=args.max_atoms),
                 "auto": CommensuratePhonons(model, delta=args.delta, max_atoms=args.max_atoms)}
        times = {k: [] for k in plans}
        results = {}
        for r in range(args.repeats + 1):
            for k in (list(plans) if r % 2 else list(plans)[::-1]):
                dt, res = timed(plans[k], si, qs)
                if r:
                    times[k].append(dt)
                results[k] = res
        ref = results["diagonal"].energies
        for k, res in results.items():
            row = dict(case=name, points=len(qs), plan=k, cells=len(res.supercells),
                       cell_sizes=sorted(c.size for c in res.supercells), evaluations=res.evaluations,
                       atoms_evaluated=res.atoms_evaluated, largest_cell_atoms=2 * max(c.size for c in res.supercells),
                       ms=1e3 * statistics.median(times[k]), max_dE_meV=1e3 * float(np.abs(res.energies - ref).max()),
                       hermitian_error=res.hermitian_error)
            rows.append(row)
            print(f"{name:9s} {len(qs):4d} pts {k:18s} cells {row['cells']:3d} atoms {row['atoms_evaluated']:6d} "
                  f"largest {row['largest_cell_atoms']:5d}  {row['ms']:9.1f} ms  max|dE| {row['max_dE_meV']:.2e} meV",
                  flush=True)
    meta = dict(model=args.model, threads=args.threads, delta=args.delta, max_atoms=args.max_atoms,
                host=platform.node(), cpu=platform.processor(), turbomace=getattr(turbomace, "__version__", "?"))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=1)
    return rows


if __name__ == "__main__":
    main()
