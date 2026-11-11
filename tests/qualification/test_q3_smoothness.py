"""Item 3: smoothness of the potential along bond-stretch scans and across the cutoff.

Knots are not exposed, so a dense scan stands in for "both sides of every knot": a jump in the
difference between the spline and exact curves shows up as a step between adjacent points.
"""

from functools import lru_cache

import numpy as np
import pytest
from ase import Atoms

R_MAX = 4.5
GRID = np.linspace(0.7, R_MAX + 0.3, 6001)


def dimer_scan(r):
    return [Atoms("CO", positions=[[0, 0, 0], [x, 0, 0]], pbc=False) for x in r]


def crowded_scan(r):
    """Atom 1 moves along x; two fixed neighbours stay inside the cutoff of both."""
    out = []
    for x in r:
        out.append(Atoms("COHC", positions=[[0, 0, 0], [x, 0, 0], [0.9, 1.7, 0.2], [1.3, -1.6, 0.9]], pbc=False))
    return out


SCANS = {"dimer": dimer_scan, "crowded": crowded_scan}


def _curve(tm, scan, r):
    atoms = scan(r)
    res = tm.compute(atoms, stress=False)
    n = len(atoms[0])
    f = res["forces"].reshape(len(r), n, 3)
    return res["energy"], f[:, 1, 0]  # energy and the x force on the moving atom


@pytest.fixture(scope="module")
def dense_curve(exact, spline):
    """Share the four dense curves; retain only the energy and moving-atom force."""
    engines = {"exact": exact, "spline": spline}

    @lru_cache(maxsize=2 * len(SCANS))
    def curve(scan, mode):
        values = _curve(engines[mode], SCANS[scan], GRID)
        # Copy the force slice so the cache does not retain every atom's forces.
        result = tuple(value.copy() for value in values)
        for value in result:
            value.setflags(write=False)
        return result

    return curve


@pytest.mark.parametrize("scan", SCANS)
def test_spline_follows_exact_without_jumps(scan, dense_curve, qual):
    e0, f0 = dense_curve(scan, "exact")
    e1, f1 = dense_curve(scan, "spline")
    qual.check("3 smoothness", f"{scan} spline-exact energy", np.abs(e1 - e0).max(), 1e-8, "eV")
    qual.check("3 smoothness", f"{scan} spline-exact force", np.abs(f1 - f0).max(), 1e-6, "eV/A")
    jump_e = np.abs(np.diff(e1 - e0)).max()
    jump_f = np.abs(np.diff(f1 - f0)).max()
    # the spline-exact error oscillates at its own size, so adjacent points differ by at most twice it
    qual.check("3 smoothness", f"{scan} energy step between grid points", jump_e, 2e-8, "eV")
    qual.check("3 smoothness", f"{scan} force step between grid points", jump_f, 1e-7, "eV/A")


@pytest.mark.parametrize("scan", SCANS)
@pytest.mark.parametrize("mode", ["exact", "spline"])
def test_cutoff_is_continuous(scan, mode, exact, spline, qual):
    tm = exact if mode == "exact" else spline
    eps = 1e-7
    r = np.array([R_MAX - eps, R_MAX + eps])
    # the crowded scan keeps other pairs, but those do not change with x
    e, f = _curve(tm, SCANS[scan], r)
    qual.check("3 cutoff", f"{scan} {mode} energy jump", abs(e[1] - e[0]), 1e-6, "eV")
    qual.check("3 cutoff", f"{scan} {mode} force jump", abs(f[1] - f[0]), 1e-4, "eV/A")


@pytest.mark.parametrize("scan", SCANS)
@pytest.mark.parametrize("mode", ["exact", "spline"])
def test_force_work_matches_energy_change(scan, mode, dense_curve, qual):
    e, f = dense_curve(scan, mode)
    # moving atom: dE/dx = -F_x; integrate with Simpson on the uniform grid
    from scipy.integrate import simpson

    work = simpson(f, x=GRID)
    qual.check("3 work", f"{scan} {mode} |W + dE|", abs(work + (e[-1] - e[0])), 1e-6, "eV")


@pytest.mark.parametrize("scan", SCANS)
def test_edge_count_changes_only_at_the_cutoff(scan, exact, qual):
    from turbomace.neighbors import build_graph

    counts = []
    for at in SCANS[scan](GRID[::20]):
        g = build_graph([at], R_MAX, exact.species_of)
        counts.append(len(g[0].sender))
    counts = np.array(counts)
    steps = np.nonzero(np.diff(counts))[0]
    qual.note("3 topology", f"{scan} number of edge-count changes", len(steps))
    # the moving atom leaves the cutoff of up to three partners; every change is a loss of pairs
    # and happens beyond the shortest cutoff distance only
    assert (np.diff(counts) <= 0).all()
    assert counts[0] >= counts[-1]


@pytest.mark.parametrize("scan", ["dimer"])
def test_exact_scan_matches_mace_torch(scan, program, qual):
    from support.helpers import make_model, mace_oracle  # noqa: F401
    from turbomace import load

    model = make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)
    r = GRID[::60]
    atoms = SCANS[scan](r)
    o = mace_oracle(model, atoms)
    tm = load(program, radial="exact")
    res = tm.compute(atoms, stress=False)
    qual.check("3 oracle scan", f"{scan} energy", np.abs(res["energy"] - o["energy"]).max(), 1e-9, "eV")
    qual.check("3 oracle scan", f"{scan} forces", np.abs(res["forces"] - o["forces"]).max(), 1e-8, "eV/A")
