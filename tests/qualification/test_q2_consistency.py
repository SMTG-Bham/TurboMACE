"""Item 2: forces and stress against finite differences of the energy."""

import numpy as np
import pytest

H_SWEEP = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def _fd_forces(tm, atoms, idx, h):
    out = np.zeros((len(idx), 3))
    for a, i in enumerate(idx):
        for k in range(3):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[i, k] += h
            minus.positions[i, k] -= h
            ep = tm.compute(plus, forces=False, stress=False)["energy"]
            em = tm.compute(minus, forces=False, stress=False)["energy"]
            out[a, k] = -(ep - em) / (2 * h)
    return out


@pytest.mark.parametrize("mode", ["exact", "spline"])
def test_finite_difference_forces(mode, exact, spline, bulk_atoms, qual):
    tm = exact if mode == "exact" else spline
    ref = tm.compute(bulk_atoms)["forces"]
    idx = [0, 3, len(bulk_atoms) - 1]
    errors = {}
    for h in H_SWEEP:
        errors[h] = np.abs(_fd_forces(tm, bulk_atoms, idx, h) - ref[idx]).max()
        qual.note("2 fd forces", f"{mode} h={h:g}", errors[h], "eV/A")
    best = min(errors.values())
    stops = min(errors, key=errors.get)
    qual.note("2 fd forces", f"{mode} best h", stops, "A")
    # exact mode is smooth, so the FD error must reach round-off level; spline mode only to the
    # stored-table error (see docs/workflow/validation.md, Known limits)
    qual.check("2 fd forces", f"{mode} best over h", best, 1e-6 if mode == "exact" else 1e-4, "eV/A")
    if mode == "exact":
        qual.check("2 fd forces", "exact h=1e-3", errors[1e-3], 1e-6, "eV/A")


@pytest.mark.parametrize("mode", ["exact", "spline"])
@pytest.mark.parametrize("cell", ["cubic", "triclinic"])
def test_finite_difference_stress(mode, cell, exact, spline, qual):
    from ase.build import bulk

    tm = exact if mode == "exact" else spline
    at = bulk("C", "diamond", a=3.57, cubic=True) * (1, 1, 2)
    at.set_atomic_numbers(np.random.default_rng(1).choice([1, 6, 8], size=len(at)))
    at.rattle(0.08, seed=2)
    if cell == "triclinic":
        at.set_cell(at.cell.array @ np.array([[1, 0.03, 0.02], [0.01, 1, 0.04], [0.02, 0.01, 1]]),
                    scale_atoms=True)
    ref = tm.compute(at)["stress"]
    eps = 1e-4
    fd = np.zeros((3, 3))
    for a in range(3):
        for b in range(a, 3):
            vals = []
            for sgn in (1, -1):
                strain = np.eye(3)
                strain[a, b] += sgn * eps / (1 if a == b else 2)
                strain[b, a] = strain[a, b]
                s = at.copy()
                s.set_cell(at.cell.array @ strain, scale_atoms=True)
                vals.append(tm.compute(s, forces=False, stress=False)["energy"])
            fd[a, b] = fd[b, a] = (vals[0] - vals[1]) / (2 * eps) / at.get_volume()
    err = np.abs(fd - ref).max()
    qual.check("2 fd stress", f"{mode} {cell}", err, 1e-6 if mode == "exact" else 1e-5, "eV/A^3")
