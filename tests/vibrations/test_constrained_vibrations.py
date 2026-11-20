"""Vibrations with partial constraints (#431): FixCartesian, FixedPlane and FixedLine.

An atom under a partial constraint is displaced only along its free directions (the unfixed axes for FixCartesian,
two in-plane directions for FixedPlane, the line for FixedLine; several constraints intersect), and has one mode per
free direction. On anisotropic analytic springs (with and without a quartic term, so the Hessian depends on the
position) the modes must be those of the analytic Hessian projected on the free directions and mass weighted, for
both stencils and both force conventions; to_ase() adds one zero mode per constrained direction; unsupported
constraints and constrained Phonons stay refused.
"""

import numpy as np
import pytest
from ase import Atoms, units
from ase.constraints import FixAtoms, FixBondLength, FixCartesian, FixedLine, FixedPlane

from support.vibration_helpers import HarmonicModel, SpringLatticeModel, lattice_cell
from turbomace._constrained_vibrations import free_bases
from turbomace.phonons import Phonons
from turbomace.vibrations import Vibrations


def _atoms():
    a = Atoms("HHeLiH", positions=[[0.2, -0.1, 0.3], [-0.15, 0.25, 0.1], [0.05, 0.1, -0.2], [0.3, 0.2, 0.1]])
    a.set_masses([2.0, 5.0, 7.0, 1.5])
    return a


def _modes(H, atoms, selected):
    """Mode energies (eV, complex) of a Hessian ``H`` over the selected atoms' free directions."""
    bases = free_bases(atoms)
    m = np.array([atoms.get_masses()[a] for a in selected for _ in range(bases[a].shape[1])])
    w = m ** -0.5
    omega2 = np.linalg.eigvalsh(w[:, None] * H * w[None, :])
    return units._hbar * units.m / np.sqrt(units._e * units._amu) * omega2.astype(complex) ** 0.5


def _projector(atoms, selected, n_rows):
    """``(n_rows, free)``: each selected atom's free directions, its rows at 3 k (k = its place in ``n_rows / 3``)."""
    bases = free_bases(atoms)
    cols = []
    for k, a in enumerate(selected):
        for b in bases[a].T:
            v = np.zeros(n_rows)
            v[3 * k:3 * k + 3] = b
            cols.append(v)
    return np.array(cols).T


def _analytic(model, atoms, selected):
    """The analytic Hessian projected on the free directions: its mode energies."""
    B = _projector(atoms, selected, 3 * len(selected))
    full = model.hessian(atoms, np.asarray(selected))
    return _modes(B.T @ full @ B, atoms, selected)


def _whole_atoms(model, atoms, selected, nfree, method):
    """ASE's Vibrations (the whole-atom path) on an unconstrained copy, its Hessian projected on the free directions:
    the same finite differences and force convention, displaced along x, y and z."""
    free = atoms.copy()
    free.set_constraint()
    H = Vibrations(model, nfree=nfree, method=method).run(free, indices=selected).to_ase().get_hessian_2d()
    B = _projector(atoms, selected, 3 * len(selected))
    return _modes(B.T @ H @ B, atoms, selected)


CASES = {
    "cartesian": [FixCartesian([0], mask=(True, False, False)), FixCartesian([2], mask=(False, True, True))],
    "plane": [FixedPlane([1], direction=(1.0, 2.0, -0.5))],
    "line": [FixedLine([3], direction=(0.3, -1.0, 0.4))],
    "mixed": [FixAtoms([2]), FixedPlane([0], direction=(0, 0, 1)), FixedLine([1], direction=(1, 1, 0)),
              FixCartesian([3], mask=(False, False, True))],
    "intersecting": [FixedPlane([0], direction=(0, 0, 1)), FixCartesian([0], mask=(True, False, False))],
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("nfree,method", [(2, "standard"), (4, "standard"), (2, "Frederiksen")])
@pytest.mark.parametrize("quartic", [0.0, 0.4])
def test_partial_constraints_match_the_projected_hessian(case, nfree, method, quartic):
    model = HarmonicModel(quartic=quartic)
    atoms = _atoms()
    atoms.set_constraint(CASES[case])
    bases = free_bases(atoms)
    selected = [i for i in range(len(atoms)) if bases[i].shape[1]]
    free = sum(bases[i].shape[1] for i in selected)
    result, stats = Vibrations(model, nfree=nfree, method=method).run(atoms, return_stats=True)
    assert not result.failed
    # only free directions are displaced: the reference and nfree images per free direction
    assert stats.evaluations == 1 + nfree * free
    energies = result.get_energies()
    assert len(energies) == free
    # the whole-atom path's Hessian (same stencil and convention) projected on the free directions: forces are
    # linear in the positions without the quartic term, so the finite differences agree to rounding; with it they
    # differ by the stencils' O(delta^2) truncation along other directions (4e-5 relative here). Frederiksen's
    # correction cancels these independent springs' own blocks, leaving modes near zero: an absolute floor of 1e-7 eV
    # covers the eigenvalues' rounding (sqrt of 1e-17 eV^2)
    ref = _whole_atoms(model, atoms, selected, nfree, method)
    tol = 1e-10 if not quartic else 1e-4
    np.testing.assert_allclose(np.sort_complex(energies), np.sort_complex(ref),
                               atol=max(tol * np.abs(ref).max(), 1e-7))
    if method == "standard":  # and the analytic Hessian, projected (Frederiksen changes it on purpose)
        exact = _analytic(model, atoms, selected)
        tol = 1e-9 if not quartic else 1e-4
        np.testing.assert_allclose(np.sort_complex(energies), np.sort_complex(exact), atol=tol * np.abs(exact).max())
    modes = result.get_modes()
    assert modes.shape == (free, len(selected), 3)
    full = result.get_modes(all_atoms=True)
    assert full.shape == (free, len(atoms), 3)
    for a in range(len(atoms)):  # every mode moves each atom along its free directions only
        if a not in selected:
            assert not full[:, a].any()
            continue
        b = bases[a]
        np.testing.assert_allclose(full[:, a] - (full[:, a] @ b) @ b.T, 0.0, atol=1e-12)
    np.testing.assert_allclose(result.get_frequencies(), energies / units.invcm)


def test_to_ase_adds_one_zero_mode_per_constrained_direction():
    model = HarmonicModel()
    atoms = _atoms()
    atoms.set_constraint(CASES["mixed"])  # atom 2 fixed; 1 + 2 + 1 constrained directions on atoms 0, 1, 3
    result = Vibrations(model).run(atoms)
    data = result.to_ase()
    e = data.get_energies()
    assert len(e) == 9 and np.sum(np.abs(e) < 1e-6) == 4
    np.testing.assert_allclose(np.sort(np.abs(e))[4:], np.sort(np.abs(result.get_energies())), rtol=1e-9)
    np.testing.assert_array_equal(data.get_indices(), [0, 1, 3])


def test_whole_atom_constraints_keep_ases_vibrations():
    """FixAtoms only (or partial constraints only on atoms left out by indices) runs ASE's Vibrations as before."""
    model = HarmonicModel()
    atoms = _atoms()
    atoms.set_constraint([FixAtoms([2]), FixedPlane([0], direction=(0, 0, 1))])
    result, stats = Vibrations(model).run(atoms, indices=[1, 3], return_stats=True)
    assert stats.evaluations == 1 + 2 * 3 * 2
    assert type(result.to_ase()).__name__ == "VibrationsData" and len(result.get_energies()) == 6


def test_unsupported_constraints_and_constrained_phonons_are_refused():
    atoms = _atoms()
    atoms.set_constraint(FixBondLength(0, 1))
    with pytest.raises(ValueError, match="FixAtoms, FixCartesian, FixedPlane, FixedLine.*FixBondLength"):
        Vibrations(HarmonicModel()).run(atoms)
    atoms.set_constraint(FixCartesian([0], mask=(True, True, True)))
    with pytest.raises(ValueError, match="overlaps atoms fixed"):
        Vibrations(HarmonicModel()).run(atoms, indices=[0, 1])
    model = SpringLatticeModel()
    periodic = lattice_cell(model)
    periodic.set_constraint(FixCartesian([0], mask=(True, False, False)))
    with pytest.raises(ValueError, match="Phonons does not support constrained structures"):
        Phonons(model, supercell=(2, 2, 2)).run(periodic)
