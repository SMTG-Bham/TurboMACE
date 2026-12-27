"""Phonons at selected commensurate q-points in the smallest supercells (#782)."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from support.vibration_helpers import PHONON_ENERGY, BatchPotential, MorsePairs
from turbomace.phonons import CommensuratePhonons, Phonons, commensurate_supercell


def skew_crystal(a=2.5):
    """Two atoms in a triclinic cell (no symmetry beyond inversion), with several images inside the cutoff.

    With ``SKEW_CUTOFF`` no pair distance is within 0.06 Angstrom of the cutoff, so displacements never cross it.
    """
    cell = np.array([[a, 0.0, 0.0], [0.7, a * 1.05, 0.0], [0.4, -0.5, a * 1.1]])
    atoms = Atoms("ArKr", scaled_positions=[[0.0, 0.0, 0.0], [0.47, 0.52, 0.55]], cell=cell, pbc=True)
    atoms.set_masses([20.0, 33.0])
    return atoms


SKEW_CUTOFF = 4.245


def test_smallest_supercell_is_minimal_and_reduced():
    si = bulk("Si", "diamond", a=5.43)
    m = commensurate_supercell([[0.2, 0.4, 0.2]])
    assert round(np.linalg.det(m)) == 5 and not np.any((m @ [1, 2, 1]) % 5)
    reduced = commensurate_supercell([[0.2, 0.4, 0.2]], si.cell.array)
    assert round(np.linalg.det(reduced)) == 5
    assert np.linalg.norm(reduced @ si.cell.array, axis=1).max() < np.linalg.norm(m @ si.cell.array, axis=1).max()
    # the determinant is minimal: no Hermite normal form of a smaller determinant is commensurate
    for q in ([1 / 3, 1 / 4, 0], [0.5, 0.5, 0], [1 / 6, 1 / 3, 1 / 2], [0.25, 0.5, 0.75], [2 / 7, 0, 3 / 7]):
        size = round(np.linalg.det(commensurate_supercell([q])))
        exact = [Fraction(x).limit_denominator(64) for x in q]
        assert size == np.lcm.reduce([f.denominator for f in exact])  # one point: the order of q
        for det in range(1, size):
            for a, b, c in product(range(1, det + 1), repeat=3):
                if a * b * c != det:
                    continue
                for x, y, z in product(range(b), range(c), range(c)):
                    hnf = np.array([[a, x, y], [0, b, z], [0, 0, c]])
                    assert any((hnf @ np.array(exact, dtype=object))[k].denominator != 1 for k in range(3))
    # two points generate a larger group than either
    assert round(np.linalg.det(commensurate_supercell([[0.5, 0, 0], [0, 0.5, 0]]))) == 4
    with pytest.raises(ValueError, match="commensurate"):
        commensurate_supercell([[0.1234567, 0, 0]])


def test_planning_mixed_denominators_does_not_overflow_unused_diagonal_cell():
    from math import prod

    atoms = skew_crystal()
    model = MorsePairs(cutoff=SKEW_CUTOFF)
    primes = [13, 17, 19, 23, 29, 31]
    q = [[1. / d] * 3 for d in primes]
    calc = CommensuratePhonons(model, symmetry=False)
    cells, _ = calc.plan(atoms, q)
    assert sorted(c.size for c in cells) == primes
    diagonal = CommensuratePhonons(model, symmetry=False, plan="diagonal")
    (cell,), _ = diagonal.plan(atoms, q)
    assert cell.size == prod(primes) ** 3 > np.iinfo(np.int64).max
    with pytest.raises(ValueError, match="maximum array size"):
        diagonal.run(atoms, q)
    # Even a single repeat of the unused diagonal can exceed int64.
    primes += [37, 41, 43, 47, 53, 59, 61, 11]
    q = [[1. / d] * 3 for d in primes]
    assert prod(primes) > np.iinfo(np.int64).max
    for plan in ("auto", "nondiagonal"):
        cells, _ = CommensuratePhonons(model, symmetry=False, plan=plan).plan(atoms, q)
        assert sorted(c.size for c in cells) == sorted(primes)
    with pytest.raises(ValueError, match="int64"):
        diagonal.plan(atoms, q)
    assert model.evaluations == 0


def test_exact_common_cell_for_coprime_wave_vectors():
    from math import prod

    primes = [13, 17, 19, 23, 29, 31]
    m = commensurate_supercell([[1. / d] * 3 for d in primes])
    assert m.dtype == np.int64
    assert round(np.linalg.det(m)) == prod(primes)
    assert all(not np.any(m.sum(axis=1) % d) for d in primes)
    # All three final repeats fit in int64, though the common denominator does not.
    primes += [37, 41, 43, 47, 53, 59, 61, 11]
    q = [np.eye(3)[i % 3] / d for i, d in enumerate(primes)]
    np.testing.assert_array_equal(commensurate_supercell(q), np.diag([prod(primes[i::3]) for i in range(3)]))
    with pytest.raises(ValueError, match="int64"):
        commensurate_supercell([[1. / d, 0., 0.] for d in primes])


@pytest.mark.parametrize("q", [[0, 0, 0], [0.5, 0, 0], [0.2, 0.4, 0.2], [1 / 3, -1 / 3, 0.5], [0.25, 0.75, 1 / 6]])
def test_skew_cell_matches_the_analytic_lattice_sum(q):
    atoms, model = skew_crystal(), MorsePairs(cutoff=SKEW_CUTOFF)
    res = CommensuratePhonons(model, delta=1e-3, acoustic=False, symmetry=False).run(atoms, [q])
    np.testing.assert_allclose(res.energies[0], model.energies(atoms, np.array(q)), atol=2e-6)
    assert res.hermitian_error < 1e-5
    assert res.evaluations == 6 * len(atoms) * len(res.supercells)


def test_finite_displacement_converges_quadratically():
    atoms, model = skew_crystal(), MorsePairs(cutoff=SKEW_CUTOFF)
    q = np.array([0.2, 0.4, 0.2])
    exact = model.energies(atoms, q)
    err = [np.abs(CommensuratePhonons(model, delta=h, acoustic=False, symmetry=False).run(atoms, q).energies[0]
                  - exact).max() for h in (0.02, 0.01)]
    assert 3.0 < err[0] / err[1] < 5.0


@pytest.mark.parametrize("sign", [1., -1.])
def test_acoustic_correction_preserves_translations_after_hermitian_average(sign):
    """Finite differences of a coupled quartic have unequal row and column sums (#1212)."""
    class Coupled(BatchPotential):
        def evaluate(self, atoms):
            # Independent triplets in cell-major order. The plus sign gives a
            # minimum. The minus sign tests a genuine unstable internal mode.
            x = atoms.positions.reshape(-1, 3, 3)
            u, v = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
            s = (u**2 + v**2).sum(axis=1) - 2.
            forces = 2. * sign * s[:, None, None] * np.stack([u + v, -u, -v], axis=1)
            return sign * .5 * (s @ s), forces.reshape(-1, 3)

    a = Atoms("HCO", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], cell=[8, 9, 10], pbc=True)
    qs = [[.5, 0., 0.], [0., 0., 0.], [2**26, -2, 3]]
    model = Coupled()
    raw = CommensuratePhonons(model, symmetry=False, acoustic=False).run(a, qs, modes=True)
    result = CommensuratePhonons(model, symmetry=False).run(a, qs, modes=True)
    weight = np.repeat(np.sqrt(a.get_masses()), 3)
    translations = weight[:, None] * np.tile(np.eye(3), (len(a), 1))
    gram = translations.T @ translations
    project = np.eye(9) - translations @ np.linalg.solve(gram, translations.T)
    original = raw.dynamical_matrix(1)
    assert abs(original @ translations).max() > 1.e-4
    # The correction must leave the internal block alone and preserve a
    # physical instability even if it sorts before the three translations.
    for i in (1, 2):
        d = result.dynamical_matrix(i)
        np.testing.assert_allclose(d, d.conj().T, atol=1.e-14)
        np.testing.assert_allclose(d @ translations, 0., atol=1.e-14)
        np.testing.assert_allclose(d, project @ original @ project, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(np.sort(abs(result.energies[i]))[:3], 0., atol=1.e-8)
        modes = result.modes[i].reshape(9, 9) * weight
        w2 = np.sign(result.energies[i]) * (result.energies[i] / PHONON_ENERGY)**2
        np.testing.assert_allclose(d @ modes.T, modes.T * w2, atol=1.e-13)
    if sign < 0:
        assert result.energies[1, 0] < -.1
    np.testing.assert_allclose(result.dynamical_matrix(0), raw.dynamical_matrix(0), atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(result.qpoints, qs, atol=0., rtol=0.)
    assert result.evaluations == raw.evaluations


@pytest.mark.parametrize("acoustic", [False, True])
def test_commensurate_phases_use_the_rational_points_of_the_plan(acoustic):
    # The dyadic fractions are exact even after adding this reciprocal vector.
    # Multiplying the large coordinates directly by 2 pi loses phase bits.
    q = np.array([.25, .5, .25])
    g = 2**36 * np.array([1., -1., 2.])
    qs = np.array([q, q + g, q - g, -q, np.zeros(3), g])
    model = MorsePairs(cutoff=SKEW_CUTOFF)
    result = CommensuratePhonons(model, symmetry=False, acoustic=acoustic).run(skew_crystal(), qs, modes=True)
    for i in (1, 2):
        np.testing.assert_array_equal(result.dynamical_matrix(i), result.dynamical_matrix(0))
        np.testing.assert_array_equal(result.energies[i], result.energies[0])
    np.testing.assert_array_equal(result.dynamical_matrix(4), result.dynamical_matrix(5))
    np.testing.assert_allclose(result.dynamical_matrix(3), result.dynamical_matrix(0).conj(), atol=1.e-14, rtol=0.)
    np.testing.assert_array_equal(result.qpoints, qs)


def test_gamma_soft_modes_degeneracies_and_modes():
    model = MorsePairs(cutoff=SKEW_CUTOFF)
    atoms = skew_crystal()
    res = CommensuratePhonons(model, delta=1e-3, symmetry=False).run(atoms, [[0, 0, 0], [0.5, 0, 0]], modes=True)
    np.testing.assert_allclose(np.sort(np.abs(res.energies[0]))[:3], 0, atol=1e-6)  # acoustic sum rule at Gamma
    for i in range(2):  # mass-normalised eigenvectors of the dynamical matrix
        d = res.dynamical_matrix(i)
        v = res.modes[i].reshape(6, 6) * np.sqrt(np.repeat(atoms.get_masses(), 3))
        np.testing.assert_allclose(v @ v.conj().T, np.eye(6), atol=1e-10)
        w2 = np.sign(res.energies[i]) * (res.energies[i] / PHONON_ENERGY) ** 2
        np.testing.assert_allclose(d @ v.T, v.T * w2, atol=1e-8)
    # a stretched cubic lattice beyond the Morse inflection is unstable: signed (negative) energies, degenerate pairs
    cubic = Atoms("Ar", cell=np.eye(3) * 3.4, pbc=True)
    stretched = MorsePairs(r0=2.4, width=1.3, cutoff=3.5)
    for q in ([0.5, 0, 0], [0.25, 0.25, 0.25]):
        e = CommensuratePhonons(stretched, delta=1e-3, acoustic=False).run(cubic, [q]).energies[0]
        np.testing.assert_allclose(e, stretched.energies(cubic, np.array(q)), atol=2e-6)
        assert (e < 0).any()
    x = CommensuratePhonons(stretched, delta=1e-3).run(cubic, [[0.5, 0, 0]]).energies[0]
    assert abs(x[1] - x[2]) < 1e-6  # the two transverse modes at X


def test_matches_the_diagonal_ase_supercell():
    atoms = bulk("Ar", "fcc", a=3.9) * (1, 1, 1)
    atoms.set_masses([39.9])
    model = MorsePairs(r0=2.7, cutoff=5.2)
    qs = [[0, 0, 0], [0.25, 0, 0], [0.5, 0.25, 0], [0.75, 0.5, 0.25], [0.5, 0.5, 0.5]]
    ase = Phonons(model, supercell=(4, 4, 4), delta=1e-3, method="standard", symmetrize=0, acoustic=False).run(atoms)
    calc = CommensuratePhonons(model, delta=1e-3, acoustic=False)
    res = calc.run(atoms, qs)
    np.testing.assert_allclose(res.energies, ase.band_structure(qs), atol=1e-6)
    assert max(c.size for c in res.supercells) <= 4 < 64


def test_plan_shares_multiples_symmetry_and_falls_back_to_the_diagonal_cell():
    si = bulk("Si", "diamond", a=5.43)
    calc = CommensuratePhonons(MorsePairs(), symmetry=False)
    # q and its multiples (including -q) share one 5-cell supercell
    cells, _ = calc.plan(si, [[0.2, 0.4, 0.2], [0.4, 0.8, 0.4], [0.8, 0.6, 0.8]])
    assert [c.size for c in cells] == [5]
    # the nonzero points of a 5x5x5 grid need 31 five-cell supercells, more than one 125-cell diagonal one
    grid = [np.array(v) / 5 for v in product(range(5), repeat=3) if any(v)]
    cells, _ = calc.plan(si, grid)
    assert [c.size for c in cells] == [125] and len(cells[0].qpoints) == 124
    cells, _ = CommensuratePhonons(MorsePairs(), symmetry=False, plan="nondiagonal").plan(si, grid)
    assert sum(c.size for c in cells) == 155 and len(cells) == 31
    # the 48 operations of the diamond structure leave a few irreducible points
    cells, equivalent = CommensuratePhonons(MorsePairs()).plan(si, grid)
    assert len(set(equivalent.tolist())) < 10 and sum(c.size for c in cells) < 50
    for c in cells:
        assert c.size == round(np.linalg.det(c.matrix))


def test_symmetry_copies_agree_with_direct_points():
    si = bulk("Si", "diamond", a=5.43)
    model = MorsePairs(r0=2.35, cutoff=4.0)
    qs = [[0.2, 0.4, 0.2], [0.4, 0.2, 0.2], [0.8, 0.6, 0.8], [0.2, 0.2, 0.4]]
    sym = CommensuratePhonons(model, delta=1e-3).run(si, qs)
    direct = CommensuratePhonons(model, delta=1e-3, symmetry=False).run(si, qs)
    assert len(set(sym.equivalent.tolist())) == 1
    np.testing.assert_allclose(sym.energies, direct.energies, atol=1e-6)
    with pytest.raises(KeyError, match="symmetry"):
        sym.dynamical_matrix(1)


def test_hexagonal_rotations_relate_the_right_points():
    """In a cell with a 120 degree angle, a rotation acts on wave vectors by its inverse and not by its transpose."""
    zno = bulk("ZnO", "wurtzite", a=3.28, c=5.28, u=0.379)
    model = MorsePairs(r0=1.9, cutoff=4.1)
    mesh = [[i / 4, j / 4, 0.] for i in range(4) for j in range(4)][1:]
    out = CommensuratePhonons(model, delta=1e-3).run(zno, mesh)
    direct = CommensuratePhonons(model, delta=1e-3, symmetry=False).run(zno, mesh)
    assert len(set(out.equivalent.tolist())) == 3  # M, half way to M, and three quarters of the way to K
    np.testing.assert_allclose(out.energies, direct.energies, atol=1e-6)


def perovskite(a=3.94):
    return Atoms("SrTiO3", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
                 cell=[a] * 3, pbc=True)


def test_isotopes_and_per_atom_arrays_distinguish_wave_vectors():
    """The three X points of a cubic perovskite are equivalent until one oxygen is an isotope or carries its own input."""
    atoms, model = perovskite(), MorsePairs(r0=1.9, cutoff=4.1)
    qs = [[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]]
    assert CommensuratePhonons(model).plan(atoms, qs)[1].tolist() == [0, 0, 0]
    labelled = atoms.copy()
    labelled.new_array("site_charge", np.array([0., 0., 1., 0., 0.]))  # on the oxygen of the xy plane
    assert CommensuratePhonons(model).plan(labelled, qs)[1].tolist() == [0, 0, 2]
    masses = atoms.get_masses()
    masses[2] = 17.999
    atoms.set_masses(masses)
    out = CommensuratePhonons(model).run(atoms, qs)
    assert out.equivalent.tolist() == [0, 0, 2]
    direct = CommensuratePhonons(model, symmetry=False).run(atoms, qs)
    np.testing.assert_allclose(out.energies, direct.energies, atol=1e-9)
    assert np.abs(direct.energies[0] - direct.energies[2]).max() > 1e-3  # eV: the isotope matters here


def test_the_automatic_plan_counts_the_displacements_that_symmetry_leaves():
    """X, M and R of a cubic crystal: a cell of 4 and one of 2 have fewer atoms than one 2 x 2 x 2 cell, but they are
    less symmetric and need more displacements each."""
    atoms, model = perovskite(), MorsePairs(r0=1.9, cutoff=4.1)
    qs = [[0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5]]
    auto = CommensuratePhonons(model).run(atoms, qs)
    small = CommensuratePhonons(model, plan="nondiagonal").run(atoms, qs)
    assert [c.size for c in auto.supercells] == [8] and [c.size for c in small.supercells] == [4, 2]
    assert auto.evaluations == 4 and auto.atoms_evaluated < small.atoms_evaluated
    np.testing.assert_allclose(auto.energies, small.energies, atol=2e-6)
    every = CommensuratePhonons(model, symmetry=False).run(atoms, qs)
    assert [c.size for c in every.supercells] == [4, 2] and every.evaluations == 60


def test_rejects_bad_settings():
    with pytest.raises(ValueError, match="symprec"):
        CommensuratePhonons(MorsePairs(), symprec=0)
    with pytest.raises(ValueError, match="plan"):
        CommensuratePhonons(MorsePairs(), plan="smallest")
    with pytest.raises(ValueError, match="delta"):
        CommensuratePhonons(MorsePairs(), delta=0)
    with pytest.raises(ValueError, match="periodic"):
        CommensuratePhonons(MorsePairs()).run(Atoms("Ar", cell=[3, 3, 3], pbc=[1, 1, 0]), [[0, 0, 0]])
