"""Soft-mode diagnostics need the full corrected matrix on both sides."""

import inspect

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixCartesian

from support.vibration_helpers import HarmonicModel, SpringLatticeModel
from turbomace import units
from turbomace._mode_error import ModeErrorBound, _bound
from turbomace.phonons import Phonons, PhononResult
from turbomace.vibrations import Vibrations, VibrationResult


def test_instability_counts_are_strict_at_both_ends_and_per_wave_vector():
    energies = np.array([[-1., -.5, 0., .5], [-2., -1.5, 1., 2.]])
    lower, upper = ModeErrorBound(.25).instability_counts(energies, threshold=.5)
    np.testing.assert_array_equal(lower, [1, 2])
    np.testing.assert_array_equal(upper, [2, 2])
    # An upper endpoint on the cut does not guarantee an instability.
    # A lower endpoint on the cut cannot reach one.
    assert ModeErrorBound(.75).instability_counts([1j, .5j, 0j, 1.], .5) == (0, 3)
    assert ModeErrorBound(.25).instability_counts([0., .5], .5) == (0, 0)
    assert ModeErrorBound(0.).instability_counts([1j, .5j, 0j, 2.], .5) == (1, 1)
    assert ModeErrorBound(0.).instability_counts([-.1, 0., 1.]) == (1, 1)
    assert ModeErrorBound(1.).instability_counts([]) == (0, 0)
    for bad in (-1, True, np.inf, np.nan, 1.e200):
        with pytest.raises(ValueError, match="threshold"):
            ModeErrorBound(1.).instability_counts(energies, bad)
    with pytest.raises(ValueError, match="mode axis"):
        ModeErrorBound(1.).instability_counts(0.)
    with pytest.raises(ValueError, match="overflow"):
        ModeErrorBound(1.e308).instability_counts([-1.e154])


def test_instability_counts_cover_each_reference_spectrum_and_tighten():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(2, 4, 17))
    y = x + rng.uniform(-.02, .02, x.shape)
    def root(a):
        return np.sign(a) * np.sqrt(abs(a))

    for threshold in (0., .1, .5):
        actual = np.count_nonzero(root(y) < -threshold, axis=-1)
        lo, hi = ModeErrorBound(.02).instability_counts(root(x), threshold)
        wide_lo, wide_hi = ModeErrorBound(.15).instability_counts(root(x), threshold)
        assert np.all((wide_lo <= lo) & (lo <= actual) & (actual <= hi) & (hi <= wide_hi))


def test_signed_intervals_and_strict_sign_decision():
    bound = ModeErrorBound(.25)
    for energies in ([-1., -.5, 0., .5, 1.], [1j, .5j, 0j, .5, 1.]):
        np.testing.assert_array_equal(bound.uncertain(energies), [False, True, True, True, False])
        lo, hi = bound.intervals(energies)
        np.testing.assert_allclose(lo, [-np.sqrt(1.25), -np.sqrt(.5), -.5, 0., np.sqrt(.75)])
        np.testing.assert_array_equal(hi, -lo[::-1])
    for bad in (1 + 1j, -1j, np.nan, np.inf, 1e200):
        with pytest.raises(ValueError):
            bound.intervals([bad])
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            ModeErrorBound(bad)


def test_opposite_triangles_asymmetric_leakage_and_finite_values():
    # The upper row sums of this nonsymmetric difference are only 1.
    # Completing from the upper triangle gives a norm of sqrt(2).
    blocks = np.array([[[0., 0., 1.], [0., 0., 1.], [0., 0., 0.]]])
    zero = np.zeros_like(blocks)
    bound = _bound(blocks, zero, np.ones(3))
    plain = _bound(blocks, zero, np.ones(3), iterations=0)
    assert plain.squared_energy == pytest.approx(2 * units.hbar**2)
    assert np.sqrt(2) * units.hbar**2 <= bound.squared_energy < plain.squared_energy
    assert bound == _bound(zero, blocks.transpose(0, 2, 1), np.ones(3))
    # Cancellation at Gamma must not mask a large error elsewhere.
    opposite = np.concatenate((blocks, -blocks))
    assert _bound(opposite, 0 * opposite, np.ones(3)).squared_energy == 2 * bound.squared_energy
    for bad in (blocks.astype(complex), blocks[:0], blocks[:, :, :1], blocks * np.nan):
        with pytest.raises(ValueError):
            _bound(bad, zero, np.ones(3))


def test_positive_weight_iterations_improve_a_star_and_keep_empty_rows_safe():
    # One centre, 16 leaves, two isolated coordinates. The largest
    # eigenvalue is four while the largest unweighted row sum is 16.
    star = np.zeros((1, 19, 19))
    star[0, 0, 1:17] = star[0, 1:17, 0] = 1.
    zero = np.zeros_like(star)
    limits = [_bound(star, zero, np.ones(19), iterations=k).squared_energy / units.hbar**2
              for k in range(10)]
    assert limits[0] == 16.
    assert np.all(np.diff(limits) <= 0)
    assert 4. - 1.e-14 <= limits[-1] < 4.01
    assert _bound(zero, zero, np.ones(19)).squared_energy == 0
    # A disconnected diagonal mode still takes precedence.
    star[0, -1, -1] = 6.
    assert _bound(star, zero, np.ones(19)).squared_energy >= 6. * units.hbar**2


def test_unchanged_first_row_limit_can_improve_as_weights_reach_the_middle():
    # At first the end rows change but the middle row still has two
    # neighbours of weight one. Its ratio improves on the second step.
    path = np.diag(np.ones(4), 1)
    blocks = (path + path.T)[None]
    zero = np.zeros_like(blocks)
    limits = [_bound(blocks, zero, np.ones(5), iterations=k).squared_energy for k in (0, 1, 2, 8)]
    assert limits[0] == limits[1] > limits[2] > limits[3]
    assert limits[3] >= np.sqrt(3) * units.hbar**2


def test_weighted_bounds_cover_both_complex_triangles_and_off_grid_phases():
    rng = np.random.default_rng(601)
    masses = np.geomspace(.9, 183., 12)
    blocks = rng.normal(size=(5, 12, 12))
    a = rng.normal(size=(12, 12))
    ref = a + a.T
    bound = _bound(blocks, np.zeros_like(blocks), masses)
    for phase in np.exp(2j * np.pi * rng.random((15, 5))):
        diff = np.einsum("r,rij->ij", phase, blocks) / np.sqrt(np.outer(masses, masses))
        for uplo in ("U", "L"):
            error = np.linalg.eigvalsh(ref + diff, UPLO=uplo) - np.linalg.eigvalsh(ref)
            assert np.abs(error).max() * units.hbar**2 <= bound.squared_energy


def test_all_wave_vectors_mass_weighting_and_incompatible_images():
    a = Atoms("CO", positions=[[0, 0, 0], [3, 0, 0]], cell=[6, 3, 3], masses=[3., 19.], pbc=True)
    ref, out = (Phonons(SpringLatticeModel(stiffness=k), supercell=(2, 3, 1)).run(a) for k in (1.25, 1.))
    bound = out.mode_error_bound(ref)
    assert ref.mode_error_bound(out) == bound
    assert bound.squared_energy <= out.mode_error_bound(ref, iterations=0).squared_energy
    for bad in (-1, .5, True, np.inf):
        with pytest.raises(ValueError, match="iterations"):
            out.mode_error_bound(ref, iterations=bad)
    assert ref.mode_error_bound(ref).squared_energy == 0
    q = np.vstack(([0., 0., 0.], np.random.default_rng(42).uniform(-.5, .5, (36, 3))))
    for x, y in ((ref.band_structure(q), out.band_structure(q)),
                 (out.mesh_energies((6, 3, 2)), ref.mesh_energies((6, 3, 2)))):
        error = np.max(np.abs(x * np.abs(x) - y * np.abs(y)))
        assert 0 < error <= bound.squared_energy + 1.e-16
        lo, hi = bound.intervals(x)
        assert np.all(lo <= y + 1.e-14) and np.all(y <= hi + 1.e-14)
    other = Phonons(SpringLatticeModel(), supercell=(3, 2, 1)).run(a)
    with pytest.raises(ValueError, match="lattice images"):
        ref.mode_error_bound(other)
    with pytest.raises(RuntimeError, match="failed"):
        ref.mode_error_bound(PhononResult(a, 0., failed=True))
    with pytest.raises(TypeError, match="PhononResult"):
        out.mode_error_bound(None)


def test_mean_image_bounds_require_matching_phases_even_for_identical_blocks():
    from ase.phonons import Phonons as ASEPhonons

    if "use_mean_minimum_images" not in inspect.signature(ASEPhonons.__init__).parameters:
        pytest.skip("ASE does not support mean-minimum-image phases")
    lattice = np.array([[3., 0., 0.], [.4, 3., 0.], [.1, .3, 3.]])
    cell = lattice.copy()
    cell[0] *= 2
    atoms = Atoms("CO", positions=[[0, 0, 0], [3, 0, 0]], cell=cell, masses=[3., 19.], pbc=True)

    def result(k, mean):
        return Phonons(SpringLatticeModel(lattice=lattice, stiffness=k), supercell=(1, 2, 2),
                       use_mean_minimum_images=mean).run(atoms)

    ref, other, plain = result(1.25, True), result(1., True), result(1.25, False)
    q = np.random.default_rng(42).uniform(-.5, .5, (67, 3))
    # The two carbon-oxygen images tie. The phases differ off the
    # commensurate mesh even with exactly equal force constants.
    np.testing.assert_array_equal(ref.get_force_constants(), plain.get_force_constants())
    assert np.abs(ref.band_structure(q) - plain.band_structure(q)).max() > 1.e-3
    for left, right in ((ref, plain), (plain, ref)):
        with pytest.raises(ValueError, match="image convention"):
            left.mode_error_bound(right)

    bound = ref.mode_error_bound(other)
    assert bound == other.mode_error_bound(ref)
    assert ref.mode_error_bound(ref).squared_energy == 0.
    for x, y in ((ref.band_structure(q), other.band_structure(q)),
                 (ref.mesh_energies((3, 4, 4)), other.mesh_energies((3, 4, 4)))):
        error = np.max(np.abs(x * np.abs(x) - y * np.abs(y)))
        assert 0 < error <= bound.squared_energy + 1.e-16


def test_molecular_bound_before_and_after_internal_projection():
    a = Atoms("CH", positions=[[0, 0, 0], [1.25, 0, 0]], masses=[12., 1.])
    ref, out = (Vibrations(HarmonicModel(stiffness=(k, 2., 3.))).run(a) for k in (1., -.5))
    bound = out.mode_error_bound(ref)
    assert bound.squared_energy == pytest.approx(1.5 * units.hbar**2)
    assert out.mode_error_bound(ref, iterations=0) == bound
    with pytest.raises(ValueError, match="iterations"):
        out.mode_error_bound(ref, iterations=-1)
    for x, y in ((out.get_energies(), ref.get_energies()),
                 (out.get_internal_energies(), ref.get_internal_energies())):
        lo, hi = bound.intervals(x)
        assert np.all(lo <= y.real - y.imag + 1.e-14) and np.all(y.real - y.imag <= hi + 1.e-14)
        assert bound.uncertain(x)[0]
    with pytest.raises(RuntimeError, match="failed"):
        out.mode_error_bound(VibrationResult(a, 0., failed=True))
    with pytest.raises(TypeError, match="VibrationResult"):
        out.mode_error_bound(None)
    out.atoms.set_masses([12., 2.])
    with pytest.raises(ValueError, match="masses"):
        out.mode_error_bound(ref)
    ref.atoms.set_masses([12., 2.])
    with pytest.raises(ValueError, match="masses"):
        out.mode_error_bound(ref)


def test_active_directions_and_order_must_match():
    a = Atoms("HO", positions=[[0, 0, 0], [1., 0, 0]], masses=[1., 16.])
    calc = Vibrations(HarmonicModel())
    with pytest.raises(ValueError, match="directions"):
        calc.run(a, indices=[0, 1]).mode_error_bound(calc.run(a, indices=[1, 0]))
    a.set_constraint(FixCartesian(0, mask=[True, False, False]))
    out = calc.run(a)
    ref = Vibrations(HarmonicModel(stiffness=[3., 3., 5.])).run(a)
    assert out.mode_error_bound(ref).squared_energy == pytest.approx(units.hbar**2 / 16.)
    a.set_constraint(FixCartesian(0, mask=[False, True, False]))
    with pytest.raises(ValueError, match="directions"):
        out.mode_error_bound(calc.run(a))
