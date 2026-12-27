"""Check off-line site assignments and the classical trajectory opt-in."""
from itertools import permutations, product

import numpy as np
import pytest
from ase import Atoms

from support.crystal_helpers import PairCrystal, crystal
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy


def _crystal(numbers, positions, cell=(8., 8., 8.), masses=None):
    atoms = Atoms(numbers=numbers, positions=positions, cell=cell, masses=masses, pbc=True)
    n = len(atoms)
    hessian = np.kron(np.eye(n) - np.ones((n, n)) / n, np.eye(3))
    return HarmonicCrystal(atoms, hessian, 0.)


def test_reassignment_with_drift_frames_and_an_unwrapped_lattice_crossing():
    ref = _crystal([6, 1, 6, 1], [[1., 0., 0.], [1., 0., 1.], [3., 0., 0.], [3., 0., 1.]])
    x = ref.atoms.positions
    swapped = x[[2, 1, 0, 3]]
    shifted = swapped + [24.3, -16.1, 1.]
    wind = x.copy()
    wind[0, 0] += 8.
    wind[2, 0] -= 8.
    frames = np.array([[x, swapped], [shifted, wind]])
    before = frames.copy()
    d = ref.site_distances(frames)
    np.testing.assert_array_equal(frames, before)
    np.testing.assert_array_equal(d.sites, [[[0, 1, 2, 3], [2, 1, 0, 3]], [[2, 1, 0, 3], [0, 1, 2, 3]]])
    np.testing.assert_allclose(d.matched, 0., atol=1.e-13)
    np.testing.assert_allclose(d.labelled, [[[0, 0, 0, 0], [2, 0, 2, 0]], [[2, 0, 2, 0], [8, 0, 8, 0]]],
                               rtol=0., atol=1.e-13)
    np.testing.assert_array_equal(ref.site_distances(x).sites, np.arange(4))


@pytest.mark.parametrize("numbers,masses", [([1, 1], [1., 2.]), ([1, 2], [2., 2.])])
def test_assignment_preserves_mass_and_element(numbers, masses):
    ref = _crystal(numbers, [[0., 0., 0.], [1., 0., 0.]], masses=masses)
    d = ref.site_distances(ref.atoms.positions[::-1])
    np.testing.assert_array_equal(d.sites, [0, 1])
    np.testing.assert_allclose(d.labelled, d.matched, atol=1e-13)
    assert d.labelled.max() >= 1.


def test_equal_distance_tie_keeps_labels():
    ref = _crystal([1, 1], [[1., 0., 0.], [3., 0., 0.]])
    out = ref.site_distances([[2., 0., 0.], [2., 0., 0.]])
    np.testing.assert_array_equal(out.sites, [0, 1])
    np.testing.assert_array_equal(out.matched, [1., 1.])


def test_skew_assignment_against_all_permutations_and_lattice_images():
    cell = np.array([[4., 0., 0.], [3.9, 2., 0.], [.3, .8, 4.]])
    rng = np.random.default_rng(812)
    ref = _crystal([1] * 4, rng.random((4, 3)) @ cell, cell)
    x = ref.atoms.positions
    frames = x + rng.normal(size=(9, 4, 3))
    frames[0] = x + .001
    got = ref.site_distances(frames)
    offsets = np.array(list(product(range(-4, 5), repeat=3))) @ cell
    for i, frame in enumerate(frames):
        shifted = frame - (frame - x).mean(axis=0)
        diff = shifted[:, None, None] - x[None, :, None] - offsets[None, None]
        distances = np.linalg.norm(diff, axis=-1).min(axis=-1)
        best = min(permutations(range(4)), key=lambda p: (distances[range(4), p]**2).sum())
        np.testing.assert_array_equal(got.sites[i], best)
        np.testing.assert_allclose(got.matched[i], distances[range(4), best], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("bad", [None, np.zeros((3, 3)), np.empty((0, 2, 3)), np.full((2, 3), np.nan)])
def test_invalid_frames(bad):
    with pytest.raises(ValueError, match="unwrapped positions"):
        crystal().site_distances(bad)


def test_sampled_classical_frames_resume_without_changing_either_integral(tmp_path):
    ref, model = crystal(), PairCrystal(quartic=1.)
    settings = dict(beads=2, points=2, mass_points=2, steps=11, discard=0., sample_interval=4,
                    timestep=.5, checkpoint_interval=5, seed=7)
    direct = crystal_free_energy(ref, model, **dict(settings, checkpoint_interval=0))
    assert all(w.trajectory is None for w in direct.classical_results)
    with pytest.raises(TypeError, match="save_classical_trajectory"):
        crystal_free_energy(ref, model, run_dir=tmp_path, save_classical_trajectory=1, **settings)
    assert not (tmp_path / "driver.json").exists()
    runs = [crystal_free_energy(ref, model, run_dir=tmp_path, save_classical_trajectory=True, **settings)
            for _ in range(2)]
    for result in runs:
        assert result.free_energy == direct.free_energy
        np.testing.assert_array_equal(result.integrand, direct.integrand)
        np.testing.assert_array_equal(result.quantum.integrand, direct.quantum.integrand)
        for walker in [*result.classical_results, *result.quantum.results]:
            np.testing.assert_array_equal(walker.trajectory_steps, [0, 4, 8])
            assert ref.site_distances(walker.trajectory).sites.shape == (3, 2)
    for left, right in zip(runs[0].classical_results, runs[1].classical_results):
        np.testing.assert_array_equal(left.trajectory, right.trajectory)
    with pytest.raises(ValueError, match="save_classical_trajectory"):
        crystal_free_energy(ref, model, run_dir=tmp_path, **settings)


@pytest.mark.parametrize("calls", [9, 18 + 9], ids=["classical", "quantum"])
def test_resume_between_samples_recovers_both_trajectories(tmp_path, calls):
    """Write a frame at step eight, then lose the work after the checkpoint at step five."""
    from support.pimd_helpers import Crash, crash_after

    ref = crystal()
    options = dict(beads=2, points=2, mass_points=2, steps=17, timestep=.5, discard=0., seed=42,
                   save_classical_trajectory=True)
    dense = crystal_free_energy(ref, PairCrystal(.5), sample_interval=1, **options)
    options.update(sample_interval=4, run_dir=tmp_path, checkpoint_interval=5)
    with pytest.raises(Crash):
        crystal_free_energy(ref, crash_after(PairCrystal(.5), calls), **options)
    resumed = crystal_free_energy(ref, PairCrystal(.5), **options)
    for left, right in ((dense.classical_results, resumed.classical_results),
                        (dense.quantum.results, resumed.quantum.results)):
        assert len(left) == len(right) == 2
        for expected, actual in zip(left, right):
            np.testing.assert_array_equal(actual.trajectory_steps, [0, 4, 8, 12, 16])
            np.testing.assert_array_equal(actual.trajectory, expected.trajectory[::4])
            np.testing.assert_array_equal(ref.site_distances(actual.trajectory).sites,
                                          ref.site_distances(expected.trajectory).sites[::4])
