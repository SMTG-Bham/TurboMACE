"""Per-atom centroid-virial kinetic-energy tensors (#525).

In an anisotropic harmonic trap ``sum_a k_a/2 x_a^2`` each Cartesian component is a one-dimensional oscillator, so
the tensor's principal components have exact finite-P values: with ``omega_a^2 = k_a/m`` and the free ring-polymer
frequencies ``omega_k``, ``<x_a^2> = sum_k 1/(beta m (omega_a^2 + omega_k^2))`` and ``K_aa = k_a <x_a^2>/2``; the
off-diagonal components average to zero.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import AnisotropicTrap, Crash, crash_after
from turbomace import units
from turbomace.pimd import PILE, mean_and_error, pimd, read_trajectory
from turbomace.pimd.estimators import bond_frame
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

K_AXES = (0.25, 1.0, 4.0)  # eV/A^2: beta hbar omega = 1.25, 2.5 and 5 for H at 300 K
MH = 1.008


def hydrogens(n_walkers, n_atoms, spacing=0.3):
    return [Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)) + spacing * np.arange(n_atoms)[:, None])
            for _ in range(n_walkers)]


def exact_component(k, m, P, T):
    """Exact finite-P (Trotter) centroid-virial kinetic energy of one Cartesian component in the trap (eV)."""
    beta = 1.0 / (units.kB * T)
    wk = frequencies(P) * P / (beta * units.hbar)
    return 0.5 * k * np.sum(1.0 / (beta * m * (k / m + wk ** 2)))


def test_traces_are_the_per_atom_kinetic_energies():
    """The tensors are symmetric, their traces are ``kinetic_cv_atoms`` and a frame's traces sum to the logged
    ``kinetic_cv``, with Trotter and Eco springs, centroids or beads in the trajectory, and in microbatches (same
    bits)."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=40, seed=3, log_interval=5, trajectory_interval=5,
              thermostat=PILE(tau=20.0), init="free", kinetic_cv_tensors=True)
    runs = {"trotter": pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), **kw),
            "eco": pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), path_integral="eco", omega_max=4000.0, **kw),
            "beads": pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), beads_in_trajectory=True, **kw)}
    for name, res in runs.items():
        for r in res:
            t = r.kinetic_cv_tensors
            assert t.shape == (9, 3, 3, 3), name
            np.testing.assert_array_equal(t, t.transpose(0, 1, 3, 2))
            np.testing.assert_allclose(np.trace(t, axis1=2, axis2=3), r.kinetic_cv_atoms, rtol=1e-12, atol=1e-15)
            assert np.abs(t[:, :, 0, 1]).max() > 0  # the cross terms are kept, not zeroed
            log = r.log[np.isin(r.log["step"], r.trajectory_steps)]
            np.testing.assert_allclose(np.trace(t, axis1=2, axis2=3).sum(1), log["kinetic_cv"], rtol=1e-12)
    np.testing.assert_array_equal(runs["beads"][1].kinetic_cv_tensors, runs["trotter"][1].kinetic_cv_tensors)
    split = pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), max_atoms=4, **kw)
    for a, b in zip(runs["trotter"], split):
        np.testing.assert_array_equal(b.kinetic_cv_tensors, a.kinetic_cv_tensors)


def test_anisotropic_trap_matches_the_exact_components():
    """Trapped hydrogens (P = 8, 300 K): each principal component of the tensor matches the exact finite-P kinetic
    energy of its one-dimensional oscillator within errors, the stiff axis well above the classical ``kB T/2``,
    and the off-diagonal components vanish."""
    P, T, n, W = 8, 300.0, 8, 8
    steps, interval, discard = 8000, 10, 1000
    res = pimd(hydrogens(W, n), AnisotropicTrap(K_AXES), beads=P, temperature=T, timestep=0.5, steps=steps, seed=7,
               thermostat=PILE(tau=20.0), init="free", log_interval=100, trajectory_interval=interval,
               kinetic_cv_tensors=True)
    skip = discard // interval

    def walker_mean(a, b):
        stats = [mean_and_error(r.kinetic_cv_tensors[:, :, a, b].mean(1), skip=skip) for r in res]
        return np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)

    for a, k in enumerate(K_AXES):
        exact = exact_component(k, MH, P, T)
        mean, err = walker_mean(a, a)
        assert err < 0.01 * exact
        assert abs(mean - exact) < 4 * err, (a, mean, exact, err)
    assert exact_component(K_AXES[2], MH, P, T) > 1.8 * 0.5 * units.kB * T
    for a, b in ((0, 1), (0, 2), (1, 2)):
        mean, err = walker_mean(a, b)
        assert abs(mean) < 4 * err and err < 0.01 * exact_component(K_AXES[0], MH, P, T)


def _rotations(n, rng):
    q, r = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    return q * np.sign(np.linalg.det(q))[:, None, None]  # proper rotations (columns are the axes)


def test_bond_frame_recovers_the_principal_components():
    """A tensor that is diagonal in a frame along a bond, rotated into the laboratory frame frame by frame, comes
    back diagonal in :func:`bond_frame`; with the cell, bond vectors across a periodic boundary are minimum images;
    without a third atom only the along-bond component and the perpendicular sum are fixed."""
    rng = np.random.default_rng(0)
    F = 6
    R = _rotations(F, rng)
    D = np.diag([0.08, 0.03, 0.02])
    lab = np.einsum("fai,ij,fbj->fab", R, D, R)  # R D R^T, with the frame's axes as R's columns
    x = np.zeros((F, 3, 3))
    x[:, 0] = rng.normal(size=(F, 3))
    x[:, 1] = x[:, 0] + 0.96 * R[:, :, 0]
    x[:, 2] = x[:, 0] + 0.5 * R[:, :, 0] + 0.8 * R[:, :, 1]
    t = np.zeros((F, 3, 3, 3))
    t[:, 0] = lab
    got = bond_frame(t, x, atom=0, bonded=1, plane=2)
    np.testing.assert_allclose(got, np.broadcast_to(D, got.shape), atol=1e-15)
    cell = np.diag([10.0, 11.0, 12.0])
    wrapped = x.copy()
    wrapped[:, 1] += cell[0] - cell[2]
    np.testing.assert_allclose(bond_frame(t, wrapped, 0, 1, 2, cell=cell), got, atol=1e-14)
    assert np.abs(bond_frame(t, wrapped, 0, 1, 2) - got).max() > 1e-3
    loose = bond_frame(t, x, 0, 1)
    np.testing.assert_allclose(loose[:, 0, 0], D[0, 0], atol=1e-15)
    np.testing.assert_allclose(loose[:, 1, 1] + loose[:, 2, 2], D[1, 1] + D[2, 2], atol=1e-15)
    with pytest.raises(ValueError, match="frames, n, 3, 3"):
        bond_frame(t[:, :, :2], x, 0, 1)


@pytest.mark.parametrize("changing", [False, True])
def test_bond_frame_uses_shortest_images_in_skew_cells(changing):
    from itertools import product

    cells = np.array([[[3., 0, 0], [2.5, 1., 0], [0, .2, 5.]],
                      [[3., 0, .1], [2.6, .9, 0], [0, .3, 4.8]]])
    if not changing:
        cells[1] = cells[0]
    frac = np.array([[0., 0., 0.], [.45, .45, 0.], [.40, .48, .17]])
    x = frac @ cells
    shifts = np.array(list(product(range(-2, 3), repeat=3)))
    D = np.diag([1., 4., 8.])
    t = np.tile(D, (len(x), len(frac), 1, 1))
    expected = []
    for frame, lattice in zip(x, cells):
        candidates = frame[1:, None, :] + shifts @ lattice
        bond, plane = candidates[np.arange(2), np.linalg.norm(candidates, axis=2).argmin(1)]
        along = bond / np.linalg.norm(bond)
        across = plane - (along @ plane) * along
        across /= np.linalg.norm(across)
        rotation = np.stack([along, across, np.cross(along, across)])
        expected.append(rotation @ D @ rotation.T)
    got = bond_frame(t, x, 0, 1, plane=2, cell=cells if changing else cells[0])
    np.testing.assert_allclose(got, expected, atol=1e-13)


def test_disk_frames_and_restarts(tmp_path):
    """Frames kept on disk equal those kept in memory, also across a crash and restart (bit for bit) and through
    ``read_trajectory`` with memory maps; a restart that switches the tensors off is refused."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=5, log_interval=5, trajectory_interval=5,
              thermostat=PILE(tau=20.0), init="free", kinetic_cv_tensors=True)
    mem = pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), steps=40, **kw)
    d = tmp_path / "run"
    with pytest.raises(Crash):
        pimd(hydrogens(2, 3), crash_after(AnisotropicTrap(K_AXES), 30), steps=40, checkpoint_dir=d,
             checkpoint_interval=10, **kw)
    disk = pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), steps=40, checkpoint_dir=d, **kw)
    for a, b in zip(mem, disk):
        np.testing.assert_array_equal(b.trajectory_steps, a.trajectory_steps)
        np.testing.assert_array_equal(b.kinetic_cv_tensors, a.kinetic_cv_tensors)
    maps = read_trajectory(d, 1, mmap=True)
    np.testing.assert_array_equal(maps["kinetic_cv_tensors"], mem[1].kinetic_cv_tensors)
    with pytest.raises(ValueError, match="kinetic_cv_tensors"):
        pimd(hydrogens(2, 3), AnisotropicTrap(K_AXES), steps=50, checkpoint_dir=d, **dict(kw, kinetic_cv_tensors=False))


def test_off_by_default_and_argument_checks(tmp_path):
    """Without the option nothing changes: the same bits, no tensors and no tensor file; the option needs
    trajectory frames and a boolean."""
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=20, seed=5, log_interval=5, trajectory_interval=5,
              thermostat=PILE(tau=20.0), init="free")
    off = pimd(hydrogens(1, 3)[0], AnisotropicTrap(K_AXES), checkpoint_dir=tmp_path / "off", **kw)
    on = pimd(hydrogens(1, 3)[0], AnisotropicTrap(K_AXES), kinetic_cv_tensors=True, **kw)
    assert off.kinetic_cv_tensors is None and off.config["kinetic_cv_tensors"] is False
    assert "kinetic_cv_tensors" not in read_trajectory(tmp_path / "off", 0)
    np.testing.assert_array_equal(on.beads, off.beads)
    np.testing.assert_array_equal(on.trajectory, off.trajectory)
    np.testing.assert_array_equal(on.kinetic_cv_atoms, off.kinetic_cv_atoms)
    h = hydrogens(1, 2)[0]
    with pytest.raises(ValueError, match="trajectory_interval"):
        pimd(h, AnisotropicTrap(K_AXES), beads=2, steps=1, kinetic_cv_tensors=True)
    with pytest.raises(TypeError, match="kinetic_cv_tensors"):
        pimd(h, AnisotropicTrap(K_AXES), beads=2, steps=1, trajectory_interval=1, kinetic_cv_tensors="yes")
