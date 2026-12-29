"""LO-TO splitting away from Gamma: the Gonze-Lee non-analytic correction of ``PhononResult.band_structure``.

- A rigid-ion crystal (fixed point charges, TurboMACE's own direct-Ewald ``Electrostatics``, independent of the
  dipole-dipole code under test): a small supercell with the correction (Z = Q I, eps = I) gives the larger supercell's
  plain result at q-points commensurate only with the larger one; without the correction it does not.
- The dipole-dipole Ewald sum does not depend on its splitting parameter, its q -> 0 limit along a direction is
  ``gamma_limit``, commensurate points of the supercell are unchanged, and zero Born charges reproduce ASE.
"""

import numpy as np
import pytest

from support.vibration_helpers import SpringLatticeModel, lattice_cell
from turbomace.phonons import Phonons, _dipole_dipole

Z = np.array([[1.5, .4, .3], [.8, -.3, .1], [.1, 1.3, .6]])  # off-diagonal, nonsymmetric: field vs displacement axes
EPS = np.array([[3.1, .3, -.6], [.3, 2.1, .2], [-.6, .2, 4.2]])


@pytest.fixture(scope="module")
def spring():
    lattice = np.array([[3., 0., 0.], [.5, 2.6, 0.], [.2, .3, 3.4]])
    model = SpringLatticeModel(lattice=lattice, stiffness=2.0)
    result = Phonons(model, supercell=(2, 2, 2)).run(lattice_cell(model, basis=2))
    assert not result.failed, result.error
    return result


def _nac(result):
    return dict(becs=np.stack([Z, -Z]), dielectric=EPS)


def test_zero_charges_reproduce_ase(spring):
    """Zero Born charges: the corrected path (its own lattice sum, masses and units) equals ASE's result and modes."""
    q = np.array([[0, 0, 0], [.13, -.21, .37], [.5, .25, 0], [.31, .07, -.44]])
    zero = dict(becs=np.zeros((2, 3, 3)), dielectric=EPS)
    e_ase, m_ase = spring.band_structure(q, modes=True)
    e, m = spring.band_structure(q, modes=True, **zero)
    np.testing.assert_allclose(e, e_ase, atol=1e-8)  # (acoustic modes at Gamma: square roots of rounding)
    # modes up to a sign (and degenerate rotations): compare the projectors weighted by the masses
    w = np.sqrt(spring.atoms.get_masses())[None, None, :, None]
    for k in range(len(q)):
        a, b = (m_ase[k] * w[0]).reshape(6, 6), (m[k] * w[0]).reshape(6, 6)
        for lo in range(6):
            same = np.abs(e[k] - e[k][lo]) < 1e-6
            pa, pb = a[same].T @ a[same].conj(), b[same].T @ b[same].conj()
            np.testing.assert_allclose(pb, pa, atol=1e-9)


@pytest.mark.parametrize("q", [[.13, -.21, .37], [0, 0, .01], [.5, .5, .5]])
def test_ewald_sum_does_not_depend_on_its_split(spring, q):
    atoms, z = spring.atoms, np.stack([Z, -Z])
    qc = np.asarray(q) @ (2 * np.pi * np.linalg.inv(atoms.cell.array).T)
    ref = _dipole_dipole(atoms, z, EPS, qc)
    lam0 = np.sqrt(np.pi) / atoms.get_volume() ** (1 / 3)
    for f in (0.6, 1.7):
        np.testing.assert_allclose(_dipole_dipole(atoms, z, EPS, qc, lam=f * lam0), ref,
                                   atol=1e-9 * np.abs(ref).max())
    np.testing.assert_allclose(ref, ref.conj().T, atol=1e-12 * np.abs(ref).max())  # Hermitian


def test_folded_wave_and_unwrapped_basis_share_the_same_ewald_sum(spring, monkeypatch):
    from turbomace.phonons import _DipoleSum

    atoms, z = spring.atoms.copy(), np.stack([Z, -Z])
    eps = EPS + np.diag([1., 8., 14.])
    recip = 2 * np.pi * np.linalg.inv(atoms.cell.array).T
    q = np.array([.21, -.43, 1.19]) @ recip
    ref = _dipole_dipole(atoms, z, eps, q)
    shifted = q + np.array([3, -2, 1]) @ recip
    np.testing.assert_allclose(_dipole_dipole(atoms, z, eps, shifted), ref, atol=1e-12, rtol=1e-12)
    base = np.sqrt(np.pi) * np.linalg.det(eps)**(1 / 6) / atoms.get_volume()**(1 / 3)
    for multiple in (.6, 1.6):
        val = _dipole_dipole(atoms, z, eps, q, lam=multiple * base)
        np.testing.assert_allclose(val, ref, atol=1e-12, rtol=1e-12)
    translation = np.array([12, 40, -27]) @ atoms.cell.array
    atoms.positions[1] += translation
    phase = np.repeat([1., np.exp(-1j * (translation @ q))], 3)
    expected = ref * phase[:, None] * phase.conj()
    np.testing.assert_allclose(_dipole_dipole(atoms, z, eps, q), expected, atol=1e-12, rtol=1e-12)
    monkeypatch.setattr(_DipoleSum, "cache_bytes", 0)
    np.testing.assert_allclose(_dipole_dipole(atoms, z, eps, q), expected, atol=1e-12, rtol=1e-12)


def test_response_cache_respects_in_place_changes(spring):
    from dataclasses import replace

    result = replace(spring, atoms=spring.atoms.copy())
    z, eps = np.stack([Z, -Z]), EPS.copy()
    first = result._nac(z, eps)
    again = result._nac(z.copy(), eps.copy())
    assert again._dipoles is first._dipoles
    z *= 1.1
    charges = result._nac(z, eps)
    assert charges._dipoles is not first._dipoles
    np.testing.assert_allclose(charges._dd([.2, .1, .4]), 1.21 * first._dd([.2, .1, .4]), atol=1e-12)
    eps[1, 1] += .5
    medium = result._nac(z, eps)
    assert medium._dipoles is not charges._dipoles
    result.atoms.positions[0, 1] += .03
    assert result._nac(z, eps)._dipoles is not medium._dipoles


def test_small_q_approaches_the_gamma_limit(spring):
    """Along a fixed direction, q -> 0 gives ``gamma_limit`` for the optical modes (the remaining terms are analytic in
    q, so the gap shrinks at least linearly)."""
    atoms = spring.atoms
    hkl = np.array([.3, -.2, .5])
    cart = hkl @ (2 * np.pi * np.linalg.inv(atoms.cell.array).T)
    limit = spring.gamma_limit(cart, **_nac(spring))
    gaps = [np.abs(spring.band_structure([t * hkl], **_nac(spring))[0] - limit)[3:].max() for t in (1e-3, 1e-4, 1e-5)]
    assert gaps[2] <= gaps[1] / 5 + 1e-12 and gaps[1] <= gaps[0] / 5 + 1e-12, gaps
    assert gaps[2] < 1e-5 * np.abs(limit).max(), gaps
    assert np.abs(limit[-1] - spring.band_structure([[0, 0, 0]])[0][-1]) > 1e-3  # the splitting is not negligible
    exact = spring.band_structure([[0, 0, 0]], **_nac(spring))[0]
    np.testing.assert_allclose(exact, spring.band_structure([[0, 0, 0]])[0], atol=1e-8)  # analytic at Gamma itself


def test_commensurate_points_are_unchanged(spring):
    """At q-points of the supercell's own grid the correction adds and subtracts the same sum."""
    q = [[.5, 0, 0], [0, .5, .5], [.5, .5, .5]]
    np.testing.assert_allclose(spring.band_structure(q, **_nac(spring)), spring.band_structure(q), atol=1e-9)
    off = [[.25, 0, 0]]
    assert np.abs(spring.band_structure(off, **_nac(spring)) - spring.band_structure(off)).max() > 1e-4


def test_band_path_and_dos(spring):
    """``get_band_structure`` and ``get_dos`` take the same inputs; the DOS keeps its 3N normalisation."""
    path = spring.atoms.cell.bandpath("GX", npoints=5)
    bs = spring.get_band_structure(path, **_nac(spring))
    np.testing.assert_allclose(bs.energies[0], spring.band_structure(path.kpts, **_nac(spring)), atol=1e-12)
    dos = spring.get_dos(kpts=(3, 3, 3), **_nac(spring))
    mesh = spring.mesh_energies((3, 3, 3), **_nac(spring))
    np.testing.assert_allclose(mesh.ravel(), dos.get_energies(), atol=1.e-12)
    with pytest.raises(ValueError, match="polar"):
        spring.mesh_energies((3, 3, 3), method="fft", **_nac(spring))
    assert dos.get_weights().sum() == pytest.approx(6.0)
    parts = [spring.get_dos(kpts=(3, 3, 3), indices=[i], **_nac(spring)).get_weights().sum() for i in (0, 1)]
    assert sum(parts) == pytest.approx(6.0) and min(parts) > 0  # projections onto the two atoms add up
    plain = spring.get_dos(kpts=(3, 3, 3))
    assert not np.allclose(np.sort(dos.get_energies()), np.sort(plain.get_energies()))


def test_inputs_are_validated(spring):
    with pytest.raises(ValueError, match="both becs and dielectric"):
        spring.band_structure([[.1, 0, 0]], becs=np.zeros((2, 3, 3)))
    with pytest.raises(ValueError, match="acoustic sum rule"):
        spring.band_structure([[.1, 0, 0]], becs=np.ones((2, 3, 3)), dielectric=EPS)
    with pytest.raises(ValueError, match="symmetric"):
        spring.band_structure([[.1, 0, 0]], becs=np.zeros((2, 3, 3)), dielectric=[[1, 1, 0], [0, 1, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="born=True is ASE's own correction; this analysis applies Gonze and Lee's"):
        spring._nac(**_nac(spring)).band_structure(np.array([[.1, 0, 0]]), born=True)


def test_correction_refuses_mean_minimum_images_and_failed_results(spring):
    from dataclasses import replace
    from types import SimpleNamespace

    mean_images = replace(spring, _analysis=SimpleNamespace(use_mean_minimum_images=True))
    with pytest.raises(NotImplementedError, match="not available for results run with use_mean_minimum_images=True"):
        mean_images.band_structure([[.1, 0, 0]], **_nac(spring))
    failed = replace(spring, failed=True, error="injected failure", _analysis=None)
    with pytest.raises(RuntimeError, match="phonon calculation failed: injected failure"):
        failed.band_structure([[.1, 0, 0]])
    with pytest.raises(RuntimeError, match="phonon calculation failed: incomplete result"):
        replace(spring, _analysis=None).band_structure([[.1, 0, 0]])


# ------------------------------------------------------------------------------------------------ rigid ions
@pytest.fixture(scope="module")
def rigid_ions():
    """CsCl-type point charges +-1 (a = 3 Angstrom), force constants from direct Ewald in 2x2x2 and 4x4x4 supercells."""
    from ase import Atoms

    from turbomace.electrostatics import Electrostatics

    at = Atoms("CsCl", scaled_positions=[[0, 0, 0], [.5, .5, .5]], cell=np.eye(3) * 3.0, pbc=True)
    at.set_initial_charges([1.0, -1.0])
    out = {}
    for n, grid in ((2, 8), (4, 14)):
        pot = Electrostatics("ewald", cutoff=10.0, alpha=0.5, grid=(grid,) * 3)
        r = Phonons(pot, supercell=(n, n, n), delta=0.005, symmetrize=0, acoustic=False,
                    method="standard").run(at)
        assert not r.failed, r.error
        out[n] = r
    return at, out


def test_rigid_ions_small_supercell_with_correction_matches_the_larger_one(rigid_ions):
    """Point charges have only dipole-dipole force constants (Z = Q I, eps = I), so the 2x2x2 supercell with the
    correction reproduces the 4x4x4 supercell at q-points commensurate with the latter only; the 2x2x2 supercell
    without it does not."""
    at, r = rigid_ions
    becs = np.stack([np.eye(3), -np.eye(3)])
    q = [[.25, 0, 0], [.25, .25, 0], [.25, .25, .25], [.75, .25, 0], [.25, .5, 0]]
    big = r[4].band_structure(q)
    small = r[2].band_structure(q, becs=becs, dielectric=np.eye(3))
    plain = r[2].band_structure(q)
    scale = np.abs(big).max()
    assert np.abs(small**2 - big**2).max() <= 2e-4 * scale**2, np.abs(small**2 - big**2).max() / scale**2
    assert np.abs(plain**2 - big**2).max() > 2e-2 * scale**2
