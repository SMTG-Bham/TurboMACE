"""Directional Gamma limits of a two-mass lattice with analytic optical modes."""

import numpy as np
import pytest
from ase import units

from support.vibration_helpers import SpringLatticeModel, lattice_cell
from turbomace.phonons import Phonons


def spring_result(stiffness=2.0, rotation=None):
    # A skew input cell with two inequivalent masses; each site has two springs to the other basis atom.
    lattice = np.array([[3., 0., 0.], [.5, 2.6, 0.], [.2, .3, 3.4]])
    if rotation is not None:
        lattice = lattice @ rotation.T
    model = SpringLatticeModel(lattice=lattice, stiffness=stiffness)
    result = Phonons(model, supercell=(2, 1, 1)).run(lattice_cell(model, basis=2))
    assert not result.failed, result.error
    return result


@pytest.fixture(scope="module")
def result():
    return spring_result()


def test_diatomic_analytic_splitting_and_modes(result):
    q = np.array([1., 2., -1.])
    q /= np.linalg.norm(q)
    # Off-diagonal, nonsymmetric Born charge distinguishes field and displacement axes.
    z = np.array([[1.5, .4, .3], [.8, -.3, .1], [.1, 1.3, .6]])
    becs = np.stack([z, -z])
    eps = np.array([[3.1, .3, -.6], [.3, 2.1, .2], [-.6, .2, 4.2]])
    atoms = result.atoms
    ordinary = result.band_structure([[0, 0, 0]])[0]
    values, modes = result.gamma_limit(q, becs=becs, dielectric=eps, modes=True)
    # SI electrostatic prefactor and phonon-energy conversion, independent of the implementation.
    force_constant = units._e * 1e10 / (units._eps0 * atoms.get_volume())
    reduced_mass = 1 / np.sum(1 / atoms.get_masses())
    projected = q @ z
    to_squared = 4.0 / reduced_mass
    lo_squared = to_squared + force_constant * (projected @ projected) / (reduced_mass * (q @ eps @ q))
    factor = units._hbar * 1e10 / np.sqrt(units._e * units._amu)
    np.testing.assert_allclose(values, factor * np.sqrt([0, 0, 0, to_squared, to_squared, lo_squared]),
                               atol=2e-9)
    displacement = modes[-1, 0] - modes[-1, 1]
    assert abs(displacement @ projected) == pytest.approx(np.linalg.norm(displacement) * np.linalg.norm(projected))
    weighted = (modes * np.sqrt(atoms.get_masses())[None, :, None]).reshape(6, 6)
    np.testing.assert_allclose(weighted @ weighted.T, np.eye(6), atol=2e-13)
    np.testing.assert_allclose(modes[:3, 0], modes[:3, 1], atol=2e-14)
    np.testing.assert_allclose(result.gamma_limit(-10 * q, becs=becs, dielectric=eps), values, atol=2e-9)
    zero_charge = result.gamma_limit(q, becs=0 * becs, dielectric=eps)
    np.testing.assert_allclose(zero_charge * abs(zero_charge), ordinary * abs(ordinary), atol=2e-16)
    np.testing.assert_array_equal(result.band_structure([[0, 0, 0]])[0], ordinary)

    # Rotate the entire crystal, the direction, and both response tensors together.
    rotation = np.array([[.36, -.48, .8], [.8, .60, 0], [-.48, .64, .60]])
    rotated = spring_result(rotation=rotation)
    np.testing.assert_allclose(rotated.gamma_limit(rotation @ q, becs=rotation @ becs @ rotation.T,
                                                   dielectric=rotation @ eps @ rotation.T), values, atol=2e-9)


def test_transverse_instability_retains_negative_energy():
    result = spring_result(stiffness=-.25)
    z = np.stack([np.eye(3), -np.eye(3)])
    ordinary = result.band_structure([[0, 0, 0]])[0]
    corrected = result.gamma_limit([0, 0, 1], becs=z, dielectric=np.eye(3))
    assert np.all(corrected[:2] < 0) and corrected[-1] > 0
    np.testing.assert_allclose(corrected[:2], ordinary[:2], atol=2e-13)
    np.testing.assert_allclose(corrected[2:5], 0, atol=2e-9)


@pytest.mark.parametrize("key, value, message", [
    ("direction", [0, 0, 0], "nonzero"),
    ("direction", [0, np.inf, 1], "direction"),
    ("becs", np.zeros((1, 3, 3)), "shape"),
    ("becs", np.ones((2, 3, 3)), "acoustic sum rule"),
    ("dielectric", [[1, 1, 0], [0, 1, 0], [0, 0, 1]], "symmetric"),
    ("dielectric", np.diag([1, 1, 0]), "positive definite"),
    ("dielectric", np.eye(3, dtype=complex), "real array"),
])
def test_response_inputs_are_validated(result, key, value, message):
    args = dict(direction=[1, 0, 0], becs=np.zeros((2, 3, 3)), dielectric=np.eye(3))
    args[key] = value
    with pytest.raises(ValueError, match=message):
        result.gamma_limit(**args)


def test_requires_neutral_cell_including_charge_alias(result, monkeypatch):
    monkeypatch.setitem(result.atoms.info, "charge", 1)
    with pytest.raises(ValueError, match="neutral"):
        result.gamma_limit([1, 0, 0], becs=np.zeros((2, 3, 3)), dielectric=np.eye(3))


def test_requires_physical_masses():
    result = spring_result()
    result.atoms.set_masses([0., 16.])
    with pytest.raises(ValueError, match="positive finite atomic masses"):
        result.gamma_limit([1, 0, 0], becs=np.zeros((2, 3, 3)), dielectric=np.eye(3))
