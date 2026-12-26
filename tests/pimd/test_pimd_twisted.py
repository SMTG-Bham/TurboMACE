"""Normal modes, integrands and two-well splitting from mixed closing springs (#1089)."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from turbomace import units
from turbomace.pimd.twisted import _mixed_modes, _Modes, _Symmetry


@pytest.mark.parametrize("beads", [2, 3, 7, 64])
def test_mixed_modes_reproduce_every_link(beads):
    xi = np.array([0., .06, .5, .83, 1.])
    modes, freq = _mixed_modes(beads, xi)
    x = np.random.default_rng(12).normal(size=beads)
    for coupling, c, w in zip(xi, modes, freq):
        np.testing.assert_allclose(c.T @ c, np.eye(beads), rtol=0, atol=5.e-14)
        expected = (np.sum(np.diff(x)**2) + (1 - coupling) * (x[-1] - x[0])**2
                    + coupling * (x[-1] + x[0])**2)
        assert np.sum((w * (c.T @ x))**2) == pytest.approx(expected, rel=5.e-14)


@pytest.mark.parametrize("scheme", ["exact", "cayley"])
def test_free_step_and_integrand_against_cartesian_spring_matrix(scheme):
    from scipy.linalg import expm

    beads, replicas = 5, 2
    at = Atoms("H2O", positions=[[1., 0., 0.], [2., .3, .1], [4., .3, .5]])
    mass = at.get_masses()
    perm = [1, 0, 2]
    rotation = np.diag([-1., 1., 1.])
    origin = np.array([1.5, 0., 0.])
    sym = _Symmetry(at, mass, perm, rotation, origin, None)
    xi = np.array([.07, .5, .84])
    dt, thermal = .6 * units.fs, 300. * units.kB
    setup = _Modes(sym, mass, beads, xi, replicas, thermal, dt, units.fs, scheme, torch.device("cpu"))
    setup.damp.fill_(1.)
    setup.sigma.zero_()
    rng = np.random.default_rng(3)
    shape = (beads, len(xi), replicas, len(at), 3)
    x, v = rng.normal(size=(2, *shape))
    q, p = setup.modes(torch.from_numpy(x)), setup.modes(torch.from_numpy(v))
    after, momentum = setup.step(q, p, torch.zeros_like(torch.from_numpy(x)))
    out = torch.empty(shape, dtype=torch.float64)
    integrand = setup.positions(after, out).numpy()
    velocity = (setup.C @ momentum).sum(0).transpose(0, 1).reshape(shape).numpy()
    final = (out.numpy() - sym.centre) * np.sqrt(mass[:, None])
    dim = 3 * len(at)
    transform = np.kron(np.eye(len(at))[perm], rotation)
    eye = np.eye(beads * dim)
    start, end = eye[:dim], eye[-dim:]
    links = eye[dim:] - eye[:-dim]
    close, twist = end - start, end - transform @ start
    derivative = twist.T @ twist - close.T @ close
    for i, z in enumerate(xi):
        matrix = setup.spring**2 * (links.T @ links + close.T @ close + z * derivative)
        a = np.block([[0 * eye, eye], [-matrix, 0 * eye]]) * dt
        identity = np.eye(len(a))
        step = expm(a) if scheme == "exact" else np.linalg.solve(identity - .5 * a, identity + .5 * a)
        for r in range(replicas):
            coords, speed = np.split(step @ np.r_[x[:, i, r].ravel(), v[:, i, r].ravel()], 2)
            np.testing.assert_allclose(final[:, i, r].ravel(), coords, rtol=0, atol=1.e-13)
            np.testing.assert_allclose(velocity[:, i, r].ravel(), speed, rtol=0, atol=1.e-13)
            expected = .5 * setup.spring**2 * coords @ derivative @ coords / beads
            assert integrand[i, r] == pytest.approx(expected, abs=1.e-13)


def test_operation_preserves_species_masses_lattice_images_and_fixed_atoms():
    at = Atoms("H2O", positions=[[.1, 0., 0.], [3.7, 0., 0.], [0., 0., 0.]], cell=[4., 5., 6.], pbc=True)
    at.set_constraint(FixAtoms(indices=[2]))
    m = at.get_masses()
    images = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0]])
    mirror = np.diag([-1, 1, 1])
    swap = [1, 0, 2]
    sym = _Symmetry(at, m, swap, mirror, np.zeros(3), images)
    np.testing.assert_allclose(sym.centre[:, 0], [.2, 3.8, 0.])
    for p, r, img, message in [
        ([1, 2, 0], None, None, "twice"),
        ([0, 2, 1], None, None, "elements"),
        (swap, 2 * mirror, None, "orthogonal"),
        (swap, np.eye(3)[[1, 0, 2]], None, "lattice"),
        (swap, mirror, images[:2], "integer"),
        (swap, np.eye(3), images, "square"),
        (None, None, None, "mobile"),
    ]:
        with pytest.raises(ValueError, match=message):
            _Symmetry(at, m, p, r, [0, 0, 0], img)
    with pytest.raises(ValueError, match="masses"):
        _Symmetry(at, np.array([2., 1., 16.]), swap, mirror, [0, 0, 0], images)
    with pytest.raises(ValueError, match="fixed"):
        _Symmetry(at, m, swap, mirror, [1, 0, 0], images)
