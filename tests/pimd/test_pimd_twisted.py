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


@pytest.mark.parametrize("height,distance,T,expected", [
    (.10, .50, 150., (398.545, 399.916)), (.15, .60, 100., (199.226, 200.871)),
    (.25, .70, 100., (58.894, 59.525)), (.35, .70, 100., (31.237, 31.683)),
])
def test_grid_sum_over_all_paths_agrees_with_closing_spring_integration(height, distance, T, expected):
    """Enumerate the path integral by transfer matrices. The endpoint trace is
    independent of thermodynamic integration and has no sampling uncertainty.
    """
    from turbomace.pimd.twisted import _estimate

    x = np.linspace(-1.3, 1.3, 201)
    u = height * ((2 * x / distance)**2 - 1)**2
    kT = units.kB * T
    for beads, target in zip([64, 128], expected):
        spring = 1.008 * beads * kT**2 / units.hbar**2
        action = ((u[:, None] + u[None, :]) / beads + spring * (x[:, None] - x[None, :])**2) / (2 * kT)
        link = np.exp(-action)
        opened = np.linalg.matrix_power(link / np.linalg.norm(link), beads - 1)
        ratio = (opened * link[:, ::-1]).sum() / (opened * link).sum()
        delta = 2 * spring * x[:, None] * x[None, :]
        t, w = np.polynomial.legendre.leggauss(16)
        xi = (t + 1) / 2
        means = [np.average(delta, weights=opened * np.exp(-action - z * delta / kT)) for z in xi]
        result = _estimate(np.repeat(np.array(means)[:, None, None], 2, axis=2), xi, w/2, kT)
        assert result.log_ratio == pytest.approx(np.log(ratio), abs=2.e-5)
        assert result.splitting * 8065.544 == pytest.approx(target, abs=.002)
        assert result.error == 0.


def test_sampled_splitting_of_the_quartic_double_well():
    """Two seeds, three walkers at each of ten points, 2,400 steps each.
    Compare to the 32-bead grid sum within five correlated standard errors.
    """
    from pimd.test_pimd_instanton import DoubleWell
    from turbomace.pimd import pimd_splitting

    left = Atoms("H", positions=[[-.35, 0., 0.]])
    for seed in (23, 41):
        result = pimd_splitting(left, DoubleWell(.25, .35), 32, 100., rotation=np.diag([-1., 1., 1.]),
                                steps=2400, points=10, replicas=3, timestep=.5, discard=240., seed=seed)
        assert result.log_ratio < 0 and result.log_ratio_error > 0
        assert 0 < result.error * 8065.544 < 22.
        assert abs(result.splitting - 56.862 / 8065.544) < 5 * result.error
        assert np.all(result.integrand_error > 0)
    np.testing.assert_array_equal(left.positions, [[-.35, 0., 0.]])


def test_unresolved_twisted_ratio_reports_the_integral_without_clipping_it():
    from turbomace import TurboMACEWarning
    from turbomace.pimd.twisted import _estimate

    with pytest.warns(TurboMACEWarning, match="not resolved"):
        out = _estimate(-np.ones((2, 1, 16)), np.array([.2, .8]), np.ones(2) / 2, 1.)
    assert out.log_ratio == 1. and np.isnan(out.splitting) and np.isnan(out.error)


def test_fixed_host_microbatch_and_validation():
    from support.pimd_helpers import HarmonicTrap
    from turbomace.pimd import pimd_splitting

    at = Atoms("HO", positions=[[-.3, 0., 0.], [0., 0., 2.]])
    at.set_constraint(FixAtoms(indices=[1]))
    opts = dict(beads=4, temperature=300., steps=10, points=2, rotation=np.diag([-1., 1., 1.]))
    trap = HarmonicTrap(2.)
    a = pimd_splitting(at, trap, **opts)
    b = pimd_splitting(at, trap, **opts, max_atoms=4)
    np.testing.assert_array_equal(a.integrand, b.integrand)
    assert max(trap.batch_atoms) == 16 and min(trap.batch_atoms) == 4
    for arg, value in [("beads", 1), ("discard", 20.), ("points", 0), ("timestep", -1.), ("seed", -1)]:
        with pytest.raises(ValueError, match=arg):
            pimd_splitting(at, trap, **{**opts, arg: value})
