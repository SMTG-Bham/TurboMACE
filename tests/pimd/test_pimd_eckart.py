"""Angular projection of the molecular closing spring (#1089)."""

import numpy as np
import pytest
import torch
from turbomace.pimd._eckart import _EckartSpring


def test_eckart_against_direct_so3_quadrature():
    """Integrate every angle explicitly, without a fit, singular frames or Bessel functions."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(657)
    kT, omega = .71, 1.2
    x, y = rng.normal(scale=.45, size=(2, 4, 5, 3))
    x -= x.mean(axis=-2, keepdims=True)
    y -= y.mean(axis=-2, keepdims=True)
    y[1] = -x[1]  # improper optimum
    x[2, :, 2] = 0.
    y[3] = 0.
    spring = _EckartSpring(kT, omega, "cpu")
    e, fx, fy = spring(torch.from_numpy(x), torch.from_numpy(y))
    phi = np.arange(28) * (2 * np.pi / 28)
    cos, weights = np.polynomial.legendre.leggauss(20)
    angles = np.stack(np.meshgrid(phi, np.arccos(cos), phi, indexing="ij"), axis=-1)
    rotations = Rotation.from_euler("ZYZ", angles.reshape(-1, 3)).as_matrix()
    w = np.broadcast_to(weights[None, :, None], angles.shape[:-1]).ravel() / (2 * len(phi)**2)
    for i, (a, b) in enumerate(zip(x, y)):
        d = a @ rotations - b
        prob = w * np.exp(-.5 * omega**2 * (d * d).sum((1, 2)) / kT)
        assert float(e[i]) == pytest.approx(-kT * np.log(prob.sum()), abs=1.e-12)
        mean = np.average(rotations, weights=prob, axis=0)
        np.testing.assert_allclose(fx[i], omega**2 * (b @ mean.T - a), rtol=0, atol=1.e-12)
        np.testing.assert_allclose(fy[i], omega**2 * (a @ mean - b), rtol=0, atol=1.e-12)


@pytest.mark.parametrize("s", [1.e-8, 1., 500., 1.e7])
def test_projected_spring_at_singular_and_degenerate_ends(s):
    from scipy.special import i0e, i1e

    spring = _EckartSpring(1., 1., "cpu")
    a = np.sqrt(s / 2) * torch.eye(3, dtype=torch.float64)
    x = torch.cat((a, -a))
    linear = x[[0, 3]]
    energy, fx, fy = spring(linear, linear)
    assert float(energy) == pytest.approx(-np.log(-np.expm1(-2 * s) / (2 * s)), abs=2.e-12)
    langevin = 1 / np.tanh(s) - 1 / s if s > 1.e-4 else s / 3
    torch.testing.assert_close(fx, (langevin - 1) * linear, rtol=1.e-8, atol=1.e-11)
    torch.testing.assert_close(fx, fy)
    # Haar angle density (1 - cos(theta))/pi, trace(-R) = -1 - 2 cos(theta).
    energy, fx, fy = spring(x, -x)
    expected = 2 * s - np.log(i0e(2 * s) + i1e(2 * s))
    assert float(energy) == pytest.approx(expected, rel=1.e-14, abs=2.e-12)
    torch.testing.assert_close(fx, -fy)
    torch.testing.assert_close(fx, x * (fx[0, 0] / x[0, 0]), rtol=1.e-11, atol=1.e-11)


def test_angular_forces_are_conservative_and_have_no_net_torque():
    rng = np.random.default_rng(1)
    spring = _EckartSpring(.1, 6., "cpu")
    x, y, dx, dy = torch.from_numpy(rng.normal(size=(4, 3, 7, 3)))
    x -= x.mean(-2, keepdim=True)
    y -= y.mean(-2, keepdim=True)
    _, fx, fy = spring(x, y)
    for q, f in ((x, fx), (y, fy)):
        assert f.sum(dim=-2).abs().max() < 1.e-12
        assert torch.linalg.cross(q, f).sum(dim=-2).abs().max() < 1.e-12
    h = 2.e-5
    plus = spring(x + h * dx, y + h * dy)[0]
    minus = spring(x - h * dx, y - h * dy)[0]
    torch.testing.assert_close((minus - plus) / (2 * h), (fx * dx + fy * dy).sum((-1, -2)),
                               rtol=1.e-7, atol=1.e-7)



def _molecule():
    from ase import Atoms

    positions = np.random.default_rng(7).normal(scale=.25, size=(4, 3))
    return Atoms("H4", positions=positions - positions.mean(axis=0), masses=np.ones(4))


@pytest.mark.parametrize("scheme", ["exact", "cayley"])
def test_open_molecular_modes_and_reversible_closure(scheme):
    from turbomace import units
    from turbomace.pimd._eckart import _OpenModes
    from turbomace.pimd.twisted import _Symmetry

    atoms = _molecule()
    m = np.array([2., 2., 4., 8.])
    sym = _Symmetry(atoms, m, [1, 0, 2, 3], np.diag([-1., 1., 1.]), np.zeros(3), None)
    xi = np.array([0., .35, 1.])
    beads, replicas = 7, 2
    modes = _OpenModes(atoms, m, sym, beads, xi, replicas, 300. * units.kB, 2. * units.fs, 1., scheme, "cpu")
    assert modes.inner > 1
    rng = np.random.default_rng(17)
    x, p, dq = modes.project(torch.from_numpy(rng.normal(size=(3, beads, 6, 4, 3))))
    q = modes.product(modes.C.T, x)
    torch.testing.assert_close(modes.product(modes.C, q), x)
    spring = beads * 300 * units.kB / units.hbar
    expected = .5 * spring**2 * x.diff(dim=0).square().sum((0, 2, 3))
    torch.testing.assert_close(modes.open_hamiltonian(q, p * 0.), expected)
    e, f, derivative = modes.closure(q)
    torch.testing.assert_close(e, modes.link(x[0], x[-1])[0] + modes.xi * beads * derivative)
    assert (modes.translation * f).sum(-2).abs().max() < 1.e-12
    h = 1.e-5
    fd = (modes.closure(q - h * dq)[0] - modes.closure(q + h * dq)[0]) / (2 * h)
    torch.testing.assert_close(fd, (dq * f).sum((0, 2, 3)), atol=1.e-7, rtol=1.e-7)
    new_q, new_p, _, new_f, _ = modes.propagate(q, p, f)
    back_q, back_p, _, _, _ = modes.propagate(new_q, -new_p, new_f)
    torch.testing.assert_close(back_q, q, rtol=0., atol=1.e-12)
    torch.testing.assert_close(back_p, -p, rtol=0., atol=1.e-12)


def _gaussian_ratio(beads, k, temperature, odd):
    """Independent path integral. Integrate out every Cartesian coordinate first.

    Four equal masses with fixed centre of mass give three internal 3D
    oscillators. A transposition changes one sign and inversion all three.
    Isotropy leaves just the class angle with density (1-cos(theta))/pi.
    """
    from turbomace import units

    x, w = np.polynomial.legendre.leggauss(64)
    theta = np.pi * (1 + x) / 2
    c, s = np.cos(theta), np.sin(theta)
    rotations = np.zeros((len(theta), 3, 3))
    rotations[:, 0, 0] = rotations[:, 1, 1] = c
    rotations[:, 0, 1], rotations[:, 1, 0], rotations[:, 2, 2] = s, -s, 1.
    eye = np.eye(3 * beads)
    diff = eye[3:] - eye[:-3]
    spring = beads * temperature * units.kB / units.hbar
    open_path = diff.T @ diff + k / spring**2 * eye

    def normalizer(sign):
        link = eye[-3:] - sign * rotations @ eye[:3]
        return np.linalg.det(open_path + link.swapaxes(-1, -2) @ link)**(-.5)

    ordinary, inverted = normalizer(1), normalizer(-1)
    measure = w * (1 - c) / 2
    return (measure @ (ordinary**(3 - odd) * inverted**odd)) / (measure @ ordinary**3)


def test_projected_sampler_matches_independent_full_gaussian_integral():
    from support.pimd_helpers import HarmonicTrap
    from turbomace.pimd import pimd_splitting

    # The centred trap on the COM-free subspace equals k/2 sum |x_i - COM|^2.
    # Test the partition ratio. A harmonic oscillator has no two-level doublet.
    model, beads, k, temperature = HarmonicTrap(.1), 4, .1, 300.
    target = np.log(_gaussian_ratio(beads, k, temperature, odd=1))
    out = pimd_splitting(_molecule(), model, beads, temperature, steps=1200, timestep=2.,
                         permutation=[1, 0, 2, 3], project_rotation=True, points=6, replicas=6,
                         discard=480., tau=6., seed=13)
    assert out.acceptance.shape == (6, 6) and .8 < out.acceptance.min() < 1.
    assert 0. < out.log_ratio_error < .15
    assert abs(out.log_ratio - target) < 5 * out.log_ratio_error
    assert model.calls == 1201


def test_projected_inversion_is_independent_of_origin_and_proper_rotation():
    from support.pimd_helpers import HarmonicTrap
    from turbomace.pimd import pimd_splitting

    at = _molecule()
    opts = dict(beads=3, temperature=300., steps=18, project_rotation=True, points=3, replicas=2,
                seed=25, free_ring="exact")
    a = pimd_splitting(at, HarmonicTrap(.5), rotation=-np.eye(3), **opts)
    at.translate([.5, -.2, .9])
    b = pimd_splitting(at, HarmonicTrap(.5, at.get_center_of_mass()), origin=[8., 0., 0.],
                       rotation=np.diag([1., -1., 1.]), max_atoms=12, **opts)
    np.testing.assert_allclose(a.integrand, b.integrand, atol=1.e-12)
    np.testing.assert_array_equal(a.acceptance, b.acceptance)


def test_projected_splitting_validates_free_molecular_symmetry():
    from ase.constraints import FixAtoms
    from support.pimd_helpers import HarmonicTrap
    from turbomace.pimd import pimd_splitting

    at = _molecule()
    opts = dict(beads=3, temperature=300., steps=4, project_rotation=True, points=2, rotation=-np.eye(3))
    trap = HarmonicTrap(1.)
    with pytest.raises(ValueError, match="boolean"):
        pimd_splitting(at, trap, **dict(opts, project_rotation="false"))
    with pytest.raises(ValueError, match="coincide"):
        pimd_splitting(at, trap, **dict(opts, rotation=np.diag([-1., -1., 1.])))
    with pytest.raises(ValueError, match="coincide"):
        pimd_splitting(at[:3], trap, **opts)
    fixed = at.copy()
    fixed.positions[0] = 0.
    fixed.set_constraint(FixAtoms(indices=[0]))
    with pytest.raises(ValueError, match="unconstrained"):
        pimd_splitting(fixed, trap, **opts)
    at.cell, at.pbc = [8., 8., 8.], True
    with pytest.raises(ValueError, match="isolated"):
        pimd_splitting(at, trap, **opts)
    with pytest.raises(ValueError, match="non-finite"):
        pimd_splitting(_molecule(), HarmonicTrap(np.nan), **opts)
    with pytest.raises(ValueError, match="accepted no steps"):
        pimd_splitting(_molecule(), HarmonicTrap(200.), timestep=3., **opts)
    trap.is_polar = True
    with pytest.raises(ValueError, match="polar"):
        pimd_splitting(_molecule(), trap, **opts)
    field = _molecule()
    field.info["external_field"] = [0., .1, 0.]
    with pytest.raises(ValueError, match="field"):
        pimd_splitting(field, trap, **opts)



def test_permuted_inputs_must_respect_the_molecular_symmetry():
    from types import SimpleNamespace

    from turbomace.pimd._eckart import _check_molecule
    from turbomace.pimd.twisted import _Symmetry

    at = _molecule()
    sym = _Symmetry(at, at.get_masses(), [1, 0, 2, 3], None, np.zeros(3), None)
    program = SimpleNamespace(meta={"embedding": {"features": [{"name": "site", "per": "atom"}]}})
    model = SimpleNamespace(program=program)
    inputs = {"fields": None, "features": {"site": np.arange(4.)[:, None]}}
    with pytest.raises(ValueError, match="per-atom feature 'site'"):
        _check_molecule(at, at.get_masses(), sym, inputs, model)
    inputs["features"]["site"][0] = 1.
    _check_molecule(at, at.get_masses(), sym, inputs, model)
