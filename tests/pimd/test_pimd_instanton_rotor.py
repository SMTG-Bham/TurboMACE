"""The rigid-body partitions of bound and gas-phase molecular instantons (#143)."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.eckart import A, V0, Eckart, hydrogen
from support.stub_model import StubModel
from turbomace import units
from turbomace.pimd.instanton import instanton_rate
from turbomace.pimd.rigid_partition import external_modes


class RadialBarrier(StubModel):
    """Eckart barrier in the distance between two freely rotating point atoms."""

    r_max = 0.1

    def __init__(self, radius, bound=False):
        super().__init__()
        self.radius, self.bound = radius, bound

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        d = positions.reshape(n_systems, 2, 3)[:, 1] - positions.reshape(n_systems, 2, 3)[:, 0]
        r = d.norm(dim=1)
        u = (r - self.radius) / A
        if self.bound:
            v = ((r - self.radius)/0.5)**2 - 1
            energy = 0.25 * v**2
            deriv = 4.0 * (r - self.radius) * v
        else:
            energy = V0 / torch.cosh(u)**2
            deriv = -2 * energy * torch.tanh(u) / A
        grad = (deriv / r)[:, None] * d
        return dict(energy=energy, forces=torch.stack((grad, -grad), 1).reshape(-1, 3))


def dimer(r):
    return Atoms("H2", positions=[[-r/2, 0., 0.], [r/2, 0., 0.]], masses=[2.016, 2.016])


def test_bimolecular_rate_has_the_large_radius_flux_through_a_sphere():
    rb, n, T = 24., 32, 180.
    ts, well = dimer(rb), dimer(rb+12*A)
    k = instanton_rate(ts, RadialBarrier(rb), n, T, reactant="fragments", fragments=[[0], [1]], reactant_atoms=well)
    # At radii much larger than the barrier width, radial dynamics reduces to a 1D flux of reduced mass 1.008 amu.
    # The orientational and fragment partition factors give area times its rate per unit length, i.e. Å³/fs.
    isolated = hydrogen()
    isolated.positions[0, 0] = -12*A
    mono = instanton_rate(hydrogen(), Eckart(), n, T, reactant_atoms=isolated)
    assert k.k == pytest.approx(4*np.pi*rb**2 * mono.k, rel=0.01)
    with pytest.raises(ValueError, match="partition"):
        instanton_rate(ts, RadialBarrier(rb), n, T, reactant_atoms=well, reactant="fragments", fragments=[[0],[0]])


def test_rigid_modes_and_rigid_rotor_partition_of_nonlinear_molecule():
    # A non-linear molecule with three principal moments. Translating or rotating all beads changes neither factor.
    x = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1.2, 0.]]])
    N, m, bp = 4, np.array([16., 1., 2.]), 2.5
    path = np.tile(x, (N, 1, 1))
    modes, z = external_modes(path, m, [np.arange(3)], bp)
    np.testing.assert_allclose(modes.T @ modes, np.eye(6), atol=1e-13)
    d = np.sqrt(m)[:,None] * (x[0] - np.average(x[0], axis=0, weights=m))
    inertia = N*(np.eye(3)*np.sum(d*d) - d.T @ d)
    thermal = 2*np.pi*bp*units.hbar**2
    expected = (N*m.sum()/thermal)**1.5 * 8*np.pi**2 * np.linalg.det(inertia)**0.5 / thermal**1.5
    assert np.exp(z) == pytest.approx(expected)
    _, shifted = external_modes(path + [3, -2, 11], m, [np.arange(3)], bp)
    assert shifted == pytest.approx(z)


def test_bound_rotor_rate_and_periodic_path_continuation():
    rb, T = 3., 100.
    tm, ts, well = RadialBarrier(rb, bound=True), dimer(rb), dimer(rb-.5)
    options = dict(reactant="bound", rigid_rotor=True, reactant_atoms=well)
    a = instanton_rate(ts, tm, 32, T, **options)
    b = instanton_rate(ts, tm, 64, T, initial_path=a.path, **options)
    c = instanton_rate(ts, tm, 64, T, **options)
    assert b.k > 0 and b.k == pytest.approx(c.k, rel=1e-8)
    assert b.iterations < c.iterations
    shift = np.array([3.0, 1.1, -5.])
    ts.positions += shift
    well.positions += shift
    moved = instanton_rate(ts, tm, 32, T, **options)
    assert moved.k == pytest.approx(a.k, rel=1e-8)


def test_freely_rotating_diatomic_splitting_agrees_with_radial_dynamics():
    """At J=0 the dimer's reduced radial wavefunction obeys the one-dimensional Schrödinger equation."""
    from pimd.test_pimd_instanton import DoubleWell
    from turbomace.pimd import instanton_splitting

    radius = 2.0
    left, right = dimer(radius-0.5), dimer(radius+0.5)
    right.rotate(113, [0.3, 0.6, 0.1])
    right.translate([4., -2., 3.2])
    radial = RadialBarrier(radius, bound=True)
    rotor = instanton_splitting(left, right, radial, 96, 50., rigid_rotor=True, step=1e-4)
    # Both wells lie far from the radial boundary. Their reduced mass is that of the 1D atom.
    atom = hydrogen()
    atom.positions[0, 0] = -0.5
    other = atom.copy()
    other.positions[0, 0] = 0.5
    line = instanton_splitting(atom, other, DoubleWell(), 96, 50., step=1e-4)
    assert rotor.action == pytest.approx(line.action, rel=1e-6)
    assert rotor.splitting == pytest.approx(line.splitting, rel=2e-4)
    continued = instanton_splitting(left, right, radial, 96, 50., rigid_rotor=True,
                                     initial_path=rotor.path, step=1e-4)
    assert continued.splitting == pytest.approx(rotor.splitting, rel=1e-6)
    duplicate = left.copy()
    duplicate.rotate(74., [0., 1., 0.])
    with pytest.raises(ValueError, match="coincide after"):
        instanton_splitting(left, duplicate, radial, 12, 50., rigid_rotor=True, step=1e-4)


class InvertingPyramid(StubModel):
    """Three stiff base bonds and three apex bonds, with equivalent minima above and below the base."""
    r_max = 0.1

    def __init__(self, well):
        super().__init__()
        self.a, self.b = np.triu_indices(4, k=1)
        bonds = well.positions[self.a] - well.positions[self.b]
        self.length_squared = torch.from_numpy(np.sum(bonds**2, axis=1))
        self.stiffness = torch.from_numpy(np.where(self.b == 3, 0.7, 8.0))

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1, **kwargs):
        xyz = positions.reshape(n_systems, 4, 3)
        bonds = xyz[:, self.a] - xyz[:, self.b]
        extension = (bonds*bonds).sum(-1) - self.length_squared
        energy = (0.5 * self.stiffness * extension**2).sum(1)
        pair_forces = -(2 * self.stiffness * extension)[:, :, None] * bonds
        f = torch.zeros_like(xyz)
        for k, (a, b) in enumerate(zip(self.a, self.b)):
            f[:, a] += pair_forces[:, k]
            f[:, b] -= pair_forces[:, k]
        return dict(energy=energy, forces=f.reshape(-1, 3))


def test_nonlinear_free_molecule_splitting_is_independent_of_end_orientation():
    from turbomace.pimd import instanton_splitting

    left = Atoms("C3H", positions=[[1, 0, 0], [-.5, np.sqrt(.75), 0],
                                   [-.5, -np.sqrt(.75), 0], [0, 0, .65]])
    right = left.copy()
    right.positions[:, 2] *= -1
    model = InvertingPyramid(left)
    options = dict(beads=48, temperature=45., rigid_rotor=True, step=1e-4)
    first = instanton_splitting(left, right, model, **options)
    right.rotate(68, [0.2, 0.7, 0.4])
    right.translate([3, -0.5, 1.2])
    second = instanton_splitting(right, left, model, **options)
    assert np.isfinite(first.log_splitting)
    assert first.action == pytest.approx(second.action, rel=1e-6)
    assert first.splitting == pytest.approx(second.splitting, rel=1e-5)
