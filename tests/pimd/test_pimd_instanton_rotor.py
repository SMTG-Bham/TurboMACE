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
