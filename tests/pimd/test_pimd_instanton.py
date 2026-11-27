"""Ring-polymer instanton rates (#143) on the symmetric Eckart barrier (``tests/support/eckart.py``, crossover 283 K for
hydrogen and 200 K for deuterium), whose exact quantum rate follows from the transmission probability, and on a
bound double well.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.eckart import A, V0, Eckart, exact_rate, hydrogen
from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import instanton_rate, instanton_splitting
from turbomace.pimd.instanton import bead_hessians

torch.set_default_dtype(torch.float64)

MD = 2.01410178


def reactant():
    r = hydrogen()
    r.positions[0, 0] = -6 * A
    return r


@pytest.mark.parametrize("T, mass, low, high", [(200.0, None, 0.85, 1.0), (150.0, None, 0.8, 1.0),
                                                (150.0, {"H": MD}, 0.85, 1.05), (100.0, {"H": MD}, 0.8, 1.0)])
def test_eckart_rates_converge_and_agree_with_the_exact_rate(T, mass, low, high):
    """Below the crossover the instanton rate converges in the bead number (64 against 128 beads within 2%) and is
    within 20% of the exact quantum rate (0.87-0.95 here, as instanton theory gives deep below the crossover), far
    above classical transition-state theory."""
    m = MD if mass else 1.008
    a = instanton_rate(hydrogen(), Eckart(), 64, T, reactant="unbound", reactant_atoms=reactant(), masses=mass)
    b = instanton_rate(hydrogen(), Eckart(), 128, T, reactant="unbound", reactant_atoms=reactant(), masses=mass)
    assert b.k == pytest.approx(a.k, rel=0.02)
    exact = exact_rate(T, m)
    assert low < b.k / exact < high, b.k / exact
    beta = 1.0 / (units.kB * T)
    classical = np.sqrt(1.0 / (2 * np.pi * beta * m)) * units.fs * np.exp(-beta * V0)
    assert b.k > 10 * classical
    assert b.path.shape == (128, 1, 3) and np.ptp(b.path[:, 0, 0]) > 0.3 and np.ptp(b.path[:, 0, 1:]) < 1e-9
    assert (np.delete(b.eigenvalues, np.argmin(np.abs(b.eigenvalues))) < 0).sum() == 1


def test_crossover_and_refusals():
    """At or above the crossover temperature (283 K for H, 200 K for D) the rate is refused; so are a geometry that
    is not a saddle point and an unbound reactant of several atoms."""
    with pytest.raises(ValueError, match="crossover"):
        instanton_rate(hydrogen(), Eckart(), 32, 300.0, reactant_atoms=reactant())
    with pytest.raises(ValueError, match="crossover"):
        instanton_rate(hydrogen(), Eckart(), 32, 210.0, reactant_atoms=reactant(), masses={"H": MD})
    with pytest.raises(ValueError, match="saddle"):
        instanton_rate(reactant(), Eckart(), 32, 150.0, reactant_atoms=reactant())
    two = Atoms("H2", positions=[[0, 0, 0], [3, 0, 0]])
    with pytest.raises(ValueError, match="single atom"):
        instanton_rate(two, Eckart(), 32, 150.0, reactant_atoms=two)


@pytest.mark.parametrize("pbc, cell, error", [([True, True, False], [4, 4, 12], "some directions only"),
                                            (True, [4, 4, 0], "singular cell")])
def test_instanton_boundary_conditions_before_force_evaluation(pbc, cell, error, monkeypatch):
    at = Atoms("H2", positions=[[.1, 0, 0], [3.9, 0, 0]], cell=cell, pbc=pbc)
    other = at.copy()
    other.positions[1, 0] -= .1
    model = HarmonicTrap(2.)
    monkeypatch.setattr(model, "compute_torch", lambda *a, **kw: pytest.fail("evaluated unsupported cell"))
    with pytest.raises(ValueError, match=error):
        bead_hessians(model, at, at.positions[None])
    with pytest.raises(ValueError, match=error):
        instanton_rate(at, model, 8, 50., reactant="bound", reactant_atoms=other)
    with pytest.raises(ValueError, match=error):
        instanton_splitting(at, other, model, 8, 50.)


@pytest.mark.parametrize("field,value,error", [
    ("charge", 1.0, "charges"),
    ("spin", 2.0, "spins"),
    ("external_field", [0.0, 0.0, 0.1], "fields"),
    ("masses", [MD], "masses"),
])
def test_instanton_rejects_incompatible_endpoints_before_forces(field, value, error, monkeypatch):
    ts = Atoms("H", positions=[[0., 0., 0.]])
    left = Atoms("H", positions=[[-.5, 0., 0.]])
    right = Atoms("H", positions=[[.5, 0., 0.]])
    model = HarmonicTrap(2.)
    model.is_polar = True
    monkeypatch.setattr(model, "compute_torch", lambda *args, **kwargs: pytest.fail("evaluated incompatible endpoints"))
    for endpoint in (left, right):
        if field == "masses":
            endpoint.set_masses(value)
        else:
            endpoint.info[field] = value
    with pytest.raises(ValueError, match=error):
        instanton_rate(ts, model, 8, 50., reactant="bound", reactant_atoms=left)
    with pytest.raises(ValueError, match=error):
        instanton_splitting(ts, right, model, 8, 50.)


def test_instanton_accepts_equivalent_model_inputs_and_mass_override(monkeypatch):
    first = Atoms("H", positions=[[-.5, 0., 0.]], info={"charge": 1.0})
    second = Atoms("H", positions=[[.5, 0., 0.]], masses=[MD],
                   info={"total_charge": 1, "spin": 1, "external_field": [0, 0, 0]})
    model = HarmonicTrap(2.)
    model.is_polar = True

    def reached_model(*args, **kwargs):
        raise RuntimeError("reached endpoint force evaluation")

    monkeypatch.setattr(model, "compute_torch", reached_model)
    with pytest.raises(RuntimeError, match="reached endpoint force"):
        instanton_rate(first, model, 8, 50., reactant="bound", reactant_atoms=second, masses={"H": MD})
    with pytest.raises(RuntimeError, match="reached endpoint force"):
        instanton_splitting(first, second, model, 8, 50., masses={"H": MD})


def test_finite_difference_hessian_matches_the_analytic_one():
    """The bead Hessians from finite differences of the forces match the analytic Eckart curvature
    ``(2 V0/a^2) sech^2 (2 - 3 sech^2)`` along x and vanish across, at several geometries in one batch."""
    xs = np.array([-0.6, -0.2, 0.0, 0.3, 0.9])
    beads = np.zeros((len(xs), 1, 3))
    beads[:, 0, 0] = xs
    H, E, F = bead_hessians(Eckart(), hydrogen(), beads)
    s2 = 1.0 / np.cosh(xs / A) ** 2
    np.testing.assert_allclose(H[:, 0, 0], 2 * V0 / A ** 2 * s2 * (2 - 3 * s2), rtol=1e-4, atol=1e-6)  # O(h^2)
    assert np.abs(H[:, 1:, :]).max() < 1e-9
    np.testing.assert_allclose(E, V0 * s2, rtol=1e-12)


class DoubleWell(HarmonicTrap):
    """``V0 ((x/b)^2 - 1)^2`` along x and ``k/2 (y^2 + z^2)`` across: minima at ``x = +-b``, a barrier at 0."""

    def __init__(self, v0=0.25, b=0.5, k=2.0):
        super().__init__(1.0)
        self.v0, self.b, self.k = v0, b, k

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        x, yz = positions[:, 0], positions[:, 1:]
        u = (x / self.b) ** 2 - 1.0
        e = self.v0 * u * u + 0.5 * self.k * (yz * yz).sum(1)
        f = torch.zeros_like(positions)
        f[:, 0] = -4.0 * self.v0 * u * x / self.b ** 2
        f[:, 1:] = -self.k * yz
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


def test_bound_double_well():
    """A hydrogen in a bound double well (no free directions) at half its crossover temperature: the rate converges
    in the bead number and tunnelling raises it well above the harmonic transition-state rate."""
    model = DoubleWell()
    ts = Atoms("H", positions=[[0.0, 0.0, 0.0]])
    well = Atoms("H", positions=[[-0.5, 0.0, 0.0]])
    wb = np.sqrt(4 * model.v0 / model.b ** 2 / 1.008)  # the barrier's imaginary frequency (internal units)
    T = 0.5 * units.hbar * wb / (2 * np.pi * units.kB)
    a = instanton_rate(ts, model, 64, T, reactant="bound", reactant_atoms=well)
    b = instanton_rate(ts, model, 128, T, reactant="bound", reactant_atoms=well)
    assert b.k == pytest.approx(a.k, rel=0.02)
    beta = 1.0 / (units.kB * T)
    omega = np.sqrt(8 * model.v0 / model.b ** 2 / 1.008)  # the well's curvature along x
    tst = omega / (2 * np.pi) * np.exp(-beta * model.v0) * units.fs
    assert b.k > 5 * tst


def test_open_instanton_splitting_converges_towards_the_ground_doublet():
    from scipy.linalg import eigh_tridiagonal
    from turbomace.pimd.splitting import instanton_splitting

    left = Atoms("H", positions=[[-0.5, 0., 0.]])
    right = Atoms("H", positions=[[0.5, 0., 0.]])
    potential = DoubleWell(v0=0.5)
    a = instanton_splitting(left, right, potential, 96, 75.)
    b = instanton_splitting(left, right, potential, 160, 50., initial_path=a.path)
    # Independent finite-difference time-independent Schrödinger equation, grid spacing 0.002 Å.
    x = np.linspace(-1.2, 1.2, 1201)
    t = units.hbar**2 / (2 * left.get_masses()[0] * (x[1]-x[0])**2)
    v = potential.v0 * ((x/potential.b)**2 - 1.)**2
    levels = eigh_tridiagonal(2*t + v, np.full(len(x)-1, -t), select="i", select_range=(0,1),
                              eigvals_only=True)
    assert b.splitting == pytest.approx(a.splitting, rel=0.01)
    assert b.splitting == pytest.approx(levels[1]-levels[0], rel=0.13)
    assert b.action > 10
    np.testing.assert_array_equal(b.path[[0,-1]], [left.positions, right.positions])


def test_splitting_rejects_nonstationary_ends_and_unresolved_time_shift():
    from turbomace.pimd.splitting import instanton_splitting

    left = Atoms("H", positions=[[-.5, 0., 0.]])
    right = Atoms("H", positions=[[.48, 0., 0.]])
    with pytest.raises(ValueError, match="stationary"):
        instanton_splitting(left, right, DoubleWell(), 16, 70.)
    right.positions[0, 0] = .5
    with pytest.raises(ValueError, match="shift mode"):
        instanton_splitting(left, right, DoubleWell(), 16, 2000.)
