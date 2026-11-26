"""Classical crystal free energies including free translation, coupling integration and restart (#535)."""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.stub_model import StubModel
from turbomace import units
from turbomace.pimd.crystal import HarmonicCrystal, crystal_free_energy


class PairCrystal(StubModel):
    """Periodic bond with harmonic relative coordinates and an optional x quartic, free translation."""

    r_max = 0.1

    def __init__(self, quartic=0.0, offset=-1.0):
        super().__init__()
        self.quartic = quartic
        self.offset = offset

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        q = positions.view(n_systems, 2, 3)
        d = q[:, 1] - q[:, 0] - q.new_tensor([1., 0., 0.])
        d = d - torch.round(d / 10) * 10
        energy = self.offset + 0.5 * (d * d).sum(1) + self.quartic * d[:, 0]**4
        grad = d.clone()
        grad[:, 0] += 4 * self.quartic * d[:, 0]**3
        return dict(energy=energy, forces=torch.stack((grad, -grad), dim=1).reshape(-1, 3))


def crystal():
    atoms = Atoms("H2", positions=[[3., 3., 3.], [4., 3., 3.]], masses=[1., 2.],
                  cell=[10., 10., 10.], pbc=True)
    hessian = np.kron([[1., -1.], [-1., 1.]], np.eye(3))
    return HarmonicCrystal(atoms, hessian, energy=-1.0)


def test_translating_crystal_partition_function_and_restart(tmp_path):
    ref = crystal()
    kt = units.kB * 300.0
    # Direct separation into centre of mass M=3 and relative oscillator with reduced mass 2/3.
    exact = -1 + kt * (3 * np.log(units.hbar * np.sqrt(1.5) / kt)
                        - np.log(1000 * (3 * kt / (2 * np.pi * units.hbar**2))**1.5))
    assert ref.classical_free_energy(300.) == pytest.approx(exact)
    options = dict(beads=1, points=2, mass_points=2, steps=12, sample_interval=2, timestep=0.5,
                   discard=1., run_dir=tmp_path, checkpoint_interval=4)
    result = crystal_free_energy(ref, PairCrystal(offset=-0.8), **options)
    np.testing.assert_allclose(result.integrand, 0.2, atol=2e-15)
    assert result.quantum.delta_f == 0.
    assert result.free_energy == pytest.approx(exact + 0.2)
    resumed = crystal_free_energy(ref, PairCrystal(offset=-0.8), **options)
    assert resumed.free_energy == result.free_energy
    assert resumed.error == result.error
    with pytest.raises(ValueError, match="mix"):
        crystal_free_energy(HarmonicCrystal(ref.atoms, 2 * ref.hessian, -1.), PairCrystal(), **options)


def test_reference_refuses_unstable_or_pinned_crystals():
    ref = crystal()
    with pytest.raises(ValueError, match="translations"):
        HarmonicCrystal(ref.atoms, np.eye(6), 0.)
    with pytest.raises(ValueError, match="unstable"):
        HarmonicCrystal(ref.atoms, -ref.hessian, 0.)


def test_anharmonic_free_energy_matches_quadrature():
    from scipy.integrate import quad
    from turbomace.pimd import PILE

    ref = crystal()
    kt, quartic = units.kB * 300., 5.0
    exact = -kt * np.log(quad(lambda x: np.exp(-(0.5*x*x + quartic*x**4) / kt), -3., 3.)[0]
                         / np.sqrt(2 * np.pi * kt))
    result = crystal_free_energy(ref, PairCrystal(quartic), beads=1, points=4, mass_points=1, replicas=12,
                                 steps=450, sample_interval=3, timestep=1., discard=60., thermostat=PILE(tau=10.),
                                 seed=21)
    assert abs(result.anharmonic - exact) < 4 * result.anharmonic_error
    assert result.anharmonic_error < 0.15 * exact


def test_harmonic_quantum_crystal_at_finite_p():
    from turbomace.pimd import PILE
    from turbomace.pimd.normal_modes import frequencies

    ref = crystal()
    beads, kt = 4, 300.0 * units.kB
    spring = (frequencies(beads)[1:] * beads * kt / units.hbar)**2
    exact_excess = 1.5 * kt * np.log1p(1.5 / spring).sum()
    result = crystal_free_energy(ref, PairCrystal(), beads=beads, points=1, mass_points=3, replicas=8,
                                 steps=400, sample_interval=2, timestep=0.8, discard=40., thermostat=PILE(tau=10.))
    assert result.anharmonic == pytest.approx(0., abs=2e-15)
    assert abs(result.quantum.delta_f - exact_excess) < 4 * result.quantum.error
    assert result.quantum.error < 0.12 * exact_excess
