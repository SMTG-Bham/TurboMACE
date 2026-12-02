"""Harmonic detailed balance for two-site isotope-exchange proposals (#528)."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import isotope_fep
from turbomace.pimd.normal_modes import transform


def test_one_bead_exchange_accepts_both_directions():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], masses=[1., 2.])
    for _ in range(2):
        target = atoms.get_masses()[::-1]
        result = isotope_fep(atoms, HarmonicTrap(1.), target, beads=1, method="both",
                             steps=4, trajectory_interval=1, discard=0)
        assert result.sc.swap_acceptance() == result.td.swap_acceptance() == (1., 0.)
        atoms.set_masses(target)
    changed = isotope_fep(atoms, HarmonicTrap(1.), [2., 2.], beads=1, steps=4, trajectory_interval=1, discard=0)
    with pytest.raises(ValueError, match="exchange of two"):
        changed.swap_acceptance()
    atoms.set_constraint(FixAtoms(indices=[0]))
    fixed = isotope_fep(atoms, HarmonicTrap(1.), [2., 1.], beads=1, method="both",
                        steps=4, trajectory_interval=1, discard=0)
    # Only the mobile atom contributes a momentum integral. It changes from mass 2 to 1.
    for result in (fixed.sc, fixed.td):
        assert result.swap_acceptance()[0] == pytest.approx(2**-1.5)


@pytest.mark.parametrize("reweight", [None, "ti"])
def test_bidirectional_acceptance_recovers_exact_heavy_site_occupation(monkeypatch, reweight):
    # Draw independent Gaussian normal modes for the two assignments. Conditional mean
    # acceptances a and b obey p(heavy at stiff site) = a / (a+b) by detailed balance.
    beads, frames, temperature = 16, 2048, 300.
    kt = units.kB * temperature
    spring = (2 * beads * kt / units.hbar * np.sin(np.pi * np.arange(beads) / beads))**2
    stiffness = np.array([1., 4.])
    atoms = Atoms("H2", positions=[[0, 0, 0], [2, 0, 0]])
    rng = np.random.default_rng(805)

    def harmonic_energy(paths, *, force_square=False):
        displacement = paths - atoms.positions
        energy = 0.5 * ((displacement**2).sum(-1) * stiffness).sum(-1)
        force2 = ((displacement * stiffness[:, None])**2).sum(-1).mean(1) if force_square else None
        return energy, force2

    monkeypatch.setattr("turbomace.pimd.isotopes._bead_evaluator", lambda *a: harmonic_energy)
    means = {method: [] for method in ("td", "sc")}
    errors = {method: [] for method in means}
    log_partition = []
    # Begin with the heavy isotope at the softer site.
    for mass in (np.array([2., 1.]), np.array([1., 2.])):
        precision = stiffness + spring[:, None] * mass
        modes = rng.normal(size=(frames, beads, 2, 3)) * np.sqrt(beads * kt / precision)[:, :, None]
        paths = np.einsum("sk,fkia->fsia", transform(beads), modes, optimize=True) + atoms.positions
        run = SimpleNamespace(atoms=atoms, trajectory=paths, trajectory_steps=np.arange(frames),
                              failed=False, config={"beads": beads})
        monkeypatch.setattr("turbomace.pimd.driver.pimd", lambda *args, timestep=0.5, **kw: [run])
        result = isotope_fep(atoms, None, mass[::-1], initial_masses=mass, beads=beads, temperature=temperature,
                             method="both", reweight=reweight, steps=frames, trajectory_interval=1, discard=0)
        for method in means:
            mean, error = getattr(result, method).swap_acceptance()
            means[method].append(mean)
            errors[method].append(error)
        if reweight:
            precision = precision + (units.hbar / (beads * kt))**2 * stiffness**2 / (12 * mass)
        # The momenta have the same product of masses in both assignments.
        log_partition.append(-1.5 * np.log(precision).sum())

    occupation = 1 / (1 + np.exp(log_partition[0] - log_partition[1]))
    assert occupation > 0.6
    for method, (a, b) in means.items():
        se = np.hypot(b * errors[method][0], a * errors[method][1]) / (a + b)**2
        assert abs(a / (a + b) - occupation) < 4 * se
    assert min(means["sc"]) > 4 * max(means["td"])
