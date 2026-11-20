"""Native swaps conserve composition and obey the canonical acceptance ratio."""

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from turbomace.md import SwapMonteCarlo
from turbomace.units import kB


class TwoSites:
    """Two unlike atoms on two sites. Swapping from the low state costs 0.1 eV."""

    @staticmethod
    def compute(structures, **kwargs):
        return {"energy": np.array([0.1 * at.positions[0, 0] for at in structures])}


def pair():
    return Atoms("NaCl", positions=[[0, 0, 0], [1, 0, 0]], charges=[0.9, -0.9])


def test_two_site_detailed_balance_and_zero_temperature():
    mc = SwapMonteCarlo(TwoSites(), seed=17)
    at = pair()
    hot = mc.run([at]*400, temperature=0.1/kB, structure_ids=range(400))
    # One uphill trial per independent walker, p=exp(-1).
    assert abs(sum(r.accepted for r in hot)/len(hot) - np.exp(-1)) < 0.06
    for r in hot:
        assert r.energy == pytest.approx(r.accepted * 0.1)
        np.testing.assert_array_equal(r.atoms.numbers, at.numbers)
        np.testing.assert_array_equal(r.atoms.get_initial_charges(), at.get_initial_charges())
    assert mc.run(at, temperature=0, cycles=8).accepted == 0
    at.positions[:] = at.positions[::-1].copy()
    downhill = mc.run(at, temperature=0, cycles=8)
    assert (downhill.accepted, downhill.attempts, downhill.energy) == (1, 8, 0)
    assert at.positions[0, 0] == 1


def test_hybrid_batched_and_single_walkers_agree():
    from turbomace import Electrostatics

    model = Electrostatics("dsf", cutoff=3, alpha=0.3)
    mc = SwapMonteCarlo(model, seed=7)
    at = Atoms("HHO", positions=[[0,0,0], [-0.4,0.8,0], [0.9,0.1,0]], charges=[0.04,0.04,-0.08])
    kw = dict(temperature=315, cycles=3, swaps_per_cycle=4, md_steps=3, timestep=0.2)
    r, _ = mc.run([at, at], structure_ids=[42, 11], **kw)
    solo = mc.run(at, structure_ids=[42], **kw)
    assert 0 < r.accepted <= r.attempts == 12
    assert solo.accepted == r.accepted
    np.testing.assert_allclose(solo.atoms.positions, r.atoms.positions, atol=1e-12)
    assert np.any(r.atoms.get_momenta())
    assert r.atoms.get_potential_energy() == pytest.approx(model.compute(r.atoms)["energy"], abs=1e-12)
    assert not at.has("momenta")


def test_swap_rejects_undefined_moves():
    mc = SwapMonteCarlo(TwoSites())
    with pytest.raises(ValueError, match="two elements"):
        mc.run(Atoms("H"), temperature=300)
    at = pair()
    at.set_constraint(FixAtoms([1]))
    with pytest.raises(NotImplementedError, match="unconstrained"):
        mc.run(at, temperature=300)


@pytest.mark.cuda
def test_hybrid_native_cuda_energies(variant_cases, cuda_device):
    from support.helpers import sample_structures
    from turbomace import load

    model = load(variant_cases()[0][0], device="cuda:0")
    structures = sample_structures()[:2]
    mc = SwapMonteCarlo(model, seed=3)
    results = mc.run(structures, temperature=400, cycles=2, swaps_per_cycle=3, md_steps=2, timestep=0.2)
    ref = model.compute([r.atoms for r in results], forces=False, stress=False)
    np.testing.assert_allclose([r.energy for r in results], ref["energy"], atol=1e-9, rtol=0)
    assert all(r.attempts == 6 for r in results)
