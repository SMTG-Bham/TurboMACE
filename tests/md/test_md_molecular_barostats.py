"""Molecular scaling for the time-stepping barostats (``molecular=True``).

Rigid molecules (clusters held by FixBondLengths) scale by their centres of mass, their atoms move rigidly with them,
only the centre-of-mass velocity is rescaled, and the pressure is the molecular one.

* Ideal gas of rigid dimers: the volume has the statistics of a gas of the same number of free atoms (the centres),
  for every barostat.
* Langevin piston, exact law: Gamma distribution of shape (3 centres - 3)/3 + 1.
* Interacting rigid dimers (Lennard-Jones argon with nearest-neighbour pairs bonded): the same mean volume with
  molecular and with atomic scaling, within the statistical error.
* Bonds keep their length exactly; the default (``molecular=False``) is unchanged: same serialisation, same repr,
  same trajectory as before; validation and refusals.
"""

import numpy as np
import pytest
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from support.exact_refs import gamma_law
from support.md_helpers import ARGON_NPT, IdealGasModel, argon_crescale
from support.relax_helpers import LJModel, thermal_argon
from turbomace.constraints import FixAtoms, FixBondLengths
from turbomace.md import (MD, NPT, BerendsenBarostat, CRescale, GJF, IsotropicMTK, Langevin, LangevinPiston,
                          MaskedMTK, Melchionna, MonteCarloBarostat, MTK, ensemble_from_dict)

BOND = 1.2


def _dimers(n, length=10.0, seed=0, temp=300.0):
    """``n`` rigid dimers (atoms 2k, 2k+1, ``BOND`` apart) in a cubic cell, Maxwell-Boltzmann velocities."""
    rng = np.random.default_rng(seed)
    pos = []
    for _ in range(n):
        c, v = rng.uniform(0, length, size=3), rng.normal(size=3)
        pos += [c, c + v * BOND / np.linalg.norm(v)]
    at = Atoms("Ar" * (2 * n), positions=np.array(pos), cell=np.eye(3) * length, pbc=True)
    MaxwellBoltzmannDistribution(at, temperature_K=temp, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


def _atoms(n, length=10.0, seed=0, temp=300.0):
    rng = np.random.default_rng(seed)
    at = Atoms("Ar" * n, positions=rng.uniform(0, length, size=(n, 3)), cell=np.eye(3) * length, pbc=True)
    MaxwellBoltzmannDistribution(at, temperature_K=temp, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


def _bonds(n):
    return [FixBondLengths([(2 * k, 2 * k + 1) for k in range(n)])]


P_GPA = 0.016  # 6 centres at 300 K in about 1000 A^3
TEMP = 300.0


def _barostat(name, p, molecular):
    kw = dict(molecular=True) if molecular else {}
    return {
        "crescale": lambda: CRescale(p, compressibility=1 / p, tau=200.0, **kw),
        "crescale_aniso": lambda: CRescale(p, compressibility=1 / p, tau=200.0, anisotropic=True, **kw),
        "berendsen": lambda: BerendsenBarostat(p, compressibility=1 / p, tau=200.0, **kw),
        "mtk": lambda: MTK(p, tau=300.0, **kw),
        "mtk_iso": lambda: IsotropicMTK(p, tau=300.0, **kw),
        # one free axis: with two or three, an ideal gas's cell shape has no restoring force, one axis collapses and
        # the run's periodic images grow without bound (#742)
        "mtk_masked": lambda: MaskedMTK((False, False, True), p, tau=300.0, **kw),
        "piston": lambda: LangevinPiston(p, compressibility=1 / p, tau=300.0, friction=0.01, **kw),
        "piston_aniso": lambda: LangevinPiston(p, compressibility=1 / p, tau=300.0, friction=0.01, anisotropic=True,
                                               **kw),
    }[name]()


def _thermostat(name):
    return GJF(friction=0.01) if name.startswith("piston") else Langevin(0.02)


def _gas_volumes(name, structures, constraints, molecular, steps=3000, dt=4.0):
    ens = NPT(_thermostat(name), _barostat(name, P_GPA, molecular))
    sim = MD(IdealGasModel(), ensemble=ens, timestep=dt, seed=5, skin=0.5, log_interval=10, noise="hash",
             constraints=constraints)
    res = sim.run(structures, steps=steps, temperature=TEMP)
    assert not any(r.failed for r in res)
    return np.stack([r.log["volume"][len(r.log) // 5:] for r in res]), res


# The isotropic barostats start at the mean volume, 6 kT/P (about 1550 A^3: the centres' Gamma law), and run 1000
# steps (#741; 3000 from 1000 A^3 before): over MD seeds 1-6 the difference uses at most 31% of the gate (crescale 7%,
# mtk_iso 31%), against 15% at 3000 steps. Six free centres counted as twelve atoms would give about 10 kT/P.
SHORT = {"crescale", "mtk_iso"}
MEAN_BOX = gamma_law(6, units.kB * TEMP, P_GPA * units.GPa)[0] ** (1 / 3)


# slow: berendsen's molecular branch is CRescale's _move without the velocity scaling; piston (#741): the molecular
# piston is checked against the exact Gamma law in test_langevin_piston_of_rigid_dimers_follows_the_exact_gamma_law
@pytest.mark.parametrize("name", ["crescale", pytest.param("berendsen", marks=pytest.mark.slow), "mtk_iso",
                                  "mtk_masked", pytest.param("piston", marks=pytest.mark.slow)])
def test_ideal_gas_of_rigid_dimers_has_the_volume_statistics_of_free_centres(name):
    """Six rigid dimers with ``molecular=True`` against six free atoms, same barostat: the centres are the particles
    (both have 15 degrees of freedom), so the mean volume agrees within the statistical error; the bonds keep their
    length. The errors come from the per-system means (independent systems)."""
    systems = 32
    box, steps = (MEAN_BOX, 1000) if name in SHORT else (10.0, 3000)
    mol, res = _gas_volumes(name, [_dimers(6, length=box, seed=s) for s in range(systems)], _bonds(6), True, steps)
    free, _ = _gas_volumes(name, [_atoms(6, length=box, seed=100 + s) for s in range(systems)], None, False, steps)
    vm, vf = mol.mean(1), free.mean(1)
    err = np.hypot(vm.std(ddof=1), vf.std(ddof=1)) / np.sqrt(systems)
    assert abs(mol.mean() - free.mean()) < 4 * err + 0.02 * free.mean(), (mol.mean(), free.mean(), err)
    for r in res:
        if r.atoms.cell.lengths().min() < 4.0:  # an ideal gas can squeeze its cell far below the bond: no mic then
            continue
        for k in range(6):
            assert abs(r.atoms.get_distance(2 * k, 2 * k + 1, mic=True) - BOND) < 1e-8


@pytest.mark.parametrize("barostat", [CRescale(P_GPA, compressibility=1 / P_GPA, tau=200.0, molecular=True),
                                      CRescale(P_GPA, compressibility=1 / P_GPA, tau=200.0, molecular=True,
                                               anisotropic=True),
                                      MTK(P_GPA, tau=300.0, molecular=True), MonteCarloBarostat(P_GPA)],
                         ids=["crescale", "crescale_aniso", "mtk", "montecarlo"])
def test_molecules_across_the_boundary_follow_the_same_trajectory(barostat):
    """Wrapping the input atom by atom splits molecules at the cell boundary and changes nothing else. The scaled
    molecules used to be put back whole, one lattice vector from where the constraints expect them, and the run blew
    up."""
    whole = _dimers(8, length=9.0, seed=3)
    split = whole.copy()
    split.wrap()
    moved = np.round((split.positions - whole.positions) / 9.0)
    assert (moved[::2] != moved[1::2]).any(axis=1).sum() >= 2
    ens = NPT(Langevin(0.02), barostat)
    sim = MD(IdealGasModel(), ensemble=ens, timestep=2.0, seed=5, skin=0.5, log_interval=10, noise="hash",
             constraints=_bonds(8))
    a, b = (sim.run([at], steps=100, temperature=TEMP)[0] for at in (whole, split))
    assert not a.failed and not b.failed
    assert np.ptp(a.log["volume"]) > 1.0
    np.testing.assert_allclose(b.log["volume"], a.log["volume"], rtol=1e-9)
    np.testing.assert_allclose(b.atoms.positions, a.atoms.positions + moved @ a.atoms.cell.array, atol=1e-6)


def test_langevin_piston_of_rigid_dimers_follows_the_exact_gamma_law():
    """Twelve rigid dimers: the piston samples V^N exp(-P V/kT) with N = (3 centres - 3)/3 = 11 (the particles are the
    centres, the centre-of-mass translation is removed), a Gamma law of shape 12: <V> = 12 kT/P, var V = 12 (kT/P)^2
    (a gas of the 24 atoms would have shape 21.7 - 1 + 1)."""
    kt = units.kB * TEMP
    p_gpa = 0.01
    p = p_gpa * units.GPa
    mean, var = gamma_law(12, kt, p)
    box = mean ** (1 / 3)
    gases = [_dimers(12, length=box, seed=s) for s in range(16)]
    ens = NPT(GJF(friction=0.01), LangevinPiston(p_gpa, compressibility=1 / p_gpa, tau=400.0, friction=0.01,
                                                 molecular=True))
    steps = 3000
    res = MD(IdealGasModel(), ensemble=ens, timestep=20.0, log_interval=1, seed=2, skin=0.0,
             constraints=_bonds(12)).run(gases, temperature=TEMP, steps=steps)
    assert not any(r.failed for r in res)
    v = np.concatenate([r.log["volume"][steps // 6:] for r in res])
    assert abs(v.mean() / mean - 1) < 0.04, (v.mean(), mean)
    assert abs(v.var() / var - 1) < 0.2, (v.var(), var)


def _dumbbell_argon(seed):
    # 2 x 2 x 2 cubic fcc cells: atoms 2k, 2k+1 are neighbours
    at = thermal_argon(seed=seed, temperature=ARGON_NPT["temperature"])
    return at


def test_interacting_rigid_dimers_have_the_same_mean_volume_with_atomic_and_molecular_scaling():
    """Lennard-Jones argon with every second atom bonded to its nearest neighbour (rigid dumbbells), 60 K, 0.05 GPa,
    stochastic cell rescaling: the molecular pressure (virial of the molecules' forces, kinetic energy of the centres)
    and the atomic one with the bond constraints' virial describe the same ensemble, so the mean volumes agree within
    the statistical error of the runs."""
    systems = [_dumbbell_argon(s) for s in range(8)]
    cons = [FixBondLengths([(2 * k, 2 * k + 1) for k in range(16)])]
    out = {}
    for molecular in (False, True):
        kw = dict(molecular=True) if molecular else {}
        res = MD(LJModel(), ensemble=NPT(Langevin(ARGON_NPT["friction"]), argon_crescale(**kw)),
                 timestep=ARGON_NPT["timestep"], seed=1, skin=0.5, log_interval=10, noise="hash",
                 constraints=cons).run([a.copy() for a in systems], steps=3000,  # 6000 before #741: same margin, 6 seeds
                                       temperature=ARGON_NPT["temperature"])
        assert not any(r.failed for r in res)
        out[molecular] = np.array([r.log["volume"][100:].mean() for r in res])
        for r in res:
            for k in range(16):
                assert abs(r.atoms.get_distance(2 * k, 2 * k + 1, mic=True)
                           - systems[0].get_distance(2 * k, 2 * k + 1, mic=True)) < 1e-6
    err = np.hypot(out[False].std(ddof=1), out[True].std(ddof=1)) / np.sqrt(len(systems))
    assert abs(out[True].mean() - out[False].mean()) < 4 * err + 0.005 * out[False].mean(), out


def test_default_is_unchanged_and_molecular_serialises_only_when_set():
    for cls in (CRescale, BerendsenBarostat, LangevinPiston, MTK, IsotropicMTK, MaskedMTK):
        b = cls()
        assert not b.molecular and "molecular" not in b.to_dict() and "molecular" not in repr(b)
        assert cls(molecular=False) == b
        m = cls(molecular=True)
        assert m.to_dict()["molecular"] is True and repr(m).endswith("molecular=True)") and m != b
        assert ensemble_from_dict(NPT(Langevin(0.01), m).to_dict()) == NPT(Langevin(0.01), m)
    assert repr(CRescale(0.1, 0.3, 500.0)) == "CRescale(pressure=0.1, compressibility=0.3, tau=500.0, anisotropic=False)"
    assert not CRescale(molecular=True).graph_safe and CRescale().graph_safe
    assert not LangevinPiston(molecular=True).graph_safe and LangevinPiston().graph_safe
    assert not BerendsenBarostat(molecular=True).graph_safe and BerendsenBarostat().graph_safe
    for bad in (1, "yes", None):
        with pytest.raises(ValueError, match="molecular"):
            CRescale(molecular=bad)


def test_molecular_false_gives_the_same_trajectory_as_leaving_it_out():
    """Bit-identical: the flag's default routes through the code that was there before."""
    structures = [_dimers(5, seed=s) for s in range(3)]
    results = []
    for kw in ({}, {"molecular": False}):
        res = MD(IdealGasModel(), ensemble=NPT(Langevin(0.02), CRescale(0.02, compressibility=60.0, tau=100.0, **kw)),
                 timestep=2.0, seed=4, skin=0.5, log_interval=5, noise="hash", constraints=_bonds(5)).run(
            [a.copy() for a in structures], steps=100, temperature=TEMP)
        results.append(res)
    for a, b in zip(*results):
        assert np.array_equal(a.atoms.positions, b.atoms.positions)
        assert np.array_equal(a.atoms.cell.array, b.atoms.cell.array)
        assert np.array_equal(a.log["volume"], b.log["volume"])


def test_validation_and_refusals():
    ens = NPT(Langevin(0.02), CRescale(0.02, compressibility=60.0, tau=100.0, molecular=True))
    kw = dict(timestep=2.0, seed=4, skin=0.5, log_interval=5, noise="hash")
    # no rigid molecules to scale
    with pytest.raises(ValueError, match="bond-length"):
        MD(IdealGasModel(), ensemble=ens, **kw).run([_atoms(4)], steps=2, temperature=TEMP)
    with pytest.raises(ValueError, match="bond-length"):
        MD(IdealGasModel(), ensemble=ens, constraints=[FixAtoms([0])], **kw).run([_atoms(4)], steps=2,
                                                                                  temperature=TEMP)
    # a fixed atom inside a moving cluster has no meaning
    with pytest.raises(NotImplementedError, match="fixed atoms"):
        MD(IdealGasModel(), ensemble=ens, constraints=_bonds(2) + [FixAtoms([0])], **kw).run(
            [_dimers(2)], steps=2, temperature=TEMP)
    with pytest.raises(NotImplementedError, match="Melchionna"):
        Melchionna(molecular=True)
    assert not Melchionna().molecular


@pytest.mark.parametrize("anisotropic", [False, True])
def test_piston_heat_counts_centres_but_keeps_rotational_kinetic_energy(anisotropic):
    n = 4
    atoms = _dimers(n, seed=8)
    # Pure rotation, zero centre velocity for each pair. The piston acts on n-1 centres,
    # but the internal motion must still enter the logged particle kinetic energy.
    direction = atoms.positions[1::2] - atoms.positions[::2]
    v = 0.02 * np.cross(direction, [0., 1., 0.])
    atoms.set_velocities(np.stack([v, -v], axis=1).reshape(-1, 3))
    bath = GJF(.01, track_heat=True)
    piston = LangevinPiston(P_GPA, compressibility=1 / P_GPA, tau=200., molecular=True,
                            anisotropic=anisotropic, track_heat=True)
    sim = MD(IdealGasModel(), ensemble=NPT(bath, piston), timestep=.2, seed=5, log_interval=1,
             noise="hash", constraints=_bonds(n))
    result = sim.run(atoms, steps=4, temperature=TEMP)
    assert not result.failed
    volume, kinetic = atoms.get_volume(), atoms.get_kinetic_energy()
    expected = kinetic + P_GPA * units.GPa * volume - (n - 1) * units.kB * TEMP * np.log(volume)
    assert result.log["kinetic"][0] == pytest.approx(kinetic, abs=1e-12)
    assert result.log["conserved"][0] == pytest.approx(expected, abs=1e-12)
    assert np.ptp(result.log["conserved"]) < .01 * np.ptp(result.log["kinetic"])
