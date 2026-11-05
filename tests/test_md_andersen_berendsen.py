"""The Andersen thermostat and the Berendsen barostat of turbomace.md (#45).

Andersen: H. C. Andersen, J. Chem. Phys. 72, 2384 (1980). Checks: the collision probability per atom and step,
the canonical kinetic-energy distribution (Gamma with dof/2 shape) with and without ``fix_com`` and with either
noise source, zero total momentum under ``fix_com``, independence of batching with ``noise="hash"``, and ASE's
``Andersen`` as a black-box oracle of the heating rate (which the collision frequency sets).

Berendsen barostat: H. J. C. Berendsen et al., J. Chem. Phys. 81, 3684 (1984). Checks: one step against the
scaling factor of each mode, convergence of the mean pressure to the target, and ASE's ``NPTBerendsen`` as a
black-box oracle of the volume relaxation V(t) (which beta, tau and the scaling law set).

The model is the Lennard-Jones stand-in of tests/relax_helpers.py (argon-like); all runs are seeded.
"""

import math

import numpy as np
import pytest
import torch
from ase import units
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from relax_helpers import LJCalculator, LJModel
from turbomace.md import (NPT, NVE, NVT, Andersen, Berendsen, BerendsenBarostat, Bussi, Ensemble, Thermostat,
                          ensemble_from_dict, md)

torch.set_default_dtype(torch.float64)


def argon(cells=(2, 2, 2), temperature=60.0, seed=0, a=5.26):
    at = bulk("Ar", "fcc", a=a, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


def _gamma_check(kin, dof, temp, mean_tol, var_tol):
    """Kinetic energies ``kin`` (eV) against the canonical Gamma(dof/2, kT): mean dof kT/2, variance dof (kT)^2/2."""
    kt = units.kB * temp
    mean, var = kin.mean(), kin.var()
    assert abs(mean / (0.5 * dof * kt) - 1) < mean_tol, (mean, 0.5 * dof * kt)
    assert abs(var / (0.5 * dof * kt * kt) - 1) < var_tol, (var, 0.5 * dof * kt * kt)


# ---------------------------------------------------------------- classes

OBJECTS = [NVT(Andersen()), NVT(Andersen(collision_frequency=0.2)),
           NPT(Andersen(0.05), BerendsenBarostat()),
           NPT(Bussi(tau=50.0), BerendsenBarostat(pressure=1.5, compressibility=0.01, tau=300.0, mode="orthorhombic")),
           NPT(Berendsen(tau=20.0), BerendsenBarostat(pressure=-0.2, compressibility=0.3, mode="anisotropic"))]


@pytest.mark.parametrize("ens", OBJECTS, ids=repr)
def test_round_trip_and_repr(ens):
    d = ens.to_dict()
    assert ensemble_from_dict(d) == ens and Ensemble.from_dict(d) == ens
    assert eval(repr(ens)) == ens
    assert ensemble_from_dict(d).to_dict() == d
    t = ens.thermostat
    assert Thermostat.from_dict(t.to_dict()) == t


def test_reprs_are_constructor_calls():
    assert repr(Andersen(0.02)) == "Andersen(collision_frequency=0.02)"
    assert repr(BerendsenBarostat()) == ("BerendsenBarostat(pressure=0.0, compressibility=0.45, tau=1000.0, "
                                         "mode='isotropic')")


@pytest.mark.parametrize("make", [lambda: Andersen(0), lambda: Andersen(-0.1), lambda: Andersen(float("inf")),
                                  lambda: Andersen("x"), lambda: Andersen(None),
                                  lambda: BerendsenBarostat(mode="triclinic"), lambda: BerendsenBarostat(mode=True),
                                  lambda: BerendsenBarostat(compressibility=0),
                                  lambda: BerendsenBarostat(tau=float("nan")),
                                  lambda: BerendsenBarostat(pressure=float("inf")),
                                  lambda: BerendsenBarostat(pressure="1 GPa"),
                                  lambda: NVT(BerendsenBarostat()), lambda: NPT(Andersen(), Andersen()),
                                  lambda: NPT(BerendsenBarostat(), BerendsenBarostat()),
                                  lambda: ensemble_from_dict({"type": "NVT",
                                                              "thermostat": BerendsenBarostat().to_dict()})])
def test_invalid_arguments_are_rejected(make):
    with pytest.raises(ValueError):
        make()


# ---------------------------------------------------------------- Andersen

@pytest.mark.parametrize("fix_com", [True, False])
def test_andersen_collision_probability(fix_com):
    """After one step exactly the colliding atoms differ from velocity Verlet; their fraction is 1 - exp(-nu dt).
    nu dt = 0.5 and 2048 atoms: p = 0.393 against the first-order nu dt = 0.5, 9.7 binomial sigmas apart, so the
    4-sigma window holds only the exact probability."""
    nu, dt = 0.125, 4.0
    p = -math.expm1(-nu * dt)
    structures = [argon((4, 4, 4), seed=s) for s in range(8)]  # 8 x 256 atoms
    ref = md(structures, LJModel(), ensemble=NVE(), timestep=dt, steps=1, fix_com=fix_com)
    out = md(structures, LJModel(), ensemble=NVT(Andersen(nu)), temperature=60.0, timestep=dt, steps=1,
             fix_com=fix_com, seed=4)
    changed = 0
    for r, o in zip(ref, out):
        assert np.array_equal(r.atoms.positions, o.atoms.positions)  # the collision follows the step
        diff = np.abs(r.atoms.get_velocities() - o.atoms.get_velocities()).max(1)
        changed += int((diff > 1e-12).sum())
        if fix_com:
            assert np.abs(o.atoms.get_momenta().sum(0)).max() < 1e-12
    n, sigma = 8 * 256, math.sqrt(8 * 256 * p * (1 - p))
    assert abs(n * nu * dt - n * p) > 8 * sigma  # the window below excludes the first-order probability
    assert abs(changed - n * p) < 4 * sigma, (changed, n * p)


@pytest.mark.parametrize("noise", ["torch", "hash"])
@pytest.mark.parametrize("fix_com", [True, False])
def test_andersen_canonical_kinetic_energy(fix_com, noise):
    """Small cells (4 atoms) with frequent collisions: the kinetic energy follows Gamma(dof/2, kT) with dof = 3n - 3
    under fix_com (the heat-bath collision keeps the zero-momentum distribution exact; plain collisions followed by
    removing the centre-of-mass velocity would be about 13% cold here) and 3n without."""
    temp, n_rep = 60.0, 48
    res = md([argon((1, 1, 1), seed=s) for s in range(n_rep)], LJModel(), ensemble=NVT(Andersen(0.15)),
             temperature=temp, timestep=4.0, steps=400, log_interval=2, fix_com=fix_com, noise=noise, seed=7)
    kin = np.concatenate([r.log["kinetic"][r.log["step"] >= 50] for r in res])
    dof = 9 if fix_com else 12
    _gamma_check(kin, dof, temp, mean_tol=0.03, var_tol=0.08)
    if fix_com:
        assert max(np.abs(r.atoms.get_momenta().sum(0)).max() for r in res) < 1e-10


def test_andersen_canonical_kinetic_energy_larger_cell():
    temp = 60.0
    res = md([argon(seed=s) for s in range(8)], LJModel(), ensemble=NVT(Andersen(0.02)), temperature=temp,
             timestep=4.0, steps=800, log_interval=4, seed=2)
    kin = np.concatenate([r.log["kinetic"][r.log["step"] >= 200] for r in res])
    _gamma_check(kin, 3 * 32 - 3, temp, mean_tol=0.02, var_tol=0.15)


def test_andersen_hash_noise_is_independent_of_batching():
    """noise="hash": the collisions and new velocities depend on the seed, the atom and the step only, so a
    structure follows the same trajectory alone and in a batch (the property the domains= path relies on)."""
    a, b = argon(seed=1), argon((3, 2, 2), seed=2)
    kw = dict(ensemble=NVT(Andersen(0.05)), temperature=80.0, steps=25, timestep=4.0, seed=5, noise="hash")
    alone = md([a], LJModel(), **kw)[0]
    both = md([a, b], LJModel(), **kw)[0]  # same index, so the same structure id and noise keys
    assert np.abs(alone.atoms.positions - both.atoms.positions).max() < 1e-12
    assert np.abs(alone.atoms.get_velocities() - both.atoms.get_velocities()).max() < 1e-12


def test_andersen_heating_rate_matches_ase():
    """The rate, not only the end point: a crystal at 5 K is heated by collisions with a 40 K bath. Each collision
    moves the total energy E by 3 kT/2 - K_i on average, so dE/dt = nu (3 N kT/2 - K), and with K ~ E/2 in a
    near-harmonic solid E relaxes as 1 - exp(-nu t / 2). The mean energy gained over the second half of the run
    (nu t/2 from 0.48 to 0.96) is compared with ASE's Andersen (black box, andersen_prob = 1 - exp(-nu dt),
    fixcm=False) and, loosely (anharmonicity puts both about 0.05 below it), with that law. Ours gives 0.45 of
    the harmonic scale; with nu x 2 or nu / 2 it gives 0.60 or 0.30, more than twice the 0.07 tolerance against
    ASE. The canonical distribution itself is checked above."""
    from ase.md.andersen import Andersen as AseAndersen

    t0, t1, nu, dt, steps, li = 5.0, 40.0, 0.008, 4.0, 60, 6
    cells, n_at = (3, 3, 3), 108
    scale = 1.5 * n_at * units.kB * (2 * t1 - t0)  # harmonic E(inf) - E(0)
    res = md([argon(cells, temperature=t0, seed=s) for s in range(8)], LJModel(), ensemble=NVT(Andersen(nu)),
             temperature=t1, timestep=dt, steps=steps, log_interval=li, fix_com=False, seed=1)
    e = np.array([r.log["energy"] + r.log["kinetic"] for r in res])
    ours = ((e - e[:, :1]) / scale).mean(0)
    t = res[0].log["step"] * dt
    ase = []
    for k in range(3):
        at = argon(cells, temperature=t0, seed=100 + k)
        at.calc = LJCalculator()
        dyn = AseAndersen(at, dt * units.fs, temperature_K=t1, andersen_prob=-math.expm1(-nu * dt), fixcm=False,
                          rng=np.random.default_rng(k))
        ek = [at.get_total_energy()]
        for _ in range(steps // li):
            dyn.run(li)
            ek.append(at.get_total_energy())
        ase.append((np.array(ek) - ek[0]) / scale)
    ase = np.mean(ase, 0)
    model = -np.expm1(-nu * t / 2)
    late = t >= t[-1] / 2
    m_ours, m_ase, m_model = ours[late].mean(), ase[late].mean(), model[late].mean()
    assert abs(m_ours - m_ase) < 0.07, (m_ours, m_ase)
    assert abs(m_ours - m_model) < 0.1 and abs(m_ase - m_model) < 0.1, (m_ours, m_ase, m_model)


# ---------------------------------------------------------------- Berendsen barostat

FROZEN = Berendsen(tau=1e15)  # a thermostat that leaves the velocities unchanged to ~1e-15


def _pressure_tensor(r):
    """(2 K - W)/V of an md result (eV/A^3), from its velocities and the potential stress W/V."""
    at = r.atoms
    v, m = at.get_velocities(), at.get_masses()
    kin = 0.5 * np.einsum("n,ni,nj->ij", m, v, v)
    vol = at.get_volume()
    return 2 * kin / vol - at.get_stress(voigt=False)


@pytest.mark.parametrize("mode", BerendsenBarostat.MODES)
def test_berendsen_barostat_one_step(mode):
    """One step scales the coordinates and the cell of the velocity-Verlet step by mu (velocities unchanged):
    isotropic mu = [1 - (beta dt/tau)(P0 - P)]^(1/3), orthorhombic and anisotropic I - (beta dt/(3 tau))(P0 I - P)
    (diagonal for orthorhombic)."""
    at = argon(seed=3, a=5.1)  # compressed: P is about 0.4 GPa
    at.set_cell(at.cell.array @ np.array([[1.0, 0.02, 0.0], [0.0, 0.97, 0.01], [0.0, 0.0, 1.03]]),
                scale_atoms=True)
    p0, beta, tau, dt = 0.1, 0.3, 40.0, 4.0
    nve = md([at], LJModel(), ensemble=NVE(), timestep=dt, steps=1)[0]
    out = md([at], LJModel(), ensemble=NPT(FROZEN, BerendsenBarostat(p0, beta, tau, mode)), timestep=dt,
             steps=1)[0]
    pt = _pressure_tensor(nve)
    c = (beta / units.GPa) * (dt * units.fs) / (tau * units.fs)
    if mode == "isotropic":
        p = np.trace(pt) / 3
        assert abs(p / units.GPa - nve.log["pressure"][-1]) < 1e-12
        mu = (1 - c * (p0 * units.GPa - p)) ** (1 / 3) * np.eye(3)
    else:
        pt = 0.5 * (pt + pt.T)
        mu = np.eye(3) - c / 3 * (p0 * units.GPa * np.eye(3) - pt)
        if mode == "orthorhombic":
            mu = np.diag(np.diag(mu))
    assert np.abs(mu - np.eye(3)).max() > 1e-3  # the test sees the scaling
    assert np.allclose(out.atoms.cell.array, nve.atoms.cell.array @ mu, rtol=0, atol=1e-12)
    assert np.allclose(out.atoms.positions, nve.atoms.positions @ mu, rtol=0, atol=1e-12)
    assert np.allclose(out.atoms.get_velocities(), nve.atoms.get_velocities(), rtol=0, atol=1e-13)


@pytest.mark.parametrize("mode", BerendsenBarostat.MODES)
def test_berendsen_barostat_converges_to_the_target_pressure(mode):
    """From a compressed and a stretched start the mean pressure over the second half is the target (all modes);
    the anisotropic and orthorhombic cells of the cubic crystal stay about cubic."""
    p0, temp = 0.05, 40.0
    starts = [argon(seed=s, a=a) for s, a in ((1, 5.15), (2, 5.40), (3, 5.20), (4, 5.35))]
    ens = NPT(Bussi(tau=100.0), BerendsenBarostat(pressure=p0, compressibility=0.3, tau=200.0, mode=mode))
    res = md(starts, LJModel(), ensemble=ens, temperature=temp, timestep=4.0, steps=1200, log_interval=4, seed=1)
    p = np.concatenate([r.log["pressure"][r.log["step"] >= 600] for r in res])
    vols = [r.log["volume"][r.log["step"] >= 600].mean() for r in res]
    assert abs(p.mean() - p0) < 0.015, p.mean()
    assert max(vols) / min(vols) - 1 < 0.01, vols  # every start reaches the same volume
    for r in res:
        lengths = r.atoms.cell.lengths()
        assert lengths.max() / lengths.min() - 1 < 0.02, lengths
        assert np.abs(r.atoms.cell.angles() - 90).max() < 1.0


def test_berendsen_barostat_relaxation_matches_ase():
    """The relaxation, not only the end point: from the same compressed start (P about 0.4 GPa, same velocities)
    the volume trajectory V(t) under ASE's NPTBerendsen (black box, same target, taup, compressibility and
    Berendsen thermostat; both are deterministic) follows ours to 5% of the volume change. A coupling off by 3
    (beta dt/tau without the 1/3, or tau/3) moves the trajectory by about 35% of the change, which the test
    checks it can see by running ours with tau/3 and 3 tau."""
    from ase.md.nptberendsen import NPTBerendsen

    p0, temp, beta, taup, taut, dt, steps, li = 0.05, 40.0, 0.3, 300.0, 100.0, 4.0, 300, 5

    def ours(tau_p):
        r = md([argon(seed=5, a=5.15)], LJModel(), timestep=dt, steps=steps, log_interval=li, temperature=temp,
               ensemble=NPT(Berendsen(tau=taut), BerendsenBarostat(p0, beta, tau_p)))[0]
        return r.log["volume"]

    v = ours(taup)
    at = argon(seed=5, a=5.15)
    at.calc = LJCalculator()
    dyn = NPTBerendsen(at, dt * units.fs, temperature_K=temp, pressure_au=p0 * units.GPa, taut=taut * units.fs,
                       taup=taup * units.fs, compressibility_au=beta / units.GPa)
    va = [at.get_volume()]
    for _ in range(steps // li):
        dyn.run(li)
        va.append(at.get_volume())
    span = abs(v[-1] - v[0])
    assert span > 0.1 * v[0]  # the volume relaxes by more than 10%
    assert np.abs(v - np.array(va)).max() < 0.05 * span, (v, va)
    for wrong in (taup / 3, 3 * taup):
        assert np.abs(ours(wrong) - np.array(va)).max() > 0.2 * span
