"""The Vanden-Eijnden-Ciccotti Langevin thermostat (#45, item 8: ASE's non-BAOAB ``Langevin``).

* One step against the scheme of Vanden-Eijnden and Ciccotti, Chem. Phys. Lett. 429, 310 (2006), with the same
  normals (``noise="hash"``).
* At zero temperature the step is deterministic: the trajectory against ASE's ``Langevin`` at 0 K (black box),
  which differs from this scheme at third order in the time step.
* Harmonic springs: potential and kinetic energy at kT/2 per degree of freedom at a moderate time step.
* Batching independence.

Lennard-Jones argon (tests/support/relax_helpers.py) and the harmonic stand-in model of tests/support/md_helpers.py
keep the tests on the CPU.
"""

import math

import numpy as np
import pytest
import torch
from ase import units

from support.relax_helpers import LJCalculator, LJModel
from support.md_helpers import HarmonicModel, argon
from turbomace.md import NVT, Ensemble, VECLangevin, ensemble_from_dict, md
from turbomace.md import integrators as integ

torch.set_default_dtype(torch.float64)


def test_round_trip_repr_and_validation():
    ens = NVT(VECLangevin(friction=0.02))
    assert ensemble_from_dict(ens.to_dict()) == ens and Ensemble.from_dict(ens.to_dict()) == ens
    assert eval(repr(ens)) == ens
    assert repr(VECLangevin()) == "VECLangevin(friction=0.01)"
    for bad in (0, -1, "x", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            VECLangevin(friction=bad)
    with pytest.raises(ValueError, match="below 1"):
        md([argon()], LJModel(), ensemble=NVT(VECLangevin(friction=0.2)), timestep=5.0, steps=1)


def _lj_forces(atoms):
    atoms = atoms.copy()
    atoms.calc = LJCalculator()
    return atoms.get_forces()


def test_step_is_the_papers_scheme():
    """One step equals the scheme of the class docstring with the normals xi (Langevin stream) and eta (its own
    stream) that noise="hash" draws for the atom and the step."""
    at = argon(seed=4)
    gamma_fs, dt_fs, temp, seed = 0.05, 8.0, 60.0, 7
    r = md([at], LJModel(), ensemble=NVT(VECLangevin(friction=gamma_fs)), temperature=temp, timestep=dt_fs,
           steps=1, seed=seed, noise="hash", fix_com=False)[0]
    m = at.get_masses()[:, None]
    h, kt = dt_fs * units.fs, units.kB * temp
    gamma = gamma_fs / units.fs
    sigma = np.sqrt(2 * gamma * kt / m)
    keys = integ.atom_keys(0, torch.arange(len(at)))
    xi = integ.hashed_normals(keys, 1, integ.langevin_stream(seed)).numpy()
    eta = integ.hashed_normals(keys, 1, integ.vec_stream(seed)).numpy()
    x0, v0 = at.positions, at.get_velocities()
    a0 = _lj_forces(at) / m
    big_a = 0.5 * h ** 2 * (a0 - gamma * v0) + sigma * h ** 1.5 * (0.5 * xi + eta / (2 * math.sqrt(3)))
    x1 = x0 + h * v0 + big_a
    nxt = at.copy()
    nxt.positions = x1
    a1 = _lj_forces(nxt) / m
    v1 = v0 + 0.5 * h * (a0 + a1) - h * gamma * v0 + sigma * math.sqrt(h) * xi - gamma * big_a
    assert np.abs(r.atoms.positions - x1).max() < 1e-12
    assert np.abs(r.atoms.get_velocities() - v1).max() < 1e-12


def _ase_langevin(at, dt_fs, gamma_fs, steps):
    from ase.md.langevin import Langevin as AseLangevin

    ref = at.copy()
    ref.calc = LJCalculator()
    AseLangevin(ref, timestep=dt_fs * units.fs, temperature_K=0.0, friction=gamma_fs / units.fs, fixcm=False).run(steps)
    return ref


def test_zero_temperature_agrees_with_ase_langevin_to_third_order():
    """At 0 K both schemes are deterministic. ASE's ``Langevin`` (black box) and this one differ per step by a term
    of third order in the time step (measured: ``(gamma h)^2 h v / 8`` in the positions), beyond the order of either
    scheme, so one-step differences fall 8x per halving of the step and a 40-step trajectory agrees to 1e-4 A."""
    at = argon(seed=3, temperature=120.0)
    gamma_fs = 0.02
    one = []
    for dt_fs in (2.0, 4.0):
        ours = md([at], LJModel(), ensemble=NVT(VECLangevin(friction=gamma_fs)), temperature=0.0, timestep=dt_fs,
                  steps=1, fix_com=False)[0]
        one.append(np.abs(ours.atoms.positions - _ase_langevin(at, dt_fs, gamma_fs, 1).positions).max())
    print(f"one-step position differences {one}")
    assert 7.5 < one[1] / one[0] < 8.5
    ours = md([at], LJModel(), ensemble=NVT(VECLangevin(friction=gamma_fs)), temperature=0.0, timestep=5.0,
              steps=40, fix_com=False)[0]
    ref = _ase_langevin(at, 5.0, gamma_fs, 40)
    dx = np.abs(ours.atoms.positions - ref.positions).max()
    dv = np.abs(ours.atoms.get_velocities() - ref.get_velocities()).max()
    print(f"40 steps at 0 K against ASE Langevin: positions {dx:.2e} A, velocities {dv:.2e}")
    assert np.abs(ref.positions - at.positions).max() > 0.01  # it moved
    assert dx < 1e-4 and dv < 1e-4


def test_harmonic_sampling():
    """Harmonic springs at Omega dt = 0.2: potential and kinetic energy within 2% of kT/2 per degree of freedom
    (the scheme's errors are second order in the time step)."""
    temp, dt_fs = 300.0, 10.0
    structures = [argon(cells=(2, 2, 2), temperature=temp, seed=s, a=8.0) for s in range(8)]
    mass = structures[0].get_masses()[0]
    k = mass * (0.2 / (dt_fs * units.fs)) ** 2
    model = HarmonicModel(structures, k)
    res = md(structures, model, ensemble=NVT(VECLangevin(friction=0.01)), temperature=temp, timestep=dt_fs,
             steps=4000, fix_com=False, log_interval=5, seed=1)
    half_kt = 0.5 * units.kB * temp
    rows = np.concatenate([r.log[r.log["step"] >= 800] for r in res])
    dof = 3 * len(structures[0])
    u, kin = rows["energy"].mean() / (dof * half_kt), rows["kinetic"].mean() / (dof * half_kt)
    print(f"harmonic: U {u:.4f}, K {kin:.4f}")
    assert abs(u - 1) < 0.02, u
    assert abs(kin - 1) < 0.02, kin


def test_lennard_jones_temperature_with_fix_com():
    """Argon at 60 K: the mean kinetic temperature (3n - 3 degrees of freedom with fix_com) is the target."""
    temp, dt = 60.0, 5.0
    res = md([argon(seed=s) for s in range(4)], LJModel(), ensemble=NVT(VECLangevin(friction=0.02)),
             temperature=temp, timestep=dt, steps=1600, log_interval=4, seed=5)
    t = np.concatenate([r.log["temperature"][r.log["step"] >= 400] for r in res])
    print(f"LJ argon: <T> {t.mean():.2f} K")
    assert abs(t.mean() / temp - 1) < 0.03
    for r in res:
        p = (r.atoms.get_masses()[:, None] * r.atoms.get_velocities()).sum(0)
        assert np.abs(p).max() < 1e-10


def test_trajectory_does_not_depend_on_batching():
    kw = dict(ensemble=NVT(VECLangevin(friction=0.02)), temperature=80.0, timestep=8.0, steps=30, seed=4,
              noise="hash")
    alone = md([argon(seed=1)], LJModel(), **kw)[0]
    both = md([argon(seed=2, cells=(3, 2, 2)), argon(seed=1)], LJModel(), structure_ids=[1, 0], **kw)[1]
    assert np.abs(alone.atoms.positions - both.atoms.positions).max() < 1e-10
    assert np.abs(alone.atoms.get_velocities() - both.atoms.get_velocities()).max() < 1e-10
