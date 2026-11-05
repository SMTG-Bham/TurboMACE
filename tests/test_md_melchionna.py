"""Melchionna NpT (#45): Melchionna, Ciccotti and Holian, Mol. Phys. 78, 533 (1993); Melchionna, PRE 61, 6165
(2000). Classes, the conserved quantity (second order in dt), the triangular cell and its orientation, the mask,
batching, the mean pressure, and the mean volume against ASE's MelchionnaNPT as a black-box oracle.

Lennard-Jones argon (tests/relax_helpers.py) stands in for a model.
"""

import numpy as np
import pytest
import torch
from ase import units
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from relax_helpers import LJCalculator, LJModel
from turbomace.md import (NPT, NVT, Barostat, Melchionna, MelchionnaThermostat, Stage, Thermostat,
                          ensemble_from_dict, md)
from turbomace.md import stepper as stepper_mod

torch.set_default_dtype(torch.float64)


def argon(temperature=40.0, seed=0, a=5.30, cells=(2, 2, 2)):
    at = bulk("Ar", "fcc", a=a, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


# ---------------------------------------------------------------- classes

OBJECTS = [Melchionna(), Melchionna(pressure=0.5, compressibility=0.2, tau=150.0, mask=(1, 1, 0)),
           Melchionna(mask=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]), MelchionnaThermostat(),
           MelchionnaThermostat(tau=40.0)]


@pytest.mark.parametrize("obj", OBJECTS, ids=repr)
def test_round_trip_and_repr(obj):
    base = Barostat if isinstance(obj, Barostat) else Thermostat
    assert base.from_dict(obj.to_dict()) == obj
    assert eval(repr(obj)) == obj
    ens = NPT(MelchionnaThermostat(), obj) if isinstance(obj, Barostat) else NVT(obj)
    assert ensemble_from_dict(ens.to_dict()) == ens and eval(repr(ens)) == ens


def test_mask_forms():
    assert Melchionna(mask=(1, 1, 0)).mask == ((1, 1, 0), (1, 1, 0), (0, 0, 0))
    assert Melchionna(mask=(1, 1, 1)) == Melchionna(mask=np.ones((3, 3)))
    assert Melchionna(mask=np.eye(3)).mask == ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@pytest.mark.parametrize("make", [lambda: Melchionna(pressure=float("nan")), lambda: Melchionna(compressibility=0),
                                  lambda: Melchionna(tau=-1), lambda: Melchionna(tau="x"),
                                  lambda: Melchionna(mask=(1, 0)), lambda: Melchionna(mask=(0, 0, 0)),
                                  lambda: Melchionna(mask=(1, 2, 0)), lambda: Melchionna(mask=[[1, 1, 0], [0, 1, 0],
                                                                                              [0, 0, 1]]),
                                  lambda: Melchionna(mask="xyz"), lambda: MelchionnaThermostat(tau=0),
                                  lambda: MelchionnaThermostat(tau=float("inf")),
                                  lambda: NVT(Melchionna()), lambda: NPT(Melchionna(), Melchionna())])
def test_invalid_arguments_are_rejected(make):
    with pytest.raises(ValueError):
        make()


# ---------------------------------------------------------------- dynamics

def _conserved_run(at, ens, timestep, steps, **kw):
    """Run md and record H' = E_pot + K + thermostat.energy + barostat.energy after every step (a spy on the
    stepper, the public energy() methods give the extended terms)."""
    rec = []
    orig = stepper_mod.MDStepper.after_forces

    def spy(self, st):
        orig(self, st)
        h = st.energy + st.kinetic()
        for k, c in enumerate(self.ensemble.components):
            h = h + c.energy(st, st.comp_state[k])
        rec.append(h.cpu().numpy().copy())

    stepper_mod.MDStepper.after_forces = spy
    try:
        res = md(at, LJModel(), ensemble=ens, timestep=timestep, steps=steps, log_interval=steps, **kw)
    finally:
        stepper_mod.MDStepper.after_forces = orig
    return res, np.array(rec)


def test_conserved_quantity_is_second_order():
    """The splitting is symmetric: the fluctuation of H' falls by 4 when dt halves, and it is small."""
    ens = NPT(MelchionnaThermostat(tau=100.0), Melchionna(pressure=0.1, compressibility=0.3, tau=300.0))
    spread = {}
    for dt in (8.0, 4.0):
        res, h = _conserved_run([argon(seed=1)], ens, dt, int(1600 / dt), temperature=40.0)
        assert not res[0].failed
        spread[dt] = np.ptp(h[:, 0])
    ratio = spread[8.0] / spread[4.0]
    assert 3.0 < ratio < 5.5, (spread, ratio)
    # measured 2.0e-4 eV at dt = 4 fs; N kT = 0.11 eV, so the bound is 0.5% of the thermal energy
    assert spread[4.0] < 5e-3 * 32 * units.kB * 40.0, spread


def test_pre_step_runs_components_in_reverse_order():
    from turbomace.md.stepper import MDStepper

    ens = NPT(MelchionnaThermostat(), Melchionna())
    s = MDStepper(ens)
    assert [type(c).__name__ for _, c in s.at[Stage.PRE_STEP]] == ["Melchionna", "MelchionnaThermostat"]
    assert [type(c).__name__ for _, c in s.at[Stage.POST_STEP]] == ["MelchionnaThermostat", "Melchionna"]


def test_triangular_cell_stays_triangular_and_batching_does_not_matter():
    a = argon(seed=2)
    a.set_cell(a.cell.array @ np.array([[1.0, 0.02, -0.01], [0, 0.98, 0.03], [0, 0, 1.01]]), scale_atoms=True)
    b = argon(seed=3, cells=(2, 2, 3))
    ens = NPT(MelchionnaThermostat(tau=100.0), Melchionna(pressure=0.3, compressibility=0.3, tau=200.0))
    kw = dict(ensemble=ens, temperature=40.0, timestep=5.0, steps=300, log_interval=50)
    alone = md([a], LJModel(), **kw)[0]
    both = md([b, a], LJModel(), **kw)
    c = alone.atoms.cell.array
    assert np.abs(np.tril(c, -1)).max() == 0.0
    assert np.abs(c - a.cell.array).max() > 0.05  # the cell moved, shape included
    np.testing.assert_allclose(both[1].atoms.cell.array, c, rtol=0, atol=1e-10)
    np.testing.assert_allclose(both[1].atoms.positions, alone.atoms.positions, rtol=0, atol=1e-9)


def test_translated_start_runs_the_same_dynamics_with_the_same_rebuilds():
    """The dilation acts about the origin, so fractional coordinates are fixed by it: a rigidly translated start
    gives the same cell, fractional coordinates shifted by the same constant, and the same neighbour-list
    rebuilds (about the centre of mass the translation counted as displacement: 168 rebuilds instead of 20)."""
    ens = NPT(MelchionnaThermostat(tau=100.0), Melchionna(pressure=0.5, compressibility=0.3, tau=200.0))
    kw = dict(ensemble=ens, temperature=40.0, timestep=5.0, steps=200, log_interval=200, return_stats=True)
    shift = np.array([200.0, 200.0, 200.0])
    runs = []
    for d in (np.zeros(3), shift):
        a = argon(seed=0)
        a.positions += d
        res, stats = md([a], LJModel(), **kw)
        runs.append((res[0], stats.rebuilds))
    (r0, n0), (r1, n1) = runs
    assert n1 == n0, (n0, n1)
    np.testing.assert_allclose(r1.atoms.cell.array, r0.atoms.cell.array, rtol=0, atol=1e-9)
    assert abs(r1.atoms.get_volume() / argon().get_volume() - 1) > 0.01  # the cell moved
    df = r1.atoms.cell.scaled_positions(r1.atoms.positions) - r0.atoms.cell.scaled_positions(r0.atoms.positions)
    df -= df[0]
    np.testing.assert_allclose(df - np.round(df), 0, atol=1e-8)


def _rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def test_rotated_cell_keeps_its_orientation_and_follows_the_triangular_run():
    """A rotated input runs the same dynamics, rotated: the third cell vector keeps its direction and the second
    stays in the plane of the second and third."""
    a = argon(seed=4)
    rot = _rotation(5)
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1
    b = a.copy()
    b.set_cell(a.cell.array @ rot)
    b.positions = a.positions @ rot
    b.set_velocities(a.get_velocities() @ rot)
    ens = NPT(MelchionnaThermostat(tau=100.0), Melchionna(pressure=0.3, compressibility=0.3, tau=200.0))
    kw = dict(ensemble=ens, temperature=40.0, timestep=5.0, steps=200, log_interval=50)
    ra, rb = md([a], LJModel(), **kw)[0], md([b], LJModel(), **kw)[0]
    np.testing.assert_allclose(rb.atoms.cell.array, ra.atoms.cell.array @ rot, rtol=0, atol=1e-8)
    np.testing.assert_allclose(rb.atoms.positions, ra.atoms.positions @ rot, rtol=0, atol=1e-7)
    c0, c = b.cell.array, rb.atoms.cell.array
    assert np.allclose(np.cross(c[2], c0[2]), 0, atol=1e-10)
    n0 = np.cross(c0[1], c0[2])
    assert abs(c[1] @ n0) < 1e-10 and abs(c[2] @ n0) < 1e-10


def test_mask_fixes_the_masked_strain():
    """mask=(1, 1, 0): the z row of the triangular cell (c) and the xz, yz components keep their values."""
    a = argon(seed=6)
    ens = NPT(MelchionnaThermostat(tau=100.0), Melchionna(pressure=0.5, compressibility=0.3, tau=200.0,
                                                          mask=(1, 1, 0)))
    r = md([a], LJModel(), ensemble=ens, temperature=40.0, timestep=5.0, steps=300, log_interval=50)[0]
    c, c0 = r.atoms.cell.array, a.cell.array
    assert abs(c[0, 0] - c0[0, 0]) > 0.02 and abs(c[1, 1] - c0[1, 1]) > 0.02
    np.testing.assert_allclose(c[:, 2], c0[:, 2], rtol=0, atol=1e-12)
    assert np.abs(np.tril(c, -1)).max() == 0.0


def _start(seed):
    return argon(temperature=40.0, seed=seed)


T, P = 40.0, 0.1  # K, GPa (solid argon)
TAU_T, TAU_P, BETA = 100.0, 300.0, 0.3  # fs, fs, 1/GPa
DT, N, EQ = 5.0, 800, 160  # fs, steps, equilibration steps


def test_statistics_against_ase():
    """Two seeded replicas, 4 ps each, against ASE's MelchionnaNPT (black-box oracle: public API only) on the same
    potential, state point, coupling times and starts. Means: pressure and temperature at the targets, volume and
    kinetic energy as ASE's (the kinetic energy fixes the thermostat's degrees of freedom: 3N vs 3N - 3 moves it by
    3%). Fluctuations: the standard deviations of V and K as ASE's, and the volume trajectory follows ASE's (its
    correlation with ASE's V(t) is set by the barostat mass and the coupling: twice the mass makes it 0.5).
    (Measured: 0.101 GPa, 40.4 K; V 1265.9 vs 1266.2 A^3, std(V) 82.2 vs 82.7 A^3, mean K and std(K) within 0.3%
    and 3% of ASE's, correlation of V(t) 0.99.)"""
    from ase.md.melchionna import MelchionnaNPT

    seeds = (0, 1)
    ens = NPT(MelchionnaThermostat(tau=TAU_T), Melchionna(pressure=P, compressibility=BETA, tau=TAU_P))
    res = md([_start(s) for s in seeds], LJModel(), ensemble=ens, temperature=T, timestep=DT, steps=N,
             log_interval=5)
    keep = res[0].log["step"] > EQ
    n_dof = 3 * len(_start(0)) - 3  # momentum fixed: what the logged temperature divides by
    p = np.concatenate([r.log["pressure"][keep] for r in res])
    t = np.concatenate([r.log["temperature"][keep] for r in res])
    v = np.stack([r.log["volume"][keep] for r in res])
    k = 0.5 * n_dof * units.kB * t
    ase_v, ase_k = [], []
    for s in seeds:
        at = _start(s)
        at.calc = LJCalculator()
        dyn = MelchionnaNPT(at, timestep=DT * units.fs, temperature_K=T, externalstress=P * units.GPa,
                            ttime=TAU_T * units.fs, pfactor=(TAU_P * units.fs) ** 2 / (BETA / units.GPa))
        for i in range(N // 5):
            dyn.run(5)
            if 5 * (i + 1) > EQ:
                ase_v.append(at.get_volume())
                ase_k.append(at.get_kinetic_energy())
    ase_v, ase_k = np.array(ase_v).reshape(v.shape), np.array(ase_k)
    corr = min(np.corrcoef(v[i], ase_v[i])[0, 1] for i in range(len(seeds)))
    print(f"P {p.mean():.4f} T {t.mean():.3f} V {v.mean():.2f}/{ase_v.mean():.2f} std(V) {v.std():.2f}/"
          f"{ase_v.std():.2f} K {k.mean():.5f}/{ase_k.mean():.5f} std(K) {k.std():.5f}/{ase_k.std():.5f} "
          f"corr {corr:.4f}")
    assert abs(p.mean() - P) < 0.03, p.mean()
    assert abs(t.mean() / T - 1) < 0.05, t.mean()
    # the volume moves by beta dP = 3% per 0.1 GPa: 1% resolves the state point
    assert abs(v.mean() / ase_v.mean() - 1) < 0.01, (v.mean(), ase_v.mean())
    assert abs(k.mean() / ase_k.mean() - 1) < 0.01, (k.mean(), ase_k.mean())
    assert abs(v.std() / ase_v.std() - 1) < 0.1, (v.std(), ase_v.std())
    assert abs(k.std() / ase_k.std() - 1) < 0.1, (k.std(), ase_k.std())
    assert corr > 0.9, corr
