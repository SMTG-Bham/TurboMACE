"""The md ensemble, thermostat and barostat classes and the relax optimiser and cell-filter classes (#48):
validation, repr, to_dict/from_dict, the extension point (a new thermostat is one class), Berendsen, per-system
component state across requeues, and the ExpCell constraints.

Bit-for-bit agreement with the string API they replaced is in tests/test_ensembles_golden.py.
"""

import math

import numpy as np
import pytest
import torch
from ase import units
from ase.build import bulk
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from relax_helpers import LJModel
from turbomace.md import (NPT, NVE, NVT, Berendsen, Bussi, CRescale, Ensemble, Langevin, Stage, Thermostat,
                          ensemble_from_dict, md)
from turbomace.relax import BFGS, FIRE, FIRE2, LBFGS, CellFilter, ExpCell, NoCell, Optimizer, relax

torch.set_default_dtype(torch.float64)


def argon(cells=(2, 2, 2), temperature=80.0, seed=0):
    at = bulk("Ar", "fcc", a=5.26, cubic=True) * cells
    MaxwellBoltzmannDistribution(at, temperature_K=temperature, rng=np.random.default_rng(seed))
    Stationary(at)
    return at


# ---------------------------------------------------------------- md classes

ENSEMBLES = [NVE(), NVT(Langevin(friction=0.02)), NVT(Bussi(tau=50.0)), NVT(Berendsen(tau=20.0)),
             NPT(Bussi(), CRescale(pressure=1.5, compressibility=0.01, tau=300.0, anisotropic=True)),
             NPT(Langevin(), CRescale())]


@pytest.mark.parametrize("ens", ENSEMBLES, ids=repr)
def test_ensembles_round_trip_and_repr(ens):
    d = ens.to_dict()
    assert ensemble_from_dict(d) == ens and Ensemble.from_dict(d) == ens
    assert eval(repr(ens)) == ens  # the repr is the constructor call
    assert ensemble_from_dict(d).to_dict() == d


@pytest.mark.parametrize("make", [lambda: Langevin(friction=0), lambda: Langevin(friction=-1),
                                  lambda: Bussi(tau=float("inf")), lambda: Bussi(tau="x"),
                                  lambda: Berendsen(tau=0), lambda: CRescale(compressibility=-1),
                                  lambda: CRescale(tau=float("nan")), lambda: CRescale(pressure=float("inf")),
                                  lambda: CRescale(anisotropic=1), lambda: NVT(CRescale()), lambda: NVT("langevin"),
                                  lambda: NPT(Bussi(), Bussi()), lambda: NPT(CRescale(), CRescale()),
                                  lambda: ensemble_from_dict({"type": "NVT", "thermostat": {"type": "Nope"}}),
                                  lambda: ensemble_from_dict({"type": "NPH"}),
                                  lambda: ensemble_from_dict({"type": "NVT", "thermostat": CRescale().to_dict()})])
def test_invalid_components_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_npt_rejects_a_non_periodic_structure():
    at = argon()
    at.pbc = (True, True, False)
    with pytest.raises(ValueError, match="periodic"):
        md([argon(), at], LJModel(), ensemble=NPT(Bussi(), CRescale()), steps=1)


def test_berendsen_scaling_factor():
    """One step rescales by sqrt(1 + dt/tau (T0/T - 1)) (Berendsen et al. 1984, eq. 11); tau = dt hits T0."""
    at = argon(temperature=40.0, seed=3)
    dof = 3 * len(at) - 3
    for tau, temp in ((4.0, 80.0), (40.0, 80.0), (40.0, 10.0)):
        r = md([at], LJModel(), ensemble=NVT(Berendsen(tau=tau)), temperature=temp, timestep=4.0, steps=1,
               log_interval=1)[0]
        nve = md([at], LJModel(), ensemble=NVE(), timestep=4.0, steps=1, log_interval=1)[0]
        k_nve = nve.log["kinetic"][-1]
        lam2 = 1 + 4.0 / tau * (0.5 * dof * units.kB * temp / k_nve - 1)
        assert np.allclose(r.atoms.get_velocities(), nve.atoms.get_velocities() * math.sqrt(lam2), rtol=0, atol=1e-14)
        assert np.allclose(r.atoms.positions, nve.atoms.positions, rtol=0, atol=1e-13)
        if tau == 4.0:
            assert abs(r.log["temperature"][-1] - temp) < 1e-9


def test_berendsen_relaxes_to_the_target_temperature():
    res = md([argon(temperature=20.0, seed=s) for s in range(4)], LJModel(), ensemble=NVT(Berendsen(tau=100.0)),
             temperature=60.0, timestep=4.0, steps=1500, log_interval=10)
    t = np.concatenate([r.log["temperature"][r.log["step"] >= 800] for r in res])
    assert abs(t.mean() / 60.0 - 1) < 0.05


class CountingThermostat(Thermostat):
    """A toy component with per-system and per-atom state: counts the steps each system took and scales nothing."""

    stages = (Stage.PRE_STEP, Stage.POST_STEP)
    params = ("tag",)
    state_tags = {"count": "sys", "seen": "atom"}

    def __init__(self, tag: str = "x"):
        self.tag = tag

    def init_state(self, st):
        return {"count": torch.zeros(st.S, dtype=torch.int64, device=st.vel.device),
                "seen": torch.zeros(len(st.vel), dtype=torch.float64, device=st.vel.device)}

    def apply(self, st, stage):
        if stage is Stage.POST_STEP:
            st.cstate["count"] += 1
            st.cstate["seen"] += 1.0


def test_a_new_thermostat_is_one_class_and_its_state_survives_requeueing(monkeypatch):
    """The extension point: a Thermostat subclass runs without driver changes, registers for from_dict, and its
    per-system state follows its structures when a failed structure sends the others back to the queue."""
    ens = NVT(CountingThermostat("a"))
    assert ensemble_from_dict(ens.to_dict()) == ens
    seen = {}
    from turbomace.md import driver

    orig = driver._Batch.save_comp_state

    def spy(self, j):
        out = orig(self, j)
        seen.setdefault(self.items[j].index, []).append(int(out[0]["count"]))
        return out

    monkeypatch.setattr(driver._Batch, "save_comp_state", spy)
    bad = argon(seed=3)
    bad.numbers[0] = 36  # the model returns NaN for systems containing Kr
    out = md([argon(seed=1), bad, argon(seed=2)], LJModel(nan_element=36), ensemble=ens, steps=12)
    assert out[1].failed and not out[0].failed and out[0].steps == 12
    assert seen[0] == [0, 12]  # requeued before any step completed, then 12 counted steps
    ref = md([argon(seed=1)], LJModel(), ensemble=NVE(), steps=12)[0]
    assert np.array_equal(out[0].atoms.positions, ref.atoms.positions)  # the toy changes nothing


def test_shared_component_object_is_not_modified():
    ens = NPT(Langevin(friction=0.02), CRescale(pressure=0.1, compressibility=0.3, tau=200.0))
    before = repr(ens), ens.to_dict()
    md([argon()], LJModel(), ensemble=ens, steps=3)
    assert (repr(ens), ens.to_dict()) == before
    assert vars(ens.thermostat) == {"friction": 0.02}


# ---------------------------------------------------------------- relax classes

OPTS = [FIRE(dt=0.05, n_min=3), FIRE2(abc=True), FIRE2(dtmin=1e-3), LBFGS(maxstep=0.1, memory=7, alpha=50.0),
        BFGS(alpha=30.0)]
CELLS = [NoCell(), ExpCell(), ExpCell(pressure=0.01, mask=[1, 1, 1, 0, 0, 0]), ExpCell(hydrostatic_strain=True),
         ExpCell(constant_volume=True)]


@pytest.mark.parametrize("obj", OPTS + CELLS, ids=repr)
def test_relax_objects_round_trip_and_repr(obj):
    base = Optimizer if isinstance(obj, Optimizer) else CellFilter
    assert base.from_dict(obj.to_dict()) == obj
    assert eval(repr(obj)) == obj


@pytest.mark.parametrize("make", [lambda: FIRE(dt=0), lambda: FIRE(maxstep=-0.1), lambda: FIRE(n_min=1.5),
                                  lambda: FIRE(fdec=1.5), lambda: FIRE(finc=0.9), lambda: FIRE2(abc="yes"),
                                  lambda: FIRE2(dtmin=float("nan")), lambda: LBFGS(memory=0),
                                  lambda: LBFGS(alpha=0), lambda: BFGS(maxstep=float("inf")),
                                  lambda: ExpCell(mask=[1, 0]), lambda: ExpCell(mask=[0] * 6),
                                  lambda: ExpCell(hydrostatic_strain=True, constant_volume=True),
                                  lambda: ExpCell(constant_volume=1),
                                  lambda: Optimizer.from_dict({"type": "SGD"})])
def test_invalid_relax_objects_are_rejected(make):
    with pytest.raises(ValueError):
        make()


def test_optimizer_object_is_not_modified_by_a_run():
    opt = LBFGS(memory=3)
    structures = [bulk("Ar", "fcc", a=5.4, cubic=True) for _ in range(2)]
    for s in structures:
        s.rattle(0.05, seed=1)
    a = relax(structures, LJModel(), optimizer=opt, fmax=1e-4)
    assert opt.head == 0
    b = relax(structures, LJModel(), optimizer=opt, fmax=1e-4)
    assert [r.steps for r in a] == [r.steps for r in b]
    assert np.array_equal(a[0].atoms.positions, b[0].atoms.positions)


def _strained():
    a = bulk("Ar", "fcc", a=5.5, cubic=True) * (1, 1, 2)
    a.rattle(0.03, seed=2)
    a.set_cell(a.cell @ (np.eye(3) + np.array([[0.03, 0.01, 0], [0.01, -0.02, 0], [0, 0, 0.04]])),
               scale_atoms=True)
    return a


def test_exp_cell_constraints():
    """hydrostatic_strain keeps the shape, constant_volume the volume, a mask the masked strain components."""
    a = _strained()
    c0 = a.cell.array
    r = relax(a, LJModel(), cell=ExpCell(hydrostatic_strain=True), fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)
    assert r.converged and abs(np.linalg.det(f) - 1) > 1e-3
    assert np.allclose(f, np.eye(3) * np.cbrt(np.linalg.det(f)), atol=1e-12)
    r = relax(a, LJModel(), cell=ExpCell(constant_volume=True), fmax=1e-4, steps=3000)
    assert r.converged and abs(r.atoms.get_volume() / a.get_volume() - 1) < 1e-12
    assert np.abs(r.atoms.cell.array - c0).max() > 1e-3
    r = relax(a, LJModel(), cell=ExpCell(mask=[1, 1, 0, 0, 0, 0]), fmax=1e-4, steps=3000)
    f = np.linalg.solve(c0, r.atoms.cell.array)  # F^T in row convention: the c axis and the shears stay
    assert r.converged and np.allclose(f[2], [0, 0, 1], atol=1e-12) and np.allclose(f[:, 2], [0, 0, 1], atol=1e-12)
    assert np.allclose(f[0, 1], f[1, 0], atol=1e-12) and abs(f[0, 1]) < 1e-12
    free = relax(a, LJModel(), fmax=1e-4, steps=3000)
    assert free.energy < r.energy - 1e-6  # the full relaxation goes lower
