"""The Martyna-Tobias-Klein barostats (#45): IsotropicMTK, MTK (full cell) and MaskedMTK.

Lennard-Jones argon (``relax_helpers.LJModel``) stands in for a MACE model. Checks: argument validation, repr and
to_dict round trips; the conserved quantity (Tuckerman et al. 2006; Shinohara 2026, eq. 17) with a deterministic
particle Nose-Hoover chain, its drift falling as dt^2; the masked cell keeping its inactive axes; no cell
rotation; batched runs (also of mixed sizes) equal to single runs; the mean pressure and temperature at their
targets under Langevin; ASE's IsotropicMTKNPT as a black-box oracle of the mean volume.
"""

import numpy as np
import pytest
import torch
from ase import units
from ase.build import bulk

from support.mtk_helpers import ChainNVTForTests, FastLJ, FastLJCalculator, NoThermostatForTests
from support.relax_helpers import LJModel
from turbomace.md import (MTK, NPT, Barostat, Bussi, IsotropicMTK, Langevin, MaskedMTK, ensemble_from_dict, md)
from turbomace.md.component import Stage
from turbomace.md.stepper import MDStepper

torch.set_default_dtype(torch.float64)


def argon(cells=(2, 2, 2), temperature=60.0, seed=0, a=5.3):
    at = bulk("Ar", "fcc", a=a, cubic=True) * cells
    rng = np.random.default_rng(seed)
    m = at.get_masses()[:, None]
    v = rng.normal(size=(len(at), 3)) * np.sqrt(units.kB * temperature / m)
    v -= (m * v).sum(0) / m.sum()
    at.set_velocities(v)
    return at


BAROSTATS = [IsotropicMTK(), IsotropicMTK(pressure=0.5, tau=300.0, chain_tau=50.0, chain_length=1, chain_steps=2),
             MTK(pressure=-0.1, tau=400.0), MaskedMTK(), MaskedMTK(mask=(True, False, True), pressure=0.2, tau=250.0,
                                                                   chain_length=4)]


@pytest.mark.parametrize("baro", BAROSTATS, ids=repr)
def test_round_trip_and_repr(baro):
    ens = NPT(Bussi(), baro)
    d = ens.to_dict()
    assert ensemble_from_dict(d) == ens
    assert eval(repr(baro)) == baro
    assert Barostat.from_dict(baro.to_dict()) == baro
    import json
    assert ensemble_from_dict(json.loads(json.dumps(d))).to_dict() == d  # checkpoints store JSON


@pytest.mark.parametrize("make", [lambda: IsotropicMTK(tau=0), lambda: IsotropicMTK(pressure=float("nan")),
                                  lambda: MTK(chain_tau=-1.0), lambda: MTK(chain_length=0),
                                  lambda: MTK(chain_steps=1.5), lambda: IsotropicMTK(chain_length=True),
                                  lambda: MaskedMTK(mask=(False, False, False)), lambda: MaskedMTK(mask=(1, 0, 1)),
                                  lambda: MaskedMTK(mask=(True, True)), lambda: MaskedMTK(mask=None),
                                  lambda: IsotropicMTK(tau="x")])
def test_invalid_arguments(make):
    with pytest.raises(ValueError):
        make()


def test_masked_rejects_an_oblique_active_axis_and_zero_temperature():
    at = bulk("Ar", "fcc", a=5.3)  # primitive cell: no axis orthogonal to the others
    with pytest.raises(ValueError, match="orthogonal"):
        md([at * (3, 3, 3)], LJModel(), ensemble=NPT(Bussi(), MaskedMTK()), steps=1)
    with pytest.raises(ValueError, match="positive temperature"):
        md([argon()], LJModel(), ensemble=NPT(Bussi(), IsotropicMTK()), temperature=0.0, steps=1)


def test_inner_barostat_acts_before_the_thermostat_at_post_step():
    st = MDStepper(NPT(Bussi(), MTK()))
    assert [type(c).__name__ for _, c in st.at[Stage.POST_STEP]] == ["MTK", "Bussi"]
    assert [type(c).__name__ for _, c in st.at[Stage.PRE_STEP]] == ["MTK"]


def _drift(baro, dt, steps, thermostat=None):
    ens = NPT(thermostat or ChainNVTForTests(tau=100.0), baro)
    r = md([argon(temperature=40.0)], FastLJ(), ensemble=ens, temperature=40.0, timestep=dt, steps=steps,
           log_interval=5)[0]
    c = r.log["conserved"]
    return np.abs(c - c[0]).max(), r


@pytest.mark.parametrize("baro", [IsotropicMTK(pressure=0.1, tau=400.0), MTK(pressure=0.1, tau=400.0),
                                  MaskedMTK(mask=(False, True, True), pressure=0.1, tau=400.0)], ids=repr)
def test_conserved_quantity_and_second_order(baro):
    """With a deterministic particle chain the extended energy is conserved; its error scales as dt^2."""
    err4, r = _drift(baro, 5.0, 160)
    err2, _ = _drift(baro, 2.5, 320)
    k = r.log["kinetic"]
    assert err4 < 0.02 * k.mean(), (err4, k.mean())
    v = r.log["volume"]
    assert v.max() - v.min() > 1e-3 * v.mean()  # the cell moved
    assert 2.5 < err4 / err2 < 6.0, (err4, err2)


def test_nph_conserves_the_mtk_energy():
    err, r = _drift(IsotropicMTK(pressure=0.0, tau=400.0), 5.0, 200, NoThermostatForTests())
    assert err < 0.01 * r.log["kinetic"].mean()


def test_masked_keeps_the_inactive_axes():
    at = argon(cells=(2, 2, 3))
    r = md([at], LJModel(), ensemble=NPT(Langevin(friction=0.02), MaskedMTK(mask=(False, False, True), pressure=0.3,
                                                                            tau=200.0)),
           temperature=60.0, timestep=5.0, steps=200, log_interval=50)[0]
    c0, c1 = at.cell.array, r.atoms.cell.array
    assert np.array_equal(c1[:2], c0[:2])  # exactly: the inactive rows never move
    assert abs(c1[2, 2] - c0[2, 2]) > 1e-3 and np.allclose(c1[2, :2], 0.0, atol=1e-14)


def test_full_cell_does_not_rotate():
    at = argon()
    r = md([at], LJModel(), ensemble=NPT(Bussi(tau=50.0), MTK(pressure=0.2, tau=200.0)), temperature=60.0,
           timestep=5.0, steps=200, log_interval=50)[0]
    c = r.atoms.cell.array
    g = np.linalg.solve(at.cell.array, c)
    assert np.allclose(g, g.T, atol=1e-10)  # the deformation from the input cell is a pure strain
    assert not np.allclose(c, at.cell.array, atol=1e-2)


def test_batched_equals_one_at_a_time():
    ats = [argon(seed=s) for s in range(3)]
    ens = NPT(ChainNVTForTests(), MTK(pressure=0.1, tau=300.0))
    together = md(ats, FastLJ(), ensemble=ens, timestep=5.0, steps=40)
    alone = [md([a], FastLJ(), ensemble=ens, timestep=5.0, steps=40)[0] for a in ats]
    for x, y in zip(together, alone):
        assert np.allclose(x.atoms.positions, y.atoms.positions, atol=1e-10)
        assert np.allclose(x.atoms.cell.array, y.atoms.cell.array, atol=1e-12)
        assert np.allclose(x.log["conserved"], y.log["conserved"], atol=1e-10)


def _sample(baro, steps=4000, burn=1000, seed=0, p=0.2):
    r = md([argon(temperature=40.0, seed=seed)], FastLJ(), ensemble=NPT(Langevin(friction=0.02), baro),
           temperature=40.0, timestep=5.0, steps=steps, log_interval=2, seed=seed)[0]
    k = burn // 2
    return r.log["pressure"][k:], r.log["volume"][k:], r.log["temperature"][k:]


@pytest.mark.parametrize("baro", [IsotropicMTK(pressure=0.2, tau=300.0), MTK(pressure=0.2, tau=300.0),
                                  MaskedMTK(pressure=0.2, tau=300.0)], ids=lambda b: type(b).__name__)
def test_mean_pressure_and_temperature_at_the_targets(baro):
    pr, _, t = _sample(baro)
    assert abs(pr.mean() - 0.2) < 0.02, pr.mean()
    assert abs(t.mean() - 40.0) < 3.0, t.mean()


def test_mean_volume_against_ase_isotropic_mtk():
    """ASE's IsotropicMTKNPT (black-box oracle) at the same state point gives the same mean volume."""
    from ase.md.langevin import Langevin as ASELangevin  # noqa: F401
    try:
        from ase.md.nose_hoover_chain import IsotropicMTKNPT
    except ImportError:
        pytest.skip("ASE without IsotropicMTKNPT")
    _, vol, _ = _sample(IsotropicMTK(pressure=0.2, tau=300.0), steps=6000, burn=1500)
    at = argon(temperature=40.0)
    at.calc = FastLJCalculator()
    dyn = IsotropicMTKNPT(at, 5.0 * units.fs, temperature_K=40.0, pressure_au=0.2 * units.GPa,
                          tdamp=100.0 * units.fs, pdamp=300.0 * units.fs)
    vs = []
    dyn.attach(lambda: vs.append(at.get_volume()), interval=2)
    dyn.run(6000)
    ref = np.mean(vs[750:])
    assert abs(vol.mean() / ref - 1.0) < 0.01, (vol.mean(), ref)


@pytest.mark.parametrize("baro", [IsotropicMTK(pressure=0.1, tau=300.0), MaskedMTK(pressure=0.1, tau=300.0)],
                         ids=lambda b: type(b).__name__)
def test_batched_mixed_sizes_equal_single(baro):
    ats = [argon(seed=1), argon(cells=(2, 2, 3), seed=2), argon(cells=(3, 2, 2), seed=3)]
    ens = NPT(ChainNVTForTests(), baro)
    together = md(ats, FastLJ(), ensemble=ens, timestep=5.0, steps=30)
    alone = [md([a], FastLJ(), ensemble=ens, timestep=5.0, steps=30)[0] for a in ats]
    for x, y in zip(together, alone):
        assert np.allclose(x.atoms.positions, y.atoms.positions, atol=1e-10)
        assert np.allclose(x.atoms.cell.array, y.atoms.cell.array, atol=1e-12)
