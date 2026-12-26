"""Kinetic energy handed to a bath and the timestep bias of a stationary run."""

import math

import numpy as np
import pytest
import torch

from support.md_helpers import HarmonicModel, IdealGasModel, argon
from turbomace.md import Andersen, Bussi, GJF, Langevin, MD, NVT, VECLangevin, ensemble_from_dict

torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize("bath,rate", [(Langevin, 0.2), (Andersen, 0.5), (Bussi, 2.), (GJF, 0.2),
                                       (VECLangevin, 0.2)])
@pytest.mark.parametrize("noise,fix_com", [("torch", True), ("hash", False)])
def test_free_particles_exchange_only_heat(bath, rate, noise, fix_com, monkeypatch):
    """The sum of bath and particle energies stays constant even at sparse log steps."""
    with pytest.raises(ValueError, match="track_heat"):
        bath(rate, track_heat=1)
    plain = NVT(bath(rate))
    heat = NVT(bath(rate, track_heat=True))
    assert "track_heat" not in plain.thermostat.to_dict()
    assert ensemble_from_dict(heat.to_dict()) == heat
    assert heat != plain
    group = [argon(seed=3), argon(cells=(1, 2, 1), seed=7)]

    def run(ensemble, sync):
        monkeypatch.setenv("TM_MD_SYNC", str(sync))
        return MD(IdealGasModel(), ensemble=ensemble, fix_com=fix_com, noise=noise, seed=17,
                  timestep=2., log_interval=3).run(group, temperature=[90., 140.], steps=13)

    for ref, r, repeated in zip(run(plain, 1), run(heat, 1), run(heat, 8)):
        assert not r.failed and r.steps == 13
        assert np.ptp(r.log["kinetic"]) > 1e-4
        np.testing.assert_allclose(r.log["conserved"], r.log["kinetic"][0], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(r.log["kinetic"], ref.log["kinetic"])
        np.testing.assert_array_equal(r.atoms.positions, ref.atoms.positions)
        assert r.log.tobytes() == repeated.log.tobytes()


def test_gjf_logs_the_equivalent_baoab_heat():
    dt, gamma = 2., 0.08
    a = (1 - 0.5 * gamma * dt) / (1 + 0.5 * gamma * dt)
    atoms = argon(seed=4)
    trap = HarmonicModel([atoms], 10.)

    def run(bath):
        return MD(trap, ensemble=NVT(bath), timestep=dt, noise="hash", log_interval=1,
                  seed=4).run(atoms, temperature=70., steps=32).log

    gjf = run(GJF(gamma, track_heat=True))
    baoab = run(Langevin(-math.log(a) / dt, track_heat=True))
    np.testing.assert_allclose(gjf["conserved"], baoab["conserved"], rtol=0, atol=1e-13)
    assert np.ptp(gjf["conserved"]) < 0.05 * np.ptp(gjf["kinetic"])


def test_one_run_recovers_harmonic_kinetic_shift():
    """BAOAB at Omega dt = 0.5 samples K 6.25% low, U exactly."""
    from ase import units
    from turbomace.md import timestep_error

    dt, temp, gamma = 2., 300., 0.12
    group = [argon(cells=(1, 1, 1), temperature=temp, seed=s, a=6.) for s in range(6)]
    k = group[0].get_masses()[0] * (0.5 / (dt * units.fs)) ** 2
    bath = Langevin(gamma, track_heat=True)
    results = MD(HarmonicModel(group, k), ensemble=NVT(bath), timestep=dt, log_interval=1,
                 fix_com=False, seed=41).run(group, temperature=temp, steps=1600)
    reports = [timestep_error(r.log[150:], timestep=dt, friction=gamma) for r in results]
    target = 1.5 * len(group[0]) * units.kB * temp
    assert np.mean([r["kinetic"].shift for r in reports]) / target == pytest.approx(-0.0625, abs=.012)
    assert abs(np.mean([r["energy"].shift for r in reports])) / target < .015
    for r in reports:
        assert r["kinetic"].window == 18.
        assert 0 < r["kinetic"].shift_error < r["kinetic"].error


def test_timestep_error_checks_the_run_and_blocks():
    from turbomace.md import LOG_DTYPE, timestep_error

    log = np.zeros(120, dtype=LOG_DTYPE)
    log["step"] = np.arange(120)
    log["target_temperature"] = 100.
    with pytest.raises(ValueError, match="track_heat"):
        timestep_error(log, timestep=1., window=2.)
    log["conserved"] = np.arange(120)
    for kwargs, match in [({}, "friction"), ({"window": -1}, "window"), ({"friction": 0}, "friction"),
                          ({"window": 2., "blocks": 1}, "blocks"), ({"window": 30.}, "blocks"),
                          ({"window": 2., "observables": {"wrong": [2., 4.]}}, "wrong")]:
        with pytest.raises(ValueError, match=match):
            timestep_error(log, timestep=1., **kwargs)
    for name, match in [("step", "equally"), ("volume", "volume"), ("target_temperature", "constant")]:
        changed = log.copy()
        changed[name][6] += 1
        with pytest.raises(ValueError, match=match):
            timestep_error(changed, timestep=1., window=2.)
