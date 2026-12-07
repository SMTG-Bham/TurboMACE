"""Unit and ensemble translation shared by benchmark protocols."""

import sys
from types import SimpleNamespace

import pytest

from bench.md_common import ase_dynamics, torchsim_md_options


@pytest.mark.parametrize("fix_com", [True, False])
def test_ensemble_diagnostic_uses_each_cases_kinetic_dof(fix_com):
    import numpy as np
    from ase import Atoms, units
    from ase.calculators.singlepoint import SinglePointCalculator
    from scipy.special import gammaincinv
    from bench.diagnose_md_thermostat import analyse

    atoms = Atoms("H2")
    atoms.set_momenta(np.zeros((2, 3)))
    atoms.calc = SinglePointCalculator(atoms, forces=np.zeros((2, 3)))
    dof = 3 if fix_com else 6
    temperature = 300.
    quantiles = (np.arange(20) + .5) / 20
    k = units.kB * temperature * gammaincinv(dof / 2, quantiles)
    log = np.rec.fromarrays([5*np.arange(20, 40), k, np.ones_like(k), 2*k/(dof*units.kB)],
                            names="step,kinetic,energy,temperature")
    run = SimpleNamespace(atoms=atoms, failed=False, log=log)
    report = analyse("analytic fixture", [atoms], [run], 195, temperature, fix_com, wall=4.)
    assert report["kinetic_decile_counts"] == [2]*10
    assert report["kinetic_decile_relative"] == [1.]*10
    n_eff = report["effective_samples"]["kinetic"]
    assert report["kinetic_decile_expected_scatter"] == pytest.approx(np.sqrt(0.9 / (0.1 * n_eff)))
    assert report["pooled_temperature_K"] == pytest.approx(log.temperature.mean())
    assert report["effective_samples_per_s"]["potential"] == 5.
    assert 0 < report["effective_samples_per_s"]["kinetic"] < 5.


@pytest.mark.parametrize("steps,retained,regular,rate", [(2, 1, 0, None), (11, 2, 1, None),
                                                          (17, 3, 2, 1.), (1000, 101, 101, 50.5)])
def test_thermostat_ess_uses_regular_second_half_frames(steps, retained, regular, rate):
    import numpy as np
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from bench.diagnose_md_thermostat import analyse

    atoms = Atoms("H2")
    atoms.calc = SinglePointCalculator(atoms, forces=np.zeros((2, 3)))
    grid = np.unique(np.r_[np.arange(0, steps + 1, 5), steps])
    values = np.ones(len(grid))
    log = np.rec.fromarrays([grid, values, values, values], names="step,kinetic,energy,temperature")
    result = SimpleNamespace(atoms=atoms, failed=False, log=log)
    row = analyse("logging cadence", [atoms], [result], steps, 300., False, wall=2.)
    assert row["frames"] == retained and row["regular_frames"] == regular
    assert row["effective_samples_per_s"] == dict(kinetic=rate, potential=rate)
    assert row["effective_samples"]["kinetic"] == (None if rate is None else regular)
    assert (row["kinetic_decile_expected_scatter"] is None) == (rate is None)


def test_thermostat_long_settings_replace_the_short_ones(tmp_path):
    import json
    from bench.diagnose_md_thermostat import main

    out = tmp_path / "long.json"
    main(["--long", "--device", "cpu", "--count", "3", "--max-steps", "10", "--case", "dt1 20ps",
          "--output", str(out)])
    runs = json.loads(out.read_text())["runs"]
    assert [r["setting"] for r in runs] == ["bussi tau100 dt1 20ps (capped at 10 steps)",
                                            "langevin g0.01 dt1 20ps (capped at 10 steps)",
                                            "bussi 2x2x2 tau100 dt1 20ps (capped at 10 steps)",
                                            "langevin 2x2x2 g0.01 dt1 20ps (capped at 10 steps)"]
    for r in runs:
        assert sum(r["kinetic_decile_counts"]) == r["frames"]
        assert len(r["kinetic_decile_relative"]) == 10


@pytest.mark.parametrize("name,integrator,extra", [
    ("nve", "verlet", {}),
    ("nvt_langevin", "langevin", {"gamma": 10.0}),
    ("nvt_bussi", "vrescale", {"tau": 0.1}),
])
def test_torchsim_unit_translation(monkeypatch, name, integrator, extra):
    enums = SimpleNamespace(nve="verlet", nvt_langevin="langevin", nvt_vrescale="vrescale")
    monkeypatch.setitem(sys.modules, "torch_sim", SimpleNamespace(Integrator=enums))
    assert torchsim_md_options(name, 0.5, 0.01, 100.0) == {
        "integrator": integrator, "timestep": 0.0005, **extra}


@pytest.mark.parametrize("name,constructor", [("nve", "VelocityVerlet"), ("nvt_langevin", "Langevin"),
                                               ("nvt_bussi", "Bussi")])
def test_ase_unit_translation_retains_caller_rng(monkeypatch, name, constructor):
    from ase import units
    import ase.md.bussi
    import ase.md.langevin
    import ase.md.verlet

    def capture(atoms, **kwargs):
        return atoms, kwargs

    for module, cls in ((ase.md.bussi, "Bussi"), (ase.md.langevin, "Langevin"), (ase.md.verlet, "VelocityVerlet")):
        monkeypatch.setattr(module, cls, capture if cls == constructor else lambda *a, **kw: pytest.fail("wrong integrator"))
    atoms, rng = object(), object()
    actual_atoms, kwargs = ase_dynamics(atoms, name, timestep=0.5, temperature=300.0, friction=0.01, tau=100.0, rng=rng)
    expected = {"timestep": 0.5 * units.fs}
    if name != "nve":
        expected.update(temperature_K=300.0, rng=rng)
        expected.update({"friction": 0.01 / units.fs} if name == "nvt_langevin" else {"taut": 100.0 * units.fs})
    assert actual_atoms is atoms and kwargs == expected
