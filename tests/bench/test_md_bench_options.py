"""Unit and ensemble translation shared by benchmark protocols."""

import sys
from types import SimpleNamespace

import pytest

from bench.md_common import ase_dynamics, torchsim_md_options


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
