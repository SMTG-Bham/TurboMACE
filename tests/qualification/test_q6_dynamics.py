"""Item 6: dynamics (slow). NVE drift, NPT neighbour-list reuse, and a mace-torch comparison."""

import numpy as np
import pytest
from ase import units
from ase.build import bulk
from ase.md.langevin import Langevin
from ase.md.npt import NPT  # noqa: F401
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.md.verlet import VelocityVerlet

from turbomace import load
from turbomace.ase import TurboMACECalculator

pytestmark = pytest.mark.slow


def _system(seed=0, n=2):
    at = bulk("C", "diamond", a=3.57, cubic=True) * (n, n, n)
    at.set_atomic_numbers(np.random.default_rng(seed).choice([6, 8], size=len(at)))
    at.rattle(0.05, seed=seed)
    MaxwellBoltzmannDistribution(at, temperature_K=300, rng=np.random.default_rng(seed))
    return at


def _nve_drift(model, steps=300, dt_fs=0.25):
    at = _system()
    at.calc = TurboMACECalculator(model)
    dyn = VelocityVerlet(at, timestep=dt_fs * units.fs)
    e = []
    for _ in range(steps):
        dyn.run(1)
        e.append(at.get_potential_energy() + at.get_kinetic_energy())
    e = np.array(e)
    return np.polyfit(np.arange(steps) * dt_fs, e, 1)[0] / len(at), e.std() / len(at)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("mode", ["exact", "spline"])
def test_nve_energy_drift(mode, precision, program, qual):
    model = load(program, radial=mode, spline_tol=1e-7, precision=precision)
    slope, std = _nve_drift(model)
    qual.note("6 nve", f"{mode} {precision} drift", abs(slope), "eV/atom/fs")
    qual.note("6 nve", f"{mode} {precision} fluctuation", std, "eV/atom")
    qual.check("6 nve", f"{mode} {precision} |drift| per atom per fs", abs(slope), 5e-5, "eV/atom/fs")


def test_npt_reuse_matches_fresh_lists(program, qual):
    model = load(program, radial="spline", spline_tol=1e-7)
    results, builds = {}, {}
    for skin in (0.5, 0.0):
        at = _system(seed=2)
        at.calc = TurboMACECalculator(model, skin=skin)
        calc = at.calc
        dyn = NPTBerendsen(at, timestep=0.5 * units.fs, temperature_K=300, taut=100 * units.fs,
                           pressure_au=1.0 * units.bar, taup=500 * units.fs, compressibility_au=4.57e-5 / units.bar)
        pressure = []
        for _ in range(150):
            dyn.run(1)
            pressure.append(-np.trace(at.get_stress(voigt=False)) / 3)
        builds[skin] = calc.neighbors.n_builds
        results[skin] = (at.positions.copy(), at.cell.array.copy(), np.array(pressure))
    qual.note("6 npt", "list builds with skin=0.5 (150 steps)", builds[0.5])
    qual.note("6 npt", "list builds with skin=0", builds[0.0])
    assert builds[0.5] < builds[0.0] / 2, builds  # the comparison is only meaningful if the list was reused
    qual.check("6 npt", "positions skin=0.5 vs 0", np.abs(results[0.5][0] - results[0.0][0]).max(), 1e-7, "A")
    qual.check("6 npt", "cell skin=0.5 vs 0", np.abs(results[0.5][1] - results[0.0][1]).max(), 1e-7, "A")
    qual.check("6 npt", "pressure series skin=0.5 vs 0", np.abs(results[0.5][2] - results[0.0][2]).max(), 1e-8, "eV/A^3")


def test_langevin_against_mace_torch(program, qual):
    """Same seed and thermostat through mace-torch and TurboMACE: short-time trajectory and means."""
    from mace.calculators import MACECalculator
    from helpers import make_model

    torch_model = make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)
    tm = load(program, radial="exact")
    series = {}
    for name in ("mace", "turbo"):
        at = _system(seed=4)
        at.calc = MACECalculator(models=[torch_model], device="cpu", default_dtype="float64") if name == "mace" \
            else TurboMACECalculator(tm)
        dyn = Langevin(at, timestep=0.5 * units.fs, temperature_K=300, friction=0.02 / units.fs,
                       rng=np.random.default_rng(5))
        temps, epot, early = [], [], None
        for step in range(400):
            dyn.run(1)
            temps.append(at.get_temperature())
            epot.append(at.get_potential_energy() / len(at))
            if step == 49:
                early = at.positions.copy()
        series[name] = (np.array(temps), np.array(epot), early)
    qual.check("6 langevin", "positions after 50 steps", np.abs(series["mace"][2] - series["turbo"][2]).max(), 1e-8, "A")
    for i, label in ((0, "temperature"), (1, "potential energy")):
        a, b = series["mace"][i], series["turbo"][i]
        sem = max(a.std(), b.std()) / np.sqrt(len(a) / 10)  # crude: correlation time of ~10 steps
        qual.note("6 langevin", f"{label} mean difference / sem", abs(a.mean() - b.mean()) / max(sem, 1e-12))
        qual.check("6 langevin", f"{label} mean difference in sems", abs(a.mean() - b.mean()) / max(sem, 1e-12), 5.0)
