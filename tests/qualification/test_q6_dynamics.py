"""Item 6: dynamics (slow). NVE drift, NPT neighbour-list reuse, and a mace-torch comparison."""

import os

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
    steps = int(os.environ.get("TM_QUAL_NPT_STEPS", "150"))
    assert steps >= 150, "TM_QUAL_NPT_STEPS must be at least 150"
    model = load(program, radial="spline", spline_tol=1e-7)
    results, builds = {}, {}
    for skin in (0.5, 0.0):
        at = _system(seed=2)
        at.calc = TurboMACECalculator(model, skin=skin)
        calc = at.calc
        dyn = NPTBerendsen(at, timestep=0.5 * units.fs, temperature_K=300, taut=100 * units.fs,
                           pressure_au=1.0 * units.bar, taup=500 * units.fs, compressibility_au=4.57e-5 / units.bar)
        pressure = []
        for _ in range(steps):
            dyn.run(1)
            pressure.append(-np.trace(at.get_stress(voigt=False)) / 3)
        builds[skin] = calc.neighbors.n_builds
        results[skin] = (at.positions.copy(), at.cell.array.copy(), np.array(pressure))
    qual.note("6 npt", "trajectory length", steps, "steps")
    qual.note("6 npt", "list builds with skin=0.5", builds[0.5])
    qual.note("6 npt", "list builds with skin=0", builds[0.0])
    assert builds[0.5] < builds[0.0] / 2, builds  # the comparison is only meaningful if the list was reused
    qual.check("6 npt", "positions skin=0.5 vs 0", np.abs(results[0.5][0] - results[0.0][0]).max(), 1e-7, "A")
    qual.check("6 npt", "cell skin=0.5 vs 0", np.abs(results[0.5][1] - results[0.0][1]).max(), 1e-7, "A")
    qual.check("6 npt", "pressure series skin=0.5 vs 0", np.abs(results[0.5][2] - results[0.0][2]).max(), 1e-8, "eV/A^3")
    qual.check("6 npt", "mean pressure skin=0.5 vs 0",
               abs(results[0.5][2].mean() - results[0.0][2].mean()), 1e-9, "eV/A^3")


def test_langevin_against_mace_torch(program, qual):
    """Same seed and thermostat through mace-torch and TurboMACE: short-time trajectory and means."""
    from mace.calculators import MACECalculator
    from support.helpers import make_model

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


def test_langevin_independent_ensembles(program, qual):
    """Compare backends using independent replicas as the statistical units.

    Paired replicas use the same initial state and thermostat noise in both
    backends. Samples within a trajectory are correlated, so uncertainty comes
    from the variation between independent replica summaries, not the number of
    timesteps. This qualifies backend agreement, not canonical sampling itself.
    """
    from mace.calculators import MACECalculator
    from support.helpers import make_model

    replicas = int(os.environ.get("TM_QUAL_ENSEMBLE_REPLICAS", "4"))
    steps = int(os.environ.get("TM_QUAL_ENSEMBLE_STEPS", "200"))
    assert replicas >= 4 and steps >= 200
    burnin = steps // 4
    torch_model = make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)
    tm = load(program, radial="spline", spline_tol=1e-10)
    summaries = {name: [] for name in ("mace", "turbo")}
    for seed in range(replicas):
        for name in summaries:
            at = _system(seed=100 + seed, n=1)
            at.calc = (MACECalculator(models=[torch_model], device="cpu", default_dtype="float64")
                       if name == "mace" else TurboMACECalculator(tm))
            dyn = Langevin(at, timestep=0.5 * units.fs, temperature_K=300,
                           friction=0.02 / units.fs, rng=np.random.default_rng(1000 + seed))
            samples = []
            for step in range(steps):
                dyn.run(1)
                if step >= burnin:
                    samples.append((at.get_temperature(), at.get_potential_energy() / len(at)))
            samples = np.asarray(samples)
            assert np.isfinite(samples).all(), (name, seed)
            summaries[name].append(np.concatenate([
                samples.mean(axis=0), np.quantile(samples, 0.1, axis=0),
                np.quantile(samples, 0.9, axis=0),
            ]))

    delta = np.asarray(summaries["turbo"]) - np.asarray(summaries["mace"])
    # Absolute floors handle paired trajectories that differ only by roundoff.
    # For longer chaotic trajectories, the between-replica uncertainty dominates.
    floors = np.tile([1e-3, 1e-7], 3)
    sem = delta.std(axis=0, ddof=1) / np.sqrt(replicas)
    qual.note("6 ensembles", "independent paired replicas", replicas)
    qual.note("6 ensembles", "steps per trajectory", steps)
    qual.note("6 ensembles", "discarded steps per trajectory", burnin)
    labels = [f"{stat} {observable}" for stat in ("mean", "10th percentile", "90th percentile")
              for observable in ("temperature", "potential energy")]
    for i, label in enumerate(labels):
        unit = "K" if i % 2 == 0 else "eV/atom"
        qual.note("6 ensembles", label + " paired SEM", sem[i], unit)
        qual.check("6 ensembles", label + " backend difference",
                   abs(delta[:, i].mean()), 5 * sem[i] + floors[i], unit)


@pytest.mark.parametrize("barostat", ["isotropic", "anisotropic"])
def test_md_npt_reuse_matches_fresh_lists(program, qual, barostat):
    """E20 for turbomace.md's own NpT (stochastic cell rescaling, #41): the neighbour lists are reused under the
    changing cell by the strain-aware skin rule; with the same counter-based noise, a run that rebuilds every step
    (skin 0) follows the same trajectory and pressure series."""
    import torch

    from turbomace.md import NPT, Bussi, CRescale, md

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    steps = int(os.environ.get("TM_QUAL_NPT_STEPS", "150"))
    ensemble = NPT(Bussi(), CRescale(pressure=1.0, compressibility=0.02, tau=100.0,
                                     anisotropic=barostat == "anisotropic"))
    model = load(program, device="cuda", radial="spline", spline_tol=1e-7)
    results, rebuilds = {}, {}
    for skin in (0.5, 0.0):
        r, stats = md(_system(seed=2), model, ensemble=ensemble, temperature=300.0, timestep=0.5, steps=steps, seed=4,
                      noise="hash", skin=skin, log_interval=1, return_stats=True)
        assert not r.failed
        rebuilds[skin] = stats.rebuilds
        results[skin] = (r.atoms.positions.copy(), r.atoms.cell.array.copy(), r.log["pressure"].copy())
    tag = f"md {barostat}"
    qual.note("6 npt", f"{tag} list builds with skin=0.5", rebuilds[0.5])
    qual.note("6 npt", f"{tag} list builds with skin=0", rebuilds[0.0])
    assert rebuilds[0.5] < rebuilds[0.0] / 2, rebuilds
    gpa = units.GPa  # log pressures are GPa
    qual.check("6 npt", f"{tag} positions skin=0.5 vs 0", np.abs(results[0.5][0] - results[0.0][0]).max(), 1e-7, "A")
    qual.check("6 npt", f"{tag} cell skin=0.5 vs 0", np.abs(results[0.5][1] - results[0.0][1]).max(), 1e-7, "A")
    qual.check("6 npt", f"{tag} pressure series skin=0.5 vs 0",
               np.abs(results[0.5][2] - results[0.0][2]).max() * gpa, 1e-8, "eV/A^3")
    qual.check("6 npt", f"{tag} mean pressure skin=0.5 vs 0",
               abs(results[0.5][2].mean() - results[0.0][2].mean()) * gpa, 1e-9, "eV/A^3")
