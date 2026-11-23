"""Centroid-virial pressure and stress estimators (#524).

The estimator: the volume derivative of the path-integral partition function (bead positions scaled with the cell)
gives the primitive pressure tensor ``(1/V) [N P kB T delta - (2/P) S + (1/P) sum_s W_s]``, ``S`` the spring
tensor and ``W_s = -dE_s/de`` the bead virial. Equipartition over the internal modes (whose spring energy is
quadratic in them, for Trotter and Eco springs alike) replaces ``(2/P) S`` by ``N (P - 1) kB T delta +
(1/P) sum_s (q_s - qbar) (x) F_s`` on average, leaving ``(1/V) [2 K_cv + (1/P) sum_s W_s]``.

The check is a periodic Einstein crystal whose spring constant depends on the volume, ``k(V) = k0 (V0/V)^gamma``:
its finite-P free energy is ``F = 3N (kB T/2) sum_k ln(k(V)/m + omega_k^2) + const``, so the exact pressure
``-dF/dV`` is ``gamma U / V`` with ``U = 3N (k/2) <x^2>`` the exact potential energy.
"""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from support.pimd_helpers import Crash, HarmonicTrap, VolumeEinstein, crash_after
from turbomace import units
from turbomace.pimd import LOG_DTYPE, PILE, DistanceCV, mean_and_error, pimd, read_log
from turbomace.pimd.driver import LOG_STRESS_DTYPE
from turbomace.pimd.eco import eco_fit, reduced_cutoff
from turbomace.pimd.forces import Contraction
from turbomace.pimd.normal_modes import frequencies

torch.set_default_dtype(torch.float64)

MH, K0, GAMMA = 1.008, 1.0, 1.5
STRESS = ("stress_cv_xx", "stress_cv_yy", "stress_cv_zz", "stress_cv_yz", "stress_cv_xz", "stress_cv_xy")


def crystal(n=2, a=2.5):
    """``n^3`` hydrogens on a simple cubic lattice of spacing ``a`` (sites at the cell's quarter points, away from
    its faces), fully periodic."""
    g = (np.arange(n) + 0.25) * a
    sites = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    return Atoms("H" * len(sites), positions=sites, cell=np.eye(3) * n * a, pbc=True)


def model_of(atoms, k0=K0, gamma=GAMMA):
    return VolumeEinstein(k0, gamma, atoms.positions, atoms.cell.array)


def exact_pressure(atoms, model, P, T, ratios=None):
    """``-dF/dV`` (GPa) of the finite-P Einstein crystal, by a central difference of the exact free energy, and the
    closed form ``gamma U / V``; ``ratios`` the free ring-polymer frequencies over ``omega_P`` (Trotter by
    default)."""
    beta = 1.0 / (units.kB * T)
    wk2 = ((frequencies(P) if ratios is None else ratios) * P / (beta * units.hbar)) ** 2
    V = atoms.get_volume()
    N = len(atoms)

    def free(v):
        k = model.k_v * (V / v) ** model.gamma
        return 3 * N * 0.5 * units.kB * T * np.sum(np.log(k / MH + wk2))

    h = 1e-4 * V
    fd = -(free(V + h) - free(V - h)) / (2 * h)
    u = 3 * N * 0.5 * model.k_v * np.sum(1.0 / (beta * MH * (model.k_v / MH + wk2)))
    return fd / units.GPa, model.gamma * u / V / units.GPa


def walker_mean(series, skip):
    stats = [mean_and_error(s, skip=skip) for s in series]
    return np.mean([s[0] for s in stats]), np.sqrt(np.sum([s[1] ** 2 for s in stats])) / len(stats)


@pytest.mark.parametrize("springs", ["trotter", "eco"])
def test_einstein_crystal_pressure_is_exact(springs):
    """The mean centroid-virial pressure of the Einstein crystal (P = 8, 300 K) matches ``-dF/dV`` of the exact
    finite-P free energy within errors, with Trotter and with Eco springs; it is well above the classical value
    (the same estimator at P = 1), the stress is isotropic and its off-diagonal components vanish."""
    P, T, W = 8, 300.0, 6
    atoms = crystal()
    model = model_of(atoms)
    kw = {} if springs == "trotter" else dict(path_integral="eco", omega_max=4000.0)
    ratios = None if springs == "trotter" else eco_fit(P, reduced_cutoff(4000.0, T)).ratios
    fd, closed = exact_pressure(atoms, model, P, T, ratios)
    assert fd == pytest.approx(closed, rel=1e-6)
    res = pimd([atoms.copy() for _ in range(W)], model, beads=P, temperature=T, timestep=0.5, steps=6000, seed=3,
               thermostat=PILE(tau=20.0), init="free", log_interval=5, log_stress=True, **kw)
    skip = 1000 // 5
    mean, err = walker_mean([r.log["pressure_cv"] for r in res], skip)
    assert abs(mean - fd) < 4 * err and err < 0.01 * fd, (mean, fd, err)
    classical, _ = exact_pressure(atoms, model, 1, T)
    assert mean > 1.3 * classical
    for name in STRESS[:3]:
        m, e = walker_mean([-r.log[name] for r in res], skip)
        assert abs(m - fd) < 4 * e
    for name in STRESS[3:]:
        m, e = walker_mean([r.log[name] for r in res], skip)
        assert abs(m) < 4 * e
    for r in res:
        trace = (r.log["stress_cv_xx"] + r.log["stress_cv_yy"] + r.log["stress_cv_zz"]) / 3
        np.testing.assert_allclose(-trace, r.log["pressure_cv"], rtol=1e-12, atol=1e-12)


def test_one_bead_is_the_classical_virial_pressure():
    """At P = 1 the estimator is ``(N kB T delta + W) / V``: at the first step (beads at the input positions) the
    stress is the engine's (ASE's sign: ``-trace/3`` is the pressure) less ``N kB T / V``."""
    pytest.importorskip("mace")
    from turbomace import load
    from turbomace._testing import bulk_structures, make_model
    from turbomace.export.mace_export import export_model

    model = load(export_model(make_model(seed=3, zs=(1, 6, 8), r_max=4.5, num_interactions=2)))
    atoms = bulk_structures(16, 1, (1, 6, 8), seed=2)[0]
    T = 300.0
    r = pimd(atoms.copy(), model, beads=1, temperature=T, steps=2, log_interval=1, log_stress=True)
    s = np.asarray(model.compute(atoms)["stress"], dtype=np.float64).reshape(-1)
    full = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]]) if s.size == 6 else s.reshape(3, 3)
    expect = full - len(atoms) * units.kB * T / atoms.get_volume() * np.eye(3)
    voigt = [expect[0, 0], expect[1, 1], expect[2, 2], expect[1, 2], expect[0, 2], expect[0, 1]]
    got = [r.log[name][0] for name in STRESS]
    np.testing.assert_allclose(got, np.array(voigt) / units.GPa, rtol=1e-9, atol=1e-9)
    assert r.log["pressure_cv"][0] == pytest.approx(-np.trace(expect) / 3 / units.GPa, rel=1e-9)


def test_contraction_identity_and_isolated_walkers():
    """A contraction to all P beads gives the full model's stress to rounding; fewer beads run; isolated walkers
    log NaN beside periodic ones; without ``log_stress`` the log has no stress fields."""
    atoms = crystal()
    weak, strong = model_of(atoms, k0=1.0), model_of(atoms, k0=1.5)
    kw = dict(beads=4, temperature=300.0, timestep=0.5, steps=40, seed=2, init="free", thermostat=PILE(tau=20.0),
              log_interval=5, log_stress=True)
    ref = pimd(atoms.copy(), strong, **kw)
    same = pimd(atoms.copy(), weak, contraction=Contraction(strong, beads=4), **kw)
    for name in ("pressure_cv",) + STRESS:
        np.testing.assert_allclose(same.log[name], ref.log[name], rtol=1e-9, atol=1e-9)
    fewer = pimd(atoms.copy(), weak, contraction=Contraction(strong, beads=2), **kw)
    assert np.isfinite(fewer.log["pressure_cv"]).all()
    mol = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    mixed = pimd([mol, atoms.copy()], HarmonicTrap(1.0), beads=2, temperature=300.0, steps=4, log_interval=2,
                 log_stress=True)
    assert np.isnan(mixed[0].log["pressure_cv"]).all() and np.isfinite(mixed[1].log["pressure_cv"]).all()
    off = pimd(atoms.copy(), strong, beads=2, steps=4, log_interval=2)
    assert off.log.dtype == LOG_DTYPE and ref.log.dtype == LOG_STRESS_DTYPE


def test_restarts_and_refusals(tmp_path):
    """A crashed run with stresses restarts bit for bit; a restart that switches them off is refused; fixed atoms,
    frozen and constrained centroids are refused, and ``log_stress`` must be a boolean."""
    atoms = crystal()
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=5, init="free", thermostat=PILE(tau=20.0),
              log_interval=5, log_stress=True)
    ref = pimd(atoms.copy(), model_of(atoms), steps=40, **kw)
    d = tmp_path / "run"
    with pytest.raises(Crash):
        pimd(atoms.copy(), crash_after(model_of(atoms), 30), steps=40, checkpoint_dir=d, checkpoint_interval=10,
             **kw)
    again = pimd(atoms.copy(), model_of(atoms), steps=40, checkpoint_dir=d, **kw)
    for name in ("pressure_cv",) + STRESS:
        np.testing.assert_array_equal(again.log[name], ref.log[name])
    assert read_log(d, 0).dtype == LOG_STRESS_DTYPE
    with pytest.raises(ValueError, match="log_stress"):
        pimd(atoms.copy(), model_of(atoms), steps=50, checkpoint_dir=d, **dict(kw, log_stress=False))
    fixed = atoms.copy()
    fixed.set_constraint(FixAtoms([0]))
    short = dict(beads=2, steps=1, log_stress=True)
    with pytest.raises(ValueError, match="log_stress"):
        pimd(fixed, model_of(atoms), **short)
    with pytest.raises(ValueError, match="log_stress"):
        pimd(atoms.copy(), model_of(atoms), freeze_centroid=[np.eye(8, 3, dtype=bool)], **short)
    with pytest.raises(ValueError, match="log_stress"):
        pimd(atoms.copy(), model_of(atoms), constrain_centroid=(DistanceCV([(0, 1)]), 2.5), **short)
    with pytest.raises(TypeError, match="log_stress"):
        pimd(atoms.copy(), model_of(atoms), beads=2, steps=1, log_stress="yes")


def test_checkpoints_written_before_the_new_fields_restart(tmp_path):
    """A checkpoint whose configuration predates ``kinetic_cv_tensors``, fixed atoms and ``log_stress`` (#525, #527,
    #524) reads them as off and restarts, continuing the uninterrupted run bit for bit."""
    import json

    from turbomace.pimd.checkpoint import latest
    from turbomace.pimd.config import PIMDConfig

    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    kw = dict(beads=4, temperature=300.0, timestep=0.5, seed=2, init="free", thermostat=PILE(tau=20.0),
              log_interval=5)
    ref = pimd(atoms.copy(), HarmonicTrap(1.0), steps=40, **kw)
    d = tmp_path / "run"
    pimd(atoms.copy(), HarmonicTrap(1.0), steps=20, checkpoint_dir=d, **kw)
    meta_path = latest(d) / "meta.json"
    meta = json.loads(meta_path.read_text())
    for key in ("kinetic_cv_tensors", "fixed", "log_stress"):
        meta["config"].pop(key)
    meta_path.write_text(json.dumps(meta))
    old = PIMDConfig.from_dict(meta["config"])
    assert (old.kinetic_cv_tensors, old.fixed, old.log_stress) == (False, None, False)
    again = pimd(atoms.copy(), HarmonicTrap(1.0), steps=40, checkpoint_dir=d, **kw)
    np.testing.assert_array_equal(again.beads, ref.beads)
