"""Economised (Eco) path integrals: the frequency fit and Eco sampling.

The fit (:mod:`turbomace.pimd.eco`) is checked for the paper's trend (Zeng and Manolopoulos, J. Chem. Phys. 165,
134104 (2026), Fig. 1), the structure of the frequencies and its stopping rule. Sampling uses the harmonic trap,
whose finite-P answers are exact for any free ring-polymer frequencies ``omega_k``: with ``omega^2 = k/m`` each
Cartesian component of a bead has ``<q^2> = sum_k 1/(beta m (omega^2 + omega_k^2))``, the potential and both kinetic
estimators are ``m omega^2 <q^2>/2``, the centroid variance is classical and the squared radius of gyration is the
internal part; the substitution free energy is ``(kB T/2) sum_k ln((k/m1 + omega_k^2) / (k/m0 + omega_k^2))``, the
Eco ``omega_k`` not depending on the mass.
"""

import math

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after, state_from
from turbomace import units
from turbomace.pimd import (DistanceCV, DistanceRestraint, PILE, isotope_fep, isotope_free_energy, mean_and_error,
                            pimd, rpmd, rpmd_rate)
from turbomace.pimd.config import PIMDConfig
from turbomace.pimd.eco import MAX_ITERATIONS, RMS_TARGET, _inverse_rg2, eco_fit, reduced_cutoff
from turbomace.pimd.estimators import estimators, takahashi_imada
from turbomace.pimd.forces import Contraction
from turbomace.pimd.normal_modes import frequencies, transform
from turbomace.pimd.thermostats import mode_frequencies

torch.set_default_dtype(torch.float64)

K_TRAP = 1.0  # eV/A^2: beta hbar omega = 2.5 for H at 300 K
W_MAX = 4000.0  # cm^-1
MH, MD = 1.008, 2.01410178


def eco_wk(P, T, omega_max=W_MAX):
    beta = 1.0 / (units.kB * T)
    return eco_fit(P, reduced_cutoff(omega_max, T)).ratios * P / (beta * units.hbar)


def trotter_wk(P, T):
    beta = 1.0 / (units.kB * T)
    return frequencies(P) * P / (beta * units.hbar)


def exact_q2(wk, m, k, T):
    """Exact ``<q^2>`` per Cartesian component of a bead, its centroid part and its internal part (A^2)."""
    beta = 1.0 / (units.kB * T)
    terms = 1.0 / (beta * m * (k / m + wk ** 2))
    return terms.sum(), terms[0], terms[1:].sum()


def quantum_q2(m, k, T):
    w = math.sqrt(k / m)
    beta = 1.0 / (units.kB * T)
    return units.hbar / (2 * m * w) / math.tanh(beta * units.hbar * w / 2)


def hydrogens(n_walkers, n_atoms, spacing=0.3):
    return [Atoms("H" * n_atoms, positions=np.zeros((n_atoms, 3)) + spacing * np.arange(n_atoms)[:, None])
            for _ in range(n_walkers)]


def kappa(ratios):
    """The dimensionless circulant coefficients ``kappa_n = (1/P) sum_k (omega_k/omega_P)^2 cos(2 pi k n/P)``
    (Eq. 11): the spring matrix in bead space is ``m omega_P^2 kappa_{(i - j) mod P}``."""
    P = len(ratios)
    n = np.arange(P)
    return np.cos(2 * np.pi * np.outer(n, n) / P) @ (ratios ** 2) / P


# ---------------------------------------------------------------------------------------------------- the fit
def _check_structure(fit, P):
    r = fit.ratios
    half = P // 2
    assert r.shape == (P,) and r[0] == 0.0
    assert np.all(r[1:] > 0)
    np.testing.assert_array_equal(r[1:], r[1:][::-1])  # omega_k = omega_{P-k}
    assert np.all(np.diff(r[1:half + 1]) >= 0)  # non-decreasing towards k = P/2


def test_fit_follows_the_papers_trend():
    """At ``x_max = 50`` (the paper's Fig. 1) the rms fractional error in ``R^2`` falls with every added bead and
    beats Trotter's; at P = 100 it is 1.3e-5 against Trotter's 1.4e-2. The frequencies keep the Trotter structure:
    a zero centroid, degenerate pairs, non-decreasing towards ``k = P/2``; the circulant coefficients sum to zero
    (a zero centroid eigenvalue) and the highest Eco frequency is below Trotter's ``2 omega_P``."""
    prev = 1.0
    for P in range(2, 65):
        fit = eco_fit(P, 50.0)
        _check_structure(fit, P)
        assert fit.rms < prev and fit.rms < fit.rms_trotter
        assert abs(kappa(fit.ratios).sum()) < 1e-12
        assert fit.ratios.max() < 2.0
        prev = fit.rms
    fit = eco_fit(100, 50.0)
    assert fit.rms == pytest.approx(1.31e-5, rel=0.02) and fit.rms_trotter == pytest.approx(1.425e-2, rel=0.01)
    np.testing.assert_allclose(kappa(frequencies(8)), [2, -1, 0, 0, 0, 0, 0, -1], atol=1e-14)  # Trotter's springs


def test_fit_for_one_two_and_odd_bead_counts():
    one = eco_fit(1, 20.0)
    assert one.ratios.tolist() == [0.0] and one.stop == "classical" and one.rms == 1.0
    for P in (2, 3, 5, 7, 9):
        fit = eco_fit(P, 20.0)
        _check_structure(fit, P)
        assert fit.rms < fit.rms_trotter
    assert eco_fit(np.int64(4), 20.0).ratios.shape == (4,)


def test_inverse_radius_of_gyration_is_smooth_at_zero():
    """``f(x) = x^2/((x/2) coth(x/2) - 1)`` tends to 12 with ``f = 12 (1 + x^2/60 + ...)``; the series below 0.1 and
    the closed form above it agree where they meet, and a tiny ``x_max`` fits without cancellation."""
    x = np.array([1e-9, 1e-4, 1e-2])
    np.testing.assert_allclose(_inverse_rg2(x), 12 * (1 + x ** 2 / 60), rtol=1e-9)
    a, b = _inverse_rg2(np.array([0.1 - 1e-12, 0.1]))
    assert a == pytest.approx(b, rel=1e-11)
    fit = eco_fit(8, 0.05)
    assert np.isfinite(fit.ratios).all() and fit.rms < fit.rms_trotter


@pytest.mark.parametrize("P, x_max", [(0, 10.0), (2.5, 10.0), (True, 10.0), (8, 0.0), (8, -1.0), (8, math.nan),
                                      (8, math.inf)])
def test_fit_argument_checks(P, x_max):
    with pytest.raises(ValueError):
        eco_fit(P, x_max)


def test_reduced_cutoff():
    """``x_max = hc omega_max / (kB T)``, with the second radiation constant ``hc/kB`` (cm K) of the CODATA 2014
    constants of :mod:`turbomace.units` (ASE's; the exact 2018 SI value is 3e-7 lower)."""
    c2 = 6.626070040e-34 * 2.99792458e10 / 1.38064852e-23
    assert c2 == pytest.approx(1.43877736, rel=1e-8)
    assert reduced_cutoff(4000.0, 300.0) == pytest.approx(c2 * 4000 / 300, rel=1e-12)


def test_tables_depend_on_the_cutoff_through_x_max_only():
    """The table is a function of ``P`` and ``x_max = beta hbar omega_max``: halving the cutoff and the temperature
    together gives the same frequencies, and a lower cutoff (smaller ``x_max``) gives others, fitted better over its
    shorter range."""
    a = eco_fit(16, reduced_cutoff(4000.0, 300.0))
    b = eco_fit(16, reduced_cutoff(2000.0, 150.0))
    np.testing.assert_allclose(b.ratios, a.ratios, rtol=1e-12, atol=0)
    low = eco_fit(16, reduced_cutoff(3000.0, 300.0))
    assert np.abs(low.ratios - a.ratios).max() > 1e-3 and low.rms < a.rms


@pytest.mark.parametrize("P, x_max, stops", [
    (64, 19.18, ("stall",)),  # converges by itself
    (96, 19.18, ("target",)),  # water at 300 K: the reference rule does not terminate in 200 000 steps
    (160, 50.36, ("target", "stall")),  # GPUMD's example: 100 K, 3500 cm^-1
    (256, 50.36, ("target", "stall")),  # the paper's MOF-5 heat capacity at 100 K
    pytest.param(256, 83.94, ("target", "stall"), marks=pytest.mark.slow),  # ... and at 60 K (about 7 s)
])
def test_fit_stops_where_the_frequencies_are_ill_determined(P, x_max, stops):
    """Well past ``P = 2 x_max`` many tables fit to better than 1e-7: the fit stops at :data:`RMS_TARGET` (or where
    a step no longer helps) well before the iteration cap, with the Trotter structure kept; where it converges by
    itself it stops there."""
    fit = eco_fit(P, x_max)
    _check_structure(fit, P)
    assert fit.stop in stops and fit.iterations < MAX_ITERATIONS
    assert fit.rms < 1e-6
    if fit.stop == "target":
        assert fit.rms <= RMS_TARGET


@pytest.mark.parametrize("P, x_max", [
    (48, 19.18),
    (96, 19.18),  # water at 300 K
    (256, 50.36),  # MOF-5 at 100 K
    pytest.param(256, 83.94, marks=pytest.mark.slow),  # ... and at 60 K
])
def test_fit_is_deterministic(P, x_max):
    """Two fits (no cache) give the same bits, also where the table is set by the stopping rule, well past
    ``P = 2 x_max``. Each fit takes a stated time: under 60 s here; measured 0.3 s (96, 19.18), 0.7 s
    (256, 50.36) and 5.3 s (256, 83.94) on one core of an AMD EPYC 7502."""
    import time

    t0 = time.perf_counter()
    a = eco_fit(P, x_max)
    elapsed = time.perf_counter() - t0
    b = eco_fit(P, x_max)
    np.testing.assert_array_equal(a.ratios, b.ratios)
    assert (a.rms, a.iterations, a.stop) == (b.rms, b.iterations, b.stop)
    assert elapsed < 60.0


def test_harmonic_energies_converge_faster_than_trotter():
    """The finite-P harmonic energy ``kT (1 + sum_k x^2/(x^2 + y_k^2))`` against the exact ``(x/2) coth(x/2) kT``
    for water at 300 K (``omega_max = 4000 cm^-1``): for the O-H stretch Eco at P = 24 is within 0.3%, as Trotter is
    at P = 128, and at P = 32 within 1e-4 (Trotter: 3.6%). This is the quantity Eco is fitted to, so it is its best
    case; anharmonic systems gain less."""
    T = 300.0

    def error(wk, wcm):
        beta = 1.0 / (units.kB * T)
        x = reduced_cutoff(wcm, T)
        y = beta * units.hbar * wk
        exact = 0.5 * x / math.tanh(0.5 * x)
        return (1 + np.sum(x * x / (x * x + y[1:] ** 2))) / exact - 1

    assert abs(error(eco_wk(24, T), 3700.0)) < 0.003 and abs(error(trotter_wk(128, T), 3700.0)) < 0.003
    assert abs(error(eco_wk(32, T), 3700.0)) < 1e-4 < 0.1 * abs(error(trotter_wk(128, T), 3700.0))
    assert error(trotter_wk(32, T), 3700.0) == pytest.approx(-0.0364, rel=0.01)
    assert abs(error(eco_wk(32, T), 1600.0)) < 1e-3


# ---------------------------------------------------------------------------------------------------- springs
def test_spring_energy_is_the_circulant_spring_matrix():
    """The logged spring energy of Eco springs, summed in normal modes, equals ``1/2 q^T K q`` with ``K`` the bead-space
    circulant matrix built from the frequencies alone (Eq. 11); for Trotter frequencies the normal-mode sum equals
    the adjacent-bead sum that Trotter runs log."""
    P, T = 8, (250.0, 400.0)
    st = state_from(hydrogens(2, 3), P, temperature=np.array(T))
    gen = torch.Generator().manual_seed(3)
    st.q.add_(0.05 * torch.randn(st.q.shape, generator=gen))
    C = torch.as_tensor(transform(P))
    blocks = [(int(st.offsets[w]), int(st.offsets[w + 1])) for w in range(st.W)]
    ratios = np.stack([eco_fit(P, reduced_cutoff(W_MAX, t)).ratios for t in T])
    omega = mode_frequencies(P, st.temperature, st.walker, torch.as_tensor(ratios))
    E = torch.zeros(P, st.W)
    F = torch.zeros(P, st.A, 3)
    heat = torch.zeros(st.W)
    got = estimators(st, E, F, heat, springs=(C, omega, blocks))
    q = st.q.numpy()
    m = st.masses.numpy()
    for w in range(st.W):
        wP = P * units.kB * T[w] / units.hbar
        kap = kappa(ratios[w])
        K = np.array([[kap[(i - j) % P] for j in range(P)] for i in range(P)])
        a0, a1 = blocks[w]
        want = sum(0.5 * m[a] * wP ** 2 * np.einsum("sx,st,tx->", q[:, a], K, q[:, a]) for a in range(a0, a1))
        assert float(got["spring"][w]) == pytest.approx(want, rel=1e-11)
    assert torch.isnan(got["ti_correction"]).all()  # Takahashi-Imada is Trotter's only
    trotter = estimators(st, E, F, heat)
    omega_t = mode_frequencies(P, st.temperature, st.walker)
    as_modes = estimators(st, E, F, heat, springs=(C, omega_t, blocks))
    torch.testing.assert_close(as_modes["spring"], trotter["spring"], rtol=1e-12, atol=0)
    torch.testing.assert_close(as_modes["kinetic_prim"], trotter["kinetic_prim"], rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------------------------------- sampling
def test_harmonic_trap_matches_exact_eco_values():
    """Bead variance, potential, both kinetic estimators, total energy, centroid variance and radius of gyration of
    trapped hydrogens at two temperatures (one Eco table each) match their exact finite-P Eco values (P = 16), which
    are closer to the quantum limit than Trotter's at the same P. 16 walkers of 4000 steps per temperature (#741; 8 of
    12000 before, 44% longer): over seeds 1-5 and 11 the largest error uses 52% of its tolerance (the primitive
    kinetic energy and the centroid variance), against 38% before; 24 walkers of 4000 steps were only 20% faster than
    8 of 12000, 8 of 6000 used 62%."""
    m, P, n, W = 1.008, 16, 8, 16
    temps = [300.0] * W + [200.0] * W
    steps, discard = 4000, 1000
    res = pimd(hydrogens(2 * W, n), HarmonicTrap(K_TRAP), beads=P, temperature=temps, timestep=0.5, steps=steps,
               thermostat=PILE(tau=20.0), seed=11, init="free", log_interval=5, trajectory_interval=20,
               path_integral="eco", omega_max=W_MAX)
    tables = res[0].config["frequencies"]
    assert [e["temperature"] for e in tables] == [200.0, 300.0]
    d, f = discard // 5, discard // 20
    for T, group in ((300.0, res[:W]), (200.0, res[W:])):
        q2, c2, i2 = exact_q2(eco_wk(P, T), m, K_TRAP, T)
        assert abs(q2 - quantum_q2(m, K_TRAP, T)) < abs(exact_q2(trotter_wk(P, T), m, K_TRAP, T)[0]
                                                         - quantum_q2(m, K_TRAP, T))
        per_atom_v = 3 * 0.5 * K_TRAP * q2
        for name, rel in (("potential", 0.03), ("kinetic_cv", 0.03), ("kinetic_prim", 0.05)):
            assert np.mean([r.log[name][d:] for r in group]) / n == pytest.approx(per_atom_v, rel=rel), name
        assert np.mean([r.log["energy"][d:] for r in group]) / n == pytest.approx(2 * per_atom_v, rel=0.03)
        assert np.mean([r.log["temperature"][d:] for r in group]) == pytest.approx(T, rel=0.02)
        cent = np.concatenate([r.trajectory[f:] for r in group])
        assert np.mean(cent ** 2) == pytest.approx(c2, rel=0.04)
        rg2 = np.concatenate([r.rgyr[f:] ** 2 for r in group])
        assert np.mean(rg2) == pytest.approx(3 * i2, rel=0.03)


# slow (#741): Eco only changes the frequencies given to free_ring_coefficients; the cayley step and the bcocb
# splitting are checked in test_pimd_sampling.py, and all four combinations at three time steps in the slow test below
@pytest.mark.slow
@pytest.mark.parametrize("free_ring, splitting, dt", [("cayley", "obabo", 0.5), ("exact", "bcocb", 0.5),
                                                      ("cayley", "bcocb", 1.0)])
def test_integrator_variants_sample_the_eco_ensemble(free_ring, splitting, dt):
    """The other free ring-polymer steps and splittings sample the exact Eco potential and centroid-virial kinetic
    energy of the trap too (the default exact OBABO is checked above)."""
    T, m, P, W, n = 300.0, 1.008, 16, 8, 8
    res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=dt, steps=int(3000 / dt),
               seed=3, init="free", thermostat=PILE(tau=20.0), log_interval=5, free_ring=free_ring,
               splitting=splitting, path_integral="eco", omega_max=W_MAX)
    per_atom_v = 3 * 0.5 * K_TRAP * exact_q2(eco_wk(P, T), m, K_TRAP, T)[0]
    d = int(250 / dt) // 5
    assert np.mean([r.log["kinetic_cv"][d:] for r in res]) / n == pytest.approx(per_atom_v, rel=0.03)
    assert np.mean([r.log["potential"][d:] for r in res]) / n == pytest.approx(per_atom_v, rel=0.03)


def test_constant_hp_error_scales_with_timestep_squared():
    """Without a thermostat the logged ``conserved`` (with the Eco spring energy) fluctuates four times less when the
    timestep halves: the propagation and the logged energy are the same Eco Hamiltonian."""
    def spread(dt):
        res = pimd(hydrogens(2, 4), HarmonicTrap(K_TRAP), beads=8, temperature=300.0, timestep=dt,
                   steps=int(400 / dt), thermostat=None, init="free", seed=2, log_interval=1, path_integral="eco",
                   omega_max=W_MAX)
        return np.mean([np.std(r.log["conserved"]) for r in res])

    ratio = spread(0.5) / spread(0.25)
    assert 3.0 < ratio < 5.0


def test_walkers_and_microbatches_do_not_change_an_eco_trajectory():
    walkers = hydrogens(3, 4, spacing=0.3)
    kw = dict(beads=4, temperature=200.0, timestep=0.5, steps=60, seed=9, log_interval=10, path_integral="eco",
              omega_max=W_MAX)
    all3 = pimd(walkers, HarmonicTrap(K_TRAP), **kw)
    alone = pimd(walkers[1], HarmonicTrap(K_TRAP), structure_ids=[1], **kw)
    split = pimd(walkers, HarmonicTrap(K_TRAP), max_atoms=4, **kw)
    np.testing.assert_allclose(all3[1].beads, alone.beads, rtol=0, atol=1e-13)
    for a, b in zip(all3, split):
        np.testing.assert_array_equal(a.beads, b.beads)


# ---------------------------------------------------------------------------------------------------- configuration
def test_restart_reuses_the_saved_tables(tmp_path, monkeypatch):
    """An interrupted Eco run resumes bit for bit on the tables in its checkpoint, without fitting again; a restart
    refuses another cutoff or Trotter springs."""
    import turbomace.pimd.eco as eco

    walkers = hydrogens(2, 3, spacing=0.4)
    kw = dict(beads=4, temperature=[250.0, 320.0], timestep=0.5, seed=4, log_interval=5, init="free",
              path_integral="eco", omega_max=W_MAX)
    ref = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, **kw)
    d = tmp_path / "run"
    with pytest.raises(Crash):
        pimd(walkers, crash_after(HarmonicTrap(K_TRAP), 30), steps=40, checkpoint_dir=d, checkpoint_interval=10,
             **kw)

    def no_fit(*a, **k):
        raise AssertionError("a restart fitted again")

    monkeypatch.setattr(eco, "eco_fit", no_fit)
    again, stats = pimd(walkers, HarmonicTrap(K_TRAP), steps=40, checkpoint_dir=d, return_stats=True, **kw)
    assert stats.restarted_from is not None and stats.restarted_from > 0
    for a, b in zip(ref, again):
        np.testing.assert_array_equal(a.beads, b.beads)
        np.testing.assert_array_equal(a.bead_momenta, b.bead_momenta)
        for name in a.log.dtype.names:  # field by field: ti_correction is NaN
            np.testing.assert_array_equal(a.log[name], b.log[name])
    assert again[0].config["frequencies"] == ref[0].config["frequencies"]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="omega_max"):
        pimd(walkers, HarmonicTrap(K_TRAP), steps=50, checkpoint_dir=d, **dict(kw, omega_max=3500.0))
    with pytest.raises(ValueError, match="path_integral"):
        pimd(walkers, HarmonicTrap(K_TRAP), steps=50, checkpoint_dir=d,
             **{k: v for k, v in kw.items() if k not in ("path_integral", "omega_max")})


def test_configuration_and_legacy_checkpoints():
    """The configuration records the springs (and no table for Trotter); a configuration written before Eco reads as
    Trotter and matches a Trotter run's."""
    eco_run = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, steps=2, path_integral="eco", omega_max=W_MAX)
    cfg = eco_run.config
    assert cfg["path_integral"] == "eco" and cfg["omega_max"] == W_MAX
    (table,) = cfg["frequencies"]
    assert table["temperature"] == 300.0 and len(table["ratios"]) == 4
    assert table["solver"]["rms_target"] == RMS_TARGET and table["stop"] in ("stall", "target")
    assert table["rms"] < table["rms_trotter"]
    trotter = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, steps=2).config
    assert (trotter["path_integral"], trotter["omega_max"], trotter["frequencies"]) == ("trotter", None, None)
    legacy = {k: v for k, v in trotter.items() if k not in ("path_integral", "omega_max", "frequencies")}
    old = PIMDConfig.from_dict(legacy)
    assert old.path_integral == "trotter" and old.mismatches(PIMDConfig.from_dict(trotter)) == []
    assert PIMDConfig.from_dict(cfg).mismatches(PIMDConfig.from_dict(trotter)) == ["path_integral", "omega_max"]


def test_argument_checks():
    h = hydrogens(1, 2)[0]
    for kw, match in (({"path_integral": "unknown"}, "path_integral"),
                      ({"path_integral": "eco"}, "omega_max"),
                      ({"omega_max": 4000.0}, "omega_max"),
                      ({"path_integral": "eco", "omega_max": 0.0}, "omega_max"),
                      ({"path_integral": "eco", "omega_max": math.nan}, "omega_max"),
                      ({"path_integral": "eco", "omega_max": True}, "omega_max")):
        with pytest.raises(ValueError, match=match):
            pimd(h, HarmonicTrap(K_TRAP), beads=4, steps=1, **kw)


def test_takahashi_imada_reweighting_is_refused():
    res = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, steps=20, log_interval=5, path_integral="eco",
               omega_max=W_MAX)
    assert np.isnan(res.log["ti_correction"]).all() and np.isfinite(res.log["kinetic_prim"]).all()
    with pytest.raises(ValueError, match="Trotter"):
        res.mean("potential", reweight="ti")
    with pytest.raises(ValueError, match="Eco"):
        takahashi_imada(res.log, "potential", 300.0)


def test_dynamics_drivers_refuse_eco():
    """RPMD, TRPMD and RPMD rates with Eco springs are not validated: both drivers refuse them before any run."""
    h = hydrogens(1, 2)[0]
    with pytest.raises(ValueError, match="Trotter springs only"):
        rpmd(h, HarmonicTrap(K_TRAP), beads=4, path_integral="eco", omega_max=W_MAX)
    with pytest.raises(ValueError, match="Trotter springs only"):
        rpmd_rate(h, HarmonicTrap(K_TRAP), atom=0, axis=0, x_reactant=-1.0, x_barrier=0.0, beads=4,
                  path_integral="eco", omega_max=W_MAX)


# ---------------------------------------------------------------------------------------------------- combinations
def _eco_delta_f(P, T, m0, m1):
    """Substitution free energy per Cartesian component (eV) with Eco springs."""
    wk2 = eco_wk(P, T) ** 2
    return 0.5 * units.kB * T * np.sum(np.log((K_TRAP / m1 + wk2) / (K_TRAP / m0 + wk2)))


@pytest.mark.slow  # the only check of mass TI with Eco springs: kept in the slow tier
def test_isotope_free_energy_and_fep_with_eco():
    """The Eco springs do not depend on the mass, so ``dF/dm = -<K>/m`` and the FEP scaling hold: mass TI and FEP
    with Eco springs give the exact Eco H -> D substitution free energy of trapped atoms within four standard
    errors."""
    T, P = 300.0, 8
    eco = dict(path_integral="eco", omega_max=W_MAX)
    n = 4
    atoms = Atoms("H" * n, positions=0.3 * np.arange(n)[:, None] * np.ones(3))
    ti = isotope_free_energy(atoms, HarmonicTrap(K_TRAP), {"H": MD}, beads=P, temperature=T, points=3, replicas=6,
                             steps=8000, discard=500.0, timestep=0.5, thermostat=PILE(tau=20.0), seed=4, **eco)
    exact = 3 * n * _eco_delta_f(P, T, MH, MD)
    assert ti.results[0].config["path_integral"] == "eco"
    assert abs(ti.delta_f - exact) < 4 * ti.error and ti.error < 0.02 * abs(exact)
    two = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    fep = isotope_fep(two, HarmonicTrap(K_TRAP), {"H": MD}, beads=P, temperature=T, replicas=8, steps=4000,
                      discard=200.0, trajectory_interval=5, timestep=0.5, seed=1, **eco)
    exact = 6 * _eco_delta_f(P, T, MH, MD)
    assert abs(fep.delta_f - exact) < 4 * fep.error and fep.error < 0.01 * abs(fep.quantum_excess)


def test_centroid_constraints_biases_and_contraction_with_eco():
    """Eco springs leave the centroid alone, so the centroid machinery is unchanged: a frozen centroid coordinate stays
    put with the exact trap force on it; a centroid distance held by RATTLE stays at its value; a centroid bias
    keeps ``H_P + P B`` conserved to second order in the timestep; a contraction to all beads reproduces the full
    model."""
    T, P, n, x0 = 300.0, 8, 4, 0.3
    eco = dict(path_integral="eco", omega_max=W_MAX)
    q = np.repeat(hydrogens(1, n)[0].positions[None], P, 0)
    q[:, :, 0] = x0
    mask = np.zeros((n, 3), dtype=bool)
    mask[:, 0] = True
    r = pimd(hydrogens(1, n)[0], HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=0.5, steps=400,
             thermostat=PILE(tau=20.0), seed=6, initial_beads=[q], freeze_centroid=[mask], trajectory_interval=10,
             **eco)
    np.testing.assert_allclose(r.trajectory[:, :, 0], x0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(r.centroid_forces[:, :, 0], -K_TRAP * x0, rtol=0, atol=1e-10)
    assert r.beads[:, :, 0].std() > 0.01

    cv = DistanceCV([(0, 1)])
    c = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=4, temperature=T, timestep=0.5, steps=100, seed=2,
             trajectory_interval=1, constrain_centroid=(cv, 0.4), **eco)
    np.testing.assert_allclose(cv.value(c.trajectory), 0.4, atol=1e-9)

    def spread(dt):
        res = pimd(hydrogens(1, 2)[0], HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=dt,
                   steps=int(400 / dt), thermostat=None, init="free", seed=2, log_interval=1,
                   bias=DistanceRestraint(0, 1, at=0.5, kappa=2.0), **eco)
        assert np.ptp(res.log["bias"]) > 0
        return np.std(res.log["conserved"])

    assert 3.0 < spread(0.5) / spread(0.25) < 5.0

    kw = dict(beads=8, temperature=T, timestep=0.5, steps=200, thermostat=PILE(tau=20.0), seed=4, init="free",
              log_interval=20, **eco)
    ref = pimd(hydrogens(2, 3), HarmonicTrap(1.5), **kw)
    out = pimd(hydrogens(2, 3), HarmonicTrap(1.0), contraction=Contraction(HarmonicTrap(1.5), beads=8), **kw)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(a.beads, b.beads, rtol=0, atol=1e-9)
        np.testing.assert_allclose(a.log["kinetic_cv"], b.log["kinetic_cv"], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("P2", [1, 2, 3])
def test_contracted_eco_run_conserves_its_hamiltonian(P2):
    """With fewer contracted beads than the ring, ``H_P`` with Eco springs and the contracted potential (the log's
    ``conserved``) drifts no more than in the uncontracted Eco run: the expanded forces stay the gradient of the
    contracted energy whatever the springs."""
    kw = dict(beads=8, temperature=300.0, timestep=0.1, steps=2000, thermostat=None, seed=6, init="free",
              log_interval=10, path_integral="eco", omega_max=W_MAX)
    ref = pimd(hydrogens(1, 3), HarmonicTrap(1.5), **kw)[0].log["conserved"]
    out = pimd(hydrogens(1, 3), HarmonicTrap(1.0), contraction=Contraction(HarmonicTrap(1.5), beads=P2),
               **kw)[0].log["conserved"]
    assert np.ptp(out) < 3 * np.ptp(ref) + 1e-8, (np.ptp(out), np.ptp(ref))


def test_one_bead_is_the_classical_run():
    """With one bead there are no internal modes: an Eco run is the Trotter run (classical Langevin dynamics), bit for
    bit, apart from the Takahashi-Imada correction it does not log."""
    kw = dict(beads=1, temperature=300.0, timestep=0.5, steps=100, seed=5, log_interval=10)
    a = pimd(hydrogens(2, 3), HarmonicTrap(K_TRAP), **kw)
    b = pimd(hydrogens(2, 3), HarmonicTrap(K_TRAP), path_integral="eco", omega_max=W_MAX, **kw)
    assert b[0].config["frequencies"][0]["stop"] == "classical"
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.beads, y.beads)
        np.testing.assert_array_equal(x.bead_momenta, y.bead_momenta)
        for name in x.log.dtype.names:
            if name != "ti_correction":
                np.testing.assert_array_equal(x.log[name], y.log[name])
        assert np.isnan(y.log["ti_correction"]).all()


@pytest.mark.slow
@pytest.mark.parametrize("free_ring, splitting", [("exact", "obabo"), ("exact", "bcocb"), ("cayley", "obabo"),
                                                  ("cayley", "bcocb")])
def test_timestep_series_of_every_integrator(free_ring, splitting):
    """Trapped hydrogens with Eco springs (P = 16, 300 K) at 0.25, 0.5 and 1 fs for each free-ring step and splitting:
    the centroid-virial kinetic energy stays within 0.3% of its exact finite-P value and the potential within its
    errors; the primitive estimator's timestep error stays below 5% at 1 fs."""
    T, P, n, W = 300.0, 16, 8, 8
    beta = 1.0 / (units.kB * T)
    exact = 3 * n * 0.5 * K_TRAP * np.sum(1.0 / (beta * MH * (K_TRAP / MH + eco_wk(P, T) ** 2)))
    for dt in (0.25, 0.5, 1.0):
        res = pimd(hydrogens(W, n), HarmonicTrap(K_TRAP), beads=P, temperature=T, timestep=dt, steps=int(6000 / dt),
                   seed=3, init="free", thermostat=PILE(tau=20.0), log_interval=max(1, int(2.5 / dt)),
                   path_integral="eco", omega_max=W_MAX, free_ring=free_ring, splitting=splitting)
        for name, tol in (("kinetic_cv", 0.003), ("potential", None), ("kinetic_prim", 0.05)):
            stats = [mean_and_error(r.log[name], skip=len(r.log) // 6) for r in res]
            mean = np.mean([s[0] for s in stats])
            err = np.sqrt(np.sum([s[1] ** 2 for s in stats])) / W
            bound = 4 * err if tol is None else max(tol * exact, 4 * err)
            assert abs(mean - exact) < bound, (dt, name, mean, exact, err)
