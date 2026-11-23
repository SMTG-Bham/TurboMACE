"""Economised (Eco) path integrals (#373): the frequency fit.

The fit (:mod:`turbomace.pimd.eco`) is checked for the paper's trend (Zeng and Manolopoulos, J. Chem. Phys. 165,
134104 (2026), Fig. 1), the structure of the frequencies and its stopping rule.
"""

import math

import numpy as np
import pytest

from turbomace import units
from turbomace.pimd.eco import MAX_ITERATIONS, RMS_TARGET, _inverse_rg2, eco_fit, reduced_cutoff
from turbomace.pimd.normal_modes import frequencies

W_MAX = 4000.0  # cm^-1


def eco_wk(P, T, omega_max=W_MAX):
    beta = 1.0 / (units.kB * T)
    return eco_fit(P, reduced_cutoff(omega_max, T)).ratios * P / (beta * units.hbar)


def trotter_wk(P, T):
    beta = 1.0 / (units.kB * T)
    return frequencies(P) * P / (beta * units.hbar)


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


def test_fit_is_deterministic():
    """Two fits (no cache) give the same bits, also where the table is set by the stopping rule."""
    for P, x_max in ((48, 19.18), (96, 19.18)):
        a, b = eco_fit(P, x_max), eco_fit(P, x_max)
        np.testing.assert_array_equal(a.ratios, b.ratios)
        assert (a.rms, a.iterations, a.stop) == (b.rms, b.iterations, b.stop)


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
