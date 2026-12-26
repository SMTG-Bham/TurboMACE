"""Deconvolution of Langevin thermostat broadening from power spectra.

A harmonic mode of frequency ``w0`` under Langevin friction ``gamma`` has the velocity spectrum
``(kB T/m) 2 gamma w^2 / ((w0^2 - w^2)^2 + gamma^2 w^2)``; :func:`turbomace.pimd.rpmd.langevin_kernel` builds it for
every ``w0`` of a grid and :func:`turbomace.pimd.rpmd.deconvolve` inverts it with non-negative multiplicative
updates.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import HarmonicTrap
from turbomace import units
from turbomace.pimd import PILE, pimd, spectrum
from turbomace.pimd.rpmd import C_CM_PER_FS, autocorrelation, deconvolve, langevin_kernel

torch.set_default_dtype(torch.float64)

MH = 1.008


def wavenumber_of(k, m=MH):
    """The harmonic wavenumber (cm^-1) of a trap ``k`` (eV/A^2) for mass ``m``."""
    w = np.sqrt(k / m) * units.fs  # rad/fs
    return w / (2 * np.pi * C_CM_PER_FS)


def fwhm(nu, y):
    """Full width at half maximum of the highest line of ``y`` (cm^-1, by linear interpolation)."""
    i = int(np.argmax(y))
    half = 0.5 * y[i]
    lo = i - np.argmax(y[i::-1] < half)
    hi = i + np.argmax(y[i:] < half)
    left = np.interp(half, [y[lo], y[lo + 1]], [nu[lo], nu[lo + 1]])
    right = np.interp(half, [y[hi], y[hi - 1]], [nu[hi], nu[hi - 1]])
    return right - left


def test_kernel_keeps_the_area_and_broadens_by_the_friction():
    """Each column of the kernel (a line at ``w0``) integrates to one (less its ``2 gamma/w^2`` tail beyond the
    grid) and is a resonance at ``w0``
    whose full width at half maximum is the friction (as a wavenumber, ``gamma / (2 pi c)``); the ``w0 = 0`` column
    is the diffusive Lorentzian."""
    nu = np.arange(0.0, 12000.0, 2.0)
    gamma = 0.05  # 1/fs
    K = langevin_kernel(nu, gamma)
    dnu_w = 2 * np.pi * C_CM_PER_FS * 2.0 / np.pi  # dw/pi of the grid
    weights = np.full(len(nu), dnu_w)
    weights[0] *= 0.5
    for j in (800, 1500):  # lines at 1600 and 3000 cm^-1
        col = K[:, j] / weights[j]
        tail = 2 * gamma / (np.pi * 2 * np.pi * C_CM_PER_FS * nu[-1])  # int of 2 gamma/w^2 dw/pi beyond the grid
        assert np.sum(col) * dnu_w == pytest.approx(1.0 - tail, abs=2e-3)
        assert nu[np.argmax(col)] == pytest.approx(nu[j], abs=4.0)
        assert fwhm(nu, col) == pytest.approx(gamma / (2 * np.pi * C_CM_PER_FS), rel=0.02)
    lor = K[:, 0] / weights[0]
    w = 2 * np.pi * C_CM_PER_FS * nu
    np.testing.assert_allclose(lor[1:50], 2 * gamma / (w[1:50] ** 2 + gamma ** 2), rtol=1e-12)


def test_synthetic_lines_are_recovered():
    """Two narrow lines and a diffusive part, broadened by a strong thermostat (``gamma`` = 0.05/fs, 265 cm^-1),
    come back at their positions with their areas, and the residual falls monotonically (slowly, as multiplicative
    updates do for lines this sharp)."""
    nu = np.arange(0.0, 6000.0, 5.0)
    f = 3.0 * np.exp(-0.5 * ((nu - 1600.0) / 15.0) ** 2) + 1.5 * np.exp(-0.5 * ((nu - 3400.0) / 15.0) ** 2)
    f[0] = 2.0
    y = langevin_kernel(nu, 0.05) @ f
    got, res = deconvolve(nu, y, 0.05, iterations=3000)
    assert np.all(np.diff(res) <= 1e-12) and res[-1] < 0.05 * res[0]
    for centre in (1600.0, 3400.0):
        window = np.abs(nu - centre) < 300
        assert nu[window][np.argmax(got[window])] == pytest.approx(centre, abs=10.0)
        assert fwhm(nu[window], got[window]) < 0.4 * fwhm(nu[window], y[window])
    assert np.sum(got) == pytest.approx(np.sum(f), rel=0.02)


def test_stop_before_fitting_noise():
    nu = np.arange(0., 5000., 10.)
    bands = [(0.5, 170, 60), (0.9, 600, 120), (0.7, 1650, 45), (1., 3400, 105)]
    truth = sum(a * np.exp(-0.5 * ((nu - centre) / width) ** 2) for a, centre, width in bands)
    gamma = 1 / 30.
    K = langevin_kernel(nu, gamma)
    clean = K @ truth
    norm = np.linalg.norm
    eta = np.random.default_rng(0).normal(size=len(nu))
    y = np.maximum(0., clean + 0.1 * norm(clean) * eta / norm(eta))
    noise = norm(y - clean)
    got, res = deconvolve(nu, y, gamma, noise=noise)
    long, history = deconvolve(nu, y, gamma)
    assert 1 < len(res) < 100 and len(history) == 2000
    assert res[-1] <= noise / norm(y) < min(res[:-1])
    np.testing.assert_allclose(res, history[:len(res)])
    assert res[-1] == pytest.approx(norm(K @ got - y) / norm(y))
    assert norm(got - truth) < 0.5 * min(norm(long - truth), norm(y - truth))
    assert history[-1] < res[-1]


def test_noise_scale_and_iteration_limit():
    nu = np.arange(10.)
    y = nu - 2
    got, res = deconvolve(nu, y, 0.1, noise=100.)
    np.testing.assert_array_equal(got, y.clip(min=0.))
    assert len(res) == 0
    assert len(deconvolve(nu, 0 * y, 0.1, noise=0.)[1]) == 0
    assert len(deconvolve(nu, y, 0.1, iterations=2, noise=0.)[1]) == 2
    for bad in (True, -0.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="noise"):
            deconvolve(nu, y, 0.1, noise=bad)


def test_harmonic_oscillators_under_langevin_recover_the_unthermostatted_line():
    """Hydrogens in a trap (one bead: classical Langevin dynamics, PILE's centroid friction ``1/tau``, ``tau`` =
    20 fs): the thermostatted velocity spectrum is four times wider than the unthermostatted one; deconvolved, its
    line is back at the harmonic wavenumber with the unthermostatted width (set by the correlation's length).
    Deconvolved below 4000 cm^-1: the spectra's grid runs to about 67,000 cm^-1, where forming the kernel took half of
    the test's time. Over seeds 1-5 the result was that of the whole grid within 4e-5 of its peak, the peak within
    7 cm^-1 of the harmonic wavenumber and the width within 9% of the unthermostatted one."""
    k, tau = 10.0, 20.0
    nu0 = wavenumber_of(k)
    kw = dict(beads=1, temperature=300.0, timestep=0.25, steps=12000, seed=1, init="classical", log_interval=1000,
              trajectory_interval=1)

    def power(thermostat):
        res = pimd([Atoms("H" * 16, positions=0.3 * np.arange(16)[:, None] * np.ones(3)) for _ in range(4)],
                   HarmonicTrap(k), thermostat=thermostat, **kw)
        v = np.concatenate([r.centroid_momenta[2000:] / MH for r in res], axis=1)  # A/(ASE time)
        lags = 1600  # 400 fs
        c = autocorrelation(v, lags)
        return spectrum(np.arange(lags + 1) * 0.25, c)

    nu, langevin = power(PILE(tau=tau))
    _, nve = power(None)
    band = nu < 4000
    nu, langevin, nve = nu[band], langevin[band], nve[band]
    got, res = deconvolve(nu, langevin, 1.0 / tau, iterations=400)
    for y in (nve, got):
        assert nu[np.argmax(y)] == pytest.approx(nu0, abs=15.0)
    w_lang, w_nve, w_got = fwhm(nu, langevin), fwhm(nu, nve), fwhm(nu, got)
    assert w_lang > 3 * w_nve
    assert w_got == pytest.approx(w_nve, rel=0.35), (w_lang, w_nve, w_got)


def test_argument_checks():
    nu = np.arange(0.0, 100.0, 1.0)
    with pytest.raises(ValueError, match="uniform grid"):
        langevin_kernel(nu[1:], 0.1)
    with pytest.raises(ValueError, match="friction"):
        langevin_kernel(nu, 0.0)
    with pytest.raises(ValueError, match="one value per wavenumber"):
        deconvolve(nu, np.ones(5), 0.1)
    with pytest.raises(ValueError, match="iterations"):
        deconvolve(nu, np.ones(100), 0.1, iterations=0)
    out, res = deconvolve(nu, np.zeros(100), 0.1, iterations=3)
    assert (out == 0).all() and (res == 0).all()
