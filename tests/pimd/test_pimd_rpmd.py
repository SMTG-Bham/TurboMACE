"""RPMD and TRPMD centroid correlation functions.

**Harmonic** (exact for RPMD at any P, for linear operators): per Cartesian component of an atom in a trap ``k``,
``<x(0) x(t)> = kB T/k cos(omega t)`` and ``<v(0) v(t)> = kB T/m cos(omega t)``. The centroid of a harmonic ring
polymer is decoupled from its internal modes, so TRPMD (friction on the internal modes only) gives the same centroid
trajectory.

**Anharmonic benchmark** (Craig and Manolopoulos, J. Chem. Phys. 121, 3368 (2004)): ``V = x^4/4`` with
``m = hbar = 1`` at ``beta = 1`` and ``beta = 8``. The exact Kubo-transformed ``C_xx(t)`` is computed here from a
sinc-DVR diagonalisation. RPMD is exact at ``t = 0``, accurate at short times, and at ``beta = 1`` loses amplitude
at long times (the paper's finding). The reduced units map to Angstrom, eV and amu through ``eps = kB 300 K``,
``L = hbar/sqrt(m eps)`` and ``tau = hbar/eps``; one walker holds eight independent atoms, each with three
independent components.
"""

import numpy as np
import pytest
import torch
from ase import Atoms

from support.pimd_helpers import Crash, HarmonicTrap, crash_after
from turbomace import units
from turbomace.pimd import rpmd
from turbomace.pimd.rpmd import autocorrelation

torch.set_default_dtype(torch.float64)

T, MH, K_TRAP = 300.0, 1.008, 1.0


def atoms_at_origin(n=8):
    return Atoms("H" * n, positions=0.3 * np.arange(n)[:, None] * np.ones(3))


def test_autocorrelation_matches_direct_sum():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 4, 3))
    direct = [np.mean([np.sum(a[t] * a[t + k]) / 12 for t in range(50 - k)]) for k in range(20)]
    np.testing.assert_allclose(autocorrelation(a, 19), direct, rtol=1e-12)
    with pytest.raises(ValueError):
        autocorrelation(a, 50)


def test_harmonic_rpmd_and_trpmd_are_exact():
    """RPMD position and velocity autocorrelations of the centroid follow the exact harmonic result within four
    standard errors at every lag up to 100 fs (P = 8, 48 trajectories of 200 fs; the period is 64 fs), and TRPMD
    gives the same centroid trajectories."""
    kt = units.kB * T
    w = np.sqrt(K_TRAP / MH) * units.fs  # 1/fs
    kw = dict(beads=8, temperature=T, trajectories=48, steps=400, timestep=0.5, sample_interval=2,
              equilibration=1000, seed=3)
    rp = rpmd(atoms_at_origin(), HarmonicTrap(K_TRAP), method="rpmd", **kw)
    ex_x = kt / K_TRAP * np.cos(w * rp.times)
    ex_v = kt / MH * units.fs ** 2 * np.cos(w * rp.times)
    assert rp.times[-1] == pytest.approx(100.0)  # lags up to half the run by default
    assert np.all(np.abs(rp.position - ex_x) < 4 * rp.position_error)
    assert np.all(np.abs(rp.velocity - ex_v) < 4 * rp.velocity_error)
    assert rp.position_error[0] < 0.05 * ex_x[0] and rp.velocity_error[0] < 0.05 * ex_v[0]
    tr = rpmd(atoms_at_origin(), HarmonicTrap(K_TRAP), method="trpmd", **kw)
    for a, b in zip(rp.runs, tr.runs):
        np.testing.assert_allclose(a.trajectory, b.trajectory, rtol=0, atol=1e-10)
        assert not np.allclose(a.beads, b.beads)  # the internal modes did feel the TRPMD thermostat
    assert tr.method == "trpmd"


def kubo_xx(beta, times, n=400, half_width=7.0):
    """Exact Kubo-transformed <x(0) x(t)> of ``V = x^4/4`` (``m = hbar = 1``) by sinc-DVR (Colbert and Miller)."""
    x = np.linspace(-half_width, half_width, n)
    dx = x[1] - x[0]
    d = np.arange(n)[:, None] - np.arange(n)[None, :]
    off = 2.0 * (-1.0) ** d / np.where(d == 0, 1, d) ** 2
    kinetic = np.where(d == 0, np.pi ** 2 / 3, off) / (2 * dx * dx)
    e, u = np.linalg.eigh(kinetic + np.diag(x ** 4 / 4))
    keep = e - e[0] < 60.0 / beta
    e, u = e[keep], u[:, keep]
    xm = u.T @ (x[:, None] * u)
    w = np.exp(-beta * (e - e[0]))
    gap = e[None, :] - e[:, None]
    small = np.abs(gap) < 1e-12
    kubo = np.where(small, 1.0, (1 - np.exp(-beta * gap)) / (beta * np.where(small, 1.0, gap)))
    amp = w[:, None] * kubo * xm ** 2 / w.sum()
    return np.array([(amp * np.cos(gap * t)).sum() for t in times])


class QuarticTrap(HarmonicTrap):
    """``a sum_c x_c^4`` per atom (eV, A): three independent quartic oscillators about the origin."""

    def __init__(self, a):
        super().__init__(1.0)
        self.a = a

    def compute_torch(self, positions, species, system, sender, receiver, shifts, n_systems, version=-1,
                      forces=True, virial=True, **kw):
        e = self.a * (positions ** 4).sum(1)
        f = -4 * self.a * positions ** 3
        out = {"energy": positions.new_zeros(n_systems).index_add(0, system.long(), e), "forces": f}
        if virial:
            out["dE_dstrain"] = positions.new_zeros((n_systems, 3, 3)).index_add(
                0, system.long(), positions[:, :, None] * (-f)[:, None, :])
        return out


def test_kubo_reference_limits():
    """The DVR reference: converged in the grid, and the Kubo transform tends to the classical ``<x^2>`` at small
    beta."""
    t = np.linspace(0, 5, 11)
    np.testing.assert_allclose(kubo_xx(1.0, t), kubo_xx(1.0, t, n=600, half_width=9.0), atol=1e-8)
    beta = 0.05  # classical <x^2> of exp(-beta x^4/4) = 2 beta^(-1/2) Gamma(3/4)/Gamma(1/4)
    from math import gamma
    assert kubo_xx(beta, [0.0], n=800, half_width=14.0)[0] == pytest.approx(
        2 * beta ** -0.5 * gamma(0.75) / gamma(0.25), rel=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize("beta,P", [(1, 8), (8, 32)])
def test_quartic_rpmd_benchmark(beta, P):
    """Craig and Manolopoulos (2004) quartic oscillator: RPMD's Kubo-transformed C_xx is exact at t = 0 (within four
    standard errors), within 5% of C(0) up to t = 1.5, and at beta = 1 it loses amplitude at long times."""
    eps = units.kB * 300.0
    length = units.hbar / np.sqrt(MH * eps)
    tau_fs = units.hbar / eps / units.fs
    c = rpmd(Atoms("H" * 8, positions=np.zeros((8, 3))), QuarticTrap(eps / (4 * length ** 4)), beads=P,
             temperature=300.0 / beta, trajectories=64, steps=1200, timestep=0.25, sample_interval=4,
             max_lag=int(10 * tau_fs), equilibration=2000, seed=5)
    t = c.times / tau_fs
    got, err = c.position / length ** 2, c.position_error / length ** 2
    exact = kubo_xx(float(beta), t)
    assert abs(got[0] - exact[0]) < 4 * err[0]
    short = t <= 1.5
    assert np.all(np.abs(got[short] - exact[short]) < 0.05 * exact[0])
    if beta == 1:
        late = t >= 5.0
        assert np.abs(got[late]).mean() < 0.5 * np.abs(exact[late]).mean()


def test_argument_checks():
    atoms, model = atoms_at_origin(2), HarmonicTrap(K_TRAP)
    for kw in ({"method": "cmd"}, {"thermostat": None}, {"bias": object()}, {"checkpoint_dir": "x"},
               {"steps": 10, "sample_interval": 3}, {"trajectories": 0}, {"temperature": [300.0, 310.0]},
               {"max_lag": 99}, {"sampling_masses": {"H": 4.0}}):
        args = dict(beads=2, steps=12, equilibration=0, trajectories=2)
        args.update(kw)
        with pytest.raises(ValueError):
            rpmd(atoms, model, **args)


@pytest.mark.parametrize("crash", [12, 45])  # in the equilibration (31 force calls), in the dynamics
def test_rpmd_resumes_from_its_run_directory(tmp_path, crash):
    """Interrupted in either stage and called again, rpmd gives the uninterrupted result bit for bit; other
    arguments are refused."""
    kw = dict(beads=4, temperature=T, trajectories=4, steps=24, timestep=0.5, sample_interval=2, equilibration=30,
              seed=1, method="trpmd")
    ref = rpmd(atoms_at_origin(2), HarmonicTrap(K_TRAP), **kw)
    with pytest.raises(Crash):
        rpmd(atoms_at_origin(2), crash_after(HarmonicTrap(K_TRAP), crash), run_dir=tmp_path, checkpoint_interval=5,
             **kw)
    again = rpmd(atoms_at_origin(2), HarmonicTrap(K_TRAP), run_dir=tmp_path, checkpoint_interval=5, **kw)
    np.testing.assert_array_equal(again.position, ref.position)
    np.testing.assert_array_equal(again.velocity, ref.velocity)
    done = rpmd(atoms_at_origin(2), crash_after(HarmonicTrap(K_TRAP), 2), run_dir=tmp_path, checkpoint_interval=5,
                **dict(kw, max_lag=3))  # finished stages are restored: only the first evaluation of each runs
    np.testing.assert_array_equal(done.velocity, ref.velocity[:4])
    with pytest.raises(ValueError, match="other seed"):
        rpmd(atoms_at_origin(2), HarmonicTrap(K_TRAP), run_dir=tmp_path, checkpoint_interval=5, **dict(kw, seed=2))



def test_spectrum_of_a_cosine_has_its_line_and_area():
    """``spectrum`` of ``C(t) = c0 cos(w t)``: the line is at ``w`` within one grid step, its area
    ``int I dw / pi`` is ``c0`` for both windows, the quantum factor is ``beta hbar w / (1 - exp(-beta hbar w))`` at
    the line and 1 at zero frequency, and trailing axes transform independently."""
    from turbomace.pimd import spectrum

    w = np.sqrt(K_TRAP / MH) * units.fs  # 1/fs, a period of 64 fs
    t = np.arange(4001) * 0.5
    c = 3.0 * np.cos(w * t)
    for window in ("hann", "none"):
        nu, spec = spectrum(t, c, window=window)
        dnu = nu[1] - nu[0]
        line = w / (2 * np.pi * 2.99792458e-5)  # cm^-1
        assert abs(nu[np.argmax(spec)] - line) <= dnu
        assert np.trapezoid(spec, 2 * np.pi * 2.99792458e-5 * nu) / np.pi == pytest.approx(3.0, rel=2e-3)
    nu, spec = spectrum(t, c)
    _, spec_q = spectrum(t, c, temperature=T)
    j = np.argmax(spec)
    x = units.hbar / units.fs * 2 * np.pi * 2.99792458e-5 * nu[j] / (units.kB * T)
    assert spec_q[j] / spec[j] == pytest.approx(x / (1 - np.exp(-x)))
    assert spec_q[0] == spec[0]
    _, both = spectrum(t, np.stack([c, 2 * c], axis=1))
    np.testing.assert_allclose(both[:, 1], 2 * both[:, 0])
    for bad in (dict(times=t[1:], correlation=c[1:]), dict(times=t, correlation=c[:-1]),
                dict(times=t, correlation=c, window="gauss"), dict(times=t ** 1.01, correlation=c)):
        with pytest.raises(ValueError):
            spectrum(**bad)


def test_anharmonic_cost_gate_against_exact_harmonic_centroid(monkeypatch):
    """The PMFs, modified springs and internal masses all leave a harmonic centroid unchanged."""
    from bench import pimd_adiabatic_anharmonic as gate

    monkeypatch.setattr(gate, "polynomial", lambda x: 0.5 * x**2)
    monkeypatch.setattr(gate, "gradient", lambda x: x)
    grid = np.linspace(-10, 10, 501)
    for weight in (1., 1/6):
        p, force, _ = gate.centroid_reference(grid, .3, weight)
        np.testing.assert_allclose(p, np.exp(-grid**2 / 2), atol=1e-13)
        np.testing.assert_allclose(force, -grid, atol=1e-12)
    rng = np.random.default_rng(43)
    c, y, v, normal = rng.normal(size=(4, 16))
    reference = gate.centroid_velocity(grid, -grid, c.copy(), v.copy(), steps=400, dt=.01, stride=2)
    for omega in (3., 12.):
        history = gate.velocities(c.copy(), y.copy(), v.copy(), normal, .3, omega, 400, .01, 2, rng)
        np.testing.assert_allclose(history, reference, atol=1e-14)
