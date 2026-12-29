"""GLE mode covariance, PILE limit, packing and checkpoint continuation."""

from io import StringIO

import numpy as np
import pytest
from ase import Atoms

from support.exact_refs import trap_potential
from support.pimd_helpers import HarmonicTrap
from support.tolerances import assert_batch_equal
from turbomace import units
from turbomace.pimd import PILE, pimd
from turbomace.pimd.forces import Contraction
from turbomace.pimd.gle import PIGLET
from turbomace.pimd.normal_modes import frequencies
from turbomace.pimd.thermostats import thermostat_from_dict


def bath(P, temp):
    A = np.tile([[0.04, 0.1], [-0.1, 0.2]], (P, 1, 1))
    C = np.tile([[1, 0.07], [0.07, 1.2]], (P, 1, 1)) * temp * P
    return PIGLET(A, C, temp)


@pytest.mark.parametrize("P,mode_state", [(1, False), (4, False), (4, True)])
def test_gle_checkpoint_and_batch(tmp_path, monkeypatch, P, mode_state):
    monkeypatch.setenv("TM_PIMD_SYNC", "4")
    T = 300
    thermostat = bath(P, T)
    atom = Atoms("H", positions=[[0.2, 0, 0]])
    options = dict(beads=P, thermostat=thermostat, temperature=T, timestep=0.2, log_interval=1,
                   seed=5, structure_ids=[8], steps=8, skin=0.0001, mode_state=mode_state)
    full, = pimd([atom], HarmonicTrap(0.4), **options)
    pair = pimd([atom, atom], HarmonicTrap(0.4), **dict(options, structure_ids=[7, 8]))[1]
    cp = tmp_path / "restart"
    pimd([atom], HarmonicTrap(0.4), **dict(options, steps=4, checkpoint_dir=cp, checkpoint_interval=4))
    resumed, = pimd([atom], HarmonicTrap(0.4), **options, checkpoint_dir=cp, checkpoint_interval=4)
    for other in (pair, resumed):  # beside another structure: on macOS to rounding; a restart: its bits
        same = assert_batch_equal if other is pair else np.testing.assert_array_equal
        same(other.beads, full.beads)
        same(other.bead_momenta, full.bead_momenta)
        same(other.log, full.log)
    altered = PIGLET(2 * thermostat.A, thermostat.C, T)
    with pytest.raises(ValueError, match="different thermostat"):
        pimd([atom], HarmonicTrap(0.4), **dict(options, thermostat=altered), checkpoint_dir=cp)
    with pytest.raises(ValueError, match="physical temperature"):
        pimd([atom], HarmonicTrap(0.4), **dict(options, temperature=200))
    with pytest.raises(ValueError, match="sampling_masses change the frequencies"):
        pimd([atom], HarmonicTrap(0.4), sampling_masses={"H": 4.0}, **options)


def test_gle_exact_ou_covariance_and_serialisation():
    b = bath(4, 300)
    drift, noise = b.propagator(0.13)
    cov = units.kB * b.C
    np.testing.assert_allclose(drift @ cov @ drift.transpose(0, 2, 1) + noise @ noise.transpose(0, 2, 1), cov)
    assert thermostat_from_dict(b.to_dict()).to_dict() == b.to_dict()
    xml = StringIO('<thermostat mode="gle"><A shape="(1,1)" units="inversepicosecond">[2]</A>'
                   '<C shape="(1,1)" units="kelvin">[300]</C></thermostat>')
    parsed = PIGLET.from_xml(xml, temperature=300)
    np.testing.assert_array_equal(parsed.A, [[[0.002]]])
    np.testing.assert_array_equal(parsed.C, [[[300]]])
    full = "<simulation><ensemble><temperature units='kelvin'>300</temperature></ensemble>" + xml.getvalue() + "</simulation>"
    assert PIGLET.from_xml(StringIO(full)).temperature == 300
    with pytest.raises(ValueError, match="ensemble temperature"):
        PIGLET.from_xml(StringIO(full), temperature=275)


def test_rotating_gle_with_zero_and_weak_dissipation():
    from scipy.integrate import quad_vec
    from scipy.linalg import expm

    c = 300. * np.eye(2)
    dt = .2
    rotation = np.array([[0., .3], [-.3, 0.]])
    damping = rotation.copy()
    damping[1, 1] = 1e-15
    fit = PIGLET([rotation, damping], [c, c], 300.)
    drift, noise = fit.propagator(dt)
    np.testing.assert_array_equal(noise[0], np.zeros((2, 2)))
    np.testing.assert_allclose(drift[0] @ drift[0].T, np.eye(2), atol=2e-16)
    # The continuous noise enters only the auxiliary momentum. Integrate its propagated outer product.
    def covariance(t):
        column = expm(-damping * t)[:, 1]
        return (2 * damping[1, 1] * 300. * units.kB) * np.outer(column, column)

    expected, _ = quad_vec(covariance, 0., dt, epsabs=1e-34)
    np.testing.assert_allclose(noise[1] @ noise[1].T, expected, rtol=1e-13, atol=0.)
    with pytest.raises(ValueError, match="positive semidefinite"):
        PIGLET([[[1., 3.], [0., 1.]]], [c], 300.)


def test_gle_resolves_weak_and_strong_damping_in_one_mode():
    damping = np.array([1e-14, 1e3])
    fit = PIGLET([np.diag(damping)], [300. * np.eye(2)], 300.)
    dt = 2.
    _, noise = fit.propagator(dt)
    expected = np.diag(300. * units.kB * -np.expm1(-2. * damping * dt))
    np.testing.assert_allclose(noise[0] @ noise[0].T, expected, rtol=2e-13, atol=0.)


def test_pile_limit_and_extended_heat():
    P, T = 4, 250
    atom = Atoms("HHe", positions=[[0.2, 0, 0], [2, 0, 0]])
    gamma = 2 * frequencies(P) * P * units.kB * T / units.hbar * units.fs
    gamma[0] = 1 / 50
    thermostat = PIGLET(gamma[:, None, None], np.full((P, 1, 1), T * P), T)
    opts = dict(beads=P, temperature=T, steps=20, timestep=0.2, seed=18, log_interval=1)
    ref = pimd(atom, HarmonicTrap(0.6), thermostat=PILE(tau=50), **opts)
    run = pimd(atom, HarmonicTrap(0.6), thermostat=thermostat, **opts)
    np.testing.assert_allclose(run.beads, ref.beads, atol=2e-14)
    np.testing.assert_allclose(run.bead_momenta, ref.bead_momenta, atol=2e-14)
    # At P=1 in a flat potential only O changes the kinetic energy. The extended
    # energy (including auxiliary kinetic energy and heat) is exactly conserved.
    free = pimd(atom, HarmonicTrap(0), thermostat=bath(1, T), **dict(opts, beads=1))
    np.testing.assert_allclose(free.log["conserved"], free.log["conserved"][0], atol=1e-13)


@pytest.mark.parametrize("splitting, free_ring", [("obabo", "exact"), ("bcocb", "exact"), ("bcocb", "cayley")])
def test_harmonic_benchmark_gives_the_timestep_error_of_the_driver(splitting, free_ring):
    """``bench.pimd_gle_harmonic`` solves for the stationary averages of a harmonic mode without a trajectory. At 3700
    cm^-1 and 1 fs the default order is 12% off there, and a run of the driver agrees with it for every order. BCOCB
    with the Cayley step and white noise has no timestep error, for 32 beads too."""
    from bench.pimd_gle_harmonic import harmonic
    from turbomace.pimd.rpmd import C_CM_PER_FS

    P, T, wavenumber = 4, 300.0, 3700.0
    fit = bath(P, T)
    w = 2 * np.pi * C_CM_PER_FS * wavenumber / units.fs
    limit = harmonic(fit, wavenumber, 0.01)
    expected = harmonic(fit, wavenumber, 1.0, splitting, free_ring)
    errors = np.divide(expected, limit) - 1
    assert (errors > 0.1).all() if splitting == "obabo" else (np.abs(errors) < 0.01).all()
    atoms = Atoms("H" * 32, positions=0.02 * np.arange(32)[:, None] * np.ones(3), masses=[1.0] * 32)
    res = pimd([atoms] * 8, HarmonicTrap(w * w), beads=P, temperature=T, timestep=1.0, steps=500, thermostat=fit,
               init="free", seed=6, log_interval=5, splitting=splitting, free_ring=free_ring)
    quantum = 0.25 * units.hbar * w / np.tanh(units.hbar * w / (2 * units.kB * T))  # eV per coordinate, both energies
    got = [np.mean([r.mean(name, 100.0)[0] for r in res]) / (96 * quantum) for name in ("potential", "kinetic_cv")]
    np.testing.assert_allclose(got, expected, rtol=0.04)
    if free_ring == "cayley":
        white = PIGLET(np.full((32, 1, 1), 0.1), np.full((32, 1, 1), 32 * T), T)
        exact = trap_potential(32, 1.0, w * w, T) / quantum
        np.testing.assert_allclose(harmonic(white, wavenumber, 1.0, splitting, free_ring), exact, rtol=1e-9)


def test_harmonic_check_matches_fully_refreshed_split_centroid():
    """With a full refresh each step the exact width is SplitSampling.slow_only."""
    from bench.pimd_gle_harmonic import harmonic
    from turbomace.pimd.rpmd import C_CM_PER_FS

    T, wn, dt, interval = 300., 3700., .5, 4
    bath = PIGLET([[[2000.]]], [[[T]]], T)
    w = 2 * np.pi * C_CM_PER_FS * wn
    x = units.hbar * w / (2 * units.fs * units.kB * T)
    a = (dt * w / 2)**2
    q2, _ = harmonic(bath, wn, dt, "bcocb", interval=interval, correction=1.)
    assert q2 == pytest.approx((np.tanh(x) / x) * (1 - a) / (1 - interval * a), rel=1e-12)


@pytest.mark.parametrize("splitting", ["obabo", "bcocb"])
@pytest.mark.parametrize("scheme", ["exact", "cayley"])
def test_harmonic_period_without_a_delayed_force_is_the_unsplit_step(splitting, scheme):
    from bench.pimd_gle_harmonic import harmonic

    args = (bath(6, 300.), 3700., .5, splitting, scheme)
    ref = harmonic(*args)
    assert harmonic(*args, interval=1, correction=.7) == ref
    np.testing.assert_allclose(harmonic(*args, interval=4), ref, rtol=2e-11)
    assert abs(harmonic(*args, interval=4, correction=.1)[0] - ref[0]) > .001


def test_harmonic_comparison_includes_pile_and_eco(capsys):
    from bench.pimd_gle_harmonic import harmonic, main
    from turbomace.pimd.eco import eco_fit, reduced_cutoff

    x = reduced_cutoff(3700., 300.)
    for cutoff in (None, 4000):
        ratios = frequencies(16) if cutoff is None else eco_fit(16, reduced_cutoff(cutoff, 300.)).ratios
        exact = np.sum(x**2 / (x**2 + (16 * ratios)**2)) * (2 * np.tanh(x / 2) / x)
        got = harmonic(None, 3700, .5, "bcocb", "cayley", beads=16, temperature=300., eco=cutoff)
        np.testing.assert_allclose(got, [exact, exact], rtol=2e-10)
    main(["--beads", "16", "--temperature", "300", "--eco", "4000", "--free-ring", "cayley",
          "--splitting", "bcocb", "--frequencies", "3700", "--timestep", "0.5"])
    assert capsys.readouterr().out.splitlines()[-1] == f"3700 {exact:.6f} {exact:.6f}"
    with pytest.raises(SystemExit):
        main(["fit.xml", "--eco", "4000"])
    with pytest.raises(SystemExit):
        main(["--beads", "6"])


def test_harmonic_rejects_bad_periods_and_unstable_kicks():
    from bench.pimd_gle_harmonic import harmonic

    fit = bath(6, 300)
    for kwargs in (dict(interval=0), dict(interval=1.5), dict(interval=True), dict(correction=np.nan),
                   dict(free_ring="full"), dict(splitting="none"), dict(eco=4000)):
        with pytest.raises(ValueError):
            harmonic(fit, 3700., .5, **kwargs)
    with pytest.raises(ValueError, match="no stable stationary covariance"):
        harmonic(fit, 3700., .5, "bcocb", interval=8, correction=1.)
    with pytest.raises(ValueError, match="positive"):
        harmonic(None, 0., .5, beads=4, temperature=300.)


@pytest.mark.parametrize("splitting", ["obabo", "bcocb"])
def test_gle_all_bead_correction_at_every_step(splitting):
    """With a full correction at every call, the cheap model drops out."""
    atom = Atoms("H", positions=[[.2, 0., 0.]])
    kw = dict(beads=4, temperature=300., timestep=.5, thermostat=bath(4, 300.), splitting=splitting,
              steps=20, init="free", log_interval=4)
    full, = pimd([atom], HarmonicTrap(3.), **kw)
    split, = pimd([atom], HarmonicTrap(2.), contraction=Contraction(HarmonicTrap(3.), beads=4), **kw)
    for name in ("beads", "bead_momenta"):
        np.testing.assert_allclose(getattr(split, name), getattr(full, name), rtol=0, atol=1e-12)
    for name in ("kinetic_cv", "potential"):
        np.testing.assert_allclose(split.log[name], full.log[name], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="every bead"):
        pimd([atom], HarmonicTrap(2.), contraction=Contraction(HarmonicTrap(3.), beads=2), **kw)
    with pytest.raises(ValueError, match="every bead"):
        pimd([atom], HarmonicTrap(2.), contraction=Contraction(HarmonicTrap(3.), beads=1),
             **dict(kw, beads=1, thermostat=bath(1, 300.)))


@pytest.mark.parametrize("modes", [False, True])
@pytest.mark.parametrize("splitting", ["obabo", "bcocb"])
def test_gle_resumes_between_full_force_calls(tmp_path, modes, splitting):
    from support.pimd_helpers import Crash, crash_after
    from turbomace import TurboMACEWarning
    from turbomace.pimd.checkpoint import latest, read_meta

    atom = Atoms("H", positions=[[.2, 0., 0.]])
    slow = HarmonicTrap(3.)
    kw = dict(beads=4, temperature=300., timestep=.5, thermostat=bath(4, 300.), splitting=splitting,
              steps=16, seed=2, init="free", log_interval=4, mode_state=modes,
              contraction=Contraction(slow, beads=4, interval=4))
    with pytest.warns(TurboMACEWarning, match="PIGLET"):
        ref, = pimd([atom], HarmonicTrap(2.), **kw)
    assert slow.calls == 5
    kw.update(checkpoint_dir=tmp_path, checkpoint_interval=2)
    with pytest.warns(TurboMACEWarning, match="PIGLET"), pytest.raises(Crash):
        pimd([atom], crash_after(HarmonicTrap(2.), 7), **kw)
    assert read_meta(latest(tmp_path))["step"] == 6
    with pytest.warns(TurboMACEWarning, match="PIGLET"):
        resumed, = pimd([atom], HarmonicTrap(2.), **kw)
    for name in ("beads", "bead_momenta", "log"):
        np.testing.assert_array_equal(getattr(ref, name), getattr(resumed, name))
    with pytest.raises(ValueError, match="multiple of"):
        pimd([atom], HarmonicTrap(2.), **dict(kw, log_interval=2))


@pytest.mark.parametrize("splitting", ["obabo", "bcocb"])
def test_gle_delayed_force_agrees_with_period_covariance(splitting):
    """Four walkers of 64 independent 3D oscillators, 151 frames each. The largest relative discrepancy
    in either energy over seeds 4, 8, 12, 16, 20 and 24 was 2.04% or less. Allow 3.5% for sampling."""
    from bench.pimd_gle_harmonic import harmonic
    from turbomace import TurboMACEWarning
    from turbomace.pimd.rpmd import C_CM_PER_FS

    P, T, wn, dt, delay, fraction = 4, 300., 3700., .5, 4, .25
    fit = bath(P, T)
    w = 2 * np.pi * C_CM_PER_FS * wn / units.fs
    expected = harmonic(fit, wn, dt, splitting, interval=delay, correction=fraction)
    atoms = Atoms("H" * 64, positions=np.zeros((64, 3)), masses=np.ones(64))
    with pytest.warns(TurboMACEWarning, match="PIGLET"):
        result = pimd([atoms] * 4, HarmonicTrap((1 - fraction) * w**2), beads=P, temperature=T, timestep=dt,
                      steps=800, thermostat=fit, init="free", seed=4, log_interval=delay, splitting=splitting,
                      contraction=Contraction(HarmonicTrap(w**2), beads=P, interval=delay))
    quantum = .25 * units.hbar * w / np.tanh(units.hbar * w / (2 * units.kB * T))
    observed = [np.mean([r.mean(name, 100.)[0] for r in result]) / (3 * len(atoms) * quantum)
                for name in ("potential", "kinetic_cv")]
    np.testing.assert_allclose(observed, expected, rtol=.035)


def test_md_single_bead_gle_white_noise_limit_and_heat():
    from turbomace.md import Langevin, MD, NVT
    from turbomace.md.gle import GLE

    atom = Atoms("He", positions=[[0.1, 0, 0]])
    atom.set_velocities([[0.2, 0.1, 0.1]])
    opts = dict(fix_com=False, timestep=0.2, log_interval=1, seed=12, noise="hash")
    def run(thermo):
        return MD(HarmonicTrap(0), ensemble=NVT(thermo), **opts).run([atom], steps=7, temperature=300)[0]
    ref = run(Langevin(0.1))
    actual = run(GLE([[0.1]], [[300]], 300))
    np.testing.assert_allclose(actual.atoms.positions, ref.atoms.positions, atol=1e-14)
    np.testing.assert_allclose(actual.atoms.get_velocities(), ref.atoms.get_velocities(), atol=1e-14)
    b = bath(1, 300)
    result = run(GLE(b.A[0], b.C[0], 300))
    np.testing.assert_allclose(result.log["conserved"], result.log["conserved"][0], atol=1e-13)


def test_md_gle_restores_auxiliary_momenta_heat_and_fit(tmp_path):
    from ase.io import read, write
    from turbomace.md import GLE, MD, NVT

    atom = Atoms("HHe", positions=[[.2, 0, 0], [-.1, .4, 0.]])
    b = bath(1, 300)
    def md(drift):
        return MD(HarmonicTrap(.7), ensemble=NVT(GLE(drift, b.C[0], 300)), timestep=.2,
                  log_interval=1, seed=4, fix_com=False)
    driver = md(b.A[0])
    opts = dict(temperature=300, structure_ids=[6])
    full = driver.run(atom, steps=9, **opts)
    first = driver.run(atom, steps=4, **opts)
    path = tmp_path / "bath.traj"
    write(path, first.atoms)
    resumed = driver.run(read(path), first_step=4, steps=5, **opts)
    np.testing.assert_array_equal(resumed.atoms.positions, full.atoms.positions)
    np.testing.assert_array_equal(resumed.atoms.get_momenta(), full.atoms.get_momenta())
    np.testing.assert_array_equal(resumed.log["conserved"], full.log["conserved"][-5:])
    for name in ("aux", "heat"):
        np.testing.assert_array_equal(resumed.atoms.info["turbomace_gle"]["bath"][name],
                                      full.atoms.info["turbomace_gle"]["bath"][name])
    with pytest.raises(ValueError, match="matching saved bath"):
        md(2 * b.A[0]).run(read(path), first_step=4, steps=5, **opts)


def test_md_coloured_gle_stationary_harmonic_variances():
    from scipy.linalg import solve_continuous_lyapunov

    from turbomace.md import GLE, MD, NVT

    temperature, k = 300.0, 1.5
    A = np.array([[0.1, 0.2], [-0.1, 0.2]])
    C = temperature * np.array([[1.0, 0.65], [0.65, 2.0]])
    atoms = Atoms("H" * 32, positions=np.random.default_rng(1).normal(0, 0.1, (32, 3)))
    # In (sqrt(k)*q, p/sqrt(m), auxiliary) coordinates, the two physical
    # diagonal variances are twice the potential and kinetic energy per axis.
    omega = units.fs * np.sqrt(k / atoms.get_masses()[0])
    drift = np.zeros((3, 3))
    drift[0, 1], drift[1, 0], drift[1:, 1:] = -omega, omega, A
    diffusion = np.zeros_like(drift)
    diffusion[1:, 1:] = (A @ C + C @ A.T) * units.kB
    exact = np.diag(solve_continuous_lyapunov(drift, diffusion))[:2]
    driver = MD(HarmonicTrap(k), ensemble=NVT(GLE(A, C, temperature)), timestep=0.5,
                fix_com=False, seed=47, log_interval=4)
    result = driver.run(atoms, steps=640, temperature=temperature)
    sample = result.log[result.log["step"] >= 240]
    variances = 2 * np.array([sample[key].mean() for key in ("energy", "kinetic")]) / (3 * len(atoms))
    np.testing.assert_allclose(variances, exact, rtol=0.09)
