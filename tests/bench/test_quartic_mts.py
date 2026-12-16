"""Conservative inner fit, operator splitting and rejection rules for #780."""

import numpy as np
import pytest
import torch
from ase import units

from bench import quartic_mts as mts
from turbomace.md import _quartic as core


def test_opt_in_and_common_observations():
    options = ["--model", "test.tmace", "--seed", "123"]
    with pytest.raises(SystemExit):
        mts.parse_args(options)
    options.append("--experimental")
    assert mts.parse_args(options).ps == 24
    for suffix in (["--ps", "0"], ["--ps", "1"], ["--seed", "-1"], ["--temperature", "1250"],
                   ["--element", "Xe"], ["--repeat", "1"], ["--sample-fs", "5"], ["--outer-fs", "6"],
                   ["--inner-fs", "3"], ["--element", "C"]):
        with pytest.raises(SystemExit):
            mts.parse_args(options + suffix)


def test_fast_modes_require_fine_controls():
    base = ["--experimental", "--model", "test.tmace", "--seed", "5",
            "--element", "C", "--sample-fs", "8"]
    for flag in (["--outer-fs", "2", "--inner-fs", ".5"], ["--inner-fs", ".25"]):
        with pytest.raises(SystemExit):
            mts.parse_args(base + flag)
        assert mts.parse_args(base + flag + ["--fine"]).fine
    with pytest.raises(SystemExit):
        mts.parse_args(base + ["--outer-fs", "2", "--inner-fs", "2", "--fine"])
    args = mts.parse_args(base + ["--outer-fs", "2", "--inner-fs", ".25", "--fine"])
    assert args.outer_fs / args.inner_fs == 8


def test_fixed_topology_requires_all_atoms():
    x = np.zeros((4096, 3))
    y = x.copy()
    y[-1] = [.5, .5, .5]
    assert core.check_positions(y, x) == pytest.approx(np.sqrt(.75))
    for displacement in (1., np.nan, np.inf):
        y[-1] = [0., 0., displacement]
        with pytest.raises(ValueError, match="fixed list"):
            core.check_positions(y, x)


def test_diagnostics_reject_energy_drift_and_spectrum_failures():
    ref = dict(temp=600., rms=.12, excursion=.02, drift=.001, peak_displacement=.51)
    p = np.array([.4, .6])
    assert mts.diagnostics(ref.copy(), ref, p, p)
    bad = dict(temp=613., rms=.13, excursion=.1, drift=-.01, peak_displacement=np.nan)
    assert not mts.diagnostics(bad, ref, np.array([.34, .66]), p)
    assert set(bad["failed"]) == {"excursion", "drift", "tv", "temperature_fraction",
                                  "rms_fraction", "peak_displacement"}


@pytest.mark.parametrize("element", ["Si", "Ge", "C"])
def test_fitted_energy_gradient_and_translation(monkeypatch, element):
    class MockModel:
        r_max = 6.

        @staticmethod
        def species_of(z):
            return np.zeros_like(z, dtype=np.int32)

    monkeypatch.setattr(core, "tensor", torch.as_tensor)
    args = mts.parse_args(["--experimental", "--model", "test.tmace", "--seed", "92", "--temperature", "900",
                           "--element", element, "--outer-fs", "4", "--inner-fs", "1", "--sample-fs", "8"])
    atoms = mts.lattice(args) * 4
    assert set(atoms.get_chemical_symbols()) == {element}
    tetra = core.Tetrahedra(MockModel(), atoms)
    radial = core.Radial(MockModel(), atoms)
    rng = np.random.default_rng(88)
    u = torch.as_tensor(rng.normal(0, .02, atoms.positions.shape))
    z = tetra.features(u) / core.STEP
    mats = {}
    for degree in (3, 4):
        terms = core.derivatives(degree)
        w = torch.as_tensor(rng.normal(0, .01, len(terms[0][0])))
        mats[degree] = core.coefficients(w, terms)
        torch.testing.assert_close(tetra.force(core.grad(z, mats[degree])).flatten(),
                                   core.design(tetra, z, terms) @ w)
    if element == "Si":
        assert len(radial.counts) == 5
    if element == "C":
        assert len(radial.counts) > 5
    coeffs = torch.as_tensor(rng.normal(0, .01, (len(radial.counts), core.DEGREES)))
    add = core.correction(tetra, radial, (mats, coeffs))
    u.requires_grad_()
    force, energy = add(u, energy=True)
    torch.testing.assert_close(force, -torch.autograd.grad(energy, u)[0])
    torch.testing.assert_close(force.sum(0), torch.zeros(3, dtype=u.dtype), atol=1.e-11, rtol=0)


def test_sampling_resolves_high_frequency_carbon_trace():
    t = np.arange(3000) * .008  # ps
    trace = np.sin(2 * np.pi * 40 * t)
    spectrum = mts.power(trace[:, None, None])
    assert np.fft.rfftfreq(len(t), .008)[np.argmax(spectrum)] == pytest.approx(40.)


@pytest.mark.parametrize("dt", [.25, .5, 1, 2, 4, 8])
def test_common_observation_grid(dt):
    args = mts.parse_args(["--experimental", "--model", "test.tmace", "--seed", "1",
                           "--element", "C", "--repeat", "4", "--sample-fs", "8",
                           "--fine", "--inner-fs", ".5", "--outer-fs", "4"])
    assert args.fine and args.inner_fs == .5
    atoms = mts.lattice(args) * args.repeat
    x0 = atoms.positions.copy()
    v0 = np.random.default_rng(2).normal(0., .01, x0.shape)
    calls = []

    def full(x):
        calls.append(x[0, 0])
        return dict(energy=np.asarray(.5 * ((x - x0)**2).sum()), forces=x0 - x)

    def step(x, v):
        return x + v * dt * units.fs, v

    row, _, spectrum = mts.trial((x0, v0), atoms, full, step, dt, 96, args.sample_fs)
    assert len(calls) == 1 + int(96 / dt)
    assert len(spectrum) == (96 // args.sample_fs + 1) // 2 + 1
    assert np.isfinite(row["excursion"])
    np.testing.assert_allclose(spectrum.sum(), 1.)


def _verlet(x, v, spring, mass, stride, count):
    dt = units.fs * stride
    for _ in range(count):
        v -= .5 * dt * spring * x / mass
        x += dt * v
        v -= .5 * dt * spring * x / mass
    return x, v


def test_perturbed_reference_moves_two_atoms_without_changing_momentum():
    x = np.ones((512, 3))
    v = np.random.default_rng(78).random(x.shape)
    q, w = mts.perturbed_state((x, v))
    np.testing.assert_array_equal(x, np.ones_like(x))
    np.testing.assert_array_equal(v, w)
    np.testing.assert_array_equal(q.sum(axis=0), x.sum(axis=0))
    assert np.count_nonzero(q - x) == 2
    assert np.max(np.abs(q - x)) == pytest.approx(1.e-10, abs=1.e-15)


@pytest.mark.parametrize("count, stride", [(4, 1.), (4, 2.), (8, 1.), (16, .25), (32, .25)])
def test_harmonic_folding_matches_verlet(count, stride):
    rng = np.random.default_rng(20)
    x, v = rng.normal(size=(2, 8, 3))
    mass = np.ones((len(x), 1)) * 28.
    jac = (-3. * torch.eye(3, dtype=torch.complex128)).expand(2, 2, 2, 3, 3)
    advance = mts.compose(np.zeros_like(x), mass, jac, torch.zeros_like(torch.as_tensor(x)), count, 2, stride)
    y, w = advance(x, v - .5 * units.fs * (stride * count) * 3 * x / mass)
    w -= .5 * units.fs * (stride * count) * 3 * y / mass
    np.testing.assert_allclose((y, w), _verlet(x, v, 3., mass, stride, count), rtol=0., atol=1.e-13)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("count", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("stride", [.25, .5, 1, 2])
def test_captured_interval_matches_verlet_and_reverses(count, stride):
    x, v = np.random.default_rng(91).normal(size=(2, 64, 3))
    mass = np.full((len(x), 1), 28.)
    advance = core.capture_interval(lambda q: -3. * q, count, np.zeros_like(x), mass, stride)

    def step(q, u):
        y, w = advance(q, u - .5 * units.fs * (stride * count) * 3 * q / mass)
        return y, w - .5 * units.fs * (stride * count) * 3 * y / mass

    y, w = step(x, v)
    np.testing.assert_allclose((y, w), _verlet(x.copy(), v.copy(), 3., mass, stride, count), rtol=0., atol=1.e-13)
    np.testing.assert_allclose(step(y, -w), (x, -v), rtol=0., atol=1.e-13)
