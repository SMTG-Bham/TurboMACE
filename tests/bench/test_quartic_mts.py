"""Conservative inner fit, operator splitting and rejection rules for #780."""

import numpy as np
import pytest
import torch
from ase import units
from ase.build import bulk

from bench import quartic_mts as mts


def test_opt_in_and_common_observations():
    options = ["--model", "test.tmace", "--seed", "123"]
    with pytest.raises(SystemExit):
        mts.parse_args(options)
    options.append("--experimental")
    assert mts.parse_args(options).ps == 24
    for suffix in (["--ps", "0"], ["--ps", "1"], ["--seed", "-1"], ["--temperature", "900"]):
        with pytest.raises(SystemExit):
            mts.parse_args(options + suffix)


def test_fixed_topology_requires_all_atoms():
    x = np.zeros((4096, 3))
    y = x.copy()
    y[-1] = [.5, .5, .5]
    assert mts.check_positions(y, x) == pytest.approx(np.sqrt(.75))
    for displacement in (1., np.nan, np.inf):
        y[-1] = [0., 0., displacement]
        with pytest.raises(ValueError, match="fixed list"):
            mts.check_positions(y, x)


def test_diagnostics_reject_energy_drift_and_spectrum_failures():
    ref = dict(temp=600., rms=.12, excursion=.02, drift=.001, peak_displacement=.51)
    p = np.array([.4, .6])
    assert mts.diagnostics(ref.copy(), ref, p, p)
    bad = dict(temp=613., rms=.13, excursion=.1, drift=-.01, peak_displacement=np.nan)
    assert not mts.diagnostics(bad, ref, np.array([.34, .66]), p)
    assert set(bad["failed"]) == {"excursion", "drift", "tv", "temperature_fraction",
                                  "rms_fraction", "peak_displacement"}


def test_fitted_energy_gradient_and_translation(monkeypatch):
    class Silicon:
        r_max = 6.

        @staticmethod
        def species_of(z):
            return np.zeros_like(z, dtype=np.int32)

    monkeypatch.setattr(mts, "tensor", torch.as_tensor)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * 2
    tetra = mts.Tetrahedra(Silicon(), atoms)
    radial = mts.Radial(Silicon(), atoms)
    rng = np.random.default_rng(88)
    u = torch.as_tensor(rng.normal(0, .02, atoms.positions.shape))
    z = tetra.features(u) / mts.STEP
    mats = {}
    for degree in (3, 4):
        terms = mts.derivatives(degree)
        w = torch.as_tensor(rng.normal(0, .01, len(terms[0][0])))
        mats[degree] = mts.coefficients(w, terms)
        torch.testing.assert_close(tetra.force(mts.grad(z, mats[degree])).flatten(),
                                   mts.design(tetra, z, terms) @ w)
    coeffs = torch.as_tensor(rng.normal(0, .01, (5, mts.DEGREES)))
    add = mts.correction(tetra, radial, (mats, coeffs))
    u.requires_grad_()
    force, energy = add(u, energy=True)
    torch.testing.assert_close(force, -torch.autograd.grad(energy, u)[0])
    torch.testing.assert_close(force.sum(0), torch.zeros(3, dtype=u.dtype), atol=1.e-11, rtol=0)


def _verlet(x, v, spring, mass, stride, count):
    dt = units.fs * stride
    for _ in range(count):
        v -= .5 * dt * spring * x / mass
        x += dt * v
        v -= .5 * dt * spring * x / mass
    return x, v


def test_harmonic_folding_matches_four_steps():
    rng = np.random.default_rng(20)
    x, v = rng.normal(size=(2, 8, 3))
    mass = np.ones((len(x), 1)) * 28.
    jac = (-3. * torch.eye(3, dtype=torch.complex128)).expand(2, 2, 2, 3, 3)
    advance = mts.compose(np.zeros_like(x), mass, jac, torch.zeros_like(torch.as_tensor(x)), 4, 2)
    y, w = advance(x, v - .5 * units.fs * 4 * 3 * x / mass)
    w -= .5 * units.fs * 4 * 3 * y / mass
    np.testing.assert_allclose((y, w), _verlet(x, v, 3., mass, 1, 4), rtol=0., atol=1.e-13)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("count", [1, 2, 4])
def test_captured_interval_matches_verlet_and_reverses(count):
    x, v = np.random.default_rng(91).normal(size=(2, 64, 3))
    mass = np.full((len(x), 1), 28.)
    advance = mts.capture_interval(lambda q: -3. * q, count, np.zeros_like(x), mass, 2)

    def step(q, u):
        y, w = advance(q, u - .5 * units.fs * (2 * count) * 3 * q / mass)
        return y, w - .5 * units.fs * (2 * count) * 3 * y / mass

    y, w = step(x, v)
    np.testing.assert_allclose((y, w), _verlet(x.copy(), v.copy(), 3., mass, 2, count), rtol=0., atol=1.e-13)
    np.testing.assert_allclose(step(y, -w), (x, -v), rtol=0., atol=1.e-13)
