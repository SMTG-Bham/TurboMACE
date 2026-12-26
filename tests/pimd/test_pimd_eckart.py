"""Angular projection of the molecular closing spring (#1089)."""

import numpy as np
import pytest
import torch
from turbomace.pimd._eckart import _EckartSpring


def test_eckart_against_direct_so3_quadrature():
    """Integrate every angle explicitly, without a fit, singular frames or Bessel functions."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(657)
    kT, omega = .71, 1.2
    x, y = rng.normal(scale=.45, size=(2, 4, 5, 3))
    x -= x.mean(axis=-2, keepdims=True)
    y -= y.mean(axis=-2, keepdims=True)
    y[1] = -x[1]  # improper optimum
    x[2, :, 2] = 0.
    y[3] = 0.
    spring = _EckartSpring(kT, omega, "cpu")
    e, fx, fy = spring(torch.from_numpy(x), torch.from_numpy(y))
    phi = np.arange(28) * (2 * np.pi / 28)
    cos, weights = np.polynomial.legendre.leggauss(20)
    angles = np.stack(np.meshgrid(phi, np.arccos(cos), phi, indexing="ij"), axis=-1)
    rotations = Rotation.from_euler("ZYZ", angles.reshape(-1, 3)).as_matrix()
    w = np.broadcast_to(weights[None, :, None], angles.shape[:-1]).ravel() / (2 * len(phi)**2)
    for i, (a, b) in enumerate(zip(x, y)):
        d = a @ rotations - b
        prob = w * np.exp(-.5 * omega**2 * (d * d).sum((1, 2)) / kT)
        assert float(e[i]) == pytest.approx(-kT * np.log(prob.sum()), abs=1.e-12)
        mean = np.average(rotations, weights=prob, axis=0)
        np.testing.assert_allclose(fx[i], omega**2 * (b @ mean.T - a), rtol=0, atol=1.e-12)
        np.testing.assert_allclose(fy[i], omega**2 * (a @ mean - b), rtol=0, atol=1.e-12)


@pytest.mark.parametrize("s", [1.e-8, 1., 500., 1.e7])
def test_projected_spring_at_singular_and_degenerate_ends(s):
    from scipy.special import i0e, i1e

    spring = _EckartSpring(1., 1., "cpu")
    a = np.sqrt(s / 2) * torch.eye(3, dtype=torch.float64)
    x = torch.cat((a, -a))
    linear = x[[0, 3]]
    energy, fx, fy = spring(linear, linear)
    assert float(energy) == pytest.approx(-np.log(-np.expm1(-2 * s) / (2 * s)), abs=2.e-12)
    langevin = 1 / np.tanh(s) - 1 / s if s > 1.e-4 else s / 3
    torch.testing.assert_close(fx, (langevin - 1) * linear, rtol=1.e-8, atol=1.e-11)
    torch.testing.assert_close(fx, fy)
    # Haar angle density (1 - cos(theta))/pi, trace(-R) = -1 - 2 cos(theta).
    energy, fx, fy = spring(x, -x)
    expected = 2 * s - np.log(i0e(2 * s) + i1e(2 * s))
    assert float(energy) == pytest.approx(expected, rel=1.e-14, abs=2.e-12)
    torch.testing.assert_close(fx, -fy)
    torch.testing.assert_close(fx, x * (fx[0, 0] / x[0, 0]), rtol=1.e-11, atol=1.e-11)


def test_angular_forces_are_conservative_and_have_no_net_torque():
    rng = np.random.default_rng(1)
    spring = _EckartSpring(.1, 6., "cpu")
    x, y, dx, dy = torch.from_numpy(rng.normal(size=(4, 3, 7, 3)))
    x -= x.mean(-2, keepdim=True)
    y -= y.mean(-2, keepdim=True)
    _, fx, fy = spring(x, y)
    for q, f in ((x, fx), (y, fy)):
        assert f.sum(dim=-2).abs().max() < 1.e-12
        assert torch.linalg.cross(q, f).sum(dim=-2).abs().max() < 1.e-12
    h = 2.e-5
    plus = spring(x + h * dx, y + h * dy)[0]
    minus = spring(x - h * dx, y - h * dy)[0]
    torch.testing.assert_close((minus - plus) / (2 * h), (fx * dx + fy * dy).sum((-1, -2)),
                               rtol=1.e-7, atol=1.e-7)
